use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use vesuvite_gpu_abi::identity::{CacheModeSet, IdentityCaps};
use vesuvite_gpu_abi::{DeviceCapabilities, HostBackend, PipelineBinaryKind, PrecompileOutcome, PrecompileResult};

use super::Shader;
use super::created::{CatalogDefect, CatalogSnapshot, ListedShaders, ShaderFileIndex};
use super::host::sidecar::{AliasKind, ExpectedStageIdentity};
use super::host::{GraphicsState, HostPipeline, PrecompileAttempt, ps_uses_dual_src, sidecar};
use super::make::{GplPrewarmScope, Pending, PrepareCodeHold};

mod budget;
mod only;
mod rebind;
mod settle;

use budget::Budget;
pub use budget::{NoRoom, room_to_prepare};
use rebind::{ColdMembers, RebindTotals, Rebinder};

#[derive(Clone, Debug, Default)]
pub struct PrepareOptions {
    pub threads: Option<usize>,
    pub conservative_variants: bool,
    pub game_dir: Option<PathBuf>,
    /// Opt-in: compile drawn graphics pipelines monolithically even when GPL + pipeline_binary are active.
    pub monolithic: bool,
    /// Number of headless child worker processes (None = auto / VSV_PREPARE_SHARDS; Some(1) = in-process).
    pub shards: Option<usize>,
}

/// Shared predicate: offline GPL-only drawn alias sealing applies only when GPL + pipeline_binary are active and `--monolithic` is off.
pub(crate) fn gpl_alias_seal_mode(gpl: bool, binary_active: bool, monolithic_opt_in: bool) -> bool {
    gpl && binary_active && !monolithic_opt_in
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrepareReport {
    pub compute_total: usize,
    pub compute_compiled: usize,
    pub compute_persisted: usize,
    pub compute_aliased: usize,
    pub compute_skipped: usize,
    pub pre_rast_total: usize,
    pub pre_rast_compiled: usize,
    pub pre_rast_persisted: usize,
    pub pre_rast_aliased: usize,
    pub pre_rast_skipped: usize,
    pub frag_total: usize,
    pub frag_compiled: usize,
    pub frag_persisted: usize,
    pub frag_aliased: usize,
    pub frag_skipped: usize,
    pub drawn_total: usize,
    pub drawn_compiled: usize,
    pub drawn_persisted: usize,
    pub drawn_aliased: usize,
    pub drawn_skipped: usize,
    pub failed: usize,
    pub untranslated: usize,
    pub catalog_missing: bool,
    pub catalog_empty: bool,
    /// Damaged or unreconciled catalog inputs: torn files, malformed or unmatched key lines, duplicates, stale exclusions, unplanned skips.
    /// Stale `drawn` history keys absent from the catalog are only warned about and never counted here, so they never fail [`Self::is_complete`].
    pub catalog_defects: usize,
    pub unresolved_shaders: usize,
    /// Quad mask variants known to be unbuildable: never prepared, so the run is incomplete while any remain.
    pub unbuildable_variants: usize,
    /// Executables compiled offline whose exact live alias did not reopen afterwards.
    pub reopen_failures: usize,
}

impl PrepareReport {
    /// Whether every planned pipeline is ready and the catalog it came from was whole.
    pub fn is_complete(&self) -> bool {
        !self.catalog_missing
            && !self.catalog_empty
            && self.failed == 0
            && self.untranslated == 0
            && self.catalog_defects == 0
            && self.unresolved_shaders == 0
            && self.reopen_failures == 0
            && self.unbuildable_variants == 0
            && self.compute_total + self.libs_total() + self.drawn_total > 0
    }

    fn note_defects(&mut self, defects: &[CatalogDefect]) {
        for defect in defects {
            match defect {
                CatalogDefect::MissingCatalog => self.catalog_missing = true,
                CatalogDefect::EmptyCatalog => self.catalog_empty = true,
                CatalogDefect::UnresolvedShader { .. } => self.unresolved_shaders += 1,
                _ => self.catalog_defects += 1,
            }
        }
    }

    pub fn libs_total(&self) -> usize {
        self.pre_rast_total + self.frag_total
    }

    pub fn libs_compiled(&self) -> usize {
        self.pre_rast_compiled + self.frag_compiled
    }

    pub fn libs_persisted(&self) -> usize {
        self.pre_rast_persisted + self.frag_persisted
    }

    pub fn libs_aliased(&self) -> usize {
        self.pre_rast_aliased + self.frag_aliased
    }

    pub fn libs_skipped(&self) -> usize {
        self.pre_rast_skipped + self.frag_skipped
    }
}

#[derive(Default)]
struct PhaseCounters {
    compiled: AtomicUsize,
    persisted: AtomicUsize,
    aliased: AtomicUsize,
    skipped: AtomicUsize,
}

impl PhaseCounters {
    fn skip(&self) {
        self.skipped.fetch_add(1, Ordering::Relaxed);
    }

    fn record(&self, res: &PrecompileResult) {
        match res.outcome {
            PrecompileOutcome::Compiled => {
                self.compiled.fetch_add(1, Ordering::Relaxed);
                if res.binary_key.is_some() {
                    self.persisted.fetch_add(1, Ordering::Relaxed);
                }
            }
            PrecompileOutcome::AlreadyStored => {
                if res.alias_bound {
                    self.aliased.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.skipped.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

trait PrepareBackend: Sync {
    fn caps(&self) -> DeviceCapabilities;
    fn cache_mode(&self) -> CacheModeSet {
        CacheModeSet::EMPTY
    }
    fn binary_active(&self) -> bool;
    fn stores_identity(&self, _kind: PipelineBinaryKind, _digest: &[u8; 32]) -> bool {
        false
    }
    fn binary_batch(&self) -> Option<Box<dyn Send + '_>> {
        None
    }
    fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>>;
    fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>>;
    fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]);
    fn precompile_compute(&self, job: &Pending, alias_key: &str) -> PrecompileAttempt;
    fn precompile_compute_aliases(
        &self,
        job: &Pending,
        aliases: &[(&str, [u8; 32])],
    ) -> PrecompileAttempt {
        let Some(&(first_key, _)) = aliases.first() else {
            return PrecompileAttempt::Failed;
        };
        let res = self.precompile_compute(job, first_key);
        let PrecompileAttempt::Ok(first_res) = res else {
            return res;
        };
        for &(extra_key, _) in &aliases[1..] {
            if !matches!(self.precompile_compute(job, extra_key), PrecompileAttempt::Ok(_)) {
                return PrecompileAttempt::Failed;
            }
        }
        PrecompileAttempt::Ok(first_res)
    }
    fn precompile_pre_rast(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        alias: &[u8; 32],
    ) -> PrecompileAttempt;
    fn precompile_pre_rast_aliases(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> PrecompileAttempt {
        let Some(&first) = aliases.first() else {
            return PrecompileAttempt::Failed;
        };
        let res = self.precompile_pre_rast(job, graphics, first);
        let PrecompileAttempt::Ok(first_res) = res else {
            return res;
        };
        for &extra in &aliases[1..] {
            if !matches!(self.precompile_pre_rast(job, graphics, extra), PrecompileAttempt::Ok(_)) {
                return PrecompileAttempt::Failed;
            }
        }
        PrecompileAttempt::Ok(first_res)
    }
    fn precompile_frag(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> PrecompileAttempt;
    fn seal_gpl_drawn(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        quad: bool,
        alias_key: &str,
    ) -> PrecompileAttempt;
    fn precompile_monolithic(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
    ) -> PrecompileAttempt;
    fn precompile_monolithic_only(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
    ) -> PrecompileAttempt {
        self.precompile_monolithic(job, graphics, quad, alias_key, mono_alias)
    }
    fn trim_libraries(&self);
}

impl PrepareBackend for dyn HostBackend {
    fn caps(&self) -> DeviceCapabilities {
        HostBackend::capabilities(self)
    }

    fn cache_mode(&self) -> CacheModeSet {
        sidecar::cache_mode_of(self)
    }

    fn binary_active(&self) -> bool {
        HostBackend::pipeline_binary_active(self)
    }

    fn stores_identity(&self, kind: PipelineBinaryKind, digest: &[u8; 32]) -> bool {
        HostBackend::pipeline_binary_stores_identity(self, kind, digest)
    }

    fn binary_batch(&self) -> Option<Box<dyn Send + '_>> {
        HostBackend::pipeline_binary_batch(self)
    }

    fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        HostBackend::pipeline_binary_alias_keys(self, alias)
    }

    fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        HostBackend::pipeline_binary_get_sidecar(self, alias)
    }

    fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
        HostBackend::pipeline_binary_bind_keys(self, alias, keys, sidecar);
    }

    fn precompile_compute(&self, job: &Pending, alias_key: &str) -> PrecompileAttempt {
        let _code = nested_code_hold();
        HostPipeline::precompile_compute_attempt(self, job.shaders(), alias_key)
    }

    fn precompile_compute_aliases(&self, job: &Pending, aliases: &[(&str, [u8; 32])]) -> PrecompileAttempt {
        let _code = nested_code_hold();
        let alias_refs: Vec<&[u8; 32]> = aliases.iter().map(|(_, a)| a).collect();
        HostPipeline::precompile_compute_aliases_attempt(self, job.shaders(), &alias_refs)
    }

    fn precompile_pre_rast(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        alias: &[u8; 32],
    ) -> PrecompileAttempt {
        let _code = nested_code_hold();
        HostPipeline::precompile_pre_rast_attempt(
            self,
            HostBackend::capabilities(self),
            job.shaders(),
            graphics,
            alias,
        )
    }

    fn precompile_pre_rast_aliases(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> PrecompileAttempt {
        let _code = nested_code_hold();
        HostPipeline::precompile_pre_rast_aliases_attempt(
            self,
            HostBackend::capabilities(self),
            job.shaders(),
            graphics,
            aliases,
        )
    }

    fn precompile_frag(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> PrecompileAttempt {
        let _code = nested_code_hold();
        HostPipeline::precompile_frag_attempt(
            self,
            HostBackend::capabilities(self),
            job.shaders(),
            graphics,
            false,
            aliases,
        )
    }

    fn seal_gpl_drawn(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        quad: bool,
        alias_key: &str,
    ) -> PrecompileAttempt {
        let _code = nested_code_hold();
        HostPipeline::seal_gpl_drawn_attempt(
            self,
            HostBackend::capabilities(self),
            job.shaders(),
            graphics,
            quad,
            alias_key,
        )
    }

    fn precompile_monolithic(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
    ) -> PrecompileAttempt {
        let _code = nested_code_hold();
        HostPipeline::precompile_monolithic_attempt(
            self,
            HostBackend::capabilities(self),
            job.shaders(),
            graphics,
            quad,
            alias_key,
            mono_alias,
        )
    }

    fn precompile_monolithic_only(
        &self,
        job: &Pending,
        graphics: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
    ) -> PrecompileAttempt {
        let _code = nested_code_hold();
        HostPipeline::precompile_monolithic_only_attempt(
            self,
            HostBackend::capabilities(self),
            job.shaders(),
            graphics,
            quad,
            alias_key,
            mono_alias,
        )
    }

    fn trim_libraries(&self) {
        let _ = HostBackend::trim_pipeline_libraries(self);
    }
}

/// A backend compile's own code hold, opened only when no prepare item already holds its code through the reopen check.
fn nested_code_hold() -> Option<PrepareCodeHold> {
    (!PrepareCodeHold::active()).then(PrepareCodeHold::begin)
}

/// Lets go of every shader's kept SPIR-V on drop, on every exit path of a prepare item.
struct LetGoShaders<'a>(&'a [Arc<Shader>]);

impl Drop for LetGoShaders<'_> {
    fn drop(&mut self) {
        for s in self.0 {
            s.let_go_code();
        }
    }
}

#[derive(Clone)]
pub(super) struct PreRastJob {
    pub(super) pending: Arc<Pending>,
    pub(super) graphics: Option<GraphicsState>,
    pub(super) alias: [u8; 32],
}

#[derive(Clone)]
pub(super) struct FragJob {
    pub(super) pending: Arc<Pending>,
    pub(super) ps_hash: Option<String>,
    pub(super) stage_alias: [u8; 32],
    pub(super) ps_alias: [u8; 32],
    pub(super) single_variant: bool,
}

fn worker_count(opts: &PrepareOptions) -> usize {
    opts.threads.unwrap_or_else(default_worker_count).max(1)
}

fn default_worker_count() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get()).max(1);
    #[cfg(target_os = "linux")]
    if let Some(cores) = linux_physical_cores().filter(|&n| n > 0) {
        return cores.min(logical);
    }
    fallback_worker_count(logical)
}

fn fallback_worker_count(logical: usize) -> usize {
    if logical > 4 { (logical / 2).max(4) } else { logical.max(1) }
}

/// Shader translation is CPU-bound and SMT-friendly: it defaults to every logical thread, not physical cores.
fn resolve_worker_count(opts: &PrepareOptions) -> usize {
    resolve_worker_count_with(opts.threads, std::thread::available_parallelism().map_or(4, |n| n.get()))
}

fn resolve_worker_count_with(explicit_threads: Option<usize>, logical_threads: usize) -> usize {
    explicit_threads.unwrap_or(logical_threads).max(1)
}

#[cfg(target_os = "linux")]
fn parse_cpu_list(spec: &str) -> Option<HashSet<usize>> {
    let mut cpus = HashSet::new();
    for part in spec.trim().split(',').filter(|s| !s.is_empty()) {
        if let Some((start, end)) = part.split_once('-') {
            let lo: usize = start.trim().parse().ok()?;
            let hi: usize = end.trim().parse().ok()?;
            if lo > hi {
                return None;
            }
            cpus.extend(lo..=hi);
        } else {
            cpus.insert(part.trim().parse().ok()?);
        }
    }
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(target_os = "linux")]
fn linux_allowed_cpus() -> Option<HashSet<usize>> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    parse_cpu_list(line)
}

#[cfg(target_os = "linux")]
fn linux_physical_cores() -> Option<usize> {
    let allowed = linux_allowed_cpus();
    let mut siblings = HashSet::new();
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|n| n.strip_prefix("cpu")) else { continue };
        let Ok(cpu_idx) = id.parse::<usize>() else { continue };
        if let Some(ref set) = allowed
            && !set.contains(&cpu_idx)
        {
            continue;
        }
        let topology = entry.path().join("topology");
        let list = std::fs::read_to_string(topology.join("core_cpus_list"))
            .or_else(|_| std::fs::read_to_string(topology.join("thread_siblings_list")));
        if let Ok(list) = list {
            siblings.insert(list.trim().to_owned());
        }
    }
    Some(siblings.len())
}

pub(super) fn eligible_job(job: &Pending) -> bool {
    !job.shaders().is_empty() && !job.is_left_out() && super::skipped_shader(job.shaders()).is_none()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageWeightScope {
    All,
    Compute,
    PreRast,
    Frag,
}

impl StageWeightScope {
    fn matches_stage(self, stage: &str) -> bool {
        match self {
            Self::All => true,
            Self::Compute => stage == "compute",
            Self::PreRast => matches!(stage, "vertex" | "mesh"),
            Self::Frag => stage == "pixel",
        }
    }
}

fn job_bytes_for(job: &Pending, scope: StageWeightScope) -> usize {
    job.shaders().iter().filter(|s| scope.matches_stage(s.stage)).map(|s| s.container.len()).sum()
}

fn job_bytes(job: &Pending) -> usize {
    job_bytes_for(job, StageWeightScope::All)
}

fn parallel_map<K: Sync, V: Send>(items: &[K], threads: usize, f: &(impl Fn(&K) -> V + Sync)) -> Vec<V> {
    let workers = threads.min(items.len()).max(1);
    if workers == 1 {
        return items.iter().map(f).collect();
    }
    let chunk = items.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(f).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|payload| std::panic::resume_unwind(payload)))
            .collect()
    })
}

/// Lock-free dynamic work-stealing parallel map preserving original input order.
fn parallel_map_steal<K: Sync, V: Send>(items: &[K], threads: usize, f: &(impl Fn(&K) -> V + Sync)) -> Vec<V> {
    let workers = threads.min(items.len()).max(1);
    if workers == 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<V>> = std::iter::repeat_with(|| None).take(items.len()).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items.len() {
                            break;
                        }
                        out.push((i, f(&items[i])));
                    }
                    out
                })
            })
            .collect();
        for h in handles {
            let chunk = h.join().unwrap_or_else(|payload| std::panic::resume_unwind(payload));
            for (i, v) in chunk {
                slots[i] = Some(v);
            }
        }
    });
    slots.into_iter().map(|v| v.expect("every work-stealing slot filled")).collect()
}

/// Groups items by shared shader key, evaluates each group under one `PrepareCodeHold` via LPT work-stealing, and scatters results in input order.
fn parallel_map_grouped_code_hold<K: Sync, Key: Eq + std::hash::Hash, V: Send>(
    items: &[K],
    threads: usize,
    group_key: impl Fn(&K) -> (Key, usize),
    eval: &(impl Fn(&K) -> V + Sync),
) -> Vec<V> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut by_key: HashMap<Key, usize> = HashMap::new();
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let (key, weight) = group_key(item);
        if let Some(&g) = by_key.get(&key) {
            groups[g].0 = groups[g].0.saturating_add(weight);
            groups[g].1.push(idx);
        } else {
            by_key.insert(key, groups.len());
            groups.push((weight, vec![idx]));
        }
    }
    groups.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.len().cmp(&a.1.len())));
    let grouped = parallel_map_steal(&groups, threads, &|(_, indices)| {
        let _code = PrepareCodeHold::begin();
        indices.iter().map(|&idx| (idx, eval(&items[idx]))).collect::<Vec<_>>()
    });
    let mut slots: Vec<Option<V>> = std::iter::repeat_with(|| None).take(items.len()).collect();
    for pairs in grouped {
        for (idx, val) in pairs {
            slots[idx] = Some(val);
        }
    }
    slots.into_iter().map(|v| v.expect("every grouped slot filled")).collect()
}

fn ps_shader_ptr(shaders: &[Arc<Shader>]) -> usize {
    shaders.iter().find(|s| s.stage == "pixel").map_or(0, |s| Arc::as_ptr(s) as usize)
}

fn pre_rast_shader_group_key(shaders: &[Arc<Shader>]) -> (usize, usize) {
    let mut non_ps = shaders.iter().filter(|s| s.stage != "pixel").map(|s| Arc::as_ptr(s) as usize);
    (non_ps.next().unwrap_or(0), non_ps.next().unwrap_or(0))
}

#[derive(Default)]
struct Failures {
    failed: AtomicUsize,
    untranslated: AtomicUsize,
}

impl Failures {
    fn untranslated(&self) {
        self.untranslated.fetch_add(1, Ordering::Relaxed);
    }

    fn other(&self) {
        self.failed.fetch_add(1, Ordering::Relaxed);
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.as_str()
    } else {
        "non-string panic payload"
    }
}

pub const PROGRESS_INTERVAL_MS: u64 = 2_000;

/// Whether the worker that just finished an item owns the next periodic progress line: one per interval.
fn claim_progress_line(last_log_ms: &AtomicU64, elapsed_ms: u64, interval_ms: u64) -> bool {
    let prev = last_log_ms.load(Ordering::Relaxed);
    elapsed_ms.saturating_sub(prev) >= interval_ms
        && last_log_ms
            .compare_exchange(prev, elapsed_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
}

/// Estimated resident bytes of one NV compile per byte of SPIR-V (v2 giants peak at 322–341 B/B; headroom above that).
const RSS_PER_SPIRV_BYTE: u64 = 380;

/// SPIR-V byte threshold above which a compile job is treated as a cache-thrashing giant.
pub(crate) const GIANT_SPIRV_BYTES: u64 = 768 * 1024;
pub(crate) const MAX_CONCURRENT_GIANTS_PER_SHARD: usize = 2;
pub(crate) const MAX_CONCURRENT_GIANTS_HOST: usize = 6;
pub(crate) const MAX_SHARDS: usize = 64;
/// Minimum host `MemAvailable` reserved per single-thread shard process so 0-swap hosts keep safe headroom.
pub(crate) const MIN_AVAIL_BYTES_PER_SHARD: u64 = 768 << 20;
/// Host `MemAvailable` headroom kept outside shard budgets for OS, desktop, and parent process.
pub(crate) const HOST_RAM_SAFETY_RESERVE_BYTES: u64 = 3 << 30;
/// Estimated peak resident bytes of one single-threaded shard compiling a >=768 KiB giant shader.
pub(crate) const GIANT_SHARD_RAM_BYTES: u64 = 768 << 20;

/// Host-wide concurrent >=768 KiB giant limit shared across all worker processes, bounded by available RAM up to `total_shards`.
pub fn host_giant_cap_for_ram(total_shards: usize, physical_cores: usize, avail_bytes: Option<u64>) -> usize {
    let shards = total_shards.max(1);
    let floor = physical_cores.min(shards).max(1);
    match avail_bytes {
        Some(avail) => {
            let usable = avail.saturating_sub(HOST_RAM_SAFETY_RESERVE_BYTES);
            let ram_cap = (usable / GIANT_SHARD_RAM_BYTES) as usize;
            ram_cap.max(floor).min(shards)
        }
        None => shards,
    }
}

/// Host-wide concurrent >=768 KiB giant limit using live host `MemAvailable`.
pub fn host_giant_cap(total_shards: usize, physical_cores: usize) -> usize {
    host_giant_cap_for_ram(total_shards, physical_cores, detected_mem_available_bytes())
}

/// Caps concurrent >=768 KiB SPIR-V giants to <=2 per shard and <=6 across the whole host.
pub fn giant_cap_for_shard(shard_index: usize, total_shards: usize) -> usize {
    let total = total_shards.max(1);
    if shard_index >= total {
        return 0;
    }
    let base = MAX_CONCURRENT_GIANTS_HOST / total;
    let rem = MAX_CONCURRENT_GIANTS_HOST % total;
    let share = base + usize::from(shard_index < rem);
    share.min(MAX_CONCURRENT_GIANTS_PER_SHARD)
}

/// Detected logical hardware thread count (SMT-aware) used for default N x 1 shard sizing.
pub fn detected_logical_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).max(1)
}

/// Detected physical CPU core count used for in-process thread and host giant cap sizing.
pub fn detected_physical_cores() -> usize {
    let logical = detected_logical_threads();
    #[cfg(target_os = "linux")]
    if let Some(cores) = linux_physical_cores().filter(|&n| n > 0) {
        return cores.min(logical);
    }
    fallback_worker_count(logical)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardPlan {
    pub shards: usize,
    pub threads_per_shard: usize,
}

/// Chooses SMT-aware N x 1 process shard count and per-shard thread count from logical threads, available RAM, and overrides.
pub fn plan_shards(
    explicit_shards: Option<usize>,
    env_shards: Option<&str>,
    explicit_threads: Option<usize>,
    logical_threads: usize,
    work_items: usize,
    avail_bytes: Option<u64>,
) -> ShardPlan {
    let logical = logical_threads.max(1);
    let env_parsed = env_shards.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&n| n > 0);
    let smt_target = if logical < 6 { 1 } else { logical.saturating_sub(1).max(2) };
    let auto_shards = if logical < 6 {
        1
    } else if let Some(avail) = avail_bytes {
        let usable = avail.saturating_sub(HOST_RAM_SAFETY_RESERVE_BYTES);
        let ram_cap = (usable / MIN_AVAIL_BYTES_PER_SHARD) as usize;
        if ram_cap <= 1 {
            1
        } else {
            smt_target.min(MAX_SHARDS).min(ram_cap).max(1)
        }
    } else {
        match logical {
            24.. => 12,
            16.. => 8,
            12.. => 6,
            8.. => 4,
            _ => 3,
        }
    };
    let auto_capped = match explicit_threads {
        Some(j) if explicit_shards.is_none() && env_parsed.is_none() => auto_shards.min(j.max(1)),
        _ => auto_shards,
    };
    let requested = explicit_shards
        .map(|n| n.max(1))
        .or(env_parsed)
        .unwrap_or(auto_capped);
    let shards = if work_items <= 1 {
        1
    } else {
        requested.min(work_items).min(MAX_SHARDS).max(1)
    };
    let threads_per_shard = if shards == 1 {
        explicit_threads.unwrap_or_else(|| fallback_worker_count(logical)).max(1)
    } else if explicit_shards.is_some() || env_parsed.is_some() {
        explicit_threads.map_or(1, |total_threads| (total_threads / shards).max(1))
    } else {
        1
    };
    ShardPlan { shards, threads_per_shard }
}

/// Divides the host <=70% MemAvailable WeightGate budget evenly across active worker shards.
pub fn shard_memory_budget_bytes(total_shards: usize) -> Result<u64, NoRoom> {
    Ok(Budget::ask()?.share(total_shards).bytes())
}

/// Super-linear LPT bin-packing weight reflecting super-linear driver compile time on giant (>=768 KiB) shaders.
pub(crate) fn shard_lpt_weight(bytes: u64) -> u64 {
    bytes.saturating_mul(1u64.saturating_add(bytes / 131_072)).max(1)
}

/// Interleaves >=768 KiB giants with medium/small jobs so non-giant workers stay saturated while giants obey `giant_cap`.
pub(crate) fn interleave_giants<T>(
    items: Vec<T>,
    is_giant: impl Fn(&T) -> bool,
    giant_cap: usize,
    workers: usize,
) -> Vec<T> {
    let mut giants = Vec::new();
    let mut others = Vec::new();
    for item in items {
        if is_giant(&item) {
            giants.push(item);
        } else {
            others.push(item);
        }
    }
    if giants.is_empty() || others.is_empty() {
        giants.extend(others);
        return giants;
    }
    let cap = giant_cap.max(1);
    let stride = workers.saturating_sub(cap).max(1);
    let mut out = Vec::with_capacity(giants.len() + others.len());
    let mut g_iter = giants.into_iter();
    let mut o_iter = others.into_iter();
    for _ in 0..cap {
        if let Some(g) = g_iter.next() {
            out.push(g);
        }
    }
    loop {
        let mut pushed_other = false;
        for _ in 0..stride {
            if let Some(o) = o_iter.next() {
                out.push(o);
                pushed_other = true;
            } else {
                break;
            }
        }
        let pushed_giant = if let Some(g) = g_iter.next() {
            out.push(g);
            true
        } else {
            false
        };
        if !pushed_other && !pushed_giant {
            break;
        }
    }
    out
}

/// Estimated translated SPIR-V byte size for `scope`'s stages from already-ready translations without triggering translation.
fn ready_spirv_bytes_for(job: &Pending, scope: StageWeightScope) -> u64 {
    let dual_src = job
        .effective_graphics()
        .is_some_and(|g| ps_uses_dual_src(&g.blend, &g.targets));
    let mut bytes = 0u64;
    for s in job.shaders().iter().filter(|s| scope.matches_stage(s.stage)) {
        let tr = if s.stage == "pixel" && dual_src {
            s.ps_translated_if_ready(false, true).or_else(|| s.translated_if_ready())
        } else {
            s.translated_if_ready()
        };
        if let Some(t) = tr {
            bytes += t.spirv_bytes.as_ref().map_or_else(
                || t.spirv.as_ref().map_or(0, |spv| spv.spirv.len() as u64 * 4),
                |b| b.byte_len as u64,
            );
        }
    }
    bytes
}

fn job_weight_and_giant_for(job: &Pending, scope: StageWeightScope, translate_if_missing: bool) -> (u64, bool) {
    let bytes = if translate_if_missing {
        let release = LetGoShaders(job.shaders());
        let mut total = 0u64;
        for s in job.shaders().iter().filter(|s| scope.matches_stage(s.stage)) {
            let Some(t) = s.translated() else {
                return (0, false);
            };
            total += t.spirv_bytes.as_ref().map_or_else(
                || t.spirv.as_ref().map_or(0, |spv| spv.spirv.len() as u64 * 4),
                |b| b.byte_len as u64,
            );
        }
        std::mem::forget(release);
        total
    } else {
        ready_spirv_bytes_for(job, scope)
    };
    (bytes.saturating_mul(RSS_PER_SPIRV_BYTE), bytes >= GIANT_SPIRV_BYTES)
}

/// The `kB` value of a `/proc` key line such as `MemAvailable:`, in bytes.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_kib_bytes(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find_map(|l| l.strip_prefix(key))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024)
}

#[cfg(any(target_os = "linux", test))]
fn parse_mem_available_bytes(meminfo: &str) -> Option<u64> {
    parse_proc_kib_bytes(meminfo, "MemAvailable:")
}

/// Host `MemAvailable` in bytes when reported by the kernel; on Windows the smaller of free RAM and free commit.
pub fn detected_mem_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/meminfo").ok().as_deref().and_then(parse_mem_available_bytes)
    }
    #[cfg(windows)]
    {
        crate::os::free_memory().map(crate::os::FreeMemory::room)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

/// Current process resident set size (`VmRSS`) in bytes when reported by `/proc/self/status`.
pub fn process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .as_deref()
            .and_then(|status| parse_proc_kib_bytes(status, "VmRSS:"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// A compute job's estimated compile RSS from its SPIR-V size; zero, with its code let go, while any shader does not translate.
#[cfg(test)]
fn compute_weight(job: &Pending) -> u64 {
    job_weight_and_giant_for(job, StageWeightScope::Compute, true).0
}

const DEFAULT_MAX_BACKFILLS: usize = 8;

/// Counting semaphore over weight and concurrent giant count that admits in item order with bounded backfilling ahead of a blocked head.
struct WeightGate {
    budget: u64,
    max_backfills: usize,
    max_giants: usize,
    bypass: bool,
    state: Mutex<GateState>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct GateState {
    in_use: u64,
    /// Waiting items by index, with their (weight, is_giant).
    queued: std::collections::BTreeMap<usize, (u64, bool)>,
    /// The head `head_backfills` counts against; a new head starts from zero.
    tracked_head: Option<usize>,
    head_backfills: usize,
    /// Admitted items still holding a permit.
    active: usize,
    /// Admitted >=1 MiB SPIR-V giant items still holding a permit.
    active_giants: usize,
}

impl GateState {
    fn sync_head(&mut self) {
        let head = self.queued.first_key_value().map(|(&k, _)| k);
        if head != self.tracked_head {
            self.tracked_head = head;
            self.head_backfills = 0;
        }
    }
}

/// Holds `weight` of the gate's budget (and one giant slot if `is_giant`) until dropped.
struct Permit<'a> {
    gate: &'a WeightGate,
    weight: u64,
    is_giant: bool,
    /// Time spent queued at the gate, after weighing.
    gate_wait_ms: u64,
    /// Admitted items, this one included, at its admission.
    active: usize,
}

/// An item's place in the admission queue, given up on drop unless it was admitted.
struct Queued<'a> {
    gate: &'a WeightGate,
    idx: usize,
}

impl WeightGate {
    /// The only maker outside of tests: a lone thread passes without waiting, and it too needs a [`Budget`].
    fn for_run(budget: Budget, threads: usize, max_giants: usize) -> Self {
        let alone = threads <= 1;
        Self {
            budget: budget.bytes(),
            max_backfills: DEFAULT_MAX_BACKFILLS,
            max_giants: if alone { usize::MAX } else { max_giants.max(1) },
            bypass: alone,
            state: Mutex::new(GateState::default()),
            changed: std::sync::Condvar::new(),
        }
    }

    #[cfg(test)]
    fn new(budget: u64) -> Self {
        Self::with_max_backfills_and_giants(budget, DEFAULT_MAX_BACKFILLS, usize::MAX)
    }

    #[cfg(test)]
    fn with_giant_cap(budget: u64, max_giants: usize) -> Self {
        Self::with_max_backfills_and_giants(budget, DEFAULT_MAX_BACKFILLS, max_giants.max(1))
    }

    #[cfg(test)]
    fn with_max_backfills(budget: u64, max_backfills: usize) -> Self {
        Self::with_max_backfills_and_giants(budget, max_backfills, usize::MAX)
    }

    #[cfg(test)]
    fn bypass(budget: u64) -> Self {
        Self {
            budget,
            max_backfills: DEFAULT_MAX_BACKFILLS,
            max_giants: usize::MAX,
            bypass: true,
            state: Mutex::new(GateState::default()),
            changed: std::sync::Condvar::new(),
        }
    }

    #[cfg(test)]
    fn with_max_backfills_and_giants(budget: u64, max_backfills: usize, max_giants: usize) -> Self {
        Self {
            budget,
            max_backfills,
            max_giants: max_giants.max(1),
            bypass: false,
            state: Mutex::new(GateState::default()),
            changed: std::sync::Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether queued item `idx` of `(weight, is_giant)` may start now; counts a backfill past a budget-blocked head.
    fn admissible(&self, state: &mut GateState, idx: usize, weight: u64, is_giant: bool) -> bool {
        state.sync_head();
        let Some((&head_idx, &(head_weight, head_is_giant))) = state.queued.first_key_value() else {
            return false;
        };
        if is_giant && state.active_giants >= self.max_giants {
            return false;
        }
        let fits = state.in_use.saturating_add(weight) <= self.budget;
        if idx == head_idx {
            return state.in_use == 0 || fits;
        }
        // Non-giants run freely past a giant head blocked solely by the giant concurrency cap.
        if !is_giant && head_is_giant && state.active_giants >= self.max_giants && fits {
            return true;
        }
        let backfill = state.in_use > 0
            && state.in_use.saturating_add(head_weight) > self.budget
            && fits
            && state.head_backfills < self.max_backfills;
        if backfill {
            state.head_backfills += 1;
        }
        backfill
    }

    /// Weigh before queuing so a slow translation cannot block every ready job; the permit's wait excludes weighing.
    #[cfg(test)]
    fn admit(&self, idx: usize, weigh: impl FnOnce() -> u64) -> Permit<'_> {
        self.admit_weighted(idx, || (weigh(), false))
    }

    fn admit_weighted(&self, idx: usize, weigh: impl FnOnce() -> (u64, bool)) -> Permit<'_> {
        if self.bypass {
            return Permit {
                gate: self,
                weight: 0,
                is_giant: false,
                gate_wait_ms: 0,
                active: 1,
            };
        }
        let (weight, is_giant) = weigh();
        let queued_at = Instant::now();
        self.lock().queued.insert(idx, (weight, is_giant));
        self.changed.notify_all();
        let queued = Queued { gate: self, idx };
        let mut state = self.lock();
        while !self.admissible(&mut state, idx, weight, is_giant) {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.queued.remove(&idx);
        state.sync_head();
        state.in_use = state.in_use.saturating_add(weight);
        state.active += 1;
        if is_giant {
            state.active_giants += 1;
        }
        let active = state.active;
        drop(state);
        std::mem::forget(queued);
        self.changed.notify_all();
        Permit {
            gate: self,
            weight,
            is_giant,
            gate_wait_ms: queued_at.elapsed().as_millis() as u64,
            active,
        }
    }
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.lock();
        state.queued.remove(&self.idx);
        state.sync_head();
        drop(state);
        self.gate.changed.notify_all();
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if self.gate.bypass {
            return;
        }
        let mut state = self.gate.lock();
        state.in_use = state.in_use.saturating_sub(self.weight);
        state.active = state.active.saturating_sub(1);
        if self.is_giant {
            state.active_giants = state.active_giants.saturating_sub(1);
        }
        drop(state);
        self.gate.changed.notify_all();
    }
}

/// One item's timing: its compile time restarts at gate admission, so a gate wait is reported apart from it.
struct JobClock {
    start: std::cell::Cell<Instant>,
    gate_wait_ms: std::cell::Cell<u64>,
    /// Items of the phase running when this one started, or admitted at its gate.
    active: std::cell::Cell<usize>,
}

impl JobClock {
    fn start(active: usize) -> Self {
        Self {
            start: std::cell::Cell::new(Instant::now()),
            gate_wait_ms: std::cell::Cell::new(0),
            active: std::cell::Cell::new(active),
        }
    }

    fn after_admit(&self, permit: &Permit<'_>) {
        self.gate_wait_ms.set(permit.gate_wait_ms);
        self.active.set(permit.active);
        self.start.set(Instant::now());
    }

    fn compile_us(&self) -> u64 {
        self.start.get().elapsed().as_micros() as u64
    }
}

fn run_phase<T: Sync>(
    phase: &'static str,
    items: &[T],
    threads: usize,
    identify: impl Fn(&T) -> (&str, &[Arc<Shader>]) + Sync,
    work: &(impl Fn(&T) + Sync),
) -> usize {
    run_phase_clocked(phase, items, threads, identify, &|item, _| work(item))
}

/// [`run_phase`] whose `work` reports its gate admission on the item's [`JobClock`].
fn run_phase_clocked<T: Sync>(
    phase: &'static str,
    items: &[T],
    threads: usize,
    identify: impl Fn(&T) -> (&str, &[Arc<Shader>]) + Sync,
    work: &(impl Fn(&T, &JobClock) + Sync),
) -> usize {
    let total = items.len();
    run_phase_timed(phase, items, threads, PROGRESS_INTERVAL_MS, identify, work, &|done, elapsed_ms| {
        tracing::info!(phase, done, total, elapsed_ms, "prepare-pipelines: progress");
    })
}

#[cfg(test)]
fn run_phase_with<T: Sync>(
    phase: &'static str,
    items: &[T],
    threads: usize,
    interval_ms: u64,
    identify: impl Fn(&T) -> (&str, &[Arc<Shader>]) + Sync,
    work: &(impl Fn(&T) + Sync),
    emit: &(impl Fn(usize, u64) + Sync),
) -> usize {
    run_phase_timed(phase, items, threads, interval_ms, identify, &|item, _| work(item), emit)
}

/// `emit(done, elapsed_ms)` gets the start line, the periodic lines and, after every worker joined, the terminal `done == total` line last.
fn run_phase_timed<T: Sync>(
    phase: &'static str,
    items: &[T],
    threads: usize,
    interval_ms: u64,
    identify: impl Fn(&T) -> (&str, &[Arc<Shader>]) + Sync,
    work: &(impl Fn(&T, &JobClock) + Sync),
    emit: &(impl Fn(usize, u64) + Sync),
) -> usize {
    run_phase_timed_bytes(phase, items, threads, interval_ms, |_| 0, identify, work, &|done, _, elapsed_ms| {
        emit(done, elapsed_ms);
    })
}

/// `emit(done, done_bytes, elapsed_ms)` gets the start line, periodic lines, and terminal `done == total` line last.
#[allow(clippy::too_many_arguments)]
fn run_phase_timed_bytes<T: Sync>(
    phase: &'static str,
    items: &[T],
    threads: usize,
    interval_ms: u64,
    item_bytes: impl Fn(&T) -> u64 + Sync,
    identify: impl Fn(&T) -> (&str, &[Arc<Shader>]) + Sync,
    work: &(impl Fn(&T, &JobClock) + Sync),
    emit: &(impl Fn(usize, u64, u64) + Sync),
) -> usize {
    if items.is_empty() {
        return 0;
    }
    let workers = threads.min(items.len()).max(1);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let done_bytes = AtomicU64::new(0);
    let panicked = AtomicUsize::new(0);
    let active_workers = AtomicUsize::new(0);
    let total = items.len();
    let total_bytes: u64 = items.iter().map(&item_bytes).fold(0u64, u64::saturating_add);
    let started = Instant::now();
    let last_log_ms = AtomicU64::new(0);
    let worker_loop = || loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= total {
            break;
        }
        let clock = JobClock::start(active_workers.fetch_add(1, Ordering::Relaxed) + 1);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&items[idx], &clock)));
        active_workers.fetch_sub(1, Ordering::Relaxed);
        let compile_us = clock.compile_us();
        let gate_wait_ms = clock.gate_wait_ms.get();
        let slow = compile_us >= 100_000 || gate_wait_ms >= 100;
        if slow || tracing::enabled!(tracing::Level::DEBUG) {
            let (key, shaders) = identify(&items[idx]);
            let compile_ms = compile_us / 1_000;
            let active = clock.active.get();
            if slow {
                tracing::info!(
                    phase, idx, key, ?shaders, compile_ms, elapsed_us = compile_us, gate_wait_ms, active,
                    "prepare-pipelines: slow job"
                );
            } else {
                tracing::debug!(
                    phase, idx, key, ?shaders, compile_ms, elapsed_us = compile_us, gate_wait_ms, active,
                    "prepare-pipelines: job"
                );
            }
        }
        if let Err(payload) = result {
            panicked.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                phase,
                idx,
                total,
                panic = panic_message(payload.as_ref()),
                "prepare-pipelines: item panicked; continuing"
            );
        }
        let bytes = item_bytes(&items[idx]);
        if bytes > 0 {
            done_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
        let completed = done.fetch_add(1, Ordering::Relaxed) + 1;
        let elapsed_ms = started.elapsed().as_millis() as u64;
        if completed < total && claim_progress_line(&last_log_ms, elapsed_ms, interval_ms) {
            let cur_bytes = done_bytes.load(Ordering::Relaxed).min(total_bytes);
            emit(completed, cur_bytes, elapsed_ms);
        }
    };
    emit(0, 0, 0);
    if workers == 1 {
        worker_loop();
    } else {
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(worker_loop);
            }
        });
    }
    emit(total, total_bytes, started.elapsed().as_millis() as u64);
    panicked.load(Ordering::Relaxed)
}

pub(super) fn collect_compute_jobs(jobs: &[Arc<Pending>]) -> Vec<Arc<Pending>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for job in jobs {
        if job.is_compute() && eligible_job(job) && seen.insert(job.key().to_owned()) {
            out.push(Arc::clone(job));
        }
    }
    out
}

pub(super) fn resolve_graphics_shaders(jobs: &[Arc<Pending>], threads: usize) -> usize {
    resolve_cold_shaders_with(jobs, &[], threads, &|shader, dual_src| {
        let _ = shader.ps_translated(false, dual_src);
    })
}

fn resolve_cold_shaders_with(
    graphics_jobs: &[Arc<Pending>],
    compute_jobs: &[Arc<Pending>],
    threads: usize,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> usize {
    resolve_cold_shaders_scoped(&[], graphics_jobs, compute_jobs, threads, translate)
}

/// Which of a job's shaders a phase compiles, and so must translate first.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TranslateScope {
    /// Every stage, with the pixel shader in the dual-source variant its blend state needs.
    Graphics,
    /// The vertex/mesh producer only: a pre-raster stage library never reads the pixel shader.
    PreRast,
    Compute,
}

/// The `(shader, dual_src)` translations `job` still needs for `scope`, in stage order; the one rule resolve and shard workers share.
fn untranslated_shaders_of(job: &Pending, scope: TranslateScope) -> Vec<(Arc<Shader>, bool)> {
    if !eligible_job(job) || (scope == TranslateScope::Compute) != job.is_compute() || job.is_quad() {
        return Vec::new();
    }
    let dual_src = match scope {
        TranslateScope::Compute => false,
        _ => match job.effective_graphics() {
            Some(g) => scope == TranslateScope::Graphics && ps_uses_dual_src(&g.blend, &g.targets),
            None => return Vec::new(),
        },
    };
    job.shaders()
        .iter()
        .filter(|s| !s.container.is_empty() && !(scope == TranslateScope::PreRast && s.stage == "pixel"))
        .filter_map(|s| {
            let shader_dual_src = s.stage == "pixel" && dual_src;
            let missing = if scope == TranslateScope::Graphics {
                s.ps_translated_if_ready(false, shader_dual_src).is_none()
            } else {
                s.translated_if_ready().is_none()
            };
            missing.then(|| (Arc::clone(s), shader_dual_src))
        })
        .collect()
}

/// Translates one shader variant; a panic caches the variant as untranslatable and returns true.
fn translate_guarded(shader: &Shader, dual_src: bool, translate: &(impl Fn(&Shader, bool) + Sync)) -> bool {
    let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| translate(shader, dual_src))) else {
        return false;
    };
    let _ = if dual_src { shader.dual_src.set(None) } else { shader.translated.set(None) };
    tracing::error!(
        stage = shader.stage,
        hash = %shader.hash,
        dual_src,
        panic = panic_message(payload.as_ref()),
        "prepare-pipelines: shader translation panicked; marking untranslatable"
    );
    true
}

/// Largest DXBC containers first so the longest translations never start last; ties break by `(hash, dual_src)`.
fn sort_resolve_shaders_lpt(unique: &mut [(Arc<Shader>, bool)]) {
    unique.sort_by(|(a, a_dual), (b, b_dual)| {
        b.container.len().cmp(&a.container.len()).then_with(|| a.hash.cmp(&b.hash)).then(a_dual.cmp(b_dual))
    });
}

fn resolve_cold_shaders_scoped(
    pre_rast_only_jobs: &[Arc<Pending>],
    graphics_jobs: &[Arc<Pending>],
    compute_jobs: &[Arc<Pending>],
    threads: usize,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> usize {
    let mut seen: HashSet<(usize, bool)> = HashSet::new();
    let mut unique: Vec<(Arc<Shader>, bool)> = Vec::new();
    let scoped = graphics_jobs
        .iter()
        .map(|j| (j, TranslateScope::Graphics))
        .chain(pre_rast_only_jobs.iter().map(|j| (j, TranslateScope::PreRast)))
        .chain(compute_jobs.iter().map(|j| (j, TranslateScope::Compute)));
    for (job, scope) in scoped {
        for (s, dual_src) in untranslated_shaders_of(job, scope) {
            if seen.insert((Arc::as_ptr(&s) as usize, dual_src)) {
                unique.push((s, dual_src));
            }
        }
    }
    if unique.is_empty() {
        return 0;
    }
    sort_resolve_shaders_lpt(&mut unique);
    let total = unique.len();
    let total_bytes: u64 = unique
        .iter()
        .map(|(s, _)| shard_lpt_weight(s.container.len() as u64))
        .fold(0u64, u64::saturating_add);
    let caught_panics = AtomicUsize::new(0);
    let outer_panics = run_phase_timed_bytes(
        "resolve-shaders",
        &unique,
        threads,
        PROGRESS_INTERVAL_MS,
        |(shader, _)| shard_lpt_weight(shader.container.len() as u64),
        |(shader, _)| (shader.hash.as_str(), std::slice::from_ref(shader)),
        &|(shader, dual_src), _| {
            let _code = PrepareCodeHold::begin();
            if translate_guarded(shader, *dual_src, translate) {
                caught_panics.fetch_add(1, Ordering::Relaxed);
            } else {
                shader.let_go_code();
            }
        },
        &|done, done_bytes, elapsed_ms| {
            if total_bytes > 0 {
                tracing::info!(
                    phase = "resolve-shaders",
                    done,
                    total,
                    done_bytes,
                    total_bytes,
                    elapsed_ms,
                    "prepare-pipelines: progress"
                );
            } else {
                tracing::info!(phase = "resolve-shaders", done, total, elapsed_ms, "prepare-pipelines: progress");
            }
        },
    );
    outer_panics + caught_panics.load(Ordering::Relaxed)
}

struct DedupedComputeJob {
    primary: Arc<Pending>,
    extras: Vec<Arc<Pending>>,
    ids: Option<Vec<[u8; 32]>>,
}

struct DedupedPreRastJob {
    primary: PreRastJob,
    extras: Vec<PreRastJob>,
    id: Option<[u8; 32]>,
}

struct DedupedFragJob {
    primary: FragJob,
    extras: Vec<FragJob>,
    id: Option<[u8; 32]>,
}

impl DedupedComputeJob {
    fn members(&self) -> Vec<&Arc<Pending>> {
        std::iter::once(&self.primary).chain(&self.extras).collect()
    }
}

impl DedupedPreRastJob {
    fn members(&self) -> Vec<&PreRastJob> {
        std::iter::once(&self.primary).chain(&self.extras).collect()
    }
}

impl DedupedFragJob {
    fn members(&self) -> Vec<&FragJob> {
        std::iter::once(&self.primary).chain(&self.extras).collect()
    }
}

/// Pre-dedups compute jobs by canonical `ComputeId` digest before dispatch, keeping every extra alias to seal on one compile.
fn dedup_compute_jobs(
    jobs: Vec<Arc<Pending>>,
    mode: CacheModeSet,
    threads: usize,
    compute_single_id: bool,
) -> Vec<DedupedComputeJob> {
    if !compute_single_id && jobs.len() <= 1 {
        return jobs
            .into_iter()
            .map(|primary| DedupedComputeJob { primary, extras: Vec::new(), ids: None })
            .collect();
    }
    let ids = parallel_map_grouped_code_hold(
        &jobs,
        threads,
        |job| (job.shaders().first().map_or(0, |s| Arc::as_ptr(s) as usize), job_bytes(job)),
        &|job| ready_compute_ids(job.shaders(), mode),
    );
    let mut by_id: HashMap<[u8; 32], usize> = HashMap::new();
    let mut out: Vec<DedupedComputeJob> = Vec::with_capacity(jobs.len());
    for (job, job_ids) in jobs.into_iter().zip(ids) {
        let key = job_ids.as_ref().and_then(|v| (v.len() == 1).then(|| v[0]));
        if let Some(id) = key {
            if let Some(&pos) = by_id.get(&id) {
                out[pos].extras.push(job);
            } else {
                by_id.insert(id, out.len());
                out.push(DedupedComputeJob { primary: job, extras: Vec::new(), ids: job_ids });
            }
        } else {
            out.push(DedupedComputeJob { primary: job, extras: Vec::new(), ids: job_ids });
        }
    }
    out
}

/// Pre-dedups pre-rasterization stage jobs by canonical `PreRastId` digest before dispatch so workers never sleep on PrecompileFlight.
fn dedup_pre_rast_jobs(
    jobs: Vec<PreRastJob>,
    caps: DeviceCapabilities,
    mode: CacheModeSet,
    threads: usize,
    compute_single_id: bool,
) -> Vec<DedupedPreRastJob> {
    if !compute_single_id && jobs.len() <= 1 {
        return jobs
            .into_iter()
            .map(|primary| DedupedPreRastJob { primary, extras: Vec::new(), id: None })
            .collect();
    }
    let ids = parallel_map_grouped_code_hold(
        &jobs,
        threads,
        |job| (pre_rast_shader_group_key(job.pending.shaders()), job_bytes(&job.pending)),
        &|job| {
            job.graphics
                .as_ref()
                .or_else(|| job.pending.effective_graphics())
                .and_then(|g| ready_pre_rast_id(job.pending.shaders(), g, caps, mode))
        },
    );
    let mut by_id: HashMap<[u8; 32], usize> = HashMap::new();
    let mut out: Vec<DedupedPreRastJob> = Vec::with_capacity(jobs.len());
    for (job, id) in jobs.into_iter().zip(ids) {
        if let Some(digest) = id {
            if let Some(&pos) = by_id.get(&digest) {
                out[pos].extras.push(job);
            } else {
                by_id.insert(digest, out.len());
                out.push(DedupedPreRastJob { primary: job, extras: Vec::new(), id });
            }
        } else {
            out.push(DedupedPreRastJob { primary: job, extras: Vec::new(), id: None });
        }
    }
    out
}

/// Pre-dedups fragment stage jobs by canonical `FragId` digest before dispatch so workers never sleep on PrecompileFlight.
fn dedup_frag_jobs(
    jobs: Vec<FragJob>,
    mode: CacheModeSet,
    threads: usize,
    compute_single_id: bool,
) -> Vec<DedupedFragJob> {
    if !compute_single_id && jobs.len() <= 1 {
        return jobs
            .into_iter()
            .map(|primary| DedupedFragJob { primary, extras: Vec::new(), id: None })
            .collect();
    }
    let ids = parallel_map_grouped_code_hold(
        &jobs,
        threads,
        |job| (ps_shader_ptr(job.pending.shaders()), job_bytes(&job.pending)),
        &|job| {
            job.pending
                .effective_graphics()
                .and_then(|g| ready_frag_id(job.pending.shaders(), g, mode))
        },
    );
    let mut by_id: HashMap<[u8; 32], usize> = HashMap::new();
    let mut out: Vec<DedupedFragJob> = Vec::with_capacity(jobs.len());
    for (job, id) in jobs.into_iter().zip(ids) {
        if let Some(digest) = id {
            if let Some(&pos) = by_id.get(&digest) {
                out[pos].extras.push(job);
            } else {
                by_id.insert(digest, out.len());
                out.push(DedupedFragJob { primary: job, extras: Vec::new(), id });
            }
        } else {
            out.push(DedupedFragJob { primary: job, extras: Vec::new(), id: None });
        }
    }
    out
}

pub(super) fn tainted_ps_hashes(jobs: &[Arc<Pending>]) -> HashSet<Option<String>> {
    let mut tainted = HashSet::new();
    for job in jobs {
        if job.is_compute() || job.is_quad() || !eligible_job(job) || job.effective_graphics().is_none() {
            continue;
        }
        let missing_producer = job
            .shaders()
            .iter()
            .any(|s| matches!(s.stage, "vertex" | "mesh") && s.translated_if_ready().is_none());
        if missing_producer {
            let ps_hash = job
                .shaders()
                .iter()
                .find(|s| s.stage == "pixel")
                .map(|s| s.name().to_owned());
            tainted.insert(ps_hash);
        }
    }
    tainted
}

pub(super) fn collect_pre_rast_jobs(
    jobs: &[Arc<Pending>],
    caps: &DeviceCapabilities,
    mode: CacheModeSet,
    conservative_variants: bool,
) -> Vec<PreRastJob> {
    let mut seen_pre: HashSet<sidecar::PreRastRequestKey> = HashSet::new();
    let mut pre_jobs: Vec<PreRastJob> = Vec::new();
    let mut unique_pre_sources: Vec<(Arc<Pending>, sidecar::PreRastRequestKey)> = Vec::new();
    for job in jobs {
        if job.is_compute() || job.is_quad() || !eligible_job(job) {
            continue;
        }
        let Some(g) = job.effective_graphics() else {
            continue;
        };
        let Some(pre_key) = sidecar::PreRastRequestKey::of(job.shaders(), g, caps) else {
            continue;
        };
        if seen_pre.insert(pre_key.clone()) {
            let alias = sidecar::pre_stage_alias(&pre_key, mode);
            unique_pre_sources.push((Arc::clone(job), pre_key));
            pre_jobs.push(PreRastJob {
                pending: Arc::clone(job),
                graphics: None,
                alias,
            });
        }
    }
    if conservative_variants && caps.conservative_raster_tier > 0 {
        for (job, mut pre_key) in unique_pre_sources {
            pre_key.raster.conservative = !pre_key.raster.conservative;
            if seen_pre.insert(pre_key.clone())
                && let Some(g) = job.effective_graphics()
            {
                let alias = sidecar::pre_stage_alias(&pre_key, mode);
                pre_jobs.push(PreRastJob {
                    graphics: Some(g.with_conservative_raster_flipped()),
                    pending: job,
                    alias,
                });
            }
        }
    }
    pre_jobs
}

pub(super) fn collect_frag_jobs(
    jobs: &[Arc<Pending>],
    mode: CacheModeSet,
) -> (Vec<FragJob>, HashMap<Option<String>, usize>) {
    let mut seen_frag: HashSet<sidecar::FragRequestKey> = HashSet::new();
    let mut raw_frag: Vec<(Arc<Pending>, sidecar::FragRequestKey)> = Vec::new();
    let mut ps_counts: HashMap<Option<String>, usize> = HashMap::new();
    for job in jobs {
        if job.is_compute() || job.is_quad() || !eligible_job(job) {
            continue;
        }
        let Some(g) = job.effective_graphics() else {
            continue;
        };
        let Some(frag_key) = sidecar::FragRequestKey::of(job.shaders(), g, false) else {
            continue;
        };
        if seen_frag.insert(frag_key.clone()) {
            *ps_counts.entry(frag_key.ps_hash.clone()).or_insert(0) += 1;
            raw_frag.push((Arc::clone(job), frag_key));
        }
    }
    let frag_jobs = raw_frag
        .into_iter()
        .map(|(pending, frag_key)| {
            let single_variant = ps_counts.get(&frag_key.ps_hash).copied().unwrap_or(0) == 1;
            let stage_alias = sidecar::frag_stage_alias(&frag_key, mode);
            let ps_alias = sidecar::frag_ps_alias(frag_key.ps_hash.as_deref(), mode);
            FragJob {
                pending,
                ps_hash: frag_key.ps_hash,
                stage_alias,
                ps_alias,
                single_variant,
            }
        })
        .collect();
    (frag_jobs, ps_counts)
}

fn collect_frag_coverage(
    jobs: &[Arc<Pending>],
) -> HashMap<Option<String>, [u8; 32]> {
    let mut entries_by_ps: HashMap<Option<String>, Vec<sidecar::FragCoverageEntry<'_>>> = HashMap::new();
    for job in jobs {
        if job.is_compute() || job.is_quad() || !eligible_job(job) {
            continue;
        }
        let Some(g) = job.effective_graphics() else {
            continue;
        };
        let Some((ps_hash, entry)) = sidecar::frag_coverage_entry_of(job.shaders(), g) else {
            continue;
        };
        entries_by_ps.entry(ps_hash).or_default().push(entry);
    }
    entries_by_ps
        .into_iter()
        .map(|(ps_hash, entries)| {
            let cov = sidecar::frag_ps_coverage_sidecar(ps_hash.as_deref(), entries);
            (ps_hash, cov)
        })
        .collect()
}

fn collect_stage_lib_jobs(
    jobs: &[Arc<Pending>],
    caps: &DeviceCapabilities,
    mode: CacheModeSet,
    conservative_variants: bool,
) -> (Vec<PreRastJob>, Vec<FragJob>, HashMap<Option<String>, usize>) {
    let pre_jobs = collect_pre_rast_jobs(jobs, caps, mode, conservative_variants);
    let (frag_jobs, ps_counts) = collect_frag_jobs(jobs, mode);
    (pre_jobs, frag_jobs, ps_counts)
}

/// A catalog key the plan leaves out on purpose, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CatalogExclusion {
    pub(crate) key: String,
    pub(crate) reason: String,
}

/// One graphics executable request: `job` built as its quad mask variant when `quad`; `drawn` (history) only orders it.
#[derive(Clone)]
pub(crate) struct PlannedGraphicsRequest {
    pub(crate) job: Arc<Pending>,
    pub(crate) quad: bool,
    pub(crate) drawn: bool,
}

/// The one selection offline prepare and live startup both make from a catalog, with every input job accounted for.
#[derive(Clone)]
pub(super) struct CatalogPlan {
    pub(crate) scope: GplPrewarmScope,
    pub(crate) gpl: bool,
    pub(crate) compute_jobs: Vec<Arc<Pending>>,
    /// Every selected graphics request; its base jobs feed pre-raster and fragment stage enumeration.
    pub(crate) all_graphics_for_stages: Vec<PlannedGraphicsRequest>,
    /// The requests that get a final executable: all selected without GPL, drawn and quad ones with GPL (the rest fast-link).
    pub(crate) monolithic_executables: Vec<PlannedGraphicsRequest>,
    /// Eligible jobs a bounded startup leaves for later; empty in FullCorpus.
    pub(crate) deferred: Vec<Arc<Pending>>,
    pub(crate) excluded: Vec<CatalogExclusion>,
    /// Base keys whose quad mask variant cannot be built.
    pub(crate) unbuildable_variants: Vec<String>,
    pub(crate) defects: Vec<CatalogDefect>,
    pub(crate) total_raw_entries: usize,
    pub(crate) matched_ordinals: usize,
}

impl CatalogPlan {
    /// The distinct graphics base jobs whose stages are prepared, in plan order.
    pub(crate) fn stage_jobs(&self) -> Vec<Arc<Pending>> {
        let mut seen = HashSet::new();
        self.all_graphics_for_stages
            .iter()
            .filter(|r| !r.job.is_quad() && seen.insert(r.job.key()))
            .map(|r| Arc::clone(&r.job))
            .collect()
    }
}

/// Why an explicit environment skip leaves `job` out, if one does.
fn env_skip_reason(job: &Pending) -> Option<&'static str> {
    if job.is_left_out() {
        Some("left out by VSV_LEAVE_OUT")
    } else if super::skipped_shader(job.shaders()).is_some() {
        Some("skipped by VSV_SKIP_PIPELINES")
    } else {
        None
    }
}

/// A graphics record the host can build: graphics state, a vertex or mesh producer, and only vertex/pixel/mesh stages.
fn plannable_graphics(job: &Pending) -> bool {
    let shaders = job.shaders();
    job.effective_graphics().is_some()
        && shaders.iter().any(|s| matches!(s.stage, "vertex" | "mesh"))
        && shaders.iter().all(|s| matches!(s.stage, "vertex" | "pixel" | "mesh"))
}

fn sorted_keys(set: &HashSet<String>) -> Vec<&String> {
    let mut keys: Vec<&String> = set.iter().collect();
    keys.sort_unstable();
    keys
}

/// Plans a catalog prewarm: FullCorpus selects every eligible job (history only orders it), BoundedStartup keeps blocking, bootstrap and quad jobs.
pub(super) fn plan_catalog_prewarm(
    jobs: &[Arc<Pending>],
    used: &HashSet<String>,
    quads: &HashSet<String>,
    scope: GplPrewarmScope,
    gpl: bool,
    exclusions: &[CatalogExclusion],
    pre_defects: Vec<CatalogDefect>,
) -> CatalogPlan {
    let mut defects = pre_defects;
    let catalog_keys: HashSet<&str> = jobs.iter().map(|j| j.key()).collect();
    let quad_bases: HashSet<&str> = jobs
        .iter()
        .filter(|j| !j.is_quad() && !j.is_compute() && j.effective_graphics().is_some())
        .map(|j| j.key())
        .collect();
    // Stale drawn history only orders the corpus, so it is warned about and deliberately not a `catalog_defects` entry (F488).
    let stale_drawn = used.iter().filter(|key| !catalog_keys.contains(key.as_str())).count();
    if stale_drawn != 0 {
        tracing::warn!(stale_drawn, "prepare-pipelines: ignoring drawn history absent from the catalog");
    }
    for key in sorted_keys(quads) {
        if !quad_bases.contains(key.as_str()) {
            defects.push(CatalogDefect::UnmatchedQuadRequest { key: key.clone() });
        }
    }
    let mut excluded_by: HashMap<&str, &str> = HashMap::new();
    for e in exclusions {
        if catalog_keys.contains(e.key.as_str()) {
            excluded_by.insert(e.key.as_str(), e.reason.as_str());
        } else {
            defects.push(CatalogDefect::StaleExclusion { key: e.key.clone() });
        }
    }
    let explicit_quad_bases: HashSet<&str> = jobs.iter().filter(|j| j.is_quad()).filter_map(|j| j.base_key()).collect();
    let bounded = scope == GplPrewarmScope::BoundedStartup;
    let bootstrap = !jobs.iter().any(|p| used.contains(p.key()) && eligible_job(p));

    let mut plan = CatalogPlan {
        scope,
        gpl,
        compute_jobs: Vec::new(),
        all_graphics_for_stages: Vec::new(),
        monolithic_executables: Vec::new(),
        deferred: Vec::new(),
        excluded: Vec::new(),
        unbuildable_variants: Vec::new(),
        defects: Vec::new(),
        total_raw_entries: 0,
        matched_ordinals: 0,
    };
    let mut seen_jobs: HashSet<&str> = HashSet::new();
    let mut seen_requests: HashSet<(&str, bool)> = HashSet::new();
    let mut unplanned: HashSet<&str> = HashSet::new();
    let mut unbuildable: HashSet<String> = defects
        .iter()
        .filter_map(|d| match d {
            CatalogDefect::UnbuildableQuadVariant { key } => Some(key.clone()),
            _ => None,
        })
        .collect();
    let mut note_unbuildable = |plan: &mut CatalogPlan, defects: &mut Vec<CatalogDefect>, base: &str| {
        if !plan.unbuildable_variants.iter().any(|k| k == base) {
            plan.unbuildable_variants.push(base.to_owned());
        }
        if unbuildable.insert(base.to_owned()) {
            defects.push(CatalogDefect::UnbuildableQuadVariant { key: base.to_owned() });
        }
    };
    fn request<'a>(
        plan: &mut CatalogPlan,
        seen: &mut HashSet<(&'a str, bool)>,
        job: &'a Arc<Pending>,
        quad: bool,
        drawn: bool,
        executable: bool,
    ) {
        if seen.insert((job.key(), quad)) {
            let r = PlannedGraphicsRequest { job: Arc::clone(job), quad, drawn };
            if executable {
                plan.monolithic_executables.push(r.clone());
            }
            plan.all_graphics_for_stages.push(r);
        }
    }
    for job in jobs {
        if !job.is_quad() {
            plan.matched_ordinals += 1;
        }
        let key = job.key();
        let first = seen_jobs.insert(key);
        if let Some(reason) = excluded_by.get(key) {
            if first {
                plan.excluded.push(CatalogExclusion { key: key.to_owned(), reason: (*reason).to_owned() });
            }
            continue;
        }
        if job.shaders().is_empty() || (!job.is_compute() && !plannable_graphics(job)) {
            if unplanned.insert(key) {
                defects.push(CatalogDefect::UnplannedSkip { key: key.to_owned() });
            }
            continue;
        }
        if let Some(reason) = env_skip_reason(job) {
            if first {
                plan.excluded.push(CatalogExclusion { key: key.to_owned(), reason: reason.to_owned() });
            }
            continue;
        }
        if job.is_refused() && !job.is_quad() {
            // As a variant that cannot be built: the preparation says it and is not complete.
            if unplanned.insert(key) {
                defects.push(CatalogDefect::UnplannedSkip { key: key.to_owned() });
            }
            continue;
        }
        if job.is_refused() {
            note_unbuildable(&mut plan, &mut defects, job.base_key().unwrap_or(key));
            continue;
        }
        let drawn = used.contains(key);
        let blocks = scope.blocks(job, drawn);
        if bounded && !blocks && !bootstrap && !quads.contains(key) {
            if first {
                plan.deferred.push(Arc::clone(job));
            }
            continue;
        }
        if job.is_compute() {
            if first {
                plan.compute_jobs.push(Arc::clone(job));
            }
            continue;
        }
        if job.is_quad() {
            request(&mut plan, &mut seen_requests, job, true, drawn, true);
            continue;
        }
        let executable = if bounded { blocks } else { !gpl || drawn };
        request(&mut plan, &mut seen_requests, job, false, drawn, executable);
        if quads.contains(key) && !explicit_quad_bases.contains(key) {
            if job.is_quad_refused() {
                note_unbuildable(&mut plan, &mut defects, key);
            } else {
                request(&mut plan, &mut seen_requests, job, true, drawn, true);
            }
        }
    }
    let unresolved: HashSet<usize> = defects
        .iter()
        .filter_map(|d| match d {
            CatalogDefect::UnresolvedShader { ordinal, .. } => Some(*ordinal),
            _ => None,
        })
        .collect();
    plan.total_raw_entries = plan.matched_ordinals + unresolved.len();
    plan.defects = defects;
    plan.compute_jobs.sort_by_cached_key(|j| (!used.contains(j.key()), j.key().to_owned()));
    let priority = |r: &PlannedGraphicsRequest| (!(r.drawn || r.quad), r.job.key().to_owned(), r.quad);
    plan.all_graphics_for_stages.sort_by_cached_key(priority);
    plan.monolithic_executables.sort_by_cached_key(priority);
    plan
}

/// The catalog's jobs as live startup lists them (each resolved record's base, then its requested quad variant), and every record that yields none.
pub(super) fn catalog_jobs(snapshot: &CatalogSnapshot, shader_bytes: &[u8]) -> (Vec<Arc<Pending>>, Vec<CatalogDefect>) {
    let mut defects = snapshot.defects.clone();
    let (mut stored, _) = ListedShaders::scan_strict(shader_bytes);
    let mut seen: HashMap<String, Arc<Pending>> = HashMap::with_capacity(snapshot.entries.len());
    let mut jobs = Vec::with_capacity(snapshot.entries.len());
    for entry in &snapshot.entries {
        let listed = &entry.listed;
        let mut shaders = Vec::with_capacity(listed.shaders.len());
        let mut missing = Vec::new();
        for (stage, hash) in &listed.shaders {
            match stored.resolve(*stage, hash) {
                Some(shader) => shaders.push(shader),
                None => missing.push((*stage, hash.clone())),
            }
        }
        if !missing.is_empty() {
            let key = listed.key();
            for (stage, hash) in missing {
                defects.push(CatalogDefect::UnresolvedShader { ordinal: entry.ordinal, key: key.clone(), stage, hash });
            }
            continue;
        }
        let pending = Pending::new(shaders, listed.graphics());
        let key = pending.key().to_owned();
        let p = if let Some(existing) = seen.get(&key) {
            defects.push(CatalogDefect::DuplicateEntry { ordinal: entry.ordinal, key });
            Arc::clone(existing)
        } else {
            let arc = Arc::new(pending);
            seen.insert(key, Arc::clone(&arc));
            arc
        };
        let variant = super::make::has_quad_variant(&p, &snapshot.quads).then(|| {
            let quad = Pending::quad_of(&p);
            let qkey = quad.key().to_owned();
            seen.entry(qkey).or_insert_with(|| Arc::new(quad)).clone()
        });
        jobs.push(p);
        jobs.extend(variant);
    }
    (jobs, defects)
}

/// Whether every translation a digest of `shaders` reads is already in memory, so digesting never translates; `pixel` names the PS variant (quad, dual-source) it reads, if any.
fn translations_ready(shaders: &[Arc<Shader>], pixel: Option<(bool, bool)>) -> bool {
    shaders.iter().all(|s| match (s.stage, pixel) {
        ("pixel", None) => true,
        ("pixel", Some((quad, dual_src))) => s.ps_translated_if_ready(quad, dual_src).is_some(),
        _ => s.translated_if_ready().is_some(),
    })
}

fn pixel_variant(g: &GraphicsState, quad: bool) -> Option<(bool, bool)> {
    Some((quad, ps_uses_dual_src(&g.blend, &g.targets)))
}

/// The canonical compute digests, once the shader's translation is in memory; never translates.
fn ready_compute_ids(shaders: &[Arc<Shader>], mode: CacheModeSet) -> Option<Vec<[u8; 32]>> {
    translations_ready(shaders, None).then(|| HostPipeline::expected_compute_identity_digests(shaders, mode))?
}

/// The canonical `kind` graphics digests, once every translation they read is in memory; never translates.
fn ready_graphics_ids(
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    quad: bool,
    kind: AliasKind,
    icaps: &IdentityCaps,
    mode: CacheModeSet,
) -> Option<Vec<[u8; 32]>> {
    translations_ready(shaders, pixel_variant(g, quad))
        .then(|| HostPipeline::expected_graphics_identity_digests(shaders, g, quad, kind, icaps, mode))?
}

/// The `PreRastId` digest a pre-raster stage sidecar carries, once its stage0 translation is in memory; never translates.
fn ready_pre_rast_id(shaders: &[Arc<Shader>], g: &GraphicsState, caps: DeviceCapabilities, mode: CacheModeSet) -> Option<[u8; 32]> {
    translations_ready(shaders, None).then(|| HostPipeline::expected_pre_rast_stage_id(shaders, g, caps, mode))?
}

/// The `FragId` digest a fragment stage sidecar carries, once every translation it reads is in memory; never translates.
fn ready_frag_id(shaders: &[Arc<Shader>], g: &GraphicsState, mode: CacheModeSet) -> Option<[u8; 32]> {
    translations_ready(shaders, pixel_variant(g, false)).then(|| HostPipeline::expected_frag_stage_id(shaders, g, false, mode))?
}

fn with_ready_ids(want: ExpectedStageIdentity, ids: Option<Vec<[u8; 32]>>) -> ExpectedStageIdentity {
    match ids {
        Some(ids) => want.with_ids(ids),
        None => want,
    }
}

/// A compute alias's exact identity, digest-checked whenever the shader is translated.
fn compute_identity(shaders: &[Arc<Shader>], mode: CacheModeSet) -> ExpectedStageIdentity {
    with_ready_ids(ExpectedStageIdentity::compute(), ready_compute_ids(shaders, mode))
}

/// Whether the pre-raster stage alias holds exactly this stage: one key, the realized mesh/GS shape, and its digest once known.
fn pre_rast_stage_verified<B: PrepareBackend + ?Sized>(
    backend: &B,
    alias: &[u8; 32],
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    caps: DeviceCapabilities,
    mode: CacheModeSet,
) -> bool {
    let Some(keys) = backend.alias_keys(alias) else {
        return false;
    };
    let want = ExpectedStageIdentity::graphics(AliasKind::Gpl, shaders, g, false);
    sidecar::verify_pre_rast_stage_alias(
        alias,
        want.mesh,
        want.rects,
        ready_pre_rast_id(shaders, g, caps, mode),
        |_| Some(keys),
        |a| backend.get_sidecar(a),
    )
}

/// The fragment stage alias's one content key when it holds exactly this stage and its digest once known.
fn frag_stage_keys<B: PrepareBackend + ?Sized>(
    backend: &B,
    alias: &[u8; 32],
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    mode: CacheModeSet,
) -> Option<Vec<[u8; 32]>> {
    let keys = backend.alias_keys(alias)?;
    let has_ps = shaders.iter().any(|s| s.stage == "pixel");
    sidecar::verify_frag_stage_alias(
        alias,
        has_ps,
        false,
        ready_frag_id(shaders, g, mode),
        |_| Some(keys),
        |a| backend.get_sidecar(a),
    )
}

/// The two aliases a graphics executable reopens through, and the stage identity each must realize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExecutableAliases {
    /// The monolithic binary's identity digest, once every translation it reads is in memory.
    mono_id: Option<[u8; 32]>,
    mono: [u8; 32],
    mono_want: ExpectedStageIdentity,
    primary: [u8; 32],
    primary_want: ExpectedStageIdentity,
}

impl ExecutableAliases {
    fn alias_pair(job: &Pending, g: &GraphicsState, quad: bool, mode: CacheModeSet) -> ([u8; 32], [u8; 32]) {
        let mono_key = format!("{}:mono", job.key());
        (
            sidecar::alias_of_pending(&mono_key, job.shaders(), Some(g), quad, mode),
            sidecar::alias_of_pending(job.key(), job.shaders(), Some(g), quad, mode),
        )
    }

    /// Each want carries the canonical digests whenever the job's translations are already in memory.
    fn of(
        job: &Pending,
        g: &GraphicsState,
        quad: bool,
        gpl: bool,
        mode: CacheModeSet,
        icaps: &IdentityCaps,
    ) -> Self {
        let ids = |kind| ready_graphics_ids(job.shaders(), g, quad, kind, icaps, mode);
        let want = |kind, ids| with_ready_ids(ExpectedStageIdentity::graphics(kind, job.shaders(), g, quad), ids);
        let mono_ids = ids(AliasKind::Monolithic);
        let mono_id = mono_ids.as_ref().and_then(|ids| ids.first().copied());
        let mono_want = want(AliasKind::Monolithic, mono_ids);
        let (mono, primary) = Self::alias_pair(job, g, quad, mode);
        Self {
            mono_id,
            mono,
            mono_want,
            primary,
            primary_want: if gpl { want(AliasKind::Gpl, ids(AliasKind::Gpl)) } else { mono_want },
        }
    }

    /// Each monolithic alias must name exactly the `key` the compile just stored; a GPL primary keeps its stage keys.
    fn bound_to(mut self, key: [u8; 32], gpl: bool) -> Self {
        self.mono_want = self.mono_want.with_keys(vec![key]);
        if !gpl {
            self.primary_want = self.primary_want.with_keys(vec![key]);
        }
        self
    }

    fn checks(&self) -> [([u8; 32], ExpectedStageIdentity); 2] {
        [(self.mono, self.mono_want), (self.primary, self.primary_want)]
    }

    /// Both aliases resolve with exact stage identity; misses are recorded.
    fn resolve<B: PrepareBackend + ?Sized>(&self, backend: &B) -> Option<[sidecar::ResolvedAlias; 2]> {
        let exact = |(alias, want): ([u8; 32], ExpectedStageIdentity)| {
            sidecar::resolve_warm_alias_exact(&alias, &want, |a| backend.alias_keys(a), |a| backend.get_sidecar(a))
        };
        let [mono, primary] = self.checks();
        Some([exact(mono)?, exact(primary)?])
    }

    /// Only the monolithic alias resolves with exact stage identity (used by shard workers before post-merge GPL primary sealing).
    fn resolve_mono<B: PrepareBackend + ?Sized>(&self, backend: &B) -> Option<sidecar::ResolvedAlias> {
        sidecar::resolve_warm_alias_exact(
            &self.mono,
            &self.mono_want,
            |a| backend.alias_keys(a),
            |a| backend.get_sidecar(a),
        )
    }
}

fn warm_compute_jobs_to_resolve<B: PrepareBackend + ?Sized>(
    backend: &B,
    compute_jobs: &[Arc<Pending>],
    mode: CacheModeSet,
    threads: usize,
) -> Vec<Arc<Pending>> {
    // Only probe compute jobs that still have untranslated shaders with containers, avoiding PrepareCodeHold eviction of in-memory cached SPIR-V.
    let probes: Vec<(&Arc<Pending>, [u8; 32])> = compute_jobs
        .iter()
        .filter(|j| j.shaders().iter().any(|s| !s.container.is_empty() && s.translated_if_ready().is_none()))
        .map(|j| (j, sidecar::alias_of_pending(j.key(), j.shaders(), None, false, mode)))
        .collect();
    if probes.is_empty() {
        return Vec::new();
    }
    let want = ExpectedStageIdentity::compute();
    let warm = parallel_map(&probes, threads, &|(_, alias)| {
        sidecar::check_warm_alias_exact(alias, &want, |a| backend.alias_keys(a), |a| backend.get_sidecar(a)).is_some()
    });
    probes
        .into_iter()
        .zip(warm)
        .filter(|(_, ok)| !*ok)
        .map(|((job, _), _)| Arc::clone(job))
        .collect()
}

fn warm_jobs_to_resolve<B: PrepareBackend + ?Sized>(
    backend: &B,
    plan: &CatalogPlan,
    caps: &DeviceCapabilities,
    mode: CacheModeSet,
    coverage_by_ps: &HashMap<Option<String>, [u8; 32]>,
    gpl_seal: bool,
    threads: usize,
) -> Vec<Arc<Pending>> {
    // Digests of ready translations read their code here: held, so nothing lands in a `final_memo`.
    let _code = PrepareCodeHold::begin();
    let gpl = caps.graphics_pipeline_library;
    let icaps = IdentityCaps::of(caps);
    let stage_jobs = if gpl { plan.stage_jobs() } else { Vec::new() };
    let mut stage_probes = Vec::new();
    let mut pre_wants: HashMap<[u8; 32], (&Arc<Pending>, &GraphicsState)> = HashMap::new();
    let mut frag_wants: HashMap<[u8; 32], (&Arc<Pending>, &GraphicsState)> = HashMap::new();
    let mut ps_hashes: HashSet<&str> = HashSet::new();
    for job in &stage_jobs {
        let Some(g) = job.effective_graphics() else {
            continue;
        };
        let pre_alias = sidecar::PreRastRequestKey::of(job.shaders(), g, caps)
            .map(|pk| sidecar::pre_stage_alias(&pk, mode));
        let ps_hash = job.shaders().iter().find(|s| s.stage == "pixel").map(|s| s.name());
        let frag_alias = ps_hash
            .and_then(|_| sidecar::FragRequestKey::of(job.shaders(), g, false))
            .map(|fk| sidecar::frag_stage_alias(&fk, mode));
        if let Some(a) = pre_alias {
            pre_wants.entry(a).or_insert((job, g));
        }
        if let Some(a) = frag_alias {
            frag_wants.entry(a).or_insert((job, g));
        }
        ps_hashes.extend(ps_hash);
        stage_probes.push((job, pre_alias, frag_alias, ps_hash));
    }
    let mut exec_probes = Vec::new();
    let mut exec_wants: HashMap<[u8; 32], ExpectedStageIdentity> = HashMap::new();
    for r in &plan.monolithic_executables {
        let Some(g) = r.job.effective_graphics().filter(|_| !r.job.is_quad()) else {
            continue;
        };
        let aliases = ExecutableAliases::of(&r.job, g, r.quad, gpl, mode, &icaps);
        let primary_only = gpl_seal && !r.quad;
        if primary_only {
            exec_wants.insert(aliases.primary, aliases.primary_want);
        } else {
            exec_wants.extend(aliases.checks());
        }
        exec_probes.push((&r.job, aliases, primary_only));
    }

    let pre_wants: Vec<_> = pre_wants.into_iter().collect();
    let pre_ok: HashMap<[u8; 32], bool> = pre_wants
        .iter()
        .map(|(a, _)| *a)
        .zip(parallel_map(&pre_wants, threads, &|(a, (job, g))| {
            let _code = PrepareCodeHold::begin();
            pre_rast_stage_verified(backend, a, job.shaders(), g, *caps, mode)
        }))
        .collect();
    let frag_wants: Vec<_> = frag_wants.into_iter().collect();
    let frag_ok: HashMap<[u8; 32], bool> = frag_wants
        .iter()
        .map(|(a, _)| *a)
        .zip(parallel_map(&frag_wants, threads, &|(a, (job, g))| {
            let _code = PrepareCodeHold::begin();
            frag_stage_keys(backend, a, job.shaders(), g, mode).is_some()
        }))
        .collect();
    let ps_hashes: Vec<_> = ps_hashes.into_iter().collect();
    let ps_covered: HashMap<&str, bool> = ps_hashes
        .iter()
        .copied()
        .zip(parallel_map(&ps_hashes, threads, &|ps| {
            let _code = PrepareCodeHold::begin();
            let ps_alias = sidecar::frag_ps_alias(Some(ps), mode);
            coverage_by_ps.get(&Some((*ps).to_owned())).is_some_and(|cov| {
                backend.alias_keys(&ps_alias).is_some_and(|k| !k.is_empty())
                    && backend.get_sidecar(&ps_alias).as_deref() == Some(cov.as_slice())
            })
        }))
        .collect();
    let exec_wants: Vec<_> = exec_wants.into_iter().collect();
    let exec_ok: HashMap<[u8; 32], bool> = exec_wants
        .iter()
        .map(|(a, _)| *a)
        .zip(parallel_map(&exec_wants, threads, &|(a, want)| {
            let _code = PrepareCodeHold::begin();
            sidecar::check_warm_alias_exact(a, want, |a| backend.alias_keys(a), |a| backend.get_sidecar(a)).is_some()
        }))
        .collect();

    let mut seen = HashSet::new();
    let stage_missing = stage_probes
        .into_iter()
        .filter(|(_, pre, frag, ps)| {
            pre.is_some_and(|a| !pre_ok[&a]) || frag.is_some_and(|a| !frag_ok[&a]) || ps.is_some_and(|ps| !ps_covered[ps])
        })
        .map(|(job, _, _, _)| job);
    let exec_missing = exec_probes
        .into_iter()
        .filter(|(_, a, primary_only)| {
            if *primary_only {
                !exec_ok[&a.primary]
            } else {
                !exec_ok[&a.mono] || !exec_ok[&a.primary]
            }
        })
        .map(|(job, _, _)| job);
    stage_missing.chain(exec_missing).filter(|j| seen.insert(j.key())).map(Arc::clone).collect()
}

fn scope_label(scope: GplPrewarmScope) -> &'static str {
    if scope == GplPrewarmScope::FullCorpus { "full" } else { "bounded" }
}

#[cfg(test)]
fn prepare_pipelines_with<B: PrepareBackend + ?Sized>(
    backend: &B,
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    quads: &HashSet<String>,
    opts: &PrepareOptions,
) -> PrepareReport {
    prepare_catalog(backend, jobs, drawn, quads, opts, GplPrewarmScope::FullCorpus)
}

#[cfg(test)]
fn prepare_pipelines_with_resolver<B: PrepareBackend + ?Sized>(
    backend: &B,
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    quads: &HashSet<String>,
    opts: &PrepareOptions,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> PrepareReport {
    let gpl = backend.caps().graphics_pipeline_library;
    let plan = plan_catalog_prewarm(&jobs, drawn, quads, GplPrewarmScope::FullCorpus, gpl, &[], Vec::new());
    prepare_plan(backend, &plan, opts, translate).unwrap()
}

/// Backend identity every prepare phase reads, fixed for one run.
struct PhaseEnv<'a, B: PrepareBackend + ?Sized> {
    backend: &'a B,
    binary_active: bool,
    caps: DeviceCapabilities,
    gpl: bool,
    gpl_seal: bool,
    icaps: IdentityCaps,
    mode: CacheModeSet,
}

impl<'a, B: PrepareBackend + ?Sized> PhaseEnv<'a, B> {
    fn of(backend: &'a B, monolithic_opt_in: bool) -> Self {
        let binary_active = backend.binary_active();
        let caps = backend.caps();
        let gpl = caps.graphics_pipeline_library;
        Self {
            backend,
            binary_active,
            caps,
            gpl,
            gpl_seal: gpl_alias_seal_mode(gpl, binary_active, monolithic_opt_in),
            icaps: IdentityCaps::of(&caps),
            mode: backend.cache_mode(),
        }
    }
}

/// Items already counted as failed, untranslated or reopen-failed, whose live alias a later fresh-reader check must not expect.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShardUnverifiedItems {
    pub compute_keys: Vec<String>,
    pub pre_rast_aliases: Vec<[u8; 32]>,
    pub frag_aliases: Vec<[u8; 32]>,
    pub drawn_mono_keys: Vec<(String, bool)>,
}

/// Counters, failures and unverified items of one prepare run, shared by every phase worker.
#[derive(Default)]
struct PrepareTally {
    compute: PhaseCounters,
    pre_rast: PhaseCounters,
    frag: PhaseCounters,
    drawn: PhaseCounters,
    failures: Failures,
    reopen_failures: AtomicUsize,
    unverified: Mutex<ShardUnverifiedItems>,
    ps_groups: Mutex<HashMap<Option<String>, (usize, Vec<[u8; 32]>)>>,
}

/// Why `alias` does not resolve as `want`; `None` if it does.
fn miss_of<B: PrepareBackend + ?Sized>(backend: &B, (alias, want): &([u8; 32], ExpectedStageIdentity)) -> Option<sidecar::AliasMissReason> {
    sidecar::classify_warm_alias_exact(alias, want, |a| backend.alias_keys(a), |a| backend.get_sidecar(a)).err()
}

impl PrepareTally {
    /// `misses`: why, for each alias asked ([`miss_of`]).
    fn reopen_failed(&self, phase: &'static str, key: &str, misses: &[Option<sidecar::AliasMissReason>]) {
        tracing::warn!(phase, key, ?misses, "prepare-pipelines: compiled pipeline did not reopen through its exact live alias");
        self.reopen_failures.fetch_add(1, Ordering::Relaxed);
        self.failures.other();
    }

    fn failed_attempt(&self, attempt: &PrecompileAttempt) {
        if matches!(attempt, PrecompileAttempt::Untranslated) {
            self.failures.untranslated();
        } else {
            self.failures.other();
        }
    }

    fn unverified(&self) -> std::sync::MutexGuard<'_, ShardUnverifiedItems> {
        self.unverified.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn group_ps(&self, ps_hash: &Option<String>, keys: Vec<[u8; 32]>) {
        let mut groups = self.ps_groups.lock().unwrap_or_else(|e| e.into_inner());
        let entry = groups.entry(ps_hash.clone()).or_default();
        entry.0 += 1;
        entry.1.extend(keys);
    }

    fn take_ps_groups(&self) -> HashMap<Option<String>, (usize, Vec<[u8; 32]>)> {
        std::mem::take(&mut *self.ps_groups.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The outcome counts; the caller fills in the planned totals.
    fn counts(&self) -> PrepareReport {
        let load = |a: &AtomicUsize| a.load(Ordering::Relaxed);
        PrepareReport {
            compute_compiled: load(&self.compute.compiled),
            compute_persisted: load(&self.compute.persisted),
            compute_aliased: load(&self.compute.aliased),
            compute_skipped: load(&self.compute.skipped),
            pre_rast_compiled: load(&self.pre_rast.compiled),
            pre_rast_persisted: load(&self.pre_rast.persisted),
            pre_rast_aliased: load(&self.pre_rast.aliased),
            pre_rast_skipped: load(&self.pre_rast.skipped),
            frag_compiled: load(&self.frag.compiled),
            frag_persisted: load(&self.frag.persisted),
            frag_aliased: load(&self.frag.aliased),
            frag_skipped: load(&self.frag.skipped),
            drawn_compiled: load(&self.drawn.compiled),
            drawn_persisted: load(&self.drawn.persisted),
            drawn_aliased: load(&self.drawn.aliased),
            drawn_skipped: load(&self.drawn.skipped),
            failed: load(&self.failures.failed),
            untranslated: load(&self.failures.untranslated),
            reopen_failures: load(&self.reopen_failures),
            ..PrepareReport::default()
        }
    }
}

/// The result one compile of a deduped group stands for at position `pos`: only the lead compiled, the rest bind its binary.
fn group_member_result(res: &PrecompileResult, pos: usize) -> PrecompileResult {
    if pos == 0 { *res } else { PrecompileResult { outcome: PrecompileOutcome::AlreadyStored, ..*res } }
}

/// Compiles one canonical compute group once, binding every cold alias and verifying each reopens.
fn compile_compute_group<B: PrepareBackend + ?Sized>(
    env: &PhaseEnv<'_, B>,
    tally: &PrepareTally,
    gate: &WeightGate,
    idx: usize,
    members: &[&Arc<Pending>],
    clock: &JobClock,
) {
    let (backend, mode) = (env.backend, env.mode);
    let Some(first) = members.first() else {
        return;
    };
    let _code = PrepareCodeHold::begin();
    let _let_go = LetGoShaders(first.shaders());
    let mut cold_jobs: Vec<&Arc<Pending>> = Vec::with_capacity(members.len());
    for &job in members {
        let alias = sidecar::alias_of_pending(job.key(), job.shaders(), None, false, mode);
        let want = compute_identity(job.shaders(), mode);
        if env.binary_active
            && let Some(resolved) =
                sidecar::resolve_warm_alias_exact(&alias, &want, |a| backend.alias_keys(a), |a| backend.get_sidecar(a))
        {
            sidecar::record_warm_alias_bound(&resolved);
            tally.compute.skip();
        } else {
            cold_jobs.push(job);
        }
    }
    let Some(&lead) = cold_jobs.first() else {
        return;
    };
    let alias_pairs: Vec<(&str, [u8; 32])> = cold_jobs
        .iter()
        .map(|j| (j.key(), sidecar::alias_of_pending(j.key(), j.shaders(), None, false, mode)))
        .collect();
    let attempt = {
        let permit = gate.admit_weighted(idx, || job_weight_and_giant_for(lead, StageWeightScope::Compute, true));
        clock.after_admit(&permit);
        backend.precompile_compute_aliases(lead, &alias_pairs)
    };
    let PrecompileAttempt::Ok(res) = attempt else {
        for _ in &cold_jobs {
            tally.failed_attempt(&attempt);
        }
        tally.unverified().compute_keys.extend(cold_jobs.iter().map(|j| j.key().to_owned()));
        return;
    };
    for (pos, (job, (_, alias))) in cold_jobs.iter().zip(&alias_pairs).enumerate() {
        let reopen_ok = !env.binary_active
            || res
                .binary_key
                .and_then(|key| {
                    let want = compute_identity(job.shaders(), mode).with_keys(vec![key]);
                    sidecar::resolve_warm_alias_exact(alias, &want, |a| backend.alias_keys(a), |a| backend.get_sidecar(a))
                })
                .is_some();
        if reopen_ok {
            tally.compute.record(&group_member_result(&res, pos));
        } else {
            tally.reopen_failed("compute", job.key(), &[]);
            tally.unverified().compute_keys.push(job.key().to_owned());
        }
    }
}

/// Compiles one canonical pre-raster stage group once, binding every cold stage alias and verifying each reopens.
fn compile_pre_rast_group<B: PrepareBackend + ?Sized>(
    env: &PhaseEnv<'_, B>,
    tally: &PrepareTally,
    gate: &WeightGate,
    idx: usize,
    members: &[&PreRastJob],
    clock: &JobClock,
) {
    let (backend, caps, mode) = (env.backend, env.caps, env.mode);
    let Some(first) = members.first() else {
        return;
    };
    let _code = PrepareCodeHold::begin();
    let _let_go = LetGoShaders(first.pending.shaders());
    let mut cold_items: Vec<(&PreRastJob, &GraphicsState)> = Vec::with_capacity(members.len());
    for &item in members {
        let Some(graphics) = item.graphics.as_ref().or_else(|| item.pending.effective_graphics()) else {
            tally.failures.other();
            tally.unverified().pre_rast_aliases.push(item.alias);
            continue;
        };
        if env.binary_active && pre_rast_stage_verified(backend, &item.alias, item.pending.shaders(), graphics, caps, mode) {
            tally.pre_rast.skip();
        } else {
            cold_items.push((item, graphics));
        }
    }
    let Some(&(lead, lead_graphics)) = cold_items.first() else {
        return;
    };
    let aliases: Vec<&[u8; 32]> = cold_items.iter().map(|(item, _)| &item.alias).collect();
    let attempt = {
        let permit = gate.admit_weighted(idx, || job_weight_and_giant_for(&lead.pending, StageWeightScope::PreRast, false));
        clock.after_admit(&permit);
        backend.precompile_pre_rast_aliases(&lead.pending, lead_graphics, &aliases)
    };
    let PrecompileAttempt::Ok(res) = attempt else {
        for _ in &cold_items {
            tally.failed_attempt(&attempt);
        }
        tally.unverified().pre_rast_aliases.extend(cold_items.iter().map(|(item, _)| item.alias));
        return;
    };
    for (pos, (item, graphics)) in cold_items.iter().enumerate() {
        let ok = !env.binary_active
            || pre_rast_stage_verified(backend, &item.alias, item.pending.shaders(), graphics, caps, mode);
        if ok {
            tally.pre_rast.record(&group_member_result(&res, pos));
        } else {
            tally.reopen_failed("pre-rast", item.pending.key(), &[]);
            tally.unverified().pre_rast_aliases.push(item.alias);
        }
    }
}

/// Compiles one canonical fragment stage group once; every verified stage key joins its pixel shader's coverage group.
fn compile_frag_group<B: PrepareBackend + ?Sized>(
    env: &PhaseEnv<'_, B>,
    tally: &PrepareTally,
    gate: &WeightGate,
    idx: usize,
    members: &[&FragJob],
    clock: &JobClock,
) {
    let (backend, mode) = (env.backend, env.mode);
    let Some(first) = members.first() else {
        return;
    };
    let _code = PrepareCodeHold::begin();
    let _let_go = LetGoShaders(first.pending.shaders());
    let mut cold_items: Vec<(&FragJob, &GraphicsState)> = Vec::with_capacity(members.len());
    for &item in members {
        if env.binary_active && item.ps_hash.is_none() {
            tally.frag.skip();
            continue;
        }
        let Some(graphics) = item.pending.effective_graphics() else {
            tally.failures.other();
            tally.unverified().frag_aliases.push(item.stage_alias);
            continue;
        };
        if env.binary_active
            && let Some(keys) = frag_stage_keys(backend, &item.stage_alias, item.pending.shaders(), graphics, mode)
        {
            tally.frag.skip();
            tally.group_ps(&item.ps_hash, keys);
        } else {
            cold_items.push((item, graphics));
        }
    }
    let Some(&(lead, lead_graphics)) = cold_items.first() else {
        return;
    };
    let aliases: Vec<&[u8; 32]> = cold_items.iter().map(|(item, _)| &item.stage_alias).collect();
    let attempt = {
        let permit = gate.admit_weighted(idx, || job_weight_and_giant_for(&lead.pending, StageWeightScope::Frag, false));
        clock.after_admit(&permit);
        backend.precompile_frag(&lead.pending, lead_graphics, &aliases)
    };
    let PrecompileAttempt::Ok(res) = attempt else {
        for _ in &cold_items {
            tally.failed_attempt(&attempt);
        }
        tally.unverified().frag_aliases.extend(cold_items.iter().map(|(item, _)| item.stage_alias));
        return;
    };
    for (pos, (item, graphics)) in cold_items.iter().enumerate() {
        let verified = !env.binary_active
            || frag_stage_keys(backend, &item.stage_alias, item.pending.shaders(), graphics, mode).is_some();
        if !verified {
            tally.reopen_failed("frag", item.pending.key(), &[]);
            tally.unverified().frag_aliases.push(item.stage_alias);
            continue;
        }
        tally.frag.record(&group_member_result(&res, pos));
        if let Some(key) = res.binary_key {
            tally.group_ps(&item.ps_hash, vec![key]);
        }
    }
}

/// Seals one drawn executable's GPL primary alias from already-stored stage libs without monolithic compilation.
fn seal_gpl_primary_item<B: PrepareBackend + ?Sized>(
    env: &PhaseEnv<'_, B>,
    tally: &PrepareTally,
    job: &Arc<Pending>,
    quad: bool,
    expected_primary: Option<([u8; 32], ExpectedStageIdentity)>,
) {
    let backend = env.backend;
    let _code = PrepareCodeHold::begin();
    let _let_go = LetGoShaders(job.shaders());
    let mark_unverified = || tally.unverified().drawn_mono_keys.push((job.key().to_owned(), quad));
    let Some(graphics) = job.effective_graphics() else {
        tally.failures.other();
        mark_unverified();
        return;
    };
    let primary = || expected_primary.unwrap_or_else(|| ExecutableAliases::of(job, graphics, quad, env.gpl, env.mode, &env.icaps).checks()[1]);
    let resolve_primary = |backend: &B| -> Option<sidecar::ResolvedAlias> {
        let (alias, want) = primary();
        sidecar::resolve_warm_alias_exact(&alias, &want, |a| backend.alias_keys(a), |a| backend.get_sidecar(a))
    };
    if let Some(resolved) = resolve_primary(backend) {
        sidecar::record_warm_alias_bound(&resolved);
        tally.drawn.skip();
        return;
    }
    match backend.seal_gpl_drawn(job, graphics, quad, job.key()) {
        PrecompileAttempt::Ok(_) if resolve_primary(backend).is_none() => {
            tally.reopen_failed("drawn-gpl-seal", job.key(), &[miss_of(backend, &primary())]);
            mark_unverified();
        }
        PrecompileAttempt::Ok(res) => tally.drawn.record(&res),
        failed => {
            tally.failed_attempt(&failed);
            mark_unverified();
        }
    }
}

/// Builds one drawn executable in-process: a GPL-sealed primary alias, or a monolithic (or quad) binary behind both aliases.
fn compile_drawn_item<B: PrepareBackend + ?Sized>(env: &PhaseEnv<'_, B>, tally: &PrepareTally, job: &Arc<Pending>, quad: bool) {
    if env.gpl_seal && !quad {
        seal_gpl_primary_item(env, tally, job, false, None);
        return;
    }
    let backend = env.backend;
    let _code = PrepareCodeHold::begin();
    let _let_go = LetGoShaders(job.shaders());
    let mark_unverified = || tally.unverified().drawn_mono_keys.push((job.key().to_owned(), quad));
    let Some(graphics) = job.effective_graphics() else {
        tally.failures.other();
        mark_unverified();
        return;
    };
    let aliases = || ExecutableAliases::of(job, graphics, quad, env.gpl, env.mode, &env.icaps);
    let warm = aliases();
    if env.binary_active && let Some(resolved) = warm.resolve(backend) {
        for r in &resolved {
            sidecar::record_warm_alias_bound(r);
        }
        tally.drawn.skip();
        return;
    }
    match backend.precompile_monolithic(job, graphics, quad, job.key(), &warm.mono) {
        PrecompileAttempt::Ok(res)
            if env.binary_active
                && res.binary_key.and_then(|key| aliases().bound_to(key, env.gpl).resolve(backend)).is_none() =>
        {
            tally.reopen_failed("drawn-monolithic", job.key(), &aliases().checks().each_ref().map(|check| miss_of(backend, check)));
            mark_unverified();
        }
        PrecompileAttempt::Ok(res) => tally.drawn.record(&res),
        failed => {
            tally.failed_attempt(&failed);
            mark_unverified();
        }
    }
}

/// Compiles only the monolithic binary in a shard worker; when GPL is active, parent finalization seals the primary GPL alias post-merge.
fn compile_drawn_item_shard_mono<B: PrepareBackend + ?Sized>(
    env: &PhaseEnv<'_, B>,
    tally: &PrepareTally,
    job: &Arc<Pending>,
    quad: bool,
) {
    let backend = env.backend;
    let _code = PrepareCodeHold::begin();
    let _let_go = LetGoShaders(job.shaders());
    let mark_unverified = || tally.unverified().drawn_mono_keys.push((job.key().to_owned(), quad));
    let Some(graphics) = job.effective_graphics() else {
        tally.failures.other();
        mark_unverified();
        return;
    };
    let aliases = || ExecutableAliases::of(job, graphics, quad, env.gpl, env.mode, &env.icaps);
    let warm = aliases();
    if env.binary_active {
        let already_warm = if env.gpl {
            warm.resolve_mono(backend)
                .map(|r| sidecar::record_warm_alias_bound(&r))
                .is_some()
        } else {
            warm.resolve(backend)
                .map(|resolved| {
                    for r in &resolved {
                        sidecar::record_warm_alias_bound(r);
                    }
                })
                .is_some()
        };
        if already_warm {
            tally.drawn.skip();
            return;
        }
    }
    match backend.precompile_monolithic_only(job, graphics, quad, job.key(), &warm.mono) {
        PrecompileAttempt::Ok(res)
            if env.binary_active
                && res
                    .binary_key
                    .and_then(|key| {
                        let bound = aliases().bound_to(key, env.gpl);
                        if env.gpl {
                            bound.resolve_mono(backend).map(|_| ())
                        } else {
                            bound.resolve(backend).map(|_| ())
                        }
                    })
                    .is_none() =>
        {
            tally.reopen_failed("drawn-monolithic", job.key(), &aliases().checks().each_ref().map(|check| miss_of(backend, check)));
            mark_unverified();
        }
        PrecompileAttempt::Ok(res) => tally.drawn.record(&res),
        failed => {
            tally.failed_attempt(&failed);
            mark_unverified();
        }
    }
}

fn prepare_plan<B: PrepareBackend + ?Sized>(
    backend: &B,
    plan: &CatalogPlan,
    opts: &PrepareOptions,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> Result<PrepareReport, NoRoom> {
    Ok(prepare_plan_configured(backend, plan, opts, translate, Budget::ask()?, giant_cap_for_shard(0, 1)))
}

fn prepare_plan_configured<B: PrepareBackend + ?Sized>(
    backend: &B,
    plan: &CatalogPlan,
    opts: &PrepareOptions,
    translate: &(impl Fn(&Shader, bool) + Sync),
    memory_budget: Budget,
    giant_cap: usize,
) -> PrepareReport {
    let threads = worker_count(opts);
    let env = PhaseEnv::of(backend, opts.monolithic);
    let (caps, mode, gpl, gpl_seal, binary_active) = (env.caps, env.mode, env.gpl, env.gpl_seal, env.binary_active);

    let mut settled = plan.clone();
    let resolve_panics = settle::resolve(&env, &mut settled, opts, translate);
    let plan = &settled;

    let mut compute_jobs = collect_compute_jobs(&plan.compute_jobs);
    let stage_jobs = plan.stage_jobs();
    let (mut pre_rast_jobs, mut frag_jobs, ps_counts) = if gpl {
        collect_stage_lib_jobs(&stage_jobs, &caps, mode, opts.conservative_variants)
    } else {
        (Vec::new(), Vec::new(), HashMap::new())
    };
    let mut drawn_jobs: Vec<(Arc<Pending>, bool)> =
        plan.monolithic_executables.iter().map(|r| (Arc::clone(&r.job), r.quad)).collect();

    let coverage_by_ps = if gpl { collect_frag_coverage(&stage_jobs) } else { HashMap::new() };
    let tainted_ps = tainted_ps_hashes(&stage_jobs);

    let compute_total = compute_jobs.len();
    let pre_rast_total = pre_rast_jobs.len();
    let frag_total = frag_jobs.len();
    let drawn_total = drawn_jobs.len();

    compute_jobs.sort_by_cached_key(|j| {
        (
            Reverse(ready_spirv_bytes_for(j, StageWeightScope::Compute).max(job_bytes_for(j, StageWeightScope::Compute) as u64)),
            j.key().to_owned(),
        )
    });
    pre_rast_jobs.sort_by_cached_key(|j| {
        (
            Reverse(
                ready_spirv_bytes_for(&j.pending, StageWeightScope::PreRast)
                    .max(job_bytes_for(&j.pending, StageWeightScope::PreRast) as u64),
            ),
            j.alias,
        )
    });
    frag_jobs.sort_by_cached_key(|j| {
        (
            Reverse(
                ready_spirv_bytes_for(&j.pending, StageWeightScope::Frag)
                    .max(job_bytes_for(&j.pending, StageWeightScope::Frag) as u64),
            ),
            j.stage_alias,
        )
    });
    drawn_jobs.sort_by_cached_key(|(j, quad)| {
        (
            Reverse(ready_spirv_bytes_for(j, StageWeightScope::All).max(job_bytes_for(j, StageWeightScope::All) as u64)),
            j.key().to_owned(),
            *quad,
        )
    });

    // Pre-dedup canonical ComputeId / PreRastId / FragId before dispatch to eliminate PrecompileFlight worker sleeps.
    let dedup_threads = resolve_worker_count(opts);
    let deduped_compute = interleave_giants(
        dedup_compute_jobs(compute_jobs, mode, dedup_threads, false),
        |g| ready_spirv_bytes_for(&g.primary, StageWeightScope::Compute) >= GIANT_SPIRV_BYTES,
        giant_cap,
        threads,
    );
    let deduped_pre_rast = interleave_giants(
        dedup_pre_rast_jobs(pre_rast_jobs, caps, mode, dedup_threads, false),
        |g| ready_spirv_bytes_for(&g.primary.pending, StageWeightScope::PreRast) >= GIANT_SPIRV_BYTES,
        giant_cap,
        threads,
    );
    let deduped_frag = interleave_giants(
        dedup_frag_jobs(frag_jobs, mode, dedup_threads, false),
        |g| ready_spirv_bytes_for(&g.primary.pending, StageWeightScope::Frag) >= GIANT_SPIRV_BYTES,
        giant_cap,
        threads,
    );

    tracing::info!(
        scope = scope_label(plan.scope),
        gpl = plan.gpl,
        gpl_seal,
        compute = compute_total,
        compute_unique = deduped_compute.len(),
        pre_rast = pre_rast_total,
        pre_rast_unique = deduped_pre_rast.len(),
        frag = frag_total,
        frag_unique = deduped_frag.len(),
        stage_libs = pre_rast_total + frag_total,
        drawn = drawn_total,
        graphics = plan.all_graphics_for_stages.len(),
        deferred = plan.deferred.len(),
        excluded = plan.excluded.len(),
        unbuildable_variants = plan.unbuildable_variants.len(),
        catalog_defects = plan.defects.len(),
        catalog_entries = plan.total_raw_entries,
        matched_entries = plan.matched_ordinals,
        giant_cap,
        eds3_depth_clip = caps.eds3_depth_clip,
        eds3_polygon_mode = caps.eds3_polygon_mode,
        "prepare-pipelines: scheduled"
    );

    let tally = PrepareTally::default();
    tally.failures.failed.fetch_add(resolve_panics, Ordering::Relaxed);

    let make_gate = || WeightGate::for_run(memory_budget, threads, giant_cap);
    let compute_gate = make_gate();
    tracing::info!(budget_mb = compute_gate.budget >> 20, giant_cap, "prepare-pipelines: compute memory budget");
    let compute_items: Vec<(usize, &DedupedComputeJob)> = deduped_compute.iter().enumerate().collect();
    let batch = backend.binary_batch();
    let compute_panics = run_phase_clocked(
        "compute",
        &compute_items,
        threads,
        |(_, g)| (g.primary.key(), g.primary.shaders()),
        &|&(idx, group), clock| compile_compute_group(&env, &tally, &compute_gate, idx, &group.members(), clock),
    );
    tally.failures.failed.fetch_add(compute_panics, Ordering::Relaxed);
    drop(batch);
    backend.trim_libraries();

    let pre_rast_gate = make_gate();
    let pre_rast_items: Vec<(usize, &DedupedPreRastJob)> = deduped_pre_rast.iter().enumerate().collect();
    let batch = backend.binary_batch();
    let pre_rast_panics = run_phase_clocked(
        "pre-rast",
        &pre_rast_items,
        threads,
        |(_, g)| (g.primary.pending.key(), g.primary.pending.shaders()),
        &|&(idx, group), clock| compile_pre_rast_group(&env, &tally, &pre_rast_gate, idx, &group.members(), clock),
    );
    tally.failures.failed.fetch_add(pre_rast_panics, Ordering::Relaxed);
    drop(batch);

    let frag_gate = make_gate();
    let frag_items: Vec<(usize, &DedupedFragJob)> = deduped_frag.iter().enumerate().collect();
    let batch = backend.binary_batch();
    let frag_panics = run_phase_clocked(
        "frag",
        &frag_items,
        threads,
        |(_, g)| (g.primary.pending.key(), g.primary.pending.shaders()),
        &|&(idx, group), clock| compile_frag_group(&env, &tally, &frag_gate, idx, &group.members(), clock),
    );
    tally.failures.failed.fetch_add(frag_panics, Ordering::Relaxed);
    if binary_active {
        bind_ps_coverage_aliases(backend, tally.take_ps_groups(), &ps_counts, &tainted_ps, &coverage_by_ps, mode);
    }
    drop(batch);
    backend.trim_libraries();

    let batch = backend.binary_batch();
    let drawn_phase_name = if gpl_seal { "drawn-gpl-seal" } else { "drawn-monolithic" };
    let drawn_panics = run_phase(drawn_phase_name, &drawn_jobs, threads, |(j, _)| (j.key(), j.shaders()), &|(job, quad)| {
        compile_drawn_item(&env, &tally, job, *quad)
    });
    tally.failures.failed.fetch_add(drawn_panics, Ordering::Relaxed);
    drop(batch);
    backend.trim_libraries();

    let mut report = PrepareReport {
        compute_total,
        pre_rast_total,
        frag_total,
        drawn_total,
        unbuildable_variants: plan.unbuildable_variants.len(),
        ..tally.counts()
    };
    report.note_defects(&plan.defects);
    report
}

fn bind_ps_coverage_aliases<B: PrepareBackend + ?Sized>(
    backend: &B,
    groups: HashMap<Option<String>, (usize, Vec<[u8; 32]>)>,
    ps_counts: &HashMap<Option<String>, usize>,
    tainted_ps: &HashSet<Option<String>>,
    coverage_by_ps: &HashMap<Option<String>, [u8; 32]>,
    mode: CacheModeSet,
) {
    for (ps_hash, (covered, mut keys)) in groups {
        if ps_hash.is_none() || tainted_ps.contains(&ps_hash) {
            continue;
        }
        if ps_counts.get(&ps_hash).copied() == Some(covered) && !keys.is_empty() {
            keys.sort_unstable();
            keys.dedup();
            let ps_alias = sidecar::frag_ps_alias(ps_hash.as_deref(), mode);
            let sidecar = coverage_by_ps
                .get(&ps_hash)
                .copied()
                .unwrap_or_else(|| sidecar::frag_ps_coverage_sidecar(ps_hash.as_deref(), Vec::new()));
            let keys_match = backend.alias_keys(&ps_alias).as_deref() == Some(keys.as_slice());
            let sidecar_match = backend.get_sidecar(&ps_alias).as_deref() == Some(sidecar.as_slice());
            if !keys_match || !sidecar_match {
                backend.bind_keys(&ps_alias, &keys, &sidecar);
            }
        }
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    let bytes = s.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let val = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Some(out)
}

fn hex_decode_fixed<const N: usize>(s: &str) -> Option<[u8; N]> {
    let vec = hex_decode(s)?;
    vec.try_into().ok()
}

const SHARD_PLAN_MAGIC: &str = "VSV-SHARD-PLAN-V5";
const SHARD_RESULT_MAGIC: &str = "VSV-SHARD-RESULT-V2";
const WORK_QUEUE_MAGIC: &str = "VSV-WORK-QUEUE-V2";
const WORK_STATE_MAGIC: u64 = 0x4C41_5250_5751_5333;
const WORK_STATE_BYTES: usize = 4096;
const WORK_STATE_SLOT_BYTES: usize = 64;
const SLOT_NEXT_IDX: usize = 0;
const SLOT_DONE_UNITS: usize = 8;
const SLOT_DONE_ITEMS: usize = 16;
const SLOT_PANICKED: usize = 24;
const SLOT_DONE_BYTES: usize = 32;
const SLOT_NEXT_GIANT_IDX: usize = 40;
const SLOT_ACTIVE_GIANTS: usize = 48;
const SLOT_COMMITTED_WORKERS: usize = 56;
const GIANT_TAIL_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);
const GIANT_TAIL_STALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn parse_flag(v: &str) -> Option<bool> {
    match v {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Stores `v` in an unset field; a repeated key fails the parse closed.
fn set_once<T>(slot: &mut Option<T>, v: T, key: &str) -> io::Result<()> {
    if slot.replace(v).is_some() {
        return Err(invalid_data(format!("duplicate key {key}")));
    }
    Ok(())
}

/// A key or path written as one line field: non-empty, and never holding a separator the reader splits on.
fn line_field<'a>(s: &'a str, what: &str) -> io::Result<&'a str> {
    if s.is_empty() || s.contains(['\t', '\n', '\r']) {
        return Err(invalid_data(format!("{what} cannot be written as one line field: {s:?}")));
    }
    Ok(s)
}

fn path_field<'a>(p: &'a Path, what: &str) -> io::Result<&'a str> {
    line_field(p.to_str().ok_or_else(|| invalid_data(format!("{what} is not UTF-8")))?, what)
}

fn parse_drawn_entry(v: &str) -> Option<(String, bool)> {
    let (key, quad) = v.rsplit_once(':')?;
    if key.is_empty() {
        return None;
    }
    Some((key.to_owned(), parse_flag(quad)?))
}

/// One of the four worker phases a shared work queue hands out, in the order workers drain them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuePhase {
    Compute = 0,
    PreRast = 1,
    Frag = 2,
    DrawnMono = 3,
}

impl QueuePhase {
    pub const ALL: [QueuePhase; 4] = [Self::Compute, Self::PreRast, Self::Frag, Self::DrawnMono];

    /// The phase name progress lines carry, matching the in-process phase names.
    pub fn name(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::PreRast => "pre-rast",
            Self::Frag => "frag",
            Self::DrawnMono => "drawn-monolithic",
        }
    }

    fn slot(self, field: usize) -> usize {
        WORK_STATE_SLOT_BYTES * (1 + self as usize) + field
    }
}

/// Every cold unit of a sharded prepare (giants first in LPT order, then non-giants in LPT order), claimed through [`SharedWorkQueueState`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SharedWorkQueue {
    /// Pre-deduped canonical compute groups of job keys.
    pub compute_groups: Vec<Vec<String>>,
    /// Pre-deduped canonical pre-raster stage alias groups.
    pub pre_rast_groups: Vec<Vec<[u8; 32]>>,
    /// Pre-deduped canonical fragment stage alias groups.
    pub frag_groups: Vec<Vec<[u8; 32]>>,
    /// Cold monolithic or quad drawn executables, one per unit.
    pub drawn_mono: Vec<(String, bool)>,
    /// Prefix count of >=768 KiB giant units in each phase slice (`0..giant_counts[p]` are giants).
    pub giant_counts: [usize; 4],
}

fn parse_giant_counts(v: &str) -> Option<[usize; 4]> {
    let nums: Vec<usize> = v.split(',').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    nums.try_into().ok()
}

impl SharedWorkQueue {
    /// Claimable units of `phase`.
    pub fn units(&self, phase: QueuePhase) -> usize {
        match phase {
            QueuePhase::Compute => self.compute_groups.len(),
            QueuePhase::PreRast => self.pre_rast_groups.len(),
            QueuePhase::Frag => self.frag_groups.len(),
            QueuePhase::DrawnMono => self.drawn_mono.len(),
        }
    }

    /// Number of giant units at the front of `phase`'s slice.
    pub fn giant_units(&self, phase: QueuePhase) -> usize {
        self.giant_counts[phase as usize]
    }

    /// Catalog items across every unit of `phase`.
    pub fn items(&self, phase: QueuePhase) -> usize {
        match phase {
            QueuePhase::Compute => self.compute_groups.iter().map(Vec::len).sum(),
            QueuePhase::PreRast => self.pre_rast_groups.iter().map(Vec::len).sum(),
            QueuePhase::Frag => self.frag_groups.iter().map(Vec::len).sum(),
            QueuePhase::DrawnMono => self.drawn_mono.len(),
        }
    }

    pub fn write_to_file(&self, path: &Path) -> io::Result<()> {
        for phase in QueuePhase::ALL {
            if self.giant_counts[phase as usize] > self.units(phase) {
                return Err(invalid_data(format!("giant count exceeds {} work queue length", phase.name())));
            }
        }
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(s, "{WORK_QUEUE_MAGIC}");
        let _ = writeln!(
            s,
            "G={},{},{},{}",
            self.giant_counts[0], self.giant_counts[1], self.giant_counts[2], self.giant_counts[3]
        );
        let mut line = |tag: &str, fields: Vec<String>| -> io::Result<()> {
            if fields.is_empty() {
                return Err(invalid_data(format!("empty {tag} work queue group")));
            }
            s.push_str(tag);
            s.push('=');
            s.push_str(&fields.join("\t"));
            s.push('\n');
            Ok(())
        };
        for group in &self.compute_groups {
            line("C", group.iter().map(|k| line_field(k, "compute key").map(str::to_owned)).collect::<io::Result<_>>()?)?;
        }
        for group in &self.pre_rast_groups {
            line("P", group.iter().map(|a| hex_encode(a)).collect())?;
        }
        for group in &self.frag_groups {
            line("F", group.iter().map(|a| hex_encode(a)).collect())?;
        }
        for (key, quad) in &self.drawn_mono {
            line("M", vec![format!("{}:{}", line_field(key, "drawn key")?, u8::from(*quad))])?;
        }
        std::fs::write(path, s)
    }

    pub fn read_from_file(path: &Path) -> io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut lines = raw.lines();
        if lines.next() != Some(WORK_QUEUE_MAGIC) {
            return Err(invalid_data("invalid work queue header"));
        }
        let mut queue = Self::default();
        let mut giant_counts: Option<[usize; 4]> = None;
        let aliases = |v: &str| -> io::Result<Vec<[u8; 32]>> {
            v.split('\t').map(|h| hex_decode_fixed(h).ok_or_else(|| invalid_data("bad work queue alias"))).collect()
        };
        for line in lines.filter(|l| !l.is_empty()) {
            let (tag, v) = line.split_once('=').ok_or_else(|| invalid_data("malformed work queue line"))?;
            match tag {
                "G" => set_once(
                    &mut giant_counts,
                    parse_giant_counts(v).ok_or_else(|| invalid_data("bad work queue giant counts"))?,
                    "G",
                )?,
                "C" => {
                    let keys: Vec<String> = v.split('\t').map(str::to_owned).collect();
                    if keys.iter().any(String::is_empty) {
                        return Err(invalid_data("empty compute key in work queue"));
                    }
                    queue.compute_groups.push(keys);
                }
                "P" => queue.pre_rast_groups.push(aliases(v)?),
                "F" => queue.frag_groups.push(aliases(v)?),
                "M" => queue.drawn_mono.push(parse_drawn_entry(v).ok_or_else(|| invalid_data("bad work queue drawn entry"))?),
                _ => return Err(invalid_data("unknown work queue tag")),
            }
        }
        queue.giant_counts = giant_counts.ok_or_else(|| invalid_data("missing work queue giant counts"))?;
        for phase in QueuePhase::ALL {
            if queue.giant_counts[phase as usize] > queue.units(phase) {
                return Err(invalid_data("work queue giant count exceeds phase length"));
            }
        }
        Ok(queue)
    }
}

/// RAII lease on one host-wide giant slot in [`SharedWorkQueueState`]; releases on job completion or panic unwind.
pub struct GiantSlotGuard<'a> {
    state: &'a SharedWorkQueueState,
    phase: QueuePhase,
}

impl Drop for GiantSlotGuard<'_> {
    fn drop(&mut self) {
        self.state.release_giant_slot(self.phase);
    }
}

/// One claimed work unit from [`SharedWorkQueueState`], carrying a [`GiantSlotGuard`] when it occupies a giant slot.
pub struct ClaimedUnit<'a> {
    pub index: usize,
    pub is_giant: bool,
    _giant_guard: Option<GiantSlotGuard<'a>>,
}

/// Monotonic per-phase progress of every worker process, as one read of a [`SharedWorkQueueState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkQueueProgressSnapshot {
    pub done_items: [u64; 4],
    pub done_units: [u64; 4],
    pub panicked: [u64; 4],
    pub done_bytes: [u64; 4],
    /// Worker processes whose whole phase batch is committed, so its records are visible to a store reader.
    pub committed_workers: [u64; 4],
}

/// The 4096-byte claim/progress file every shard worker and the parent share: a magic word, then one 64-byte slot per [`QueuePhase`].
pub struct SharedWorkQueueState {
    words: work_state::Words,
}

impl SharedWorkQueueState {
    pub fn create(path: &Path) -> io::Result<Self> {
        let mut image = vec![0u8; WORK_STATE_BYTES];
        image[..8].copy_from_slice(&WORK_STATE_MAGIC.to_le_bytes());
        std::fs::write(path, &image)?;
        Self::open(path)
    }

    pub fn open(path: &Path) -> io::Result<Self> {
        let file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
        if file.metadata()?.len() != WORK_STATE_BYTES as u64 {
            return Err(invalid_data("work queue state has the wrong size"));
        }
        let state = Self { words: work_state::Words::new(file)? };
        if state.words.load(0)? != WORK_STATE_MAGIC {
            return Err(invalid_data("invalid work queue state magic"));
        }
        Ok(state)
    }

    /// The next unclaimed non-giant unit offset of `phase`, at or past the slice length once drained.
    pub fn claim_next(&self, phase: QueuePhase) -> u64 {
        self.words.fetch_add(phase.slot(SLOT_NEXT_IDX), 1, Ordering::AcqRel).unwrap_or_else(|err| {
            tracing::error!(%err, phase = phase.name(), "prepare-pipelines: work queue claim failed; stopping this worker's phase");
            u64::MAX
        })
    }

    pub fn active_giants(&self, phase: QueuePhase) -> u64 {
        self.words.load(phase.slot(SLOT_ACTIVE_GIANTS)).unwrap_or(0)
    }

    fn try_acquire_giant_slot(&self, phase: QueuePhase, host_giant_cap: usize) -> bool {
        self.words
            .try_inc_below(phase.slot(SLOT_ACTIVE_GIANTS), host_giant_cap.max(1) as u64)
            .unwrap_or(false)
    }

    fn release_giant_slot(&self, phase: QueuePhase) {
        if let Err(err) = self.words.fetch_sub_sat(phase.slot(SLOT_ACTIVE_GIANTS), 1, Ordering::AcqRel) {
            tracing::error!(%err, phase = phase.name(), "prepare-pipelines: work queue giant slot release failed");
        }
    }

    /// Claims one unit from split giant (`0..giant_len`) and non-giant (`giant_len..total_len`) queues while enforcing `host_giant_cap` with 0 ms non-giant wait.
    pub fn claim_unit(
        &self,
        phase: QueuePhase,
        giant_len: usize,
        total_len: usize,
        host_giant_cap: usize,
    ) -> Option<ClaimedUnit<'_>> {
        self.claim_unit_with_wait(
            phase,
            giant_len,
            total_len,
            host_giant_cap,
            GIANT_TAIL_POLL_INTERVAL,
            GIANT_TAIL_STALL_TIMEOUT,
        )
    }

    fn claim_unit_with_wait(
        &self,
        phase: QueuePhase,
        giant_len: usize,
        total_len: usize,
        host_giant_cap: usize,
        poll_interval: std::time::Duration,
        stall_timeout: std::time::Duration,
    ) -> Option<ClaimedUnit<'_>> {
        let giant_len = giant_len.min(total_len);
        let non_giant_len = total_len - giant_len;
        let cap = host_giant_cap.max(1);
        let mut last_done = self.words.load(phase.slot(SLOT_DONE_UNITS)).unwrap_or(0);
        let mut stalled_since = Instant::now();
        loop {
            let next_giant = self.words.load(phase.slot(SLOT_NEXT_GIANT_IDX)).unwrap_or(u64::MAX);
            if next_giant < giant_len as u64 && self.try_acquire_giant_slot(phase, cap) {
                let guard = GiantSlotGuard { state: self, phase };
                let g = self
                    .words
                    .fetch_add(phase.slot(SLOT_NEXT_GIANT_IDX), 1, Ordering::AcqRel)
                    .unwrap_or(u64::MAX);
                if g < giant_len as u64 {
                    return Some(ClaimedUnit { index: g as usize, is_giant: true, _giant_guard: Some(guard) });
                }
                drop(guard);
            }
            if non_giant_len > 0 {
                let next_non_giant = self.words.load(phase.slot(SLOT_NEXT_IDX)).unwrap_or(u64::MAX);
                if next_non_giant < non_giant_len as u64 {
                    let ng = self.claim_next(phase);
                    if ng < non_giant_len as u64 {
                        return Some(ClaimedUnit {
                            index: giant_len + ng as usize,
                            is_giant: false,
                            _giant_guard: None,
                        });
                    }
                }
            }
            let next_giant_after = self.words.load(phase.slot(SLOT_NEXT_GIANT_IDX)).unwrap_or(u64::MAX);
            if next_giant_after >= giant_len as u64 {
                return None;
            }
            let cur_done = self.words.load(phase.slot(SLOT_DONE_UNITS)).unwrap_or(last_done);
            if cur_done != last_done {
                last_done = cur_done;
                stalled_since = Instant::now();
            } else if stalled_since.elapsed() >= stall_timeout {
                let g = self
                    .words
                    .fetch_add(phase.slot(SLOT_NEXT_GIANT_IDX), 1, Ordering::AcqRel)
                    .unwrap_or(u64::MAX);
                if g < giant_len as u64 {
                    tracing::warn!(
                        phase = phase.name(),
                        idx = g,
                        active_giants = self.active_giants(phase),
                        host_giant_cap = cap,
                        "prepare-pipelines: giant slot wait stalled; claiming remaining giant without slot"
                    );
                    return Some(ClaimedUnit { index: g as usize, is_giant: true, _giant_guard: None });
                }
                return None;
            }
            std::thread::sleep(poll_interval);
        }
    }

    pub fn record_done(&self, phase: QueuePhase, units: u64, items: u64) {
        self.record_done_with_bytes(phase, units, items, 0);
    }

    pub fn record_done_with_bytes(&self, phase: QueuePhase, units: u64, items: u64, bytes: u64) {
        for (field, n) in [(SLOT_DONE_BYTES, bytes), (SLOT_DONE_ITEMS, items), (SLOT_DONE_UNITS, units)] {
            if n == 0 && field == SLOT_DONE_BYTES {
                continue;
            }
            if let Err(err) = self.words.fetch_add(phase.slot(field), n, Ordering::Release) {
                tracing::error!(%err, phase = phase.name(), "prepare-pipelines: work queue progress update failed");
            }
        }
    }

    pub fn record_panic(&self, phase: QueuePhase) {
        if let Err(err) = self.words.fetch_add(phase.slot(SLOT_PANICKED), 1, Ordering::Release) {
            tracing::error!(%err, phase = phase.name(), "prepare-pipelines: work queue panic count update failed");
        }
    }

    fn record_committed_worker(&self, phase: QueuePhase) {
        if let Err(err) = self.words.fetch_add(phase.slot(SLOT_COMMITTED_WORKERS), 1, Ordering::Release) {
            tracing::error!(%err, phase = phase.name(), "prepare-pipelines: work queue committed worker count update failed");
        }
    }

    pub fn snapshot(&self) -> WorkQueueProgressSnapshot {
        let mut snap = WorkQueueProgressSnapshot::default();
        for phase in QueuePhase::ALL {
            let p = phase as usize;
            let read = |field| self.words.load(phase.slot(field)).unwrap_or(0);
            snap.done_items[p] = read(SLOT_DONE_ITEMS);
            snap.done_units[p] = read(SLOT_DONE_UNITS);
            snap.panicked[p] = read(SLOT_PANICKED);
            snap.done_bytes[p] = read(SLOT_DONE_BYTES);
            snap.committed_workers[p] = read(SLOT_COMMITTED_WORKERS);
        }
        snap
    }
}

#[cfg(target_os = "linux")]
mod work_state {
    use std::io;
    use std::os::fd::AsRawFd;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::WORK_STATE_BYTES;

    /// The state file mapped `MAP_SHARED`, so every process's atomics act on the same page.
    pub(super) struct Words {
        ptr: std::ptr::NonNull<u8>,
    }

    // SAFETY: the mapping is only ever accessed through `AtomicU64`s and lives until `Drop`.
    unsafe impl Send for Words {}
    unsafe impl Sync for Words {}

    impl Words {
        pub(super) fn new(file: std::fs::File) -> io::Result<Self> {
            // SAFETY: maps the whole checked-size file; the mapping outlives the descriptor by design.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    WORK_STATE_BYTES,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            std::ptr::NonNull::new(ptr.cast()).map(|ptr| Self { ptr }).ok_or_else(io::Error::last_os_error)
        }

        fn word(&self, offset: usize) -> &AtomicU64 {
            assert!(offset.is_multiple_of(8) && offset + 8 <= WORK_STATE_BYTES, "work state offset {offset}");
            // SAFETY: page-aligned mapping of WORK_STATE_BYTES, offset checked in bounds and 8-aligned above.
            unsafe { &*self.ptr.as_ptr().add(offset).cast::<AtomicU64>() }
        }

        pub(super) fn fetch_add(&self, offset: usize, n: u64, order: Ordering) -> io::Result<u64> {
            Ok(self.word(offset).fetch_add(n, order))
        }

        pub(super) fn try_inc_below(&self, offset: usize, cap: u64) -> io::Result<bool> {
            let atom = self.word(offset);
            let mut cur = atom.load(Ordering::Acquire);
            loop {
                if cur >= cap {
                    return Ok(false);
                }
                match atom.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return Ok(true),
                    Err(actual) => cur = actual,
                }
            }
        }

        pub(super) fn fetch_sub_sat(&self, offset: usize, n: u64, order: Ordering) -> io::Result<u64> {
            let atom = self.word(offset);
            let mut cur = atom.load(Ordering::Acquire);
            loop {
                let next = cur.saturating_sub(n);
                match atom.compare_exchange_weak(cur, next, order, Ordering::Acquire) {
                    Ok(old) => return Ok(old),
                    Err(actual) => cur = actual,
                }
            }
        }

        pub(super) fn load(&self, offset: usize) -> io::Result<u64> {
            Ok(self.word(offset).load(Ordering::Acquire))
        }
    }

    impl Drop for Words {
        fn drop(&mut self) {
            // SAFETY: unmaps exactly the mapping `new` created; no reference outlives `self`.
            unsafe {
                libc::munmap(self.ptr.as_ptr().cast(), WORK_STATE_BYTES);
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod work_state {
    use std::fs::File;
    use std::io::{self, Read, Seek, SeekFrom, Write};
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::WORK_STATE_BYTES;

    /// The same little-endian layout as the Linux mapping, updated under an exclusive OS file lock across processes.
    pub(super) struct Words {
        file: Mutex<File>,
    }

    impl Words {
        pub(super) fn new(file: File) -> io::Result<Self> {
            Ok(Self { file: Mutex::new(file) })
        }

        fn locked<T>(&self, exclusive: bool, f: impl FnOnce(&mut File) -> io::Result<T>) -> io::Result<T> {
            let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
            if exclusive { file.lock()? } else { file.lock_shared()? }
            let result = f(&mut file);
            let unlocked = file.unlock();
            let value = result?;
            unlocked?;
            Ok(value)
        }

        fn read_at(file: &mut File, offset: usize) -> io::Result<u64> {
            assert!(offset.is_multiple_of(8) && offset + 8 <= WORK_STATE_BYTES, "work state offset {offset}");
            let mut bytes = [0u8; 8];
            file.seek(SeekFrom::Start(offset as u64))?;
            file.read_exact(&mut bytes)?;
            Ok(u64::from_le_bytes(bytes))
        }

        pub(super) fn fetch_add(&self, offset: usize, n: u64, _order: Ordering) -> io::Result<u64> {
            self.locked(true, |file| {
                let old = Self::read_at(file, offset)?;
                file.seek(SeekFrom::Start(offset as u64))?;
                file.write_all(&old.wrapping_add(n).to_le_bytes())?;
                Ok(old)
            })
        }

        pub(super) fn try_inc_below(&self, offset: usize, cap: u64) -> io::Result<bool> {
            self.locked(true, |file| {
                let cur = Self::read_at(file, offset)?;
                if cur >= cap {
                    return Ok(false);
                }
                file.seek(SeekFrom::Start(offset as u64))?;
                file.write_all(&cur.wrapping_add(1).to_le_bytes())?;
                Ok(true)
            })
        }

        pub(super) fn fetch_sub_sat(&self, offset: usize, n: u64, _order: Ordering) -> io::Result<u64> {
            self.locked(true, |file| {
                let old = Self::read_at(file, offset)?;
                file.seek(SeekFrom::Start(offset as u64))?;
                file.write_all(&old.saturating_sub(n).to_le_bytes())?;
                Ok(old)
            })
        }

        pub(super) fn load(&self, offset: usize) -> io::Result<u64> {
            self.locked(false, |file| Self::read_at(file, offset))
        }
    }
}

/// Trusted internal plan the parent writes into a private temp directory for one work-stealing shard worker process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardWorkerPlan {
    pub shard_index: usize,
    pub total_shards: usize,
    pub threads: usize,
    pub host_giant_cap: usize,
    pub budget_bytes: u64,
    pub conservative_variants: bool,
    pub monolithic: bool,
    pub expected_fingerprint: [u8; 32],
    pub catalog_dir: PathBuf,
    pub shader_cache_dir: PathBuf,
    pub shard_store_dir: PathBuf,
    pub result_path: PathBuf,
    pub work_queue_path: PathBuf,
    pub work_state_path: PathBuf,
}

impl ShardWorkerPlan {
    pub fn write_to_file(&self, path: &Path) -> io::Result<()> {
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(s, "{SHARD_PLAN_MAGIC}");
        let _ = writeln!(s, "shard_index={}", self.shard_index);
        let _ = writeln!(s, "total_shards={}", self.total_shards);
        let _ = writeln!(s, "threads={}", self.threads);
        let _ = writeln!(s, "host_giant_cap={}", self.host_giant_cap);
        let _ = writeln!(s, "budget_bytes={}", self.budget_bytes);
        let _ = writeln!(s, "conservative_variants={}", u8::from(self.conservative_variants));
        let _ = writeln!(s, "monolithic={}", u8::from(self.monolithic));
        let _ = writeln!(s, "expected_fingerprint={}", hex_encode(&self.expected_fingerprint));
        for (key, path) in [
            ("catalog_dir", &self.catalog_dir),
            ("shader_cache_dir", &self.shader_cache_dir),
            ("shard_store_dir", &self.shard_store_dir),
            ("result_path", &self.result_path),
            ("work_queue_path", &self.work_queue_path),
            ("work_state_path", &self.work_state_path),
        ] {
            let _ = writeln!(s, "{key}={}", path_field(path, key)?);
        }
        std::fs::write(path, s)
    }

    pub fn read_from_file(path: &Path) -> io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut lines = raw.lines();
        if lines.next() != Some(SHARD_PLAN_MAGIC) {
            return Err(invalid_data("invalid shard plan header"));
        }
        let (mut shard_index, mut total_shards, mut threads, mut host_giant_cap, mut budget_bytes) =
            (None, None, None, None, None);
        let (mut conservative_variants, mut monolithic, mut expected_fingerprint) = (None, None, None);
        let (mut catalog_dir, mut shader_cache_dir, mut shard_store_dir) = (None, None, None);
        let (mut result_path, mut work_queue_path, mut work_state_path) = (None, None, None);
        let bad = |k: &str| invalid_data(format!("bad shard plan {k}"));
        for line in lines.filter(|l| !l.is_empty()) {
            let (k, v) = line.split_once('=').ok_or_else(|| invalid_data("malformed shard plan line"))?;
            let num = || v.parse::<usize>().map_err(|_| bad(k));
            let flag = || parse_flag(v).ok_or_else(|| bad(k));
            let dir = || line_field(v, k).map(PathBuf::from);
            match k {
                "shard_index" => set_once(&mut shard_index, num()?, k)?,
                "total_shards" => set_once(&mut total_shards, num()?, k)?,
                "threads" => set_once(&mut threads, num()?, k)?,
                "host_giant_cap" => set_once(&mut host_giant_cap, num()?, k)?,
                "budget_bytes" => set_once(&mut budget_bytes, v.parse::<u64>().map_err(|_| bad(k))?, k)?,
                "conservative_variants" => set_once(&mut conservative_variants, flag()?, k)?,
                "monolithic" => set_once(&mut monolithic, flag()?, k)?,
                "expected_fingerprint" => set_once(&mut expected_fingerprint, hex_decode_fixed(v).ok_or_else(|| bad(k))?, k)?,
                "catalog_dir" => set_once(&mut catalog_dir, dir()?, k)?,
                "shader_cache_dir" => set_once(&mut shader_cache_dir, dir()?, k)?,
                "shard_store_dir" => set_once(&mut shard_store_dir, dir()?, k)?,
                "result_path" => set_once(&mut result_path, dir()?, k)?,
                "work_queue_path" => set_once(&mut work_queue_path, dir()?, k)?,
                "work_state_path" => set_once(&mut work_state_path, dir()?, k)?,
                _ => return Err(invalid_data("unknown shard plan key")),
            }
        }
        let missing = |k: &str| invalid_data(format!("missing shard plan {k}"));
        let plan = Self {
            shard_index: shard_index.ok_or_else(|| missing("shard_index"))?,
            total_shards: total_shards.ok_or_else(|| missing("total_shards"))?,
            threads: threads.ok_or_else(|| missing("threads"))?,
            host_giant_cap: host_giant_cap.ok_or_else(|| missing("host_giant_cap"))?,
            budget_bytes: budget_bytes.ok_or_else(|| missing("budget_bytes"))?,
            conservative_variants: conservative_variants.ok_or_else(|| missing("conservative_variants"))?,
            monolithic: monolithic.ok_or_else(|| missing("monolithic"))?,
            expected_fingerprint: expected_fingerprint.ok_or_else(|| missing("expected_fingerprint"))?,
            catalog_dir: catalog_dir.ok_or_else(|| missing("catalog_dir"))?,
            shader_cache_dir: shader_cache_dir.ok_or_else(|| missing("shader_cache_dir"))?,
            shard_store_dir: shard_store_dir.ok_or_else(|| missing("shard_store_dir"))?,
            result_path: result_path.ok_or_else(|| missing("result_path"))?,
            work_queue_path: work_queue_path.ok_or_else(|| missing("work_queue_path"))?,
            work_state_path: work_state_path.ok_or_else(|| missing("work_state_path"))?,
        };
        if plan.threads == 0 || plan.total_shards == 0 || plan.host_giant_cap == 0 || plan.shard_index >= plan.total_shards {
            return Err(invalid_data("inconsistent shard plan sizing"));
        }
        Budget::of_plan(plan.budget_bytes)?;
        Ok(plan)
    }
}

/// Trusted internal result one shard worker returns: its full VkDevice + store identity, counts, and the items it could not verify.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardWorkerResult {
    pub shard_index: usize,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub driver_id: i32,
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub device_uuid: [u8; 16],
    pub luid: Option<[u8; 8]>,
    pub global_key: Vec<u8>,
    pub cache_mode_bits: u16,
    pub subgroup_size: u32,
    pub fingerprint: [u8; 32],
    pub store_root: PathBuf,
    pub report: PrepareReport,
    pub unverified_compute_keys: Vec<String>,
    pub unverified_pre_rast_aliases: Vec<[u8; 32]>,
    pub unverified_frag_aliases: Vec<[u8; 32]>,
    pub unverified_drawn_mono_keys: Vec<(String, bool)>,
}

impl ShardWorkerResult {
    pub fn unverified(&self) -> ShardUnverifiedItems {
        ShardUnverifiedItems {
            compute_keys: self.unverified_compute_keys.clone(),
            pre_rast_aliases: self.unverified_pre_rast_aliases.clone(),
            frag_aliases: self.unverified_frag_aliases.clone(),
            drawn_mono_keys: self.unverified_drawn_mono_keys.clone(),
        }
    }

    pub fn write_to_file(&self, path: &Path) -> io::Result<()> {
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(s, "{SHARD_RESULT_MAGIC}");
        let _ = writeln!(s, "shard_index={}", self.shard_index);
        let _ = writeln!(s, "vendor_id={}", self.vendor_id);
        let _ = writeln!(s, "device_id={}", self.device_id);
        let _ = writeln!(s, "driver_version={}", self.driver_version);
        let _ = writeln!(s, "driver_id={}", self.driver_id);
        let _ = writeln!(s, "pipeline_cache_uuid={}", hex_encode(&self.pipeline_cache_uuid));
        let _ = writeln!(s, "driver_uuid={}", hex_encode(&self.driver_uuid));
        let _ = writeln!(s, "device_uuid={}", hex_encode(&self.device_uuid));
        let _ = writeln!(s, "luid={}", self.luid.as_ref().map(|b| hex_encode(b)).unwrap_or_default());
        let _ = writeln!(s, "global_key={}", hex_encode(&self.global_key));
        let _ = writeln!(s, "cache_mode_bits={}", self.cache_mode_bits);
        let _ = writeln!(s, "subgroup_size={}", self.subgroup_size);
        let _ = writeln!(s, "fingerprint={}", hex_encode(&self.fingerprint));
        let _ = writeln!(s, "store_root={}", path_field(&self.store_root, "store_root")?);
        let r = &self.report;
        let _ = writeln!(
            s,
            "counts={},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            r.compute_total, r.compute_compiled, r.compute_persisted, r.compute_aliased, r.compute_skipped,
            r.pre_rast_total, r.pre_rast_compiled, r.pre_rast_persisted, r.pre_rast_aliased, r.pre_rast_skipped,
            r.frag_total, r.frag_compiled, r.frag_persisted, r.frag_aliased, r.frag_skipped,
            r.drawn_total, r.drawn_compiled, r.drawn_persisted, r.drawn_aliased, r.drawn_skipped,
            r.failed, r.untranslated, r.reopen_failures, r.unbuildable_variants
        );
        for key in &self.unverified_compute_keys {
            let _ = writeln!(s, "UC={}", line_field(key, "unverified compute key")?);
        }
        for alias in &self.unverified_pre_rast_aliases {
            let _ = writeln!(s, "UP={}", hex_encode(alias));
        }
        for alias in &self.unverified_frag_aliases {
            let _ = writeln!(s, "UF={}", hex_encode(alias));
        }
        for (key, quad) in &self.unverified_drawn_mono_keys {
            let _ = writeln!(s, "UM={}:{}", line_field(key, "unverified drawn key")?, u8::from(*quad));
        }
        std::fs::write(path, s)
    }

    pub fn read_from_file(path: &Path) -> io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut lines = raw.lines();
        if lines.next() != Some(SHARD_RESULT_MAGIC) {
            return Err(invalid_data("invalid shard result header"));
        }
        let bad = |k: &str| invalid_data(format!("bad shard result {k}"));
        let (mut shard_index, mut vendor_id, mut device_id, mut driver_version, mut driver_id) = (None, None, None, None, None);
        let (mut pipeline_cache_uuid, mut driver_uuid, mut device_uuid, mut luid) = (None, None, None, None);
        let (mut global_key, mut cache_mode_bits, mut subgroup_size, mut fingerprint) = (None, None, None, None);
        let (mut store_root, mut report) = (None, None);
        let mut unverified = ShardUnverifiedItems::default();
        for line in lines.filter(|l| !l.is_empty()) {
            let (k, v) = line.split_once('=').ok_or_else(|| invalid_data("malformed shard result line"))?;
            match k {
                "shard_index" => set_once(&mut shard_index, v.parse().map_err(|_| bad(k))?, k)?,
                "vendor_id" => set_once(&mut vendor_id, v.parse().map_err(|_| bad(k))?, k)?,
                "device_id" => set_once(&mut device_id, v.parse().map_err(|_| bad(k))?, k)?,
                "driver_version" => set_once(&mut driver_version, v.parse().map_err(|_| bad(k))?, k)?,
                "driver_id" => set_once(&mut driver_id, v.parse().map_err(|_| bad(k))?, k)?,
                "pipeline_cache_uuid" => set_once(&mut pipeline_cache_uuid, hex_decode_fixed(v).ok_or_else(|| bad(k))?, k)?,
                "driver_uuid" => set_once(&mut driver_uuid, hex_decode_fixed(v).ok_or_else(|| bad(k))?, k)?,
                "device_uuid" => set_once(&mut device_uuid, hex_decode_fixed(v).ok_or_else(|| bad(k))?, k)?,
                "luid" => {
                    let parsed = if v.is_empty() { None } else { Some(hex_decode_fixed(v).ok_or_else(|| bad(k))?) };
                    set_once(&mut luid, parsed, k)?
                }
                "global_key" => set_once(&mut global_key, hex_decode(v).ok_or_else(|| bad(k))?, k)?,
                "cache_mode_bits" => set_once(&mut cache_mode_bits, v.parse().map_err(|_| bad(k))?, k)?,
                "subgroup_size" => set_once(&mut subgroup_size, v.parse().map_err(|_| bad(k))?, k)?,
                "fingerprint" => set_once(&mut fingerprint, hex_decode_fixed(v).ok_or_else(|| bad(k))?, k)?,
                "store_root" => set_once(&mut store_root, PathBuf::from(line_field(v, k)?), k)?,
                "counts" => set_once(&mut report, parse_report_counts(v).ok_or_else(|| bad(k))?, k)?,
                "UC" => unverified.compute_keys.push(line_field(v, k)?.to_owned()),
                "UP" => unverified.pre_rast_aliases.push(hex_decode_fixed(v).ok_or_else(|| bad(k))?),
                "UF" => unverified.frag_aliases.push(hex_decode_fixed(v).ok_or_else(|| bad(k))?),
                "UM" => unverified.drawn_mono_keys.push(parse_drawn_entry(v).ok_or_else(|| bad(k))?),
                _ => return Err(invalid_data("unknown shard result key")),
            }
        }
        let missing = |k: &str| invalid_data(format!("missing shard result {k}"));
        Ok(Self {
            shard_index: shard_index.ok_or_else(|| missing("shard_index"))?,
            vendor_id: vendor_id.ok_or_else(|| missing("vendor_id"))?,
            device_id: device_id.ok_or_else(|| missing("device_id"))?,
            driver_version: driver_version.ok_or_else(|| missing("driver_version"))?,
            driver_id: driver_id.ok_or_else(|| missing("driver_id"))?,
            pipeline_cache_uuid: pipeline_cache_uuid.ok_or_else(|| missing("pipeline_cache_uuid"))?,
            driver_uuid: driver_uuid.ok_or_else(|| missing("driver_uuid"))?,
            device_uuid: device_uuid.ok_or_else(|| missing("device_uuid"))?,
            luid: luid.ok_or_else(|| missing("luid"))?,
            global_key: global_key.ok_or_else(|| missing("global_key"))?,
            cache_mode_bits: cache_mode_bits.ok_or_else(|| missing("cache_mode_bits"))?,
            subgroup_size: subgroup_size.ok_or_else(|| missing("subgroup_size"))?,
            fingerprint: fingerprint.ok_or_else(|| missing("fingerprint"))?,
            store_root: store_root.ok_or_else(|| missing("store_root"))?,
            report: report.ok_or_else(|| missing("counts"))?,
            unverified_compute_keys: unverified.compute_keys,
            unverified_pre_rast_aliases: unverified.pre_rast_aliases,
            unverified_frag_aliases: unverified.frag_aliases,
            unverified_drawn_mono_keys: unverified.drawn_mono_keys,
        })
    }
}

fn parse_report_counts(v: &str) -> Option<PrepareReport> {
    let nums: Vec<usize> = v.split(',').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    let n: [usize; 24] = nums.try_into().ok()?;
    Some(PrepareReport {
        compute_total: n[0],
        compute_compiled: n[1],
        compute_persisted: n[2],
        compute_aliased: n[3],
        compute_skipped: n[4],
        pre_rast_total: n[5],
        pre_rast_compiled: n[6],
        pre_rast_persisted: n[7],
        pre_rast_aliased: n[8],
        pre_rast_skipped: n[9],
        frag_total: n[10],
        frag_compiled: n[11],
        frag_persisted: n[12],
        frag_aliased: n[13],
        frag_skipped: n[14],
        drawn_total: n[15],
        drawn_compiled: n[16],
        drawn_persisted: n[17],
        drawn_aliased: n[18],
        drawn_skipped: n[19],
        failed: n[20],
        untranslated: n[21],
        reopen_failures: n[22],
        unbuildable_variants: n[23],
        ..PrepareReport::default()
    })
}

/// What one shard worker process did: its counts and every item it could not verify.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShardWorkerOutcome {
    pub report: PrepareReport,
    pub unverified: ShardUnverifiedItems,
}

/// Items the post-merge fresh-reader check skips because their failure is already in the report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MergeVerifyExclusions {
    compute_keys: HashSet<String>,
    pre_rast_aliases: HashSet<[u8; 32]>,
    frag_aliases: HashSet<[u8; 32]>,
    drawn_keys: HashSet<(String, bool)>,
    /// Not excluded, but asked for by these aliases: the compiler refused a stage after the plan was made, so the pipeline was sealed under the other interface, as the game will choose it.
    moved: HashMap<(String, bool), ExecutableAliases>,
}

impl MergeVerifyExclusions {
    fn extend(&mut self, items: &ShardUnverifiedItems) {
        self.compute_keys.extend(items.compute_keys.iter().cloned());
        self.pre_rast_aliases.extend(items.pre_rast_aliases.iter().copied());
        self.frag_aliases.extend(items.frag_aliases.iter().copied());
        self.drawn_keys.extend(items.drawn_mono_keys.iter().cloned());
    }

    pub fn len(&self) -> usize {
        self.compute_keys.len() + self.pre_rast_aliases.len() + self.frag_aliases.len() + self.drawn_keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The full-catalog plan totals of a session, and the parts already done in the parent's store (warm or rebound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledTotals {
    pub compute: usize,
    pub pre_rast: usize,
    pub frag: usize,
    pub drawn: usize,
    /// Drawn executables worker processes build: quads, and every drawn one unless GPL-sealing.
    pub drawn_mono: usize,
    pub warm_compute_skipped: usize,
    pub warm_pre_rast_skipped: usize,
    pub warm_frag_skipped: usize,
    pub warm_drawn_mono_skipped: usize,
    pub phase_total_bytes: [u64; 4],
    pub phase_warm_bytes: [u64; 4],
    pub gpl_seal: bool,
    pub scope_label: &'static str,
}

/// A cold unit with its LPT weight in bytes and whether its SPIR-V makes it a giant.
#[derive(Clone)]
struct ColdGroup<T> {
    weight_bytes: u64,
    giant: bool,
    items: T,
}

fn cold_group_for<T>(lead: &Pending, scope: StageWeightScope, items: T) -> ColdGroup<T> {
    let spirv = ready_spirv_bytes_for(lead, scope);
    ColdGroup {
        weight_bytes: spirv.max(job_bytes_for(lead, scope) as u64),
        giant: spirv >= GIANT_SPIRV_BYTES,
        items,
    }
}

/// Partitions cold units into giants (`0..giant_count`) then non-giants, each longest-first by super-linear LPT weight.
fn partition_lpt_queue<T: Ord + Clone>(groups: &[ColdGroup<T>]) -> (Vec<T>, usize) {
    let mut giants: Vec<&ColdGroup<T>> = Vec::new();
    let mut others: Vec<&ColdGroup<T>> = Vec::new();
    for g in groups {
        if g.giant {
            giants.push(g);
        } else {
            others.push(g);
        }
    }
    let cmp = |a: &&ColdGroup<T>, b: &&ColdGroup<T>| {
        shard_lpt_weight(b.weight_bytes)
            .cmp(&shard_lpt_weight(a.weight_bytes))
            .then_with(|| a.items.cmp(&b.items))
    };
    giants.sort_by(cmp);
    others.sort_by(cmp);
    let giant_count = giants.len();
    let mut out = Vec::with_capacity(groups.len());
    out.extend(giants.into_iter().map(|g| g.items.clone()));
    out.extend(others.into_iter().map(|g| g.items.clone()));
    (out, giant_count)
}

struct ComputeVerifyEntry {
    key: String,
    alias: [u8; 32],
    want: ExpectedStageIdentity,
}

struct PreRastVerifyEntry {
    key: String,
    alias: [u8; 32],
    mesh: bool,
    rects: bool,
    pre_rast_id: Option<[u8; 32]>,
}

struct FragVerifyEntry {
    key: String,
    ps_hash: Option<String>,
    stage_alias: [u8; 32],
    has_ps: bool,
    frag_id: Option<[u8; 32]>,
}

struct DrawnVerifyEntry {
    key: String,
    quad: bool,
    mono: [u8; 32],
    mono_want: ExpectedStageIdentity,
    primary: [u8; 32],
    primary_want: ExpectedStageIdentity,
}

struct SessionVerifyData {
    compute: Vec<ComputeVerifyEntry>,
    pre_rast: Vec<PreRastVerifyEntry>,
    frag: Vec<FragVerifyEntry>,
    drawn: Vec<DrawnVerifyEntry>,
}

struct SessionColdQueues {
    compute: Vec<ColdGroup<Vec<String>>>,
    pre_rast: Vec<ColdGroup<Vec<[u8; 32]>>>,
    frag: Vec<ColdGroup<Vec<[u8; 32]>>>,
    drawn_mono: Vec<ColdGroup<(String, bool)>>,
}

struct SessionHeavyState {
    plan: CatalogPlan,
    drawn_jobs: Vec<(Arc<Pending>, bool)>,
}

/// Evicts shaders from the process-wide shader table whose only remaining reference is the table itself.
fn evict_unreferenced_shaders() -> usize {
    let mut evicted = Vec::new();
    {
        let mut guard = super::SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_mut() {
            map.retain(|_, shader| {
                if Arc::strong_count(shader) == 1 && shader.under_records().is_none_or(|records| Arc::strong_count(records) == 1) {
                    evicted.push(Arc::clone(shader));
                    false
                } else {
                    true
                }
            });
            if map.is_empty() {
                map.shrink_to_fit();
            }
        }
    }
    let count = evicted.len();
    for shader in evicted {
        let forms = || [Some(&shader), shader.under_records()].into_iter().flatten();
        forms().for_each(|form| form.let_go_code());
        let _ = super::KEPT[0].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(1)));
        let len = shader.container.len() as u64;
        let _ = super::KEPT[1].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(len)));
        let translated = forms().filter(|form| form.translated_if_ready().is_some()).count() as u64;
        let _ = super::KEPT[2].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(translated)));
    }
    count
}

fn reload_gpl_seal_drawn_jobs(seal_keys: &[&str]) -> Vec<Arc<Pending>> {
    let Some(dir) = super::blobs::dir() else {
        return Vec::new();
    };
    reload_gpl_seal_drawn_jobs_from_dir(dir, seal_keys)
}

fn reload_gpl_seal_drawn_jobs_from_dir(dir: &Path, seal_keys: &[&str]) -> Vec<Arc<Pending>> {
    if seal_keys.is_empty() {
        return Vec::new();
    }
    let want: HashMap<&str, usize> = seal_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let Ok(shader_index) = ShaderFileIndex::open_in_dir(dir) else {
        return Vec::new();
    };
    let quads = super::created::read_quads_in_dir(dir);
    let mut found: Vec<(usize, Arc<Pending>)> = Vec::with_capacity(want.len());
    let mut seen: HashSet<String> = HashSet::with_capacity(want.len());
    let mut loaded: HashMap<(&'static str, String), Arc<Shader>> = HashMap::new();
    let _ = super::created::visit_listed_in_dir(dir, |listed| {
        if found.len() == want.len() {
            return;
        }
        let base_key = listed.key();
        let base_order = want.get(base_key.as_str()).copied().filter(|_| !seen.contains(&base_key));
        let quad_key = (listed.has_state() && quads.contains(&base_key)).then(|| {
            let placeholders: Vec<Arc<Shader>> = listed
                .shaders
                .iter()
                .map(|(st, h)| super::created::placeholder_shader(st, h))
                .collect();
            let base = Arc::new(Pending::new(placeholders, listed.graphics()));
            Pending::quad_of(&base).key().to_owned()
        });
        let quad_order = quad_key
            .as_deref()
            .and_then(|qk| want.get(qk).copied().filter(|_| !seen.contains(qk)));
        if base_order.is_none() && quad_order.is_none() {
            return;
        }
        let mut shaders = Vec::with_capacity(listed.shaders.len());
        for (stage, hash) in &listed.shaders {
            let cache_key = (*stage, hash.clone());
            let shader = if let Some(existing) = loaded.get(&cache_key) {
                Arc::clone(existing)
            } else {
                let Some(s) = shader_index.load_shader(stage, hash) else {
                    return;
                };
                loaded.insert(cache_key, Arc::clone(&s));
                s
            };
            shaders.push(shader);
        }
        let base = Arc::new(Pending::new(shaders, listed.graphics()));
        if let Some(order) = base_order
            && seen.insert(base_key)
        {
            found.push((order, Arc::clone(&base)));
        }
        if let (Some(order), Some(qk)) = (quad_order, quad_key)
            && seen.insert(qk)
        {
            found.push((order, Arc::new(Pending::quad_of(&base))));
        }
    });
    found.sort_by_key(|(order, _)| *order);
    found.into_iter().map(|(_, job)| job).collect()
}

/// Parent-side pre-resolved, pre-deduped prepare session supporting both multi-process sharding and clean in-process fallback.
pub struct PreparedSession {
    opts: PrepareOptions,
    caps: DeviceCapabilities,
    mode: CacheModeSet,
    binary_active: bool,
    gpl_seal: bool,
    scope: GplPrewarmScope,
    gpl: bool,
    resolve_panics: usize,
    compute_total: usize,
    pre_rast_total: usize,
    frag_total: usize,
    drawn_total: usize,
    drawn_mono_total: usize,
    graphics_total: usize,
    deferred_total: usize,
    excluded_total: usize,
    unbuildable_variants_total: usize,
    total_raw_entries: usize,
    matched_ordinals: usize,
    defects: Vec<CatalogDefect>,
    warm_compute_skipped: usize,
    warm_pre_rast_skipped: usize,
    warm_frag_skipped: usize,
    warm_drawn_mono_skipped: usize,
    cold_compute_units: usize,
    cold_pre_rast_units: usize,
    cold_frag_units: usize,
    cold_drawn_mono_units: usize,
    phase_total_bytes: [u64; 4],
    phase_warm_bytes: [u64; 4],
    rebound: RebindTotals,
    ps_counts: HashMap<Option<String>, usize>,
    coverage_by_ps: HashMap<Option<String>, [u8; 32]>,
    tainted_ps: HashSet<Option<String>>,
    verify: SessionVerifyData,
    cold_queues: SessionColdQueues,
    heavy: Option<SessionHeavyState>,
}

/// Initializes host/backend, loads catalog snapshot, resolves cold graphics+compute shaders in parent, and pre-dedups canonical keys.
pub fn begin_prepare_session(opts: PrepareOptions) -> Result<PreparedSession, NoRoom> {
    let backend = crate::backend::require_backend();
    let _ = crate::host::host();
    super::prepare_host();
    let (snapshot, shader_bytes) = super::created::load_catalog_snapshot();
    if !snapshot.catalog_exists {
        tracing::warn!(
            cache_dir = ?super::blobs::dir(),
            game_dir = ?opts.game_dir,
            "prepare-pipelines: created-pipelines.bin not found; run the title once to populate the pipeline catalog"
        );
    }
    let scope = super::make::current_prewarm_scope();
    let (jobs, pre_defects) = catalog_jobs(&snapshot, &shader_bytes);
    let gpl = backend.capabilities().graphics_pipeline_library;
    let plan = plan_catalog_prewarm(&jobs, &snapshot.drawn, &snapshot.quads, scope, gpl, &only::exclusions(&jobs), pre_defects);
    drop(shader_bytes);
    drop(snapshot);
    drop(jobs);
    for defect in &plan.defects {
        tracing::warn!(?defect, "prepare-pipelines: catalog defect");
    }
    begin_prepare_session_with(backend, plan, opts, &|shader, dual_src| {
        let _ = shader.ps_translated(false, dual_src);
    })
}

fn begin_prepare_session_with<B: PrepareBackend + ?Sized>(
    backend: &B,
    plan: CatalogPlan,
    opts: PrepareOptions,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> Result<PreparedSession, NoRoom> {
    begin_prepare_session_in(backend, plan, opts, translate, &Budget::ask)
}

/// `room` is asked before any work, and again by each phase that binds what the store holds.
fn begin_prepare_session_in<B: PrepareBackend + ?Sized>(
    backend: &B,
    mut plan: CatalogPlan,
    opts: PrepareOptions,
    translate: &(impl Fn(&Shader, bool) + Sync),
    room: &dyn Fn() -> Result<Budget, NoRoom>,
) -> Result<PreparedSession, NoRoom> {
    room()?;
    let threads = worker_count(&opts);
    let resolve_threads = resolve_worker_count(&opts);
    let env = PhaseEnv::of(backend, opts.monolithic);
    let (caps, mode, gpl, gpl_seal, binary_active) = (env.caps, env.mode, env.gpl, env.gpl_seal, env.binary_active);

    let resolve_panics = settle::resolve(&env, &mut plan, &opts, translate);

    let compute_jobs = collect_compute_jobs(&plan.compute_jobs);
    let stage_jobs = plan.stage_jobs();
    let coverage_by_ps = if gpl { collect_frag_coverage(&stage_jobs) } else { HashMap::new() };
    let tainted_ps = tainted_ps_hashes(&stage_jobs);

    let (pre_rast_jobs, frag_jobs, ps_counts) = if gpl {
        collect_stage_lib_jobs(&stage_jobs, &caps, mode, opts.conservative_variants)
    } else {
        (Vec::new(), Vec::new(), HashMap::new())
    };
    drop(stage_jobs);
    let drawn_jobs: Vec<(Arc<Pending>, bool)> =
        plan.monolithic_executables.iter().map(|r| (Arc::clone(&r.job), r.quad)).collect();

    let compute_total = compute_jobs.len();
    let pre_rast_total = pre_rast_jobs.len();
    let frag_total = frag_jobs.len();
    let drawn_total = drawn_jobs.len();

    let mut phase_total_bytes = [0u64; 4];
    let mut phase_warm_bytes = [0u64; 4];

    let mut rebinder = Rebinder::new(&env, resolve_threads, room);

    // Every item lands warm, rebound or in exactly one cold unit, so worker progress reaches each phase's total.
    let mut warm_compute_skipped = 0usize;
    let mut cold_compute = Vec::new();
    let mut verify_compute = Vec::with_capacity(compute_total);
    let deduped_compute = dedup_compute_jobs(compute_jobs, mode, resolve_threads, true);
    for group in &deduped_compute {
        let want = with_ready_ids(ExpectedStageIdentity::compute(), group.ids.clone());
        let mut keys = Vec::new();
        let mut cold = ColdMembers::new();
        for job in group.members() {
            let bytes = job_bytes_for(job, StageWeightScope::Compute) as u64;
            phase_total_bytes[QueuePhase::Compute as usize] =
                phase_total_bytes[QueuePhase::Compute as usize].saturating_add(bytes);
            let alias = sidecar::alias_of_pending(job.key(), job.shaders(), None, false, mode);
            verify_compute.push(ComputeVerifyEntry { key: job.key().to_owned(), alias, want });
            let warm = binary_active
                && backend.alias_keys(&alias).is_some_and(|stored| {
                    sidecar::check_warm_alias_exact(&alias, &want, |_| Some(stored), |a| backend.get_sidecar(a)).is_some()
                });
            if warm {
                warm_compute_skipped += 1;
                phase_warm_bytes[QueuePhase::Compute as usize] =
                    phase_warm_bytes[QueuePhase::Compute as usize].saturating_add(bytes);
            } else {
                keys.push(job.key().to_owned());
                cold.push(job, bytes);
            }
        }
        if !keys.is_empty() {
            let id = group.ids.as_ref().and_then(|ids| ids.first().copied());
            cold_compute.push(cold.into_unit(id, cold_group_for(&group.primary, StageWeightScope::Compute, keys)));
        }
    }
    for s in deduped_compute.iter().flat_map(|g| g.members()).flat_map(|j| j.shaders()) {
        s.let_go_code();
    }
    let cold_compute = rebinder.compute(cold_compute)?;
    drop(deduped_compute);

    let mut warm_pre_rast_skipped = 0usize;
    let mut cold_pre_rast = Vec::new();
    let mut verify_pre_rast = Vec::with_capacity(pre_rast_total);
    let deduped_pre_rast = dedup_pre_rast_jobs(pre_rast_jobs, caps, mode, resolve_threads, true);
    for group in &deduped_pre_rast {
        let pre_rast_id = group.id;
        let mut aliases = Vec::new();
        let mut cold = ColdMembers::new();
        for item in group.members() {
            let bytes = job_bytes_for(&item.pending, StageWeightScope::PreRast) as u64;
            phase_total_bytes[QueuePhase::PreRast as usize] =
                phase_total_bytes[QueuePhase::PreRast as usize].saturating_add(bytes);
            let warm = if let Some(g) = item.graphics.as_ref().or_else(|| item.pending.effective_graphics()) {
                let want = ExpectedStageIdentity::graphics(AliasKind::Gpl, item.pending.shaders(), g, false);
                verify_pre_rast.push(PreRastVerifyEntry {
                    key: item.pending.key().to_owned(),
                    alias: item.alias,
                    mesh: want.mesh,
                    rects: want.rects,
                    pre_rast_id,
                });
                binary_active
                    && backend.alias_keys(&item.alias).is_some_and(|keys| {
                        sidecar::verify_pre_rast_stage_alias(
                            &item.alias,
                            want.mesh,
                            want.rects,
                            pre_rast_id,
                            |_| Some(keys),
                            |a| backend.get_sidecar(a),
                        )
                    })
            } else {
                false
            };
            if warm {
                warm_pre_rast_skipped += 1;
                phase_warm_bytes[QueuePhase::PreRast as usize] =
                    phase_warm_bytes[QueuePhase::PreRast as usize].saturating_add(bytes);
            } else {
                aliases.push(item.alias);
                cold.push(item, bytes);
            }
        }
        if !aliases.is_empty() {
            let queued = cold_group_for(&group.primary.pending, StageWeightScope::PreRast, aliases);
            cold_pre_rast.push(cold.into_unit(pre_rast_id, queued));
        }
    }
    for s in deduped_pre_rast.iter().flat_map(|g| g.members()).flat_map(|j| j.pending.shaders()) {
        s.let_go_code();
    }
    let cold_pre_rast = rebinder.pre_rast(cold_pre_rast)?;
    drop(deduped_pre_rast);

    let mut warm_frag_skipped = 0usize;
    let mut cold_frag = Vec::new();
    let mut verify_frag = Vec::with_capacity(frag_total);
    let deduped_frag = dedup_frag_jobs(frag_jobs, mode, resolve_threads, true);
    for group in &deduped_frag {
        let frag_id = group.id;
        let mut aliases = Vec::new();
        let mut cold = ColdMembers::new();
        for item in group.members() {
            let bytes = job_bytes_for(&item.pending, StageWeightScope::Frag) as u64;
            phase_total_bytes[QueuePhase::Frag as usize] =
                phase_total_bytes[QueuePhase::Frag as usize].saturating_add(bytes);
            let has_ps = item.pending.shaders().iter().any(|s| s.stage == "pixel");
            let has_graphics = item.pending.effective_graphics().is_some();
            if has_graphics {
                verify_frag.push(FragVerifyEntry {
                    key: item.pending.key().to_owned(),
                    ps_hash: item.ps_hash.clone(),
                    stage_alias: item.stage_alias,
                    has_ps,
                    frag_id,
                });
            }
            let warm = binary_active
                && (item.ps_hash.is_none()
                    || (has_graphics
                        && backend.alias_keys(&item.stage_alias).is_some_and(|keys| {
                            sidecar::verify_frag_stage_alias(
                                &item.stage_alias,
                                has_ps,
                                false,
                                frag_id,
                                |_| Some(keys),
                                |a| backend.get_sidecar(a),
                            )
                            .is_some()
                        })));
            if warm {
                warm_frag_skipped += 1;
                phase_warm_bytes[QueuePhase::Frag as usize] =
                    phase_warm_bytes[QueuePhase::Frag as usize].saturating_add(bytes);
            } else {
                aliases.push(item.stage_alias);
                cold.push(item, bytes);
            }
        }
        if !aliases.is_empty() {
            let queued = cold_group_for(&group.primary.pending, StageWeightScope::Frag, aliases);
            cold_frag.push(cold.into_unit(frag_id, queued));
        }
    }
    for s in deduped_frag.iter().flat_map(|g| g.members()).flat_map(|j| j.pending.shaders()) {
        s.let_go_code();
    }
    let cold_frag = rebinder.frag(cold_frag)?;
    drop(deduped_frag);

    let drawn_aliases = parallel_map_grouped_code_hold(
        &drawn_jobs,
        resolve_threads,
        |(job, _)| ((pre_rast_shader_group_key(job.shaders()), ps_shader_ptr(job.shaders())), job_bytes(job)),
        &|(job, quad)| job.effective_graphics().map(|g| ExecutableAliases::of(job, g, *quad, gpl, mode, &env.icaps)),
    );
    let mut drawn_mono_total = 0usize;
    let mut warm_drawn_mono_skipped = 0usize;
    let mut cold_drawn_mono = Vec::new();
    let mut verify_drawn = Vec::with_capacity(drawn_total);
    for (item, aliases) in drawn_jobs.iter().zip(drawn_aliases) {
        let (job, quad) = item;
        let mono_id = aliases.as_ref().and_then(|a| a.mono_id);
        if let Some(aliases) = &aliases {
            verify_drawn.push(DrawnVerifyEntry {
                key: job.key().to_owned(),
                quad: *quad,
                mono: aliases.mono,
                mono_want: aliases.mono_want,
                primary: aliases.primary,
                primary_want: aliases.primary_want,
            });
        }
        if gpl_seal && !*quad {
            continue;
        }
        drawn_mono_total += 1;
        let bytes = job_bytes_for(job, StageWeightScope::All) as u64;
        phase_total_bytes[QueuePhase::DrawnMono as usize] =
            phase_total_bytes[QueuePhase::DrawnMono as usize].saturating_add(bytes);
        let warm = binary_active
            && aliases.is_some_and(|aliases| {
                let Some(mono_keys) = backend.alias_keys(&aliases.mono) else {
                    return false;
                };
                let Some(primary_keys) = backend.alias_keys(&aliases.primary) else {
                    return false;
                };
                sidecar::check_warm_alias_exact(&aliases.mono, &aliases.mono_want, |_| Some(mono_keys), |a| backend.get_sidecar(a)).is_some()
                    && sidecar::check_warm_alias_exact(&aliases.primary, &aliases.primary_want, |_| Some(primary_keys), |a| backend.get_sidecar(a)).is_some()
            });
        if warm {
            warm_drawn_mono_skipped += 1;
            phase_warm_bytes[QueuePhase::DrawnMono as usize] =
                phase_warm_bytes[QueuePhase::DrawnMono as usize].saturating_add(bytes);
        } else {
            let mut cold = ColdMembers::new();
            cold.push(item, bytes);
            let queued = cold_group_for(job, StageWeightScope::All, (job.key().to_owned(), *quad));
            cold_drawn_mono.push(cold.into_unit(mono_id, queued));
        }
    }
    for s in drawn_jobs.iter().flat_map(|(j, _)| j.shaders()) {
        s.let_go_code();
    }
    let cold_drawn_mono = rebinder.drawn_mono(cold_drawn_mono)?;
    let rebound = rebinder.finish();
    for (warm, bytes) in phase_warm_bytes.iter_mut().zip(rebound.bytes) {
        *warm = warm.saturating_add(bytes);
    }

    let scope = plan.scope;
    let plan_gpl = plan.gpl;
    let graphics_total = plan.all_graphics_for_stages.len();
    let deferred_total = plan.deferred.len();
    let excluded_total = plan.excluded.len();
    let unbuildable_variants_total = plan.unbuildable_variants.len();
    let total_raw_entries = plan.total_raw_entries;
    let matched_ordinals = plan.matched_ordinals;
    let defects = plan.defects.clone();
    let cold_compute_units = cold_compute.len();
    let cold_pre_rast_units = cold_pre_rast.len();
    let cold_frag_units = cold_frag.len();
    let cold_drawn_mono_units = cold_drawn_mono.len();

    Ok(PreparedSession {
        opts,
        caps,
        mode,
        binary_active,
        gpl_seal,
        scope,
        gpl: plan_gpl,
        resolve_panics,
        compute_total,
        pre_rast_total,
        frag_total,
        drawn_total,
        drawn_mono_total,
        graphics_total,
        deferred_total,
        excluded_total,
        unbuildable_variants_total,
        total_raw_entries,
        matched_ordinals,
        defects,
        warm_compute_skipped,
        warm_pre_rast_skipped,
        warm_frag_skipped,
        warm_drawn_mono_skipped,
        cold_compute_units,
        cold_pre_rast_units,
        cold_frag_units,
        cold_drawn_mono_units,
        phase_total_bytes,
        phase_warm_bytes,
        rebound,
        ps_counts,
        coverage_by_ps,
        tainted_ps,
        verify: SessionVerifyData {
            compute: verify_compute,
            pre_rast: verify_pre_rast,
            frag: verify_frag,
            drawn: verify_drawn,
        },
        cold_queues: SessionColdQueues {
            compute: cold_compute,
            pre_rast: cold_pre_rast,
            frag: cold_frag,
            drawn_mono: cold_drawn_mono,
        },
        heavy: Some(SessionHeavyState {
            plan,
            drawn_jobs,
        }),
    })
}

/// Fewer are made beside the title's own loading, and nobody notices.
const FEW: usize = 64;

/// What to say of a start that finds most of its pipelines missing: `cold` of `all`. `why`: what is known of those that are there ([`super::prepared_for::missing`]).
pub fn mostly_cold(cold: usize, all: usize, why: Option<&str>) -> Option<String> {
    (cold > FEW && cold >= all.div_ceil(2)).then(|| {
        let known = why.map_or_else(String::new, |why| format!(" ({why})"));
        format!("{cold} of {all} pipelines are not made yet for a run on records: they are made now, which takes minutes{known}")
    })
}

impl PreparedSession {
    /// How many units are still to be made, and how many there are.
    pub fn count_cold(&self) -> [usize; 2] {
        let cold = self.cold_compile_work_count();
        [cold, cold + self.warm_compute_skipped + self.warm_pre_rast_skipped + self.warm_frag_skipped + self.warm_drawn_mono_skipped]
    }

    pub fn cold_compile_work_count(&self) -> usize {
        self.cold_compute_units + self.cold_pre_rast_units + self.cold_frag_units + self.cold_drawn_mono_units
    }

    /// Releases catalog plans, pending pipelines, and unreferenced shaders before shard sizing and worker launch; idempotent.
    pub fn release_heavy_state_for_shard_wait(&mut self) -> usize {
        if self.heavy.take().is_none() {
            return 0;
        }
        evict_unreferenced_shaders()
    }

    pub fn scheduled_totals(&self) -> ScheduledTotals {
        ScheduledTotals {
            compute: self.compute_total,
            pre_rast: self.pre_rast_total,
            frag: self.frag_total,
            drawn: self.drawn_total,
            drawn_mono: self.drawn_mono_total,
            warm_compute_skipped: self.warm_compute_skipped + self.rebound.items[QueuePhase::Compute as usize],
            warm_pre_rast_skipped: self.warm_pre_rast_skipped + self.rebound.items[QueuePhase::PreRast as usize],
            warm_frag_skipped: self.warm_frag_skipped + self.rebound.items[QueuePhase::Frag as usize],
            warm_drawn_mono_skipped: self.warm_drawn_mono_skipped + self.rebound.items[QueuePhase::DrawnMono as usize],
            phase_total_bytes: self.phase_total_bytes,
            phase_warm_bytes: self.phase_warm_bytes,
            gpl_seal: self.gpl_seal,
            scope_label: scope_label(self.scope),
        }
    }

    /// The one full-catalog `scheduled` line of a sharded run; workers never log their own.
    pub fn emit_scheduled_log(&self, giant_cap: usize) {
        let t = self.scheduled_totals();
        tracing::info!(
            scope = t.scope_label,
            gpl = self.gpl,
            gpl_seal = t.gpl_seal,
            compute = t.compute,
            compute_warm = self.warm_compute_skipped,
            compute_rebound = self.rebound.items[QueuePhase::Compute as usize],
            compute_cold_units = self.cold_compute_units,
            pre_rast = t.pre_rast,
            pre_rast_warm = self.warm_pre_rast_skipped,
            pre_rast_rebound = self.rebound.items[QueuePhase::PreRast as usize],
            pre_rast_cold_units = self.cold_pre_rast_units,
            frag = t.frag,
            frag_warm = self.warm_frag_skipped,
            frag_rebound = self.rebound.items[QueuePhase::Frag as usize],
            frag_cold_units = self.cold_frag_units,
            stage_libs = t.pre_rast + t.frag,
            drawn = t.drawn,
            drawn_mono = t.drawn_mono,
            drawn_mono_warm = self.warm_drawn_mono_skipped,
            drawn_mono_rebound = self.rebound.items[QueuePhase::DrawnMono as usize],
            drawn_mono_cold_units = self.cold_drawn_mono_units,
            graphics = self.graphics_total,
            deferred = self.deferred_total,
            excluded = self.excluded_total,
            unbuildable_variants = self.unbuildable_variants_total,
            catalog_defects = self.defects.len(),
            catalog_entries = self.total_raw_entries,
            matched_entries = self.matched_ordinals,
            giant_cap,
            eds3_depth_clip = self.caps.eds3_depth_clip,
            eds3_polygon_mode = self.caps.eds3_polygon_mode,
            "prepare-pipelines: scheduled"
        );
    }

    /// Writes one shared giant-partitioned LPT work queue plus its claim state under `work_root`, and one equal plan per worker process.
    #[allow(clippy::too_many_arguments)]
    pub fn build_work_stealing_plans(
        &self,
        shards: usize,
        threads_per_shard: usize,
        expected_fingerprint: [u8; 32],
        catalog_dir: &Path,
        shader_cache_dir: &Path,
        work_root: &Path,
    ) -> io::Result<(SharedWorkQueue, PathBuf, Vec<ShardWorkerPlan>)> {
        let n = shards.clamp(1, MAX_SHARDS);
        let budget_bytes = shard_memory_budget_bytes(n)?;
        let threads = threads_per_shard.max(1);
        let (compute_groups, c_giants) = partition_lpt_queue(&self.cold_queues.compute);
        let (pre_rast_groups, p_giants) = partition_lpt_queue(&self.cold_queues.pre_rast);
        let (frag_groups, f_giants) = partition_lpt_queue(&self.cold_queues.frag);
        let (drawn_mono, m_giants) = partition_lpt_queue(&self.cold_queues.drawn_mono);
        let queue = SharedWorkQueue {
            compute_groups,
            pre_rast_groups,
            frag_groups,
            drawn_mono,
            giant_counts: [c_giants, p_giants, f_giants, m_giants],
        };
        std::fs::create_dir_all(work_root)?;
        let work_queue_path = work_root.join("work-queue.txt");
        let work_state_path = work_root.join("work-queue.state");
        queue.write_to_file(&work_queue_path)?;
        drop(SharedWorkQueueState::create(&work_state_path)?);
        let giant_cap = host_giant_cap(n, detected_physical_cores());
        let plans = (0..n)
            .map(|i| {
                let shard_dir = work_root.join(format!("shard-{i}"));
                ShardWorkerPlan {
                    shard_index: i,
                    total_shards: n,
                    threads,
                    host_giant_cap: giant_cap,
                    budget_bytes,
                    conservative_variants: self.opts.conservative_variants,
                    monolithic: self.opts.monolithic,
                    expected_fingerprint,
                    catalog_dir: catalog_dir.to_path_buf(),
                    shader_cache_dir: shader_cache_dir.to_path_buf(),
                    shard_store_dir: shard_dir.join("store"),
                    result_path: shard_dir.join("result.txt"),
                    work_queue_path: work_queue_path.clone(),
                    work_state_path: work_state_path.clone(),
                }
            })
            .collect();
        Ok((queue, work_state_path, plans))
    }

    pub fn run_in_process(self) -> Result<PrepareReport, NoRoom> {
        let backend = crate::backend::require_backend();
        if let Some(heavy) = self.heavy {
            prepare_plan(backend, &heavy.plan, &self.opts, &|shader, dual_src| {
                let _ = shader.ps_translated(false, dual_src);
            })
        } else {
            begin_prepare_session(self.opts)?.run_in_process()
        }
    }

    /// Runs after every shard store merged into the authoritative store: binds cross-shard `ps_alias`, seals GPL-only drawn aliases, and returns what the fresh-reader check must skip.
    pub fn finalize_after_shard_merge(&self, results: &[ShardWorkerResult]) -> (PrepareReport, MergeVerifyExclusions) {
        let outcomes: Vec<ShardWorkerOutcome> =
            results.iter().map(|r| ShardWorkerOutcome { report: r.report.clone(), unverified: r.unverified() }).collect();
        self.finalize_with(crate::backend::require_backend(), &outcomes)
    }

    fn finalize_with<B: PrepareBackend + ?Sized>(
        &self,
        backend: &B,
        outcomes: &[ShardWorkerOutcome],
    ) -> (PrepareReport, MergeVerifyExclusions) {
        self.finalize_with_reloader(backend, outcomes, reload_gpl_seal_drawn_jobs)
    }

    fn finalize_with_reloader<B: PrepareBackend + ?Sized, R>(
        &self,
        backend: &B,
        outcomes: &[ShardWorkerOutcome],
        reload_gpl_seal: R,
    ) -> (PrepareReport, MergeVerifyExclusions)
    where
        R: FnOnce(&[&str]) -> Vec<Arc<Pending>>,
    {
        let threads = worker_count(&self.opts);
        let verify_threads = resolve_worker_count(&self.opts);
        let env = PhaseEnv::of(backend, self.opts.monolithic);
        let mut report = PrepareReport {
            compute_total: self.compute_total,
            compute_skipped: self.warm_compute_skipped,
            pre_rast_total: self.pre_rast_total,
            pre_rast_skipped: self.warm_pre_rast_skipped,
            frag_total: self.frag_total,
            frag_skipped: self.warm_frag_skipped,
            drawn_total: self.drawn_total,
            drawn_skipped: self.warm_drawn_mono_skipped,
            failed: self.resolve_panics,
            unbuildable_variants: self.unbuildable_variants_total,
            ..PrepareReport::default()
        };
        report.add_outcome_counts(&self.rebound.report);
        let mut exclusions = MergeVerifyExclusions::default();
        for outcome in outcomes {
            report.add_outcome_counts(&outcome.report);
            exclusions.extend(&outcome.unverified);
        }

        let batch = backend.binary_batch();
        if self.binary_active && env.gpl {
            let frag_with_ps: Vec<&FragVerifyEntry> =
                self.verify.frag.iter().filter(|item| item.ps_hash.is_some()).collect();
            let resolved_keys = parallel_map(&frag_with_ps, verify_threads, &|item| {
                let keys = backend.alias_keys(&item.stage_alias)?;
                sidecar::verify_frag_stage_alias(
                    &item.stage_alias,
                    item.has_ps,
                    false,
                    item.frag_id,
                    |_| Some(keys),
                    |a| backend.get_sidecar(a),
                )
            });
            let mut ps_groups: HashMap<Option<String>, (usize, Vec<[u8; 32]>)> = HashMap::new();
            for (item, keys) in frag_with_ps.into_iter().zip(resolved_keys) {
                if let Some(keys) = keys {
                    let entry = ps_groups.entry(item.ps_hash.clone()).or_default();
                    entry.0 += 1;
                    entry.1.extend(keys);
                }
            }
            bind_ps_coverage_aliases(backend, ps_groups, &self.ps_counts, &self.tainted_ps, &self.coverage_by_ps, self.mode);
        }

        if self.binary_active && env.gpl && !self.verify.drawn.is_empty() {
            let mut expected_base: HashMap<&str, ([u8; 32], ExpectedStageIdentity)> = HashMap::new();
            let mut expected_quad: HashMap<&str, ([u8; 32], ExpectedStageIdentity)> = HashMap::new();
            for e in &self.verify.drawn {
                if e.quad {
                    expected_quad.insert(e.key.as_str(), (e.primary, e.primary_want));
                } else {
                    expected_base.insert(e.key.as_str(), (e.primary, e.primary_want));
                }
            }
            let mut pre_skipped = 0usize;
            let mut missing_reload_failures = 0usize;
            let mut cold_seal_entries: Vec<(&str, bool)> = Vec::new();
            for entry in &self.verify.drawn {
                if exclusions.drawn_keys.contains(&(entry.key.clone(), entry.quad)) {
                    continue;
                }
                if let Some(resolved) = sidecar::resolve_warm_alias_exact(
                    &entry.primary,
                    &entry.primary_want,
                    |a| backend.alias_keys(a),
                    |a| backend.get_sidecar(a),
                ) {
                    sidecar::record_warm_alias_bound(&resolved);
                    if self.gpl_seal && !entry.quad {
                        pre_skipped += 1;
                    }
                } else {
                    cold_seal_entries.push((entry.key.as_str(), entry.quad));
                }
            }
            let reloaded = if self.heavy.is_none() && !cold_seal_entries.is_empty() {
                let mut unique_keys: Vec<&str> = Vec::with_capacity(cold_seal_entries.len());
                let mut seen_reload: HashSet<&str> = HashSet::with_capacity(cold_seal_entries.len());
                for &(key, _) in &cold_seal_entries {
                    if seen_reload.insert(key) {
                        unique_keys.push(key);
                    }
                }
                reload_gpl_seal(&unique_keys)
            } else {
                Vec::new()
            };
            let mut heavy_base: HashMap<&str, &Arc<Pending>> = HashMap::new();
            let mut heavy_quad: HashMap<&str, &Arc<Pending>> = HashMap::new();
            if let Some(heavy) = self.heavy.as_ref() {
                for (job, quad) in &heavy.drawn_jobs {
                    if *quad {
                        heavy_quad.insert(job.key(), job);
                    } else {
                        heavy_base.insert(job.key(), job);
                    }
                }
            }
            let reloaded_by_key: HashMap<&str, &Arc<Pending>> = reloaded.iter().map(|j| (j.key(), j)).collect();
            let mut seen_quad_frag: HashSet<sidecar::FragRequestKey> = HashSet::new();
            let mut primary_seal_batch: Vec<(&Arc<Pending>, bool)> = Vec::new();
            let mut quad_follower_batch: Vec<(&Arc<Pending>, bool)> = Vec::new();
            for (key, quad) in cold_seal_entries {
                let found = if self.heavy.is_some() {
                    if quad { heavy_quad.get(key).copied() } else { heavy_base.get(key).copied() }
                } else {
                    reloaded_by_key.get(key).copied()
                };
                let Some(job) = found else {
                    tracing::warn!(key, quad, "prepare-pipelines: drawn-gpl-seal reload missed catalog entry");
                    exclusions.drawn_keys.insert((key.to_owned(), quad));
                    missing_reload_failures += 1;
                    continue;
                };
                if quad
                    && let Some(g) = job.effective_graphics()
                    && let Some(fk) = sidecar::FragRequestKey::of(job.shaders(), g, true)
                    && !seen_quad_frag.insert(fk)
                {
                    quad_follower_batch.push((job, quad));
                } else {
                    primary_seal_batch.push((job, quad));
                }
            }
            let tally = PrepareTally::default();
            let aux_tally = PrepareTally::default();
            let moved: Mutex<HashMap<(String, bool), ExecutableAliases>> = Mutex::default();
            let run_seal_batch = |batch_items: &[(&Arc<Pending>, bool)]| -> usize {
                let total_batch = batch_items.len();
                let total_bytes: u64 = batch_items.iter().map(|(j, _)| job_bytes(j) as u64).fold(0u64, u64::saturating_add);
                run_phase_timed_bytes(
                    "drawn-gpl-seal",
                    batch_items,
                    threads,
                    PROGRESS_INTERVAL_MS,
                    |(j, _)| job_bytes(j) as u64,
                    |(j, _)| (j.key(), j.shaders()),
                    &|(job, quad), _| {
                        let expected = if *quad {
                            expected_quad.get(job.key()).copied()
                        } else {
                            expected_base.get(job.key()).copied()
                        };
                        // The plan's alias is of the interface its stages had then.
                        let planned = |(primary, _): &([u8; 32], ExpectedStageIdentity)| {
                            job.effective_graphics().is_none_or(|g| ExecutableAliases::alias_pair(job, g, *quad, env.mode).1 == *primary)
                        };
                        let is_moved = expected.is_some_and(|expected| !planned(&expected));
                        let expected = expected.filter(planned);
                        let target = if self.gpl_seal && !*quad { &tally } else { &aux_tally };
                        let sealed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            seal_gpl_primary_item(&env, target, job, *quad, expected)
                        }));
                        if let Err(payload) = sealed {
                            target.unverified().drawn_mono_keys.push((job.key().to_owned(), *quad));
                            std::panic::resume_unwind(payload);
                        }
                        if is_moved && let Some(g) = job.effective_graphics() {
                            tracing::info!(key = job.key(), quad = *quad, interface = ?super::interface::of(job.shaders()), "prepare-pipelines: sealed under another name than planned");
                            let _code = PrepareCodeHold::begin();
                            let aliases = ExecutableAliases::of(job, g, *quad, env.gpl, env.mode, &env.icaps);
                            moved.lock().unwrap_or_else(|e| e.into_inner()).insert((job.key().to_owned(), *quad), aliases);
                        }
                    },
                    &|done, done_bytes, elapsed_ms| {
                        if total_bytes > 0 {
                            tracing::info!(
                                phase = "drawn-gpl-seal",
                                done,
                                total = total_batch,
                                done_bytes,
                                total_bytes,
                                elapsed_ms,
                                "prepare-pipelines: progress"
                            );
                        } else {
                            tracing::info!(
                                phase = "drawn-gpl-seal",
                                done,
                                total = total_batch,
                                elapsed_ms,
                                "prepare-pipelines: progress"
                            );
                        }
                    },
                )
            };
            let mut panics = run_seal_batch(&primary_seal_batch);
            if !quad_follower_batch.is_empty() {
                panics += run_seal_batch(&quad_follower_batch);
            }
            drop(primary_seal_batch);
            drop(quad_follower_batch);
            drop(reloaded_by_key);
            if self.heavy.is_none() {
                drop(reloaded);
                evict_unreferenced_shaders();
            }
            let sealed = tally.counts();
            let aux = aux_tally.counts();
            report.drawn_compiled += sealed.drawn_compiled;
            report.drawn_persisted += sealed.drawn_persisted;
            report.drawn_aliased += sealed.drawn_aliased;
            report.drawn_skipped += pre_skipped + sealed.drawn_skipped;
            report.failed += panics + sealed.failed + aux.failed + missing_reload_failures;
            report.untranslated += sealed.untranslated + aux.untranslated;
            report.reopen_failures += sealed.reopen_failures + aux.reopen_failures;
            exclusions.extend(&tally.unverified());
            exclusions.extend(&aux_tally.unverified());
            exclusions.moved = moved.into_inner().unwrap_or_else(|e| e.into_inner());
        }
        drop(batch);
        report.note_defects(&self.defects);
        (report, exclusions)
    }

    /// Re-verifies every prepared primary + GPL alias directly against a brand-new read-only store reader.
    pub fn verify_aliases_with_reader(
        &self,
        alias_keys: impl Fn(&[u8; 32]) -> Option<Vec<[u8; 32]>> + Sync,
        get_sidecar: impl Fn(&[u8; 32]) -> Option<Vec<u8>> + Sync,
    ) -> usize {
        self.verify_aliases_with_reader_excluding(&MergeVerifyExclusions::default(), alias_keys, get_sidecar)
    }

    /// [`Self::verify_aliases_with_reader`] minus items already reported failed; every other warm or compiled alias must reopen.
    pub fn verify_aliases_with_reader_excluding(
        &self,
        exclusions: &MergeVerifyExclusions,
        alias_keys: impl Fn(&[u8; 32]) -> Option<Vec<[u8; 32]>> + Sync,
        get_sidecar: impl Fn(&[u8; 32]) -> Option<Vec<u8>> + Sync,
    ) -> usize {
        if !self.binary_active {
            return 0;
        }
        let verify_threads = resolve_worker_count(&self.opts);
        let mut misses = 0usize;

        misses += parallel_map(&self.verify.compute, verify_threads, &|entry| {
            if exclusions.compute_keys.contains(entry.key.as_str()) {
                return false;
            }
            if sidecar::check_warm_alias_exact(&entry.alias, &entry.want, &alias_keys, &get_sidecar).is_none() {
                tracing::warn!(phase = "fresh-reopen-compute", key = entry.key.as_str(), "fresh reader failed compute alias verification");
                return true;
            }
            false
        })
        .into_iter()
        .filter(|&m| m)
        .count();

        misses += parallel_map(&self.verify.pre_rast, verify_threads, &|entry| {
            if exclusions.pre_rast_aliases.contains(&entry.alias) {
                return false;
            }
            if !sidecar::verify_pre_rast_stage_alias(
                &entry.alias,
                entry.mesh,
                entry.rects,
                entry.pre_rast_id,
                &alias_keys,
                &get_sidecar,
            ) {
                tracing::warn!(phase = "fresh-reopen-pre-rast", key = entry.key.as_str(), "fresh reader failed pre-rast alias verification");
                return true;
            }
            false
        })
        .into_iter()
        .filter(|&m| m)
        .count();

        misses += parallel_map(&self.verify.frag, verify_threads, &|entry| {
            if entry.ps_hash.is_none() || exclusions.frag_aliases.contains(&entry.stage_alias) {
                return false;
            }
            if sidecar::verify_frag_stage_alias(
                &entry.stage_alias,
                entry.has_ps,
                false,
                entry.frag_id,
                &alias_keys,
                &get_sidecar,
            )
            .is_none()
            {
                tracing::warn!(phase = "fresh-reopen-frag", key = entry.key.as_str(), "fresh reader failed frag alias verification");
                return true;
            }
            false
        })
        .into_iter()
        .filter(|&m| m)
        .count();

        misses += parallel_map(&self.verify.drawn, verify_threads, &|entry| {
            if exclusions.drawn_keys.contains(&(entry.key.clone(), entry.quad)) {
                return false;
            }
            let moved = exclusions.moved.get(&(entry.key.clone(), entry.quad)).map(ExecutableAliases::checks);
            let [(mono, mono_want), (primary, primary_want)] = moved.unwrap_or([(entry.mono, entry.mono_want), (entry.primary, entry.primary_want)]);
            let primary_ok = || sidecar::check_warm_alias_exact(&primary, &primary_want, &alias_keys, &get_sidecar).is_some();
            let ok = if self.gpl_seal && !entry.quad {
                primary_ok()
            } else {
                sidecar::check_warm_alias_exact(&mono, &mono_want, &alias_keys, &get_sidecar).is_some() && primary_ok()
            };
            if !ok {
                tracing::warn!(phase = "fresh-reopen-drawn", key = entry.key.as_str(), quad = entry.quad, "fresh reader failed drawn alias verification");
                return true;
            }
            false
        })
        .into_iter()
        .filter(|&m| m)
        .count();

        misses
    }
}

impl PrepareReport {
    /// Adds a shard's outcome counts; planned totals stay the parent's.
    fn add_outcome_counts(&mut self, other: &PrepareReport) {
        self.compute_compiled += other.compute_compiled;
        self.compute_persisted += other.compute_persisted;
        self.compute_aliased += other.compute_aliased;
        self.compute_skipped += other.compute_skipped;
        self.pre_rast_compiled += other.pre_rast_compiled;
        self.pre_rast_persisted += other.pre_rast_persisted;
        self.pre_rast_aliased += other.pre_rast_aliased;
        self.pre_rast_skipped += other.pre_rast_skipped;
        self.frag_compiled += other.frag_compiled;
        self.frag_persisted += other.frag_persisted;
        self.frag_aliased += other.frag_aliased;
        self.frag_skipped += other.frag_skipped;
        self.drawn_compiled += other.drawn_compiled;
        self.drawn_persisted += other.drawn_persisted;
        self.drawn_aliased += other.drawn_aliased;
        self.drawn_skipped += other.drawn_skipped;
        self.failed += other.failed;
        self.untranslated += other.untranslated;
        self.reopen_failures += other.reopen_failures;
    }
}

fn trim_allocator_pages() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

struct ShaderLabel(&'static str, String);

impl std::fmt::Debug for ShaderLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.0, self.1)
    }
}

#[cfg(test)]
fn shader_labels(shaders: &[Arc<Shader>]) -> Vec<ShaderLabel> {
    shaders.iter().map(|s| ShaderLabel(s.stage, s.hash.clone())).collect()
}

fn spec_labels(shaders: &[(&'static str, String)]) -> Vec<ShaderLabel> {
    shaders.iter().map(|(st, h)| ShaderLabel(*st, h.clone())).collect()
}

fn spec_bytes_for(shader_lens: &[(&'static str, u32)], scope: StageWeightScope) -> u64 {
    shader_lens
        .iter()
        .filter(|(st, _)| scope.matches_stage(st))
        .map(|(_, len)| u64::from(*len))
        .fold(0u64, u64::saturating_add)
}

struct LazyComputeSpec {
    shaders: Vec<(&'static str, String)>,
    shader_lens: Vec<(&'static str, u32)>,
}

struct LazyPreRastSpec {
    shaders: Vec<(&'static str, String)>,
    graphics: Box<GraphicsState>,
    alias: [u8; 32],
    key: String,
    shader_lens: Vec<(&'static str, u32)>,
}

struct LazyFragSpec {
    shaders: Vec<(&'static str, String)>,
    graphics: Box<GraphicsState>,
    ps_hash: Option<String>,
    stage_alias: [u8; 32],
    key: String,
    shader_lens: Vec<(&'static str, u32)>,
}

struct LazyDrawnSpec {
    shaders: Vec<(&'static str, String)>,
    graphics: Box<GraphicsState>,
    is_quad_pending: bool,
    shader_lens: Vec<(&'static str, u32)>,
}

struct LazyShardCatalog {
    shader_index: ShaderFileIndex,
    compute_by_key: HashMap<String, LazyComputeSpec>,
    pre_rast_by_alias: HashMap<[u8; 32], LazyPreRastSpec>,
    frag_by_alias: HashMap<[u8; 32], LazyFragSpec>,
    drawn_base_by_key: HashMap<String, LazyDrawnSpec>,
    drawn_quad_by_key: HashMap<String, LazyDrawnSpec>,
}

impl LazyShardCatalog {
    fn empty() -> Self {
        Self {
            shader_index: ShaderFileIndex::empty(),
            compute_by_key: HashMap::new(),
            pre_rast_by_alias: HashMap::new(),
            frag_by_alias: HashMap::new(),
            drawn_base_by_key: HashMap::new(),
            drawn_quad_by_key: HashMap::new(),
        }
    }

    fn load_from_dir(
        catalog_dir: &Path,
        queue: &SharedWorkQueue,
        caps: &DeviceCapabilities,
        mode: CacheModeSet,
        conservative_variants: bool,
        gpl: bool,
    ) -> io::Result<Self> {
        let need_compute: HashSet<&str> = queue.compute_groups.iter().flatten().map(String::as_str).collect();
        let need_pre_rast: HashSet<[u8; 32]> = queue.pre_rast_groups.iter().flatten().copied().collect();
        let need_frag: HashSet<[u8; 32]> = queue.frag_groups.iter().flatten().copied().collect();
        let mut need_drawn_base: HashSet<&str> = HashSet::new();
        let mut need_drawn_quad: HashSet<&str> = HashSet::new();
        for (key, quad) in &queue.drawn_mono {
            if *quad {
                need_drawn_quad.insert(key.as_str());
            } else {
                need_drawn_base.insert(key.as_str());
            }
        }
        if need_compute.is_empty()
            && need_pre_rast.is_empty()
            && need_frag.is_empty()
            && need_drawn_base.is_empty()
            && need_drawn_quad.is_empty()
        {
            return Ok(Self::empty());
        }

        let shader_index = ShaderFileIndex::open_in_dir(catalog_dir)?;
        let quads = super::created::read_quads_in_dir(catalog_dir);
        let mut compute_by_key: HashMap<String, LazyComputeSpec> = HashMap::with_capacity(need_compute.len());
        let mut pre_rast_by_alias: HashMap<[u8; 32], LazyPreRastSpec> = HashMap::with_capacity(need_pre_rast.len());
        let mut frag_by_alias: HashMap<[u8; 32], LazyFragSpec> = HashMap::with_capacity(need_frag.len());
        let mut drawn_base_by_key: HashMap<String, LazyDrawnSpec> = HashMap::with_capacity(need_drawn_base.len());
        let mut drawn_quad_by_key: HashMap<String, LazyDrawnSpec> = HashMap::with_capacity(need_drawn_quad.len());

        let mut placeholders: HashMap<(&'static str, String), Arc<Shader>> = HashMap::new();
        let mut seen_keys: HashSet<String> = HashSet::new();
        let mut pre_rast_natural: HashSet<[u8; 32]> = HashSet::new();

        super::created::visit_listed_in_dir(catalog_dir, |listed| {
            let Some(shader_lens): Option<Vec<(&'static str, u32)>> = listed
                .shaders
                .iter()
                .map(|(st, h)| shader_index.byte_len(h).map(|len| (*st, len)))
                .collect()
            else {
                return;
            };
            let shaders: Vec<Arc<Shader>> = listed
                .shaders
                .iter()
                .map(|(st, h)| {
                    placeholders
                        .entry((*st, h.clone()))
                        .or_insert_with(|| super::created::placeholder_shader(st, h))
                        .clone()
                })
                .collect();
            let pending = Arc::new(Pending::new(shaders, listed.graphics()));
            let key = pending.key().to_owned();
            if !seen_keys.insert(key.clone()) || !eligible_job(&pending) {
                return;
            }
            if pending.is_compute() {
                if need_compute.contains(key.as_str()) {
                    compute_by_key.insert(key, LazyComputeSpec { shaders: listed.shaders, shader_lens });
                }
                return;
            }
            if !plannable_graphics(&pending) {
                return;
            }
            let Some(g) = pending.effective_graphics() else {
                return;
            };
            if gpl {
                if !need_pre_rast.is_empty()
                    && let Some(mut pre_key) = sidecar::PreRastRequestKey::of(pending.shaders(), g, caps)
                {
                    let alias = sidecar::pre_stage_alias(&pre_key, mode);
                    if need_pre_rast.contains(&alias) && pre_rast_natural.insert(alias) {
                        pre_rast_by_alias.insert(
                            alias,
                            LazyPreRastSpec {
                                shaders: listed.shaders.clone(),
                                graphics: Box::new(g.clone()),
                                alias,
                                key: key.clone(),
                                shader_lens: shader_lens.clone(),
                            },
                        );
                    }
                    if conservative_variants && caps.conservative_raster_tier > 0 {
                        pre_key.raster.conservative = !pre_key.raster.conservative;
                        let flipped_alias = sidecar::pre_stage_alias(&pre_key, mode);
                        if need_pre_rast.contains(&flipped_alias) && !pre_rast_by_alias.contains_key(&flipped_alias) {
                            pre_rast_by_alias.insert(
                                flipped_alias,
                                LazyPreRastSpec {
                                    shaders: listed.shaders.clone(),
                                    graphics: Box::new(g.with_conservative_raster_flipped()),
                                    alias: flipped_alias,
                                    key: key.clone(),
                                    shader_lens: shader_lens.clone(),
                                },
                            );
                        }
                    }
                }
                if !need_frag.is_empty()
                    && let Some(frag_key) = sidecar::FragRequestKey::of(pending.shaders(), g, false)
                {
                    let stage_alias = sidecar::frag_stage_alias(&frag_key, mode);
                    if need_frag.contains(&stage_alias) && !frag_by_alias.contains_key(&stage_alias) {
                        frag_by_alias.insert(
                            stage_alias,
                            LazyFragSpec {
                                shaders: listed.shaders.clone(),
                                graphics: Box::new(g.clone()),
                                ps_hash: frag_key.ps_hash,
                                stage_alias,
                                key: key.clone(),
                                shader_lens: shader_lens.clone(),
                            },
                        );
                    }
                }
            }
            if need_drawn_base.contains(key.as_str()) && !drawn_base_by_key.contains_key(&key) {
                drawn_base_by_key.insert(
                    key.clone(),
                    LazyDrawnSpec {
                        shaders: listed.shaders.clone(),
                        graphics: Box::new(g.clone()),
                        is_quad_pending: false,
                        shader_lens: shader_lens.clone(),
                    },
                );
            }
            if !need_drawn_quad.is_empty() {
                if super::make::has_quad_variant(&pending, &quads) {
                    let qkey = Pending::quad_of(&pending).key().to_owned();
                    if need_drawn_quad.contains(qkey.as_str()) && !drawn_quad_by_key.contains_key(&qkey) {
                        drawn_quad_by_key.insert(
                            qkey,
                            LazyDrawnSpec {
                                shaders: listed.shaders.clone(),
                                graphics: Box::new(g.clone()),
                                is_quad_pending: true,
                                shader_lens: shader_lens.clone(),
                            },
                        );
                    }
                }
                if need_drawn_quad.contains(key.as_str()) && !drawn_quad_by_key.contains_key(&key) {
                    drawn_quad_by_key.insert(
                        key,
                        LazyDrawnSpec {
                            shaders: listed.shaders,
                            graphics: Box::new(g.clone()),
                            is_quad_pending: false,
                            shader_lens,
                        },
                    );
                }
            }
        })?;
        drop(placeholders);
        drop(seen_keys);
        drop(pre_rast_natural);
        drop(quads);
        Ok(Self {
            shader_index,
            compute_by_key,
            pre_rast_by_alias,
            frag_by_alias,
            drawn_base_by_key,
            drawn_quad_by_key,
        })
    }

    fn load_unit_shaders<'s>(
        &self,
        specs: &'s [(&'static str, String)],
        skip_pixel: bool,
        cache: &mut HashMap<(&'static str, &'s str), Arc<Shader>>,
    ) -> Option<Vec<Arc<Shader>>> {
        let mut shaders = Vec::with_capacity(specs.len());
        for (stage, hash) in specs {
            if skip_pixel && *stage == "pixel" {
                shaders.push(super::created::placeholder_shader(stage, hash));
                continue;
            }
            let key = (*stage, hash.as_str());
            let shader = if let Some(s) = cache.get(&key) {
                Arc::clone(s)
            } else {
                let s = self.shader_index.load_shader(stage, hash)?;
                cache.insert(key, Arc::clone(&s));
                s
            };
            shaders.push(shader);
        }
        Some(shaders)
    }

    fn drawn_spec(&self, key: &str, quad: bool) -> Option<&LazyDrawnSpec> {
        if quad {
            self.drawn_quad_by_key.get(key)
        } else {
            self.drawn_base_by_key.get(key)
        }
    }
}

trait ShardWorkSource: Sync {
    fn compute_unit_bytes(&self, keys: &[String]) -> u64;
    fn compute_identify(&self, keys: &[String]) -> (String, Vec<ShaderLabel>);
    fn materialize_compute(&self, keys: &[String], on_missing: &mut dyn FnMut(&String)) -> Vec<Arc<Pending>>;
    fn pre_rast_unit_bytes(&self, aliases: &[[u8; 32]]) -> u64;
    fn pre_rast_identify(&self, aliases: &[[u8; 32]]) -> (String, Vec<ShaderLabel>);
    fn materialize_pre_rast(&self, aliases: &[[u8; 32]], on_missing: &mut dyn FnMut([u8; 32])) -> Vec<PreRastJob>;
    fn frag_unit_bytes(&self, aliases: &[[u8; 32]]) -> u64;
    fn frag_identify(&self, aliases: &[[u8; 32]]) -> (String, Vec<ShaderLabel>);
    fn materialize_frag(&self, aliases: &[[u8; 32]], on_missing: &mut dyn FnMut([u8; 32])) -> Vec<FragJob>;
    fn drawn_unit_bytes(&self, key: &str, quad: bool) -> u64;
    fn drawn_identify(&self, key: &str, quad: bool) -> (String, Vec<ShaderLabel>);
    fn materialize_drawn(&self, key: &str, quad: bool) -> Option<Arc<Pending>>;
}

impl ShardWorkSource for LazyShardCatalog {
    fn compute_unit_bytes(&self, keys: &[String]) -> u64 {
        keys.iter()
            .filter_map(|k| self.compute_by_key.get(k.as_str()))
            .map(|s| spec_bytes_for(&s.shader_lens, StageWeightScope::Compute))
            .fold(0u64, u64::saturating_add)
    }

    fn compute_identify(&self, keys: &[String]) -> (String, Vec<ShaderLabel>) {
        let first = keys.first().map_or("", String::as_str);
        let labels = self.compute_by_key.get(first).map_or_else(Vec::new, |s| spec_labels(&s.shaders));
        (first.to_owned(), labels)
    }

    fn materialize_compute(&self, keys: &[String], on_missing: &mut dyn FnMut(&String)) -> Vec<Arc<Pending>> {
        let mut cache = HashMap::new();
        keys.iter()
            .filter_map(|k| {
                let built = self
                    .compute_by_key
                    .get(k.as_str())
                    .and_then(|s| self.load_unit_shaders(&s.shaders, false, &mut cache))
                    .map(|shaders| Arc::new(Pending::new(shaders, None)));
                if built.is_none() {
                    on_missing(k);
                }
                built
            })
            .collect()
    }

    fn pre_rast_unit_bytes(&self, aliases: &[[u8; 32]]) -> u64 {
        aliases
            .iter()
            .filter_map(|a| self.pre_rast_by_alias.get(a))
            .map(|s| spec_bytes_for(&s.shader_lens, StageWeightScope::PreRast))
            .fold(0u64, u64::saturating_add)
    }

    fn pre_rast_identify(&self, aliases: &[[u8; 32]]) -> (String, Vec<ShaderLabel>) {
        let first = aliases.first().copied();
        let spec = first.and_then(|a| self.pre_rast_by_alias.get(&a));
        let key = spec.map(|s| s.key.clone()).or_else(|| first.map(|a| hex_encode(&a))).unwrap_or_default();
        let labels = spec.map_or_else(Vec::new, |s| spec_labels(&s.shaders));
        (key, labels)
    }

    fn materialize_pre_rast(&self, aliases: &[[u8; 32]], on_missing: &mut dyn FnMut([u8; 32])) -> Vec<PreRastJob> {
        let mut cache = HashMap::new();
        aliases
            .iter()
            .filter_map(|a| {
                let built = self.pre_rast_by_alias.get(a).and_then(|spec| {
                    let shaders = self.load_unit_shaders(&spec.shaders, true, &mut cache)?;
                    let g = (*spec.graphics).clone();
                    Some(PreRastJob {
                        pending: Arc::new(Pending::new(shaders, Some(Box::new(g.clone())))),
                        graphics: Some(g),
                        alias: spec.alias,
                    })
                });
                if built.is_none() {
                    on_missing(*a);
                }
                built
            })
            .collect()
    }

    fn frag_unit_bytes(&self, aliases: &[[u8; 32]]) -> u64 {
        aliases
            .iter()
            .filter_map(|a| self.frag_by_alias.get(a))
            .map(|s| spec_bytes_for(&s.shader_lens, StageWeightScope::Frag))
            .fold(0u64, u64::saturating_add)
    }

    fn frag_identify(&self, aliases: &[[u8; 32]]) -> (String, Vec<ShaderLabel>) {
        let first = aliases.first().copied();
        let spec = first.and_then(|a| self.frag_by_alias.get(&a));
        let key = spec.map(|s| s.key.clone()).or_else(|| first.map(|a| hex_encode(&a))).unwrap_or_default();
        let labels = spec.map_or_else(Vec::new, |s| spec_labels(&s.shaders));
        (key, labels)
    }

    fn materialize_frag(&self, aliases: &[[u8; 32]], on_missing: &mut dyn FnMut([u8; 32])) -> Vec<FragJob> {
        let mut cache = HashMap::new();
        aliases
            .iter()
            .filter_map(|a| {
                let built = self.frag_by_alias.get(a).and_then(|spec| {
                    let shaders = self.load_unit_shaders(&spec.shaders, false, &mut cache)?;
                    let pending = Arc::new(Pending::new(shaders, Some(Box::new((*spec.graphics).clone()))));
                    Some(FragJob {
                        pending,
                        ps_hash: spec.ps_hash.clone(),
                        stage_alias: spec.stage_alias,
                        ps_alias: [0; 32],
                        single_variant: false,
                    })
                });
                if built.is_none() {
                    on_missing(*a);
                }
                built
            })
            .collect()
    }

    fn drawn_unit_bytes(&self, key: &str, quad: bool) -> u64 {
        self.drawn_spec(key, quad)
            .map_or(0, |s| spec_bytes_for(&s.shader_lens, StageWeightScope::All))
    }

    fn drawn_identify(&self, key: &str, quad: bool) -> (String, Vec<ShaderLabel>) {
        let labels = self.drawn_spec(key, quad).map_or_else(Vec::new, |s| spec_labels(&s.shaders));
        (key.to_owned(), labels)
    }

    fn materialize_drawn(&self, key: &str, quad: bool) -> Option<Arc<Pending>> {
        let spec = self.drawn_spec(key, quad)?;
        let mut cache = HashMap::new();
        let shaders = self.load_unit_shaders(&spec.shaders, false, &mut cache)?;
        let base = Arc::new(Pending::new(shaders, Some(Box::new((*spec.graphics).clone()))));
        if spec.is_quad_pending {
            Some(Arc::new(Pending::quad_of(&base)))
        } else {
            Some(base)
        }
    }
}

#[cfg(test)]
struct PlanShardSource<'a> {
    compute_by_key: HashMap<&'a str, &'a Arc<Pending>>,
    pre_rast_by_alias: HashMap<[u8; 32], &'a PreRastJob>,
    frag_by_alias: HashMap<[u8; 32], &'a FragJob>,
    drawn_base_by_key: HashMap<&'a str, &'a Arc<Pending>>,
    drawn_quad_by_key: HashMap<&'a str, &'a Arc<Pending>>,
}

#[cfg(test)]
impl ShardWorkSource for PlanShardSource<'_> {
    fn compute_unit_bytes(&self, keys: &[String]) -> u64 {
        keys.iter()
            .filter_map(|k| self.compute_by_key.get(k.as_str()))
            .map(|j| job_bytes_for(j, StageWeightScope::Compute) as u64)
            .fold(0u64, u64::saturating_add)
    }

    fn compute_identify(&self, keys: &[String]) -> (String, Vec<ShaderLabel>) {
        let first = keys.first().map_or("", String::as_str);
        let labels = self.compute_by_key.get(first).map_or_else(Vec::new, |j| shader_labels(j.shaders()));
        (first.to_owned(), labels)
    }

    fn materialize_compute(&self, keys: &[String], on_missing: &mut dyn FnMut(&String)) -> Vec<Arc<Pending>> {
        keys.iter()
            .filter_map(|k| {
                let found = self.compute_by_key.get(k.as_str()).map(|j| Arc::clone(*j));
                if found.is_none() {
                    on_missing(k);
                }
                found
            })
            .collect()
    }

    fn pre_rast_unit_bytes(&self, aliases: &[[u8; 32]]) -> u64 {
        aliases
            .iter()
            .filter_map(|a| self.pre_rast_by_alias.get(a))
            .map(|j| job_bytes_for(&j.pending, StageWeightScope::PreRast) as u64)
            .fold(0u64, u64::saturating_add)
    }

    fn pre_rast_identify(&self, aliases: &[[u8; 32]]) -> (String, Vec<ShaderLabel>) {
        let first = aliases.first().copied();
        let job = first.and_then(|a| self.pre_rast_by_alias.get(&a).copied());
        let key = job.map(|j| j.pending.key().to_owned()).or_else(|| first.map(|a| hex_encode(&a))).unwrap_or_default();
        let labels = job.map_or_else(Vec::new, |j| shader_labels(j.pending.shaders()));
        (key, labels)
    }

    fn materialize_pre_rast(&self, aliases: &[[u8; 32]], on_missing: &mut dyn FnMut([u8; 32])) -> Vec<PreRastJob> {
        aliases
            .iter()
            .filter_map(|a| {
                let found = self.pre_rast_by_alias.get(a).map(|j| (*j).clone());
                if found.is_none() {
                    on_missing(*a);
                }
                found
            })
            .collect()
    }

    fn frag_unit_bytes(&self, aliases: &[[u8; 32]]) -> u64 {
        aliases
            .iter()
            .filter_map(|a| self.frag_by_alias.get(a))
            .map(|j| job_bytes_for(&j.pending, StageWeightScope::Frag) as u64)
            .fold(0u64, u64::saturating_add)
    }

    fn frag_identify(&self, aliases: &[[u8; 32]]) -> (String, Vec<ShaderLabel>) {
        let first = aliases.first().copied();
        let job = first.and_then(|a| self.frag_by_alias.get(&a).copied());
        let key = job.map(|j| j.pending.key().to_owned()).or_else(|| first.map(|a| hex_encode(&a))).unwrap_or_default();
        let labels = job.map_or_else(Vec::new, |j| shader_labels(j.pending.shaders()));
        (key, labels)
    }

    fn materialize_frag(&self, aliases: &[[u8; 32]], on_missing: &mut dyn FnMut([u8; 32])) -> Vec<FragJob> {
        aliases
            .iter()
            .filter_map(|a| {
                let found = self.frag_by_alias.get(a).map(|j| (*j).clone());
                if found.is_none() {
                    on_missing(*a);
                }
                found
            })
            .collect()
    }

    fn drawn_unit_bytes(&self, key: &str, quad: bool) -> u64 {
        let map = if quad { &self.drawn_quad_by_key } else { &self.drawn_base_by_key };
        map.get(key).map_or(0, |j| job_bytes_for(j, StageWeightScope::All) as u64)
    }

    fn drawn_identify(&self, key: &str, quad: bool) -> (String, Vec<ShaderLabel>) {
        let map = if quad { &self.drawn_quad_by_key } else { &self.drawn_base_by_key };
        let labels = map.get(key).map_or_else(Vec::new, |j| shader_labels(j.shaders()));
        (key.to_owned(), labels)
    }

    fn materialize_drawn(&self, key: &str, quad: bool) -> Option<Arc<Pending>> {
        let map = if quad { &self.drawn_quad_by_key } else { &self.drawn_base_by_key };
        map.get(key).map(|j| Arc::clone(*j))
    }
}

/// Runs inside a compile-only shard worker process: indexes only queued items lazily and steals units until every phase drains.
pub fn run_shard_worker_plan(worker_plan: &ShardWorkerPlan) -> io::Result<ShardWorkerOutcome> {
    run_shard_worker_plan_in(worker_plan, Budget::ask)
}

/// What this worker may commit: its part by the plan, or what this computer has left by now if that is less.
fn worker_budget(planned: u64, room: impl FnOnce() -> Result<Budget, NoRoom>) -> Result<Budget, NoRoom> {
    Ok(room()?.min(Budget::of_plan(planned)?))
}

/// `room` is asked before the queue is opened: a worker without any takes no unit from the others.
fn run_shard_worker_plan_in(worker_plan: &ShardWorkerPlan, room: impl FnOnce() -> Result<Budget, NoRoom>) -> io::Result<ShardWorkerOutcome> {
    let budget = worker_budget(worker_plan.budget_bytes, room)?;
    let queue = SharedWorkQueue::read_from_file(&worker_plan.work_queue_path)?;
    let state = SharedWorkQueueState::open(&worker_plan.work_state_path)?;
    let backend = crate::backend::require_backend();
    let _ = crate::host::host();
    super::prepare_host();
    let opts = PrepareOptions {
        threads: Some(worker_plan.threads.max(1)),
        conservative_variants: worker_plan.conservative_variants,
        game_dir: None,
        monolithic: worker_plan.monolithic,
        shards: Some(1),
    };
    let env = PhaseEnv::of(backend, opts.monolithic);
    let lazy = LazyShardCatalog::load_from_dir(
        &worker_plan.catalog_dir,
        &queue,
        &env.caps,
        env.mode,
        opts.conservative_variants,
        env.gpl,
    )?;
    trim_allocator_pages();
    let giant_cap = worker_plan.host_giant_cap.max(1);
    Ok(run_work_stealing_source(
        backend,
        &lazy,
        &queue,
        &state,
        &opts,
        budget,
        giant_cap,
        &|shader, dual_src| {
            let _ = shader.ps_translated(false, dual_src);
        },
    ))
}

/// Translates every shader `jobs` still need under the caller's code hold; each panic counts one failure.
fn translate_members<'a>(
    jobs: impl IntoIterator<Item = (&'a Pending, TranslateScope)>,
    translate: &(impl Fn(&Shader, bool) + Sync),
    tally: &PrepareTally,
) {
    for (job, scope) in jobs {
        for (shader, dual_src) in untranslated_shaders_of(job, scope) {
            if translate_guarded(&shader, dual_src, translate) {
                tally.failures.other();
            }
        }
    }
}

const SHARD_SLOW_JOB_MS: u64 = 1_000;

/// Drains one phase of the shared queue on `threads` local workers under one binary batch; returns the units that panicked.
#[allow(clippy::too_many_arguments)]
fn steal_phase<B: PrepareBackend + ?Sized, T: Sync>(
    backend: &B,
    state: &SharedWorkQueueState,
    phase: QueuePhase,
    units: &[T],
    giant_units: usize,
    host_giant_cap: usize,
    threads: usize,
    items_of: impl Fn(&T) -> usize + Sync,
    unit_bytes: impl Fn(&T) -> u64 + Sync,
    identify: impl Fn(&T) -> (String, Vec<ShaderLabel>) + Sync,
    work: &(impl Fn(usize, &T, &JobClock) + Sync),
    on_panic: &(impl Fn(&T) + Sync),
) -> usize {
    if units.is_empty() {
        state.record_committed_worker(phase);
        return 0;
    }
    let batch = backend.binary_batch();
    let panics = AtomicUsize::new(0);
    let active = AtomicUsize::new(0);
    let total = units.len();
    let pid = std::process::id();
    let worker_loop = || {
        while let Some(claimed) = state.claim_unit(phase, giant_units, total, host_giant_cap) {
            let idx = claimed.index;
            let Some(unit) = units.get(idx) else {
                break;
            };
            let clock = JobClock::start(active.fetch_add(1, Ordering::Relaxed) + 1);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(idx, unit, &clock)));
            drop(claimed);
            active.fetch_sub(1, Ordering::Relaxed);
            let compile_us = clock.compile_us();
            let compile_ms = compile_us / 1_000;
            let gate_wait_ms = clock.gate_wait_ms.get();
            let slow = compile_ms >= SHARD_SLOW_JOB_MS || gate_wait_ms >= SHARD_SLOW_JOB_MS;
            if slow || tracing::enabled!(tracing::Level::DEBUG) {
                let (key, shaders) = identify(unit);
                let active = clock.active.get();
                if slow {
                    tracing::info!(
                        phase = phase.name(),
                        pid,
                        idx,
                        key = key.as_str(),
                        ?shaders,
                        compile_ms,
                        elapsed_ms = compile_ms,
                        elapsed_us = compile_us,
                        gate_wait_ms,
                        active,
                        "prepare-pipelines: slow job"
                    );
                } else {
                    tracing::debug!(
                        phase = phase.name(),
                        pid,
                        idx,
                        key = key.as_str(),
                        ?shaders,
                        compile_ms,
                        elapsed_ms = compile_ms,
                        elapsed_us = compile_us,
                        gate_wait_ms,
                        active,
                        "prepare-pipelines: job"
                    );
                }
            }
            if let Err(payload) = result {
                panics.fetch_add(1, Ordering::Relaxed);
                state.record_panic(phase);
                on_panic(unit);
                tracing::error!(
                    phase = phase.name(),
                    idx,
                    total,
                    panic = panic_message(payload.as_ref()),
                    "prepare-pipelines: item panicked; continuing"
                );
            }
            state.record_done_with_bytes(phase, 1, items_of(unit) as u64, unit_bytes(unit));
        }
    };
    let workers = threads.min(units.len()).max(1);
    if workers == 1 {
        worker_loop();
    } else {
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(worker_loop);
            }
        });
    }
    drop(batch);
    state.record_committed_worker(phase);
    backend.trim_libraries();
    panics.into_inner()
}

/// One worker process's whole run against the shared queue backed by either an in-memory `CatalogPlan` or a lazy on-disk catalog.
#[allow(clippy::too_many_arguments)]
fn run_work_stealing_source<B: PrepareBackend + ?Sized, S: ShardWorkSource>(
    backend: &B,
    source: &S,
    queue: &SharedWorkQueue,
    state: &SharedWorkQueueState,
    opts: &PrepareOptions,
    memory_budget: Budget,
    host_giant_cap: usize,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> ShardWorkerOutcome {
    let threads = worker_count(opts);
    let host_giant_cap = host_giant_cap.max(1);
    let local_giant_cap = host_giant_cap.min(MAX_CONCURRENT_GIANTS_PER_SHARD);
    let env = PhaseEnv::of(backend, opts.monolithic);
    let tally = PrepareTally::default();

    // A unit naming an item this catalog does not plan fails that item instead of dropping it.
    let lookup = |missing: bool, mark: &dyn Fn(&mut ShardUnverifiedItems)| {
        if missing {
            tally.failures.other();
            mark(&mut tally.unverified());
        }
    };

    let make_gate = || WeightGate::for_run(memory_budget, threads, local_giant_cap);

    let mut panics = 0usize;
    let gate = make_gate();
    panics += steal_phase(
        backend,
        state,
        QueuePhase::Compute,
        &queue.compute_groups,
        queue.giant_units(QueuePhase::Compute),
        host_giant_cap,
        threads,
        Vec::len,
        |keys| source.compute_unit_bytes(keys),
        |keys| source.compute_identify(keys),
        &|idx, keys, clock| {
            let owned = source.materialize_compute(keys, &mut |k| lookup(true, &|u| u.compute_keys.push(k.clone())));
            let members: Vec<&Arc<Pending>> = owned.iter().collect();
            let _code = PrepareCodeHold::begin();
            let shaders: Vec<Arc<Shader>> = members.iter().flat_map(|j| j.shaders().iter().cloned()).collect();
            let _let_go = LetGoShaders(&shaders);
            translate_members(members.iter().map(|j| (Arc::as_ref(j), TranslateScope::Compute)), translate, &tally);
            compile_compute_group(&env, &tally, &gate, idx, &members, clock);
        },
        &|keys| tally.unverified().compute_keys.extend(keys.iter().cloned()),
    );

    let gate = make_gate();
    panics += steal_phase(
        backend,
        state,
        QueuePhase::PreRast,
        &queue.pre_rast_groups,
        queue.giant_units(QueuePhase::PreRast),
        host_giant_cap,
        threads,
        Vec::len,
        |aliases| source.pre_rast_unit_bytes(aliases),
        |aliases| source.pre_rast_identify(aliases),
        &|idx, aliases, clock| {
            let owned = source.materialize_pre_rast(aliases, &mut |a| lookup(true, &|u| u.pre_rast_aliases.push(a)));
            let members: Vec<&PreRastJob> = owned.iter().collect();
            let _code = PrepareCodeHold::begin();
            let shaders: Vec<Arc<Shader>> = members.iter().flat_map(|j| j.pending.shaders().iter().cloned()).collect();
            let _let_go = LetGoShaders(&shaders);
            translate_members(members.iter().map(|j| (Arc::as_ref(&j.pending), TranslateScope::PreRast)), translate, &tally);
            compile_pre_rast_group(&env, &tally, &gate, idx, &members, clock);
        },
        &|aliases| tally.unverified().pre_rast_aliases.extend(aliases.iter().copied()),
    );

    let gate = make_gate();
    panics += steal_phase(
        backend,
        state,
        QueuePhase::Frag,
        &queue.frag_groups,
        queue.giant_units(QueuePhase::Frag),
        host_giant_cap,
        threads,
        Vec::len,
        |aliases| source.frag_unit_bytes(aliases),
        |aliases| source.frag_identify(aliases),
        &|idx, aliases, clock| {
            let owned = source.materialize_frag(aliases, &mut |a| lookup(true, &|u| u.frag_aliases.push(a)));
            let members: Vec<&FragJob> = owned.iter().collect();
            let _code = PrepareCodeHold::begin();
            let shaders: Vec<Arc<Shader>> = members.iter().flat_map(|j| j.pending.shaders().iter().cloned()).collect();
            let _let_go = LetGoShaders(&shaders);
            translate_members(members.iter().map(|j| (Arc::as_ref(&j.pending), TranslateScope::Graphics)), translate, &tally);
            compile_frag_group(&env, &tally, &gate, idx, &members, clock);
        },
        &|aliases| tally.unverified().frag_aliases.extend(aliases.iter().copied()),
    );

    panics += steal_phase(
        backend,
        state,
        QueuePhase::DrawnMono,
        &queue.drawn_mono,
        queue.giant_units(QueuePhase::DrawnMono),
        host_giant_cap,
        threads,
        |_| 1,
        |(key, quad)| source.drawn_unit_bytes(key, *quad),
        |(key, quad)| source.drawn_identify(key, *quad),
        &|_, (key, quad), _| {
            let Some(job) = source.materialize_drawn(key, *quad) else {
                lookup(true, &|u| u.drawn_mono_keys.push((key.clone(), *quad)));
                return;
            };
            let _code = PrepareCodeHold::begin();
            let _let_go = LetGoShaders(job.shaders());
            translate_members([(Arc::as_ref(&job), TranslateScope::Graphics)], translate, &tally);
            compile_drawn_item_shard_mono(&env, &tally, &job, *quad);
        },
        &|entry| tally.unverified().drawn_mono_keys.push(entry.clone()),
    );

    tally.failures.failed.fetch_add(panics, Ordering::Relaxed);
    let report = tally.counts();
    let unverified = std::mem::take(&mut *tally.unverified());
    ShardWorkerOutcome { report, unverified }
}

/// One worker process's whole run against an in-memory `CatalogPlan`, used by unit tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_work_stealing_with<B: PrepareBackend + ?Sized>(
    backend: &B,
    plan: &CatalogPlan,
    queue: &SharedWorkQueue,
    state: &SharedWorkQueueState,
    opts: &PrepareOptions,
    memory_budget: u64,
    host_giant_cap: usize,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> ShardWorkerOutcome {
    let env = PhaseEnv::of(backend, opts.monolithic);
    let compute_jobs = collect_compute_jobs(&plan.compute_jobs);
    let compute_by_key: HashMap<&str, &Arc<Pending>> = compute_jobs.iter().map(|j| (j.key(), j)).collect();
    let stage_jobs = plan.stage_jobs();
    let (pre_rast_jobs, frag_jobs, _) = if env.gpl {
        collect_stage_lib_jobs(&stage_jobs, &env.caps, env.mode, opts.conservative_variants)
    } else {
        (Vec::new(), Vec::new(), HashMap::new())
    };
    let pre_rast_by_alias: HashMap<[u8; 32], &PreRastJob> = pre_rast_jobs.iter().map(|j| (j.alias, j)).collect();
    let frag_by_alias: HashMap<[u8; 32], &FragJob> = frag_jobs.iter().map(|j| (j.stage_alias, j)).collect();
    let mut drawn_base_by_key: HashMap<&str, &Arc<Pending>> = HashMap::new();
    let mut drawn_quad_by_key: HashMap<&str, &Arc<Pending>> = HashMap::new();
    for r in &plan.monolithic_executables {
        if r.quad {
            drawn_quad_by_key.insert(r.job.key(), &r.job);
        } else {
            drawn_base_by_key.insert(r.job.key(), &r.job);
        }
    }
    let source = PlanShardSource {
        compute_by_key,
        pre_rast_by_alias,
        frag_by_alias,
        drawn_base_by_key,
        drawn_quad_by_key,
    };
    run_work_stealing_source(backend, &source, queue, state, opts, Budget::of_plan(memory_budget).unwrap(), host_giant_cap, translate)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_work_stealing_lazy<B: PrepareBackend + ?Sized>(
    backend: &B,
    catalog_dir: &Path,
    queue: &SharedWorkQueue,
    state: &SharedWorkQueueState,
    opts: &PrepareOptions,
    memory_budget: u64,
    host_giant_cap: usize,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> io::Result<ShardWorkerOutcome> {
    let env = PhaseEnv::of(backend, opts.monolithic);
    let lazy = LazyShardCatalog::load_from_dir(
        catalog_dir,
        queue,
        &env.caps,
        env.mode,
        opts.conservative_variants,
        env.gpl,
    )?;
    Ok(run_work_stealing_source(
        backend,
        &lazy,
        queue,
        state,
        opts,
        Budget::of_plan(memory_budget)?,
        host_giant_cap,
        translate,
    ))
}

#[cfg(test)]
fn prepare_catalog<B: PrepareBackend + ?Sized>(
    backend: &B,
    jobs: Vec<Arc<Pending>>,
    used: &HashSet<String>,
    quads: &HashSet<String>,
    opts: &PrepareOptions,
    scope: GplPrewarmScope,
) -> PrepareReport {
    let caps = backend.caps();
    let plan = plan_catalog_prewarm(&jobs, used, quads, scope, caps.graphics_pipeline_library, &[], Vec::new());
    prepare_plan(backend, &plan, opts, &|shader, dual_src| {
        let _device = crate::shader_cache::test_device::with_test_device(&caps);
        let _ = shader.ps_translated(false, dual_src);
    })
    .unwrap()
}

/// Offline prepare of a frozen catalog: reconciles every record before planning, so damage fails the report even when every planned job succeeds.
fn prepare_snapshot<B: PrepareBackend + ?Sized>(
    backend: &B,
    snapshot: &CatalogSnapshot,
    shader_bytes: &[u8],
    opts: &PrepareOptions,
    scope: GplPrewarmScope,
    exclusions: &[CatalogExclusion],
) -> Result<PrepareReport, NoRoom> {
    let (jobs, pre_defects) = catalog_jobs(snapshot, shader_bytes);
    let gpl = backend.caps().graphics_pipeline_library;
    let plan = plan_catalog_prewarm(&jobs, &snapshot.drawn, &snapshot.quads, scope, gpl, exclusions, pre_defects);
    drop(jobs);
    for defect in &plan.defects {
        tracing::warn!(?defect, "prepare-pipelines: catalog defect");
    }
    prepare_plan(backend, &plan, opts, &|shader, dual_src| {
        let _ = shader.ps_translated(false, dual_src);
    })
}

pub fn prepare_pipelines(opts: PrepareOptions) -> Result<PrepareReport, NoRoom> {
    let began = Instant::now();
    let backend = crate::backend::require_backend();
    // Host::create sets max wave size and binds the pipeline cache dir on the backend.
    let _ = crate::host::host();
    super::prepare_host();

    let (snapshot, shader_bytes) = super::created::load_catalog_snapshot();
    if !snapshot.catalog_exists {
        tracing::warn!(
            cache_dir = ?super::blobs::dir(),
            game_dir = ?opts.game_dir,
            "prepare-pipelines: created-pipelines.bin not found; run the title once to populate the pipeline catalog"
        );
    }
    let scope = super::make::current_prewarm_scope();
    let report = prepare_snapshot(backend, &snapshot, &shader_bytes, &opts, scope, &[])?;
    tracing::info!(
        scope = scope_label(scope),
        compute_compiled = report.compute_compiled,
        compute_persisted = report.compute_persisted,
        compute_aliased = report.compute_aliased,
        compute_skipped = report.compute_skipped,
        compute_total = report.compute_total,
        pre_rast_compiled = report.pre_rast_compiled,
        pre_rast_persisted = report.pre_rast_persisted,
        pre_rast_aliased = report.pre_rast_aliased,
        pre_rast_skipped = report.pre_rast_skipped,
        pre_rast_total = report.pre_rast_total,
        frag_compiled = report.frag_compiled,
        frag_persisted = report.frag_persisted,
        frag_aliased = report.frag_aliased,
        frag_skipped = report.frag_skipped,
        frag_total = report.frag_total,
        libs_compiled = report.libs_compiled(),
        libs_persisted = report.libs_persisted(),
        libs_aliased = report.libs_aliased(),
        libs_skipped = report.libs_skipped(),
        libs_total = report.libs_total(),
        drawn_compiled = report.drawn_compiled,
        drawn_persisted = report.drawn_persisted,
        drawn_aliased = report.drawn_aliased,
        drawn_skipped = report.drawn_skipped,
        drawn_total = report.drawn_total,
        failed = report.failed,
        untranslated = report.untranslated,
        catalog_missing = report.catalog_missing,
        catalog_empty = report.catalog_empty,
        catalog_defects = report.catalog_defects,
        unresolved_shaders = report.unresolved_shaders,
        unbuildable_variants = report.unbuildable_variants,
        reopen_failures = report.reopen_failures,
        complete = report.is_complete(),
        ms = began.elapsed().as_millis() as u64,
        "prepare-pipelines: finished"
    );
    Ok(report)
}

#[cfg(test)]
pub(crate) fn prepare_pipelines_with_host_backend(
    backend: &dyn HostBackend,
    jobs: Vec<Arc<Pending>>,
    drawn: &HashSet<String>,
    quads: &HashSet<String>,
    opts: &PrepareOptions,
) -> PrepareReport {
    prepare_pipelines_with(backend, jobs, drawn, quads, opts)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use vesuvite_gpu_abi::{DeviceCapabilities, DxgiFormat, PrecompileOutcome, PrecompileResult};
    use vesuvite_shader::emit::HostShader;
    use vesuvite_shader::emit_spirv::{IoSemantic, SpirvCapabilities, SpirvShader};

    use super::{PrepareBackend, PrepareOptions, PrepareReport, prepare_pipelines_with, run_phase};
    use crate::pipeline::{Shader, Translated};
    use vesuvite_gpu_abi::HostBackend;
    use crate::pipeline::host::{GraphicsState, PrecompileAttempt, sidecar};
    use crate::pipeline::make::{GplPrewarmScope, Pending, collect_listed_jobs, has_quad_variant, shared};

    #[test]
    fn worker_count_honours_explicit_threads_and_defaults_within_logical_cpus() {
        let explicit = |threads| PrepareOptions { threads, ..Default::default() };
        assert_eq!(super::worker_count(&explicit(Some(7))), 7);
        assert_eq!(super::worker_count(&explicit(Some(0))), 1);
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let default = super::worker_count(&explicit(None));
        assert!((1..=logical).contains(&default), "default {default} outside 1..={logical}");
        assert_eq!(default, super::default_worker_count().max(1));
    }

    #[test]
    fn fallback_worker_count_halves_logical_cpus_above_four() {
        for (logical, want) in [(1, 1), (2, 2), (4, 4), (8, 4), (16, 8), (24, 12)] {
            assert_eq!(super::fallback_worker_count(logical), want, "logical {logical}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parse_cpu_list_handles_singles_ranges_and_invalid_specs() {
        let parsed = super::parse_cpu_list("0,2-4,8\n").expect("valid cpu list");
        let want: HashSet<usize> = [0, 2, 3, 4, 8].into_iter().collect();
        assert_eq!(parsed, want);
        assert!(super::parse_cpu_list("").is_none());
        assert!(super::parse_cpu_list("5-2").is_none());
    }

    pub(super) fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container: Default::default(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records(stage, &hash),
        })
    }

    fn semantic(name: &str, index: u32, location: u32, var_id: u32, per_primitive: bool) -> IoSemantic {
        IoSemantic {
            name: name.to_owned(),
            index,
            kind: 0,
            comp: 0,
            row: 0,
            col: 0,
            cols: 4,
            location,
            component: 0,
            per_primitive,
            var_id,
        }
    }

    fn translated_shader(
        stage: &'static str,
        hash: &str,
        inputs: Vec<IoSemantic>,
        outputs: Vec<IoSemantic>,
        caps: SpirvCapabilities,
    ) -> Arc<Shader> {
        translated_shader_with_words(stage, hash, inputs, outputs, caps, Vec::new())
    }

    fn translated_shader_with_words(
        stage: &'static str,
        hash: &str,
        inputs: Vec<IoSemantic>,
        outputs: Vec<IoSemantic>,
        caps: SpirvCapabilities,
        words: Vec<u32>,
    ) -> Arc<Shader> {
        let hw_stage = match stage {
            "pixel" => vesuvite_shader::HwStage::Ps,
            "mesh" => vesuvite_shader::HwStage::Ms,
            _ => vesuvite_shader::HwStage::Vs,
        };
        let spv = SpirvShader {
            stage: hw_stage,
            spirv: words,
            entry_point: "main",
            workgroup_size: None,
            required_subgroup_size: None,
            mesh_info: None,
            capabilities: caps,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            input_semantics: inputs,
            output_semantics: outputs,
            prim_output_semantics: Vec::new(),
            push_plan: None,
        };
        let tr = Translated {
            host: HostShader {
                stage: hw_stage,
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
            },
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            spirv: Some(Arc::new(spv)),
            spirv_bytes: None,
            final_memo: crate::pipeline::FinalBytecodeMemo::default(),
            layout: crate::pipeline::interface::tests::stage_layout(hw_stage),
            roots: Vec::new(),
        };
        let cell = OnceLock::new();
        let _ = cell.set(Some(tr));
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container: Default::default(),
            translated: cell,
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records(stage, &hash),
        })
    }

    pub(super) fn test_gfx_with(vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, g: GraphicsState) -> Arc<Pending> {
        let mut shaders = vec![Arc::clone(vs)];
        if let Some(p) = ps {
            shaders.push(Arc::clone(p));
        }
        Arc::new(crate::pipeline::interface::tests::pending(shaders, Some(Box::new(g))))
    }

    pub(super) fn test_gfx(vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, num_rts: u32) -> Arc<Pending> {
        let mut g = GraphicsState::default();
        g.targets.num_render_targets = num_rts;
        g.topology = 3;
        test_gfx_with(vs, ps, g)
    }

    fn make_shader_blob(containers: &[&[u8]]) -> Vec<u8> {
        let mut out = b"VICPSHD1".to_vec();
        for c in containers {
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
            out.extend_from_slice(c);
        }
        out
    }

    pub(super) fn short_hash(bytes: &[u8]) -> String {
        blake3::hash(bytes).to_hex()[..16].to_owned()
    }

    /// Of a stage on records that reads nothing.
    fn records_schema() -> vesuvite_gpu_abi::StageBindingSchema {
        vesuvite_gpu_abi::StageBindingSchema { interface: Some(vesuvite_gpu_abi::interface::ShaderInterface::Records { k_high: 0 }), ..Default::default() }
    }

    /// What a pixel stage's libraries are grouped by.
    fn name_of_ps(hash: &str) -> String {
        test_shader("pixel", hash).name().to_owned()
    }

    /// A sidecar realizing exactly the stages and state `want` asks for, carrying `ids` or placeholder digests.
    fn realized_sidecar(want: &sidecar::ExpectedStageIdentity, ids: Option<Vec<[u8; 32]>>) -> sidecar::PipelineSidecar {
        let ps = records_schema();
        sidecar::from_graphics_stages(
            want.kind,
            want.mesh,
            &records_schema(),
            want.has_ps.then_some(&ps),
            want.slots,
            want.samples,
            want.sample_mask,
            want.rects,
            want.quad_stage,
            ids.unwrap_or_else(|| vec![[7u8; 32]; want.kind.expected_ids_len()]),
        )
    }

    #[derive(Default)]
    pub(super) struct FakeBackend {
        pub(super) caps: DeviceCapabilities,
        pub(super) binary_active: bool,
        pub(super) aliases: Mutex<HashMap<[u8; 32], Vec<[u8; 32]>>>,
        pub(super) sidecars: Mutex<HashMap<[u8; 32], Vec<u8>>>,
        pub(super) stored_binaries: Mutex<HashSet<[u8; 32]>>,
        pub(super) compute_calls: Mutex<Vec<String>>,
        pub(super) pre_rast_calls: Mutex<Vec<(String, bool)>>,
        pub(super) frag_calls: Mutex<Vec<Option<String>>>,
        pub(super) seal_gpl_calls: Mutex<Vec<String>>,
        pub(super) mono_calls: Mutex<Vec<(String, bool)>>,
        pub(super) mono_only_calls: Mutex<Vec<(String, bool)>>,
        fail_keys: HashSet<String>,
        untranslated_keys: HashSet<String>,
        omit_binary_key: HashSet<String>,
        depth_only_unbound: bool,
        probes: Mutex<Vec<(&'static str, [u8; 32])>>,
        frag_key_override: Mutex<HashMap<Option<String>, [u8; 32]>>,
        bind_keys_calls: AtomicU64,
        trim_calls: AtomicU64,
        /// A rectangle request fails, as `host::build` fails a key whose geometry stage is refused.
        fail_gs: bool,
        /// A rectangle request "succeeds" but realizes no geometry stage, as the removed GS-less retry did.
        realize_without_gs: bool,
        /// A GPL executable compiles but never binds its primary live alias.
        skip_primary_bind: bool,
        /// A rectangle pre-raster stage "succeeds" but its alias records no geometry stage.
        pre_rast_without_gs: bool,
        /// Stages whose code each compile reads, as a host compile does; a compile whose code is gone is untranslated.
        read_code_stages: &'static [&'static str],
        /// The shaders the last compile of this phase read.
        code_watch: Mutex<Option<Vec<Arc<Shader>>>>,
        /// For each alias probe under a prepare hold after a compile: whether the code that compile read is still in memory.
        reopen_residency: Mutex<Vec<bool>>,
        /// Runs as each binary batch drops, standing in for its commit.
        pub(super) on_batch_drop: Option<Arc<dyn Fn() + Send + Sync>>,
        /// Lazily translates shaders on `seal_gpl_drawn`, mirroring `host::build::seal_gpl_drawn_attempt` calling `full_graphics`.
        pub(super) translate_on_seal: bool,
    }

    struct BatchDrop(Arc<dyn Fn() + Send + Sync>);

    impl Drop for BatchDrop {
        fn drop(&mut self) {
            (self.0)();
        }
    }

    impl FakeBackend {
        pub(super) fn new() -> Self {
            Self {
                caps: DeviceCapabilities {
                    eds3_depth_clip: true,
                    eds3_polygon_mode: true,
                    conservative_raster_tier: 3,
                    null_descriptor: true,
                    ..Default::default()
                },
                binary_active: true,
                ..Default::default()
            }
        }

        pub(super) fn gpl() -> Self {
            let mut backend = Self::new();
            backend.caps.graphics_pipeline_library = true;
            backend
        }

        fn insert_graphics_alias(&self, alias: [u8; 32], want: &sidecar::ExpectedStageIdentity) {
            let key = [0x5au8; 32];
            self.stored_binaries.lock().unwrap().insert(key);
            let keys = if want.kind == sidecar::AliasKind::Gpl && want.has_ps { vec![key, key] } else { vec![key] };
            self.sidecars.lock().unwrap().insert(alias, sidecar::encode_bound(&alias, &realized_sidecar(want, None), &keys));
            self.aliases.lock().unwrap().insert(alias, keys);
        }

        /// Binds a stage alias to one stored key with the raw `sidecar` bytes, as an earlier build left it.
        fn insert_stage_alias(&self, alias: [u8; 32], sidecar: Vec<u8>) {
            self.stored_binaries.lock().unwrap().insert(alias);
            self.aliases.lock().unwrap().insert(alias, vec![alias]);
            self.sidecars.lock().unwrap().insert(alias, sidecar);
        }

        /// The fragment stage sidecar the backend binds to `alias` over `key` for `job`, with its real digest once translated.
        fn frag_stage_sidecar(&self, alias: &[u8; 32], key: &[u8; 32], job: &Pending, g: &GraphicsState) -> Vec<u8> {
            let meta = sidecar::FragStageSidecar {
                has_ps: job.shaders().iter().any(|s| s.stage == "pixel"),
                quad_stage: false,
                frag_id: super::ready_frag_id(job.shaders(), g, self.cache_mode()).unwrap_or([7u8; 32]),
            };
            sidecar::encode_frag_stage_sidecar_bound(alias, &meta, key)
        }

        fn has_alias(&self, alias: &[u8; 32]) -> bool {
            self.stored_alias_keys(alias).is_some()
        }

        fn insert_alias(&self, alias: [u8; 32]) {
            self.stored_binaries.lock().unwrap().insert(alias);
            self.aliases.lock().unwrap().insert(alias, vec![alias]);
            let sc = sidecar::encode_bound(&alias, &sidecar::from_compute_stage(&records_schema(), None, vec![alias]), &[alias]);
            self.sidecars.lock().unwrap().insert(alias, sc);
        }

        fn insert_stored_binary(&self, key: [u8; 32]) {
            self.stored_binaries.lock().unwrap().insert(key);
        }

        pub(super) fn stored_alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
            let aliases = self.aliases.lock().unwrap();
            let keys = aliases.get(alias)?;
            let stored = self.stored_binaries.lock().unwrap();
            (!keys.is_empty() && keys.iter().all(|k| stored.contains(k))).then(|| keys.clone())
        }

        /// Reads the code of `job`'s compiled stages under the production backend's hold; false when any is gone.
        fn read_compiled_code(&self, job: &Pending) -> (Option<super::PrepareCodeHold>, bool) {
            let hold = super::nested_code_hold();
            let read: Vec<Arc<Shader>> =
                job.shaders().iter().filter(|s| self.read_code_stages.contains(&s.stage)).cloned().collect();
            let ok = read.iter().all(|s| s.translated_if_ready().is_some_and(|t| t.code(s).is_some()));
            if !read.is_empty() {
                *self.code_watch.lock().unwrap() = Some(read);
            }
            (hold, ok)
        }
    }

    impl PrepareBackend for FakeBackend {
        fn caps(&self) -> DeviceCapabilities {
            self.caps
        }

        fn binary_active(&self) -> bool {
            self.binary_active
        }

        fn binary_batch(&self) -> Option<Box<dyn Send + '_>> {
            *self.code_watch.lock().unwrap() = None;
            self.on_batch_drop.clone().map(|f| Box::new(BatchDrop(f)) as Box<dyn Send>)
        }

        fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
            self.probes.lock().unwrap().push(("alias_keys", *alias));
            if super::PrepareCodeHold::active()
                && let Some(watch) = self.code_watch.lock().unwrap().as_ref()
            {
                let resident = watch.iter().all(|s| s.translated_if_ready().is_some_and(|t| t.has_resident_spirv()));
                self.reopen_residency.lock().unwrap().push(resident);
            }
            self.stored_alias_keys(alias)
        }

        fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
            self.probes.lock().unwrap().push(("get_sidecar", *alias));
            self.sidecars.lock().unwrap().get(alias).cloned()
        }

        fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
            self.aliases.lock().unwrap().insert(*alias, keys.to_vec());
            self.sidecars.lock().unwrap().insert(*alias, sidecar.to_vec());
            self.bind_keys_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn precompile_compute(&self, job: &Pending, alias_key: &str) -> PrecompileAttempt {
            self.compute_calls.lock().unwrap().push(alias_key.to_owned());
            let (_code, read) = self.read_compiled_code(job);
            if !read || self.untranslated_keys.contains(job.key()) {
                return PrecompileAttempt::Untranslated;
            }
            if self.fail_keys.contains(job.key()) {
                return PrecompileAttempt::Failed;
            }
            if self.omit_binary_key.contains(job.key()) {
                return PrecompileAttempt::Ok(PrecompileResult {
                    outcome: PrecompileOutcome::Compiled,
                    binary_key: None,
                    alias_bound: false,
                });
            }
            let alias = sidecar::alias_of_pending(
                alias_key,
                job.shaders(),
                None,
                false,
                self.cache_mode(),
            );
            let outcome = if self.stored_binaries.lock().unwrap().insert(alias) {
                PrecompileOutcome::Compiled
            } else {
                PrecompileOutcome::AlreadyStored
            };
            if self.binary_active {
                self.aliases.lock().unwrap().insert(alias, vec![alias]);
                let ids = super::ready_compute_ids(job.shaders(), self.cache_mode()).unwrap_or_else(|| vec![alias]);
                let sc = sidecar::encode_bound(&alias, &sidecar::from_compute_stage(&records_schema(), None, ids), &[alias]);
                self.sidecars.lock().unwrap().insert(alias, sc);
            }
            PrecompileAttempt::Ok(PrecompileResult {
                outcome,
                binary_key: self.binary_active.then_some(alias),
                alias_bound: self.binary_active,
            })
        }

        fn precompile_pre_rast(
            &self,
            job: &Pending,
            graphics: &GraphicsState,
            alias: &[u8; 32],
        ) -> PrecompileAttempt {
            let Some(stage0) = job.shaders().iter().find(|s| matches!(s.stage, "vertex" | "mesh")).map(|s| s.hash.clone()) else {
                return PrecompileAttempt::Failed;
            };
            self.pre_rast_calls
                .lock()
                .unwrap()
                .push((stage0, graphics.conservative_raster()));
            let (_code, read) = self.read_compiled_code(job);
            if !read || self.untranslated_keys.contains(job.key()) {
                return PrecompileAttempt::Untranslated;
            }
            if self.fail_keys.contains(job.key()) {
                return PrecompileAttempt::Failed;
            }
            let outcome = if self.stored_binaries.lock().unwrap().insert(*alias) {
                PrecompileOutcome::Compiled
            } else {
                PrecompileOutcome::AlreadyStored
            };
            if self.binary_active {
                let want = sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Gpl, job.shaders(), graphics, false);
                let meta = sidecar::PreRastStageSidecar {
                    mesh: want.mesh,
                    rects: want.rects && !self.pre_rast_without_gs,
                    pre_rast_id: super::ready_pre_rast_id(job.shaders(), graphics, self.caps, self.cache_mode())
                        .unwrap_or([7u8; 32]),
                };
                self.aliases.lock().unwrap().insert(*alias, vec![*alias]);
                self.sidecars.lock().unwrap().insert(*alias, sidecar::encode_pre_rast_stage_sidecar_bound(alias, &meta, alias));
            }
            PrecompileAttempt::Ok(PrecompileResult {
                outcome,
                binary_key: self.binary_active.then_some(*alias),
                alias_bound: self.binary_active,
            })
        }

        fn precompile_frag(
            &self,
            job: &Pending,
            graphics: &GraphicsState,
            aliases: &[&[u8; 32]],
        ) -> PrecompileAttempt {
            let ps = job.shaders().iter().find(|s| s.stage == "pixel").map(|s| s.hash.clone());
            self.frag_calls.lock().unwrap().push(ps.clone());
            let (_code, read) = self.read_compiled_code(job);
            if !read || self.untranslated_keys.contains(job.key()) {
                return PrecompileAttempt::Untranslated;
            }
            if self.fail_keys.contains(job.key()) {
                return PrecompileAttempt::Failed;
            }
            if self.depth_only_unbound && ps.is_none() {
                return PrecompileAttempt::Ok(PrecompileResult {
                    outcome: PrecompileOutcome::Compiled,
                    binary_key: None,
                    alias_bound: false,
                });
            }
            let key = self
                .frag_key_override
                .lock()
                .unwrap()
                .get(&ps)
                .copied()
                .unwrap_or_else(|| *aliases.first().copied().unwrap_or(&[0u8; 32]));
            let outcome = if self.stored_binaries.lock().unwrap().insert(key) {
                PrecompileOutcome::Compiled
            } else {
                PrecompileOutcome::AlreadyStored
            };
            if self.binary_active {
                let mut map = self.aliases.lock().unwrap();
                let mut smap = self.sidecars.lock().unwrap();
                for &&alias in aliases {
                    map.insert(alias, vec![key]);
                    smap.insert(alias, self.frag_stage_sidecar(&alias, &key, job, graphics));
                }
            }
            PrecompileAttempt::Ok(PrecompileResult {
                outcome,
                binary_key: self.binary_active.then_some(key),
                alias_bound: self.binary_active,
            })
        }

        fn seal_gpl_drawn(
            &self,
            job: &Pending,
            graphics: &GraphicsState,
            quad: bool,
            alias_key: &str,
        ) -> PrecompileAttempt {
            self.seal_gpl_calls.lock().unwrap().push(alias_key.to_owned());
            let (_code, read) = self.read_compiled_code(job);
            if !read || self.untranslated_keys.contains(job.key()) {
                return PrecompileAttempt::Untranslated;
            }
            let want = sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Gpl, job.shaders(), graphics, quad);
            if self.fail_keys.contains(job.key()) || (self.fail_gs && want.rects) {
                return PrecompileAttempt::Failed;
            }
            let mode = self.cache_mode();
            let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&self.caps);
            let alias = sidecar::alias_of_pending(alias_key, job.shaders(), Some(graphics), quad, mode);
            let pre_alias = sidecar::PreRastRequestKey::of(job.shaders(), graphics, &self.caps)
                .map(|pk| sidecar::pre_stage_alias(&pk, mode));
            let frag_alias = want.has_ps
                .then(|| sidecar::FragRequestKey::of(job.shaders(), graphics, quad))
                .flatten()
                .map(|fk| sidecar::frag_stage_alias(&fk, mode));
            let mut keys = Vec::new();
            let mut compiled = false;
            let pre_key = pre_alias.and_then(|a| self.stored_alias_keys(&a)).and_then(|k| k.first().copied());
            match pre_key {
                Some(k) => keys.push(k),
                None => {
                    self.stored_binaries.lock().unwrap().insert(alias);
                    if let Some(a) = pre_alias {
                        self.aliases.lock().unwrap().insert(a, vec![alias]);
                    }
                    keys.push(alias);
                    compiled = true;
                }
            }
            if want.has_ps {
                let frag_key = frag_alias.and_then(|a| self.stored_alias_keys(&a)).and_then(|k| k.first().copied());
                match frag_key {
                    Some(k) => keys.push(k),
                    None => {
                        self.stored_binaries.lock().unwrap().insert(alias);
                        if let Some(a) = frag_alias {
                            self.aliases.lock().unwrap().insert(a, vec![alias]);
                        }
                        keys.push(alias);
                        compiled = true;
                    }
                }
            }
            if self.binary_active && !self.skip_primary_bind {
                if self.translate_on_seal {
                    let dual_src = super::ps_uses_dual_src(&graphics.blend, &graphics.targets);
                    for s in job.shaders() {
                        let _ = s.ps_translated(quad && s.stage == "pixel", s.stage == "pixel" && dual_src);
                    }
                }
                let ids = super::ready_graphics_ids(job.shaders(), graphics, quad, sidecar::AliasKind::Gpl, &icaps, mode);
                let realized = sidecar::PipelineSidecar {
                    rects: want.rects && !self.realize_without_gs,
                    ..realized_sidecar(&want, ids)
                };
                let sc = sidecar::encode_bound(&alias, &realized, &keys);
                self.aliases.lock().unwrap().insert(alias, keys.clone());
                self.sidecars.lock().unwrap().insert(alias, sc);
            }
            let outcome = if compiled { PrecompileOutcome::Compiled } else { PrecompileOutcome::AlreadyStored };
            PrecompileAttempt::Ok(PrecompileResult {
                outcome,
                binary_key: self.binary_active.then_some(keys[0]),
                alias_bound: self.binary_active && !self.skip_primary_bind,
            })
        }

        fn precompile_monolithic(
            &self,
            job: &Pending,
            graphics: &GraphicsState,
            quad: bool,
            alias_key: &str,
            mono_alias: &[u8; 32],
        ) -> PrecompileAttempt {
            self.mono_calls.lock().unwrap().push((alias_key.to_owned(), quad));
            let (_code, read) = self.read_compiled_code(job);
            if !read || self.untranslated_keys.contains(job.key()) {
                return PrecompileAttempt::Untranslated;
            }
            let gpl = self.caps.graphics_pipeline_library;
            let mono_want = sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Monolithic, job.shaders(), graphics, quad);
            if self.fail_keys.contains(job.key()) || (self.fail_gs && mono_want.rects) {
                return PrecompileAttempt::Failed;
            }
            let alias = sidecar::alias_of_pending(alias_key, job.shaders(), Some(graphics), quad, self.cache_mode());
            let outcome = if self.stored_binaries.lock().unwrap().insert(*mono_alias) {
                PrecompileOutcome::Compiled
            } else {
                PrecompileOutcome::AlreadyStored
            };
            if self.binary_active {
                let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&self.caps);
                let realize = |kind, target: &[u8; 32]| {
                    let want = sidecar::ExpectedStageIdentity { kind, ..mono_want };
                    let ids = super::ready_graphics_ids(job.shaders(), graphics, quad, kind, &icaps, self.cache_mode());
                    let realized = sidecar::PipelineSidecar {
                        rects: want.rects && !self.realize_without_gs,
                        ..realized_sidecar(&want, ids)
                    };
                    let keys = vec![*mono_alias; if kind == sidecar::AliasKind::Gpl && want.has_ps { 2 } else { 1 }];
                    let sc = sidecar::encode_bound(target, &realized, &keys);
                    (keys, sc)
                };
                let mut map = self.aliases.lock().unwrap();
                let mut smap = self.sidecars.lock().unwrap();
                if !gpl {
                    let (keys, sc) = realize(sidecar::AliasKind::Monolithic, &alias);
                    map.insert(alias, keys);
                    smap.insert(alias, sc);
                } else if !self.skip_primary_bind {
                    let (gpl_keys, gpl_sc) = realize(sidecar::AliasKind::Gpl, &alias);
                    map.insert(alias, gpl_keys);
                    smap.insert(alias, gpl_sc);
                }
                let (mono_keys, mono_sc) = realize(sidecar::AliasKind::Monolithic, mono_alias);
                map.insert(*mono_alias, mono_keys);
                smap.insert(*mono_alias, mono_sc);
            }
            PrecompileAttempt::Ok(PrecompileResult {
                outcome,
                binary_key: self.binary_active.then_some(*mono_alias),
                alias_bound: self.binary_active,
            })
        }

        fn precompile_monolithic_only(
            &self,
            job: &Pending,
            graphics: &GraphicsState,
            quad: bool,
            alias_key: &str,
            mono_alias: &[u8; 32],
        ) -> PrecompileAttempt {
            self.mono_calls.lock().unwrap().push((alias_key.to_owned(), quad));
            self.mono_only_calls.lock().unwrap().push((alias_key.to_owned(), quad));
            let (_code, read) = self.read_compiled_code(job);
            if !read || self.untranslated_keys.contains(job.key()) {
                return PrecompileAttempt::Untranslated;
            }
            let gpl = self.caps.graphics_pipeline_library;
            let mono_want = sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Monolithic, job.shaders(), graphics, quad);
            if self.fail_keys.contains(job.key()) || (self.fail_gs && mono_want.rects) {
                return PrecompileAttempt::Failed;
            }
            let alias = sidecar::alias_of_pending(alias_key, job.shaders(), Some(graphics), quad, self.cache_mode());
            let outcome = if self.stored_binaries.lock().unwrap().insert(*mono_alias) {
                PrecompileOutcome::Compiled
            } else {
                PrecompileOutcome::AlreadyStored
            };
            if self.binary_active {
                let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&self.caps);
                let realize = |target: &[u8; 32]| {
                    let ids = super::ready_graphics_ids(job.shaders(), graphics, quad, sidecar::AliasKind::Monolithic, &icaps, self.cache_mode());
                    let realized = sidecar::PipelineSidecar {
                        rects: mono_want.rects && !self.realize_without_gs,
                        ..realized_sidecar(&mono_want, ids)
                    };
                    let keys = vec![*mono_alias];
                    let sc = sidecar::encode_bound(target, &realized, &keys);
                    (keys, sc)
                };
                let mut map = self.aliases.lock().unwrap();
                let mut smap = self.sidecars.lock().unwrap();
                if !gpl {
                    let (keys, sc) = realize(&alias);
                    map.insert(alias, keys);
                    smap.insert(alias, sc);
                }
                let (mono_keys, mono_sc) = realize(mono_alias);
                map.insert(*mono_alias, mono_keys);
                smap.insert(*mono_alias, mono_sc);
            }
            PrecompileAttempt::Ok(PrecompileResult {
                outcome,
                binary_key: self.binary_active.then_some(*mono_alias),
                alias_bound: self.binary_active,
            })
        }

        fn trim_libraries(&self) {
            self.trim_calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The compute pipeline `job` as the next start loads it, whose process has not tried its program yet: a made-up one does not translate, and that is known from its first compile on.
    fn at_the_next_start(job: &Pending) -> Arc<Pending> {
        let shaders = job.shaders().iter().map(|shader| test_shader("compute", &shader.hash)).collect();
        Arc::new(crate::pipeline::interface::tests::pending(shaders, None))
    }

    #[test]
    fn prepare_catalog_blocks_only_drawn_and_dispatched_and_preserves_warm_skips() {
        let cs = |hash| Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", hash)], None));
        let dispatched = cs("requested_cs");
        let unseen = cs("unused_cs");
        let gfx = |vs, ps| test_gfx(&test_shader("vertex", vs), Some(&test_shader("pixel", ps)), 1);
        let drawn = gfx("requested_vs", "requested_ps");
        let unused = gfx("unused_vs", "unused_ps");
        let jobs = |dispatched: &Arc<Pending>| vec![unseen.clone(), drawn.clone(), unused.clone(), dispatched.clone(), dispatched.clone()];
        let used = HashSet::from([drawn.key().to_owned(), dispatched.key().to_owned()]);
        let backend = FakeBackend::gpl();
        let opts = PrepareOptions { threads: Some(2), ..Default::default() };
        let run = |dispatched| super::prepare_catalog(
            &backend, jobs(dispatched), &used, &HashSet::new(), &opts, GplPrewarmScope::BoundedStartup,
        );
        let cold = run(&dispatched);
        assert_eq!((cold.compute_compiled, cold.pre_rast_compiled, cold.frag_compiled, cold.drawn_compiled, cold.drawn_aliased), (1, 1, 1, 0, 1));
        assert_eq!(cold.failed, 0);
        assert_eq!(*backend.compute_calls.lock().unwrap(), [dispatched.key()]);
        assert_eq!(*backend.pre_rast_calls.lock().unwrap(), [("requested_vs".to_owned(), false)]);
        assert_eq!(*backend.frag_calls.lock().unwrap(), [Some("requested_ps".to_owned())]);
        assert!(backend.mono_calls.lock().unwrap().is_empty());
        assert_eq!(*backend.seal_gpl_calls.lock().unwrap(), [drawn.key().to_owned()]);
        let warm = run(&at_the_next_start(&dispatched));
        assert_eq!((warm.compute_skipped, warm.pre_rast_skipped, warm.frag_skipped, warm.drawn_skipped), (1, 1, 1, 1));
        assert_eq!(backend.compute_calls.lock().unwrap().len(), 1);
        assert_eq!(backend.pre_rast_calls.lock().unwrap().len(), 1);
        assert_eq!(backend.frag_calls.lock().unwrap().len(), 1);
        assert!(backend.mono_calls.lock().unwrap().is_empty());
        assert_eq!(backend.seal_gpl_calls.lock().unwrap().len(), 1);
    }

    #[test]
    fn prepare_catalog_repairs_a_corrupt_alias_and_recompiles_missing_content() {
        let backend = FakeBackend::new();
        let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "rebind_cs")], None));
        let alias = sidecar::alias_of_pending(cs.key(), cs.shaders(), None, false, backend.cache_mode());
        backend.insert_alias(alias);
        backend.sidecars.lock().unwrap().insert(alias, vec![0]);
        let used = HashSet::from([cs.key().to_owned()]);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let run = || super::prepare_catalog(
            &backend, vec![cs.clone()], &used, &HashSet::new(), &opts, GplPrewarmScope::BoundedStartup,
        );
        let repaired = run();
        assert_eq!((repaired.compute_aliased, repaired.compute_compiled), (1, 0));
        assert_eq!(run().compute_skipped, 1);
        backend.stored_binaries.lock().unwrap().remove(&alias);
        let miss = run();
        assert_eq!((miss.compute_compiled, miss.compute_persisted, miss.compute_skipped), (1, 1, 0));
        assert_eq!(run().compute_skipped, 1);
        assert_eq!(backend.compute_calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn prepare_catalog_bootstraps_missing_empty_malformed_truncated_or_stale_residency() {
        use crate::pipeline::created::residency_keys;
        let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "boot_cs")], None));
        let gfx = test_gfx(&test_shader("vertex", "boot_vs"), Some(&test_shader("pixel", "boot_ps")), 1);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let run = |used| super::prepare_catalog(
            &FakeBackend::gpl(), vec![gfx.clone(), cs.clone()], &used, &HashSet::new(),
            &opts, GplPrewarmScope::BoundedStartup,
        );
        for keys in [
            HashSet::new(),
            residency_keys(b""),
            residency_keys(b"junk\n\xff\n"),
            residency_keys(&cs.key().as_bytes()[..31]),
            HashSet::from(["0".repeat(32)]),
        ] {
            let report = run(keys);
            assert_eq!((report.compute_compiled, report.libs_compiled(), report.drawn_total), (1, 2, 0));
        }
        let partial = format!("bad\n{}\r\n{}", gfx.key(), &cs.key()[..17]);
        let report = run(residency_keys(partial.as_bytes()));
        assert_eq!((report.compute_total, report.libs_compiled(), report.drawn_compiled, report.drawn_aliased), (0, 2, 0, 1));
    }

    #[test]
    fn prepare_full_corpus_keeps_unseen_stages_and_bounded_startup_includes_bakes() {
        let used_cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "used_cs")], None));
        let unseen_cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "unseen_cs")], None));
        let bake_ps = test_shader("pixel", crate::draw::BAKE_PIXEL_SHADERS[0]);
        let bake = test_gfx(&test_shader("vertex", "bake_vs"), Some(&bake_ps), 1);
        let unseen = test_gfx(&test_shader("vertex", "cold_vs"), Some(&test_shader("pixel", "cold_ps")), 1);
        let used = HashSet::from([used_cs.key().to_owned()]);
        let jobs = vec![used_cs, unseen_cs, bake.clone(), unseen];
        let run = |scope| {
            let backend = FakeBackend::gpl();
            let report = super::prepare_catalog(
                &backend, jobs.clone(), &used, &HashSet::new(), &PrepareOptions::default(), scope,
            );
            assert_eq!(report.failed, 0);
            (report, backend)
        };
        let (full, _) = run(GplPrewarmScope::FullCorpus);
        assert_eq!((full.compute_compiled, full.pre_rast_compiled, full.frag_compiled), (2, 2, 2));
        let (bounded, backend) = run(GplPrewarmScope::BoundedStartup);
        assert_eq!((bounded.compute_compiled, bounded.pre_rast_compiled, bounded.frag_compiled), (1, 1, 1));
        assert!(backend.mono_calls.lock().unwrap().is_empty());
        assert_eq!(*backend.seal_gpl_calls.lock().unwrap(), [bake.key().to_owned()]);
        assert_eq!(*backend.frag_calls.lock().unwrap(), [Some(bake_ps.hash.clone())]);
    }

    #[test]

    fn listed_jobs_matches_boot_queue() {
        if !crate::pipeline::interface::tests::alone_in_a_run("pipeline::prepare::tests::listed_jobs_matches_boot_queue") {
            return;
        }
        let cs_bytes = b"prepare_listed_boot_cs_container_01";
        let vs_bytes = b"prepare_listed_boot_vs_container_01";
        let ps_bytes = b"prepare_listed_boot_ps_container_01";
        let blob = make_shader_blob(&[cs_bytes, vs_bytes, ps_bytes]);
        let cs_hash = short_hash(cs_bytes);
        let vs_hash = short_hash(vs_bytes);
        let ps_hash = short_hash(ps_bytes);

        let mut g_quad = GraphicsState::default();
        g_quad.targets.num_render_targets = 2;
        let quad_base_key = crate::pipeline::make::key_of(
            [("vertex", vs_hash.as_str()), ("pixel", ps_hash.as_str())].into_iter(),
            Some(&g_quad),
        );
        let with_variant: HashSet<String> = [quad_base_key.clone()].into_iter().collect();

        let entries = || -> Vec<(Vec<(&'static str, String)>, Option<Box<GraphicsState>>)> {
            let mut g_plain = GraphicsState::default();
            g_plain.targets.num_render_targets = 1;
            let mut g_q = GraphicsState::default();
            g_q.targets.num_render_targets = 2;
            vec![
                (vec![("compute", cs_hash.clone())], None),
                (vec![("vertex", vs_hash.clone()), ("pixel", ps_hash.clone())], Some(Box::new(g_plain))),
                (vec![("vertex", vs_hash.clone()), ("pixel", ps_hash.clone())], Some(Box::new(g_q))),
                (vec![("compute", "0000000000000000".to_owned())], None),
            ]
        };

        let batch = collect_listed_jobs(&blob, &with_variant, |emit| {
            for (shaders, g) in entries() {
                emit(&shaders, g);
            }
        });

        let mut stored = crate::pipeline::created::ListedShaders::new(&blob);
        let mut expected_jobs = Vec::new();
        let mut expected_listed = 0u64;
        let mut expected_variants = 0u64;
        let mut expected_missing = 0u64;
        for (entry_shaders, g) in entries() {
            let resolved: Option<Vec<Arc<Shader>>> = entry_shaders
                .iter()
                .map(|(stage, hash)| stored.resolve(stage, hash))
                .collect();
            let Some(shaders) = resolved else {
                expected_missing += 1;
                continue;
            };
            let p = shared(crate::pipeline::interface::tests::pending(shaders, g));
            expected_listed += 1;
            if has_quad_variant(&p, &with_variant) {
                let q = shared(Pending::quad_of(&p));
                expected_jobs.push(p);
                expected_jobs.push(q);
                expected_variants += 1;
            } else {
                expected_jobs.push(p);
            }
        }

        let got_keys: Vec<&str> = batch.jobs.iter().map(|p| p.key()).collect();
        let want_keys: Vec<&str> = expected_jobs.iter().map(|p| p.key()).collect();
        assert_eq!(got_keys, want_keys);
        assert_eq!(batch.listed, expected_listed);
        assert_eq!(batch.variants, expected_variants);
        assert_eq!(batch.without_shader, expected_missing);
        assert_eq!(batch.jobs.len(), 4);
        assert!(batch.jobs[0].is_compute());
        assert!(!batch.jobs[2].is_quad());
        assert!(batch.jobs[3].is_quad());
        assert_eq!(batch.jobs[3].base_key(), Some(quad_base_key.as_str()));
    }

    #[test]
    fn prepare_pipelines_compiles_single_stages_separately_and_skips_on_resume() {
        let cs_cached = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "prep_cs_cached")], None));
        let cs_fresh = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "prep_cs_fresh")], None));
        let cs_fail = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "prep_cs_fail")], None));

        let vs1 = translated_shader("vertex", "prep_vs_1", vec![], vec![semantic("TEXCOORD", 0, 0, 1, false)], SpirvCapabilities::default());
        let vs2 = translated_shader("vertex", "prep_vs_2", vec![], vec![semantic("TEXCOORD", 0, 0, 1, false)], SpirvCapabilities::default());
        let ps1 = translated_shader("pixel", "prep_ps_1", vec![semantic("TEXCOORD", 0, 0, 2, false)], vec![], SpirvCapabilities::default());
        let ps2 = translated_shader("pixel", "prep_ps_2", vec![semantic("TEXCOORD", 0, 0, 3, false)], vec![], SpirvCapabilities::default());

        let g1 = test_gfx(&vs1, Some(&ps1), 1);
        let g1_dup = test_gfx(&vs1, Some(&ps1), 2);
        let g1_quad = Arc::new(Pending::quad_of(&g1));
        let g2 = test_gfx(&vs2, Some(&ps1), 1);
        let g3 = test_gfx(&vs2, Some(&ps2), 1);

        let mut backend = FakeBackend::gpl();
        let mode = backend.cache_mode();
        backend.insert_alias(sidecar::alias_of_pending(cs_cached.key(), cs_cached.shaders(), None, false, mode));
        backend.fail_keys.insert(cs_fail.key().to_owned());

        let drawn: HashSet<String> = [g1.key().to_owned()].into_iter().collect();
        let quads: HashSet<String> = [g1.key().to_owned()].into_iter().collect();
        let opts = PrepareOptions {
            threads: Some(2),
            conservative_variants: true,
            game_dir: None,
            ..Default::default()
        };

        let jobs = vec![
            Arc::clone(&cs_cached),
            Arc::clone(&cs_fresh),
            Arc::clone(&cs_fresh),
            Arc::clone(&cs_fail),
            Arc::clone(&g1),
            Arc::clone(&g1_dup),
            Arc::clone(&g1_quad),
            Arc::clone(&g2),
            Arc::clone(&g3),
        ];

        let report1 = prepare_pipelines_with(&backend, jobs, &drawn, &quads, &opts);
        assert_eq!(
            report1,
            PrepareReport {
                compute_total: 3,
                compute_compiled: 1,
                compute_persisted: 1,
                compute_aliased: 0,
                compute_skipped: 1,
                pre_rast_total: 4,
                pre_rast_compiled: 4,
                pre_rast_persisted: 4,
                pre_rast_aliased: 0,
                pre_rast_skipped: 0,
                frag_total: 3,
                frag_compiled: 3,
                frag_persisted: 3,
                frag_aliased: 0,
                frag_skipped: 0,
                drawn_total: 2,
                drawn_compiled: 1,
                drawn_persisted: 1,
                drawn_aliased: 1,
                drawn_skipped: 0,
                failed: 1,
                untranslated: 0,
                ..PrepareReport::default()
            }
        );
        assert!(!report1.is_complete(), "a failed compute job leaves the run incomplete");
        assert_eq!(report1.libs_total(), 7);
        assert_eq!(report1.libs_compiled(), 7);
        assert_eq!(report1.libs_persisted(), 7);
        assert_eq!(report1.libs_aliased(), 0);
        assert_eq!(report1.libs_skipped(), 0);

        let pre_calls = backend.pre_rast_calls.lock().unwrap().clone();
        assert_eq!(pre_calls.len(), 4);
        assert_eq!(pre_calls.iter().filter(|(_, cons)| *cons).count(), 2);
        assert_eq!(pre_calls.iter().filter(|(_, cons)| !*cons).count(), 2);

        let frag_calls = backend.frag_calls.lock().unwrap().clone();
        assert_eq!(frag_calls.len(), 3, "pre-translation FragRequestKey separates vs1+ps1, vs2+ps1, vs2+ps2");

        assert!(backend.has_alias(&sidecar::frag_ps_alias(Some(&name_of_ps("prep_ps_1")), mode)));
        assert!(backend.has_alias(&sidecar::frag_ps_alias(Some(&name_of_ps("prep_ps_2")), mode)));
        assert!(backend.has_alias(&sidecar::alias_of_pending(g1.key(), g1.shaders(), g1.effective_graphics(), false, mode)));
        assert!(!backend.has_alias(&sidecar::alias_of_pending(&format!("{}:mono", g1.key()), g1.shaders(), g1.effective_graphics(), false, mode)));
        assert!(backend.has_alias(&sidecar::alias_of_pending(g1_quad.key(), g1_quad.shaders(), g1_quad.effective_graphics(), true, mode)));
        assert!(backend.has_alias(&sidecar::alias_of_pending(&format!("{}:mono", g1_quad.key()), g1_quad.shaders(), g1_quad.effective_graphics(), true, mode)));

        let compute_calls_run1 = backend.compute_calls.lock().unwrap().len();
        let mono_calls_run1 = backend.mono_calls.lock().unwrap().len();
        let bind_calls_run1 = backend.bind_keys_calls.load(Ordering::Relaxed);

        let resume_jobs = vec![
            at_the_next_start(&cs_cached),
            at_the_next_start(&cs_fresh),
            Arc::clone(&g1),
            Arc::clone(&g1_dup),
            Arc::clone(&g1_quad),
            Arc::clone(&g2),
            Arc::clone(&g3),
        ];
        let report2 = prepare_pipelines_with(&backend, resume_jobs, &drawn, &quads, &opts);
        assert_eq!(
            report2,
            PrepareReport {
                compute_total: 2,
                compute_compiled: 0,
                compute_persisted: 0,
                compute_aliased: 0,
                compute_skipped: 2,
                pre_rast_total: 4,
                pre_rast_compiled: 0,
                pre_rast_persisted: 0,
                pre_rast_aliased: 0,
                pre_rast_skipped: 4,
                frag_total: 3,
                frag_compiled: 0,
                frag_persisted: 0,
                frag_aliased: 0,
                frag_skipped: 3,
                drawn_total: 2,
                drawn_compiled: 0,
                drawn_persisted: 0,
                drawn_aliased: 0,
                drawn_skipped: 2,
                failed: 0,
                untranslated: 0,
                ..PrepareReport::default()
            }
        );
        assert!(report2.is_complete());
        assert_eq!(backend.compute_calls.lock().unwrap().len(), compute_calls_run1);
        assert_eq!(backend.pre_rast_calls.lock().unwrap().len(), 4);
        assert_eq!(backend.frag_calls.lock().unwrap().len(), 3);
        assert_eq!(backend.mono_calls.lock().unwrap().len(), mono_calls_run1);
        assert_eq!(backend.bind_keys_calls.load(Ordering::Relaxed), bind_calls_run1);
        assert_eq!(backend.trim_calls.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn stage_dedup_collapses_dynamic_and_unrelated_state_but_keeps_linked_and_sample_shaded_variants() {
        let vs1 = translated_shader("vertex", "dedup_vs_1", vec![], vec![semantic("TEXCOORD", 0, 0, 1, false)], SpirvCapabilities::default());
        let vs2 = translated_shader("vertex", "dedup_vs_2", vec![], vec![semantic("TEXCOORD", 0, 0, 1, false)], SpirvCapabilities::default());
        let ms_reloc = translated_shader("mesh", "dedup_ms_reloc", vec![], vec![semantic("TEXCOORD", 0, 2, 1, true)], SpirvCapabilities::default());
        let ps_plain = translated_shader("pixel", "dedup_ps_plain", vec![semantic("TEXCOORD", 0, 0, 4, false)], vec![], SpirvCapabilities::default());
        let ps_sample = translated_shader(
            "pixel",
            "dedup_ps_sample",
            vec![semantic("TEXCOORD", 0, 0, 5, false)],
            vec![],
            SpirvCapabilities(SpirvCapabilities::SAMPLE_RATE),
        );

        let mut g_base = GraphicsState::default();
        g_base.topology = 3;
        g_base.rasterizer.fill_mode = 3;
        g_base.rasterizer.cull_mode = 3;
        g_base.rasterizer.depth_clip_enable = 1;
        g_base.depth_format = DxgiFormat(40);
        g_base.targets.num_render_targets = 1;
        g_base.targets.rt_formats[0] = DxgiFormat(28);

        let mut g_dyn = g_base.clone();
        g_dyn.rasterizer.fill_mode = 2;
        g_dyn.rasterizer.cull_mode = 2;
        g_dyn.rasterizer.depth_clip_enable = 0;
        g_dyn.depth_format = DxgiFormat(45);
        g_dyn.targets.num_render_targets = 3;
        g_dyn.targets.rt_formats[1] = DxgiFormat(10);
        g_dyn.samples.count = 4;
        g_dyn.sample_mask = 0x5;
        g_dyn.blend.alpha_to_coverage_enable = 1;

        let jobs = vec![
            test_gfx_with(&vs1, Some(&ps_plain), g_base.clone()),
            test_gfx_with(&vs1, Some(&ps_plain), g_dyn.clone()),
            test_gfx_with(&vs2, Some(&ps_plain), g_dyn.clone()),
            test_gfx_with(&ms_reloc, Some(&ps_plain), g_base.clone()),
            test_gfx_with(&vs1, Some(&ps_sample), g_base.clone()),
            test_gfx_with(&vs1, Some(&ps_sample), g_dyn.clone()),
            test_gfx_with(&vs1, None, g_base.clone()),
            test_gfx_with(&vs2, None, g_dyn.clone()),
        ];

        let backend = FakeBackend::gpl();
        let opts = PrepareOptions { threads: Some(2), conservative_variants: false, game_dir: None, ..Default::default() };
        let report = prepare_pipelines_with(&backend, jobs, &HashSet::new(), &HashSet::new(), &opts);

        assert_eq!(report.pre_rast_total, 3, "only vs1, vs2, ms_reloc under EDS3");
        assert_eq!(report.frag_total, 7, "distinct pre-translation (stage0, ps, ms) pairs + 1 collapsed depth-only");
        assert_eq!(report.pre_rast_compiled, 3);
        assert_eq!(report.frag_compiled, 6, "the depth-only fragment library has no binary to compile");
        assert_eq!(report.frag_skipped, 1);
        let mode = backend.cache_mode();
        assert!(backend.has_alias(&sidecar::frag_ps_alias(Some(&name_of_ps("dedup_ps_plain")), mode)));
        assert!(backend.has_alias(&sidecar::frag_ps_alias(Some(&name_of_ps("dedup_ps_sample")), mode)));
        assert!(!backend.has_alias(&sidecar::frag_ps_alias(None, mode)));
    }

    #[test]
    fn prepare_pipelines_counts_store_contains_hits_as_aliased() {
        let vs1 = translated_shader("vertex", "hit_vs_1", vec![], vec![], SpirvCapabilities::default());
        let ps1 = translated_shader("pixel", "hit_ps_1", vec![], vec![], SpirvCapabilities::default());
        let g1 = test_gfx(&vs1, Some(&ps1), 1);

        let backend = FakeBackend::gpl();
        let mode = backend.cache_mode();
        let pre_key = sidecar::PreRastRequestKey::of(
            g1.shaders(),
            g1.effective_graphics().unwrap(),
            &backend.caps,
        )
        .unwrap();
        let frag_key = sidecar::FragRequestKey::of(
            g1.shaders(),
            g1.effective_graphics().unwrap(),
            false,
        )
        .unwrap();
        backend.insert_stored_binary(sidecar::pre_stage_alias(&pre_key, mode));
        backend.insert_stored_binary(sidecar::frag_stage_alias(&frag_key, mode));

        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };
        let report = prepare_pipelines_with(&backend, vec![g1], &HashSet::new(), &HashSet::new(), &opts);
        assert_eq!(report.pre_rast_total, 1);
        assert_eq!(report.pre_rast_compiled, 0);
        assert_eq!(report.pre_rast_persisted, 0);
        assert_eq!(report.pre_rast_aliased, 1);
        assert_eq!(report.pre_rast_skipped, 0);
        assert_eq!(report.frag_total, 1);
        assert_eq!(report.frag_compiled, 0);
        assert_eq!(report.frag_persisted, 0);
        assert_eq!(report.frag_aliased, 1);
        assert_eq!(report.frag_skipped, 0);
    }

    #[test]
    fn prepare_pipelines_separates_compiled_persisted_aliased_and_skipped() {
        let cs_compiled_only = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "sep_cs_no_key")], None));
        let cs_persisted = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "sep_cs_persisted")], None));
        let cs_aliased = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "sep_cs_aliased")], None));
        let cs_skipped = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "sep_cs_skipped")], None));

        let vs1 = translated_shader("vertex", "sep_vs_1", vec![], vec![semantic("TEXCOORD", 0, 0, 1, false)], SpirvCapabilities::default());
        let ps_sample = translated_shader(
            "pixel",
            "sep_ps_dup",
            vec![semantic("TEXCOORD", 0, 0, 2, false)],
            vec![],
            SpirvCapabilities(SpirvCapabilities::SAMPLE_RATE),
        );
        let mut g_1x = GraphicsState::default();
        g_1x.topology = 3;
        g_1x.samples.count = 1;
        let mut g_4x = g_1x.clone();
        g_4x.samples.count = 4;

        let mut backend = FakeBackend::gpl();
        let mode = backend.cache_mode();
        backend.omit_binary_key.insert(cs_compiled_only.key().to_owned());
        backend.insert_stored_binary(sidecar::alias_of_pending(cs_aliased.key(), cs_aliased.shaders(), None, false, mode));
        backend.insert_alias(sidecar::alias_of_pending(cs_skipped.key(), cs_skipped.shaders(), None, false, mode));
        let shared_frag_key = [0xABu8; 32];
        backend
            .frag_key_override
            .lock()
            .unwrap()
            .insert(Some("sep_ps_dup".to_owned()), shared_frag_key);

        let jobs = vec![
            Arc::clone(&cs_compiled_only),
            Arc::clone(&cs_persisted),
            Arc::clone(&cs_aliased),
            Arc::clone(&cs_skipped),
            test_gfx_with(&vs1, Some(&ps_sample), g_1x),
            test_gfx_with(&vs1, Some(&ps_sample), g_4x),
        ];
        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };
        let report = prepare_pipelines_with(&backend, jobs, &HashSet::new(), &HashSet::new(), &opts);

        assert_eq!(report.compute_total, 4);
        assert_eq!(report.compute_compiled, 1, "a compile that persisted no binary is not credited");
        assert_eq!(report.compute_persisted, 1);
        assert_eq!(report.compute_aliased, 1);
        assert_eq!(report.compute_skipped, 1);
        assert_eq!((report.reopen_failures, report.failed), (1, 1), "its alias never reopens: {report:?}");
        assert!(!report.is_complete());

        assert_eq!(report.frag_total, 2);
        assert_eq!(report.frag_compiled, 1);
        assert_eq!(report.frag_persisted, 1);
        assert_eq!(report.frag_aliased, 1);
        assert_eq!(report.frag_skipped, 0);

        let ps_alias = sidecar::frag_ps_alias(Some(&name_of_ps("sep_ps_dup")), mode);
        assert_eq!(backend.alias_keys(&ps_alias), Some(vec![shared_frag_key]));
    }

    #[test]
    fn prepare_options_default_disables_conservative_variants() {
        let default_opts = PrepareOptions::default();
        assert!(!default_opts.conservative_variants);

        let vs1 = translated_shader("vertex", "cons_vs_1", vec![], vec![], SpirvCapabilities::default());
        let vs2 = translated_shader("vertex", "cons_vs_2", vec![], vec![], SpirvCapabilities::default());
        let ps1 = translated_shader("pixel", "cons_ps_1", vec![], vec![], SpirvCapabilities::default());
        let jobs = vec![test_gfx(&vs1, Some(&ps1), 1), test_gfx(&vs2, Some(&ps1), 1)];

        let backend_default = FakeBackend::gpl();
        let report_default = prepare_pipelines_with(&backend_default, jobs.clone(), &HashSet::new(), &HashSet::new(), &default_opts);

        let backend_cons = FakeBackend::gpl();
        let cons_opts = PrepareOptions {
            conservative_variants: true,
            ..PrepareOptions::default()
        };
        let report_cons = prepare_pipelines_with(&backend_cons, jobs, &HashSet::new(), &HashSet::new(), &cons_opts);

        assert_eq!(report_default.pre_rast_total, 2);
        assert_eq!(report_cons.pre_rast_total, 4);
        assert_eq!(report_default.pre_rast_total * 2, report_cons.pre_rast_total);
    }

    #[test]
    fn claim_progress_line_fires_once_per_interval() {
        let last = AtomicU64::new(0);
        let claims: Vec<bool> = [500, 1_999, 2_000, 2_500, 4_100, 4_200]
            .into_iter()
            .map(|ms| super::claim_progress_line(&last, ms, super::PROGRESS_INTERVAL_MS))
            .collect();
        assert_eq!(claims, [false, false, true, false, true, false]);
        assert_eq!(last.load(Ordering::Relaxed), 4_100);
        assert_eq!(super::PROGRESS_INTERVAL_MS, 2_000);
    }

    #[test]
    fn run_phase_logs_the_total_last_even_when_a_worker_stalls_after_claiming() {
        for threads in [1, 4] {
            let items: Vec<usize> = (0..8).collect();
            let lines = Mutex::new(Vec::new());
            let panicked = super::run_phase_with("test-order", &items, threads, 0, |_| ("test", &[]), &|&item| {
                if item == 3 {
                    panic!("simulated worker panic");
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }, &|done, _| {
                if done == 1 {
                    std::thread::sleep(std::time::Duration::from_millis(150));
                }
                lines.lock().unwrap().push(done);
            });
            assert_eq!(panicked, 1);
            let lines = lines.into_inner().unwrap();
            assert_eq!(lines.first(), Some(&0), "threads={threads}: {lines:?}");
            assert_eq!(lines.last(), Some(&items.len()), "threads={threads}: {lines:?}");
            assert_eq!(lines.iter().filter(|&&d| d == items.len()).count(), 1, "threads={threads}: {lines:?}");
        }
    }

    #[test]
    fn run_phase_timed_bytes_tracks_container_bytes_to_total() {
        for threads in [1, 4] {
            let items: Vec<u64> = vec![1_000, 100, 10];
            let lines = Mutex::new(Vec::new());
            let panicked = super::run_phase_timed_bytes(
                "test-bytes",
                &items,
                threads,
                0,
                |&b| b,
                |_| ("test", &[]),
                &|_, _| {},
                &|done, done_bytes, _| lines.lock().unwrap().push((done, done_bytes)),
            );
            assert_eq!(panicked, 0);
            let lines = lines.into_inner().unwrap();
            assert_eq!(lines.first(), Some(&(0, 0)), "threads={threads}: {lines:?}");
            assert_eq!(lines.last(), Some(&(3, 1_110)), "threads={threads}: {lines:?}");
            for pair in lines.windows(2) {
                assert!(pair[0].1 <= pair[1].1, "done_bytes regressed: {lines:?}");
            }
        }
    }

    #[test]
    fn claim_progress_line_grants_a_contended_slot_to_one_worker() {
        let last = AtomicU64::new(0);
        let winners = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let (last, winners) = (&last, &winners);
                scope.spawn(move || {
                    if super::claim_progress_line(last, 2_500, super::PROGRESS_INTERVAL_MS) {
                        winners.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(winners.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn run_phase_isolates_item_panics_and_continues_remaining_items() {
        let items = [0usize, 1, 2, 3, 4];
        let visited = Mutex::new(Vec::new());
        let panicked = run_phase("test-panic", &items, 2, |_| ("test", &[]), &|&item| {
            if item == 2 {
                panic!("simulated worker panic");
            }
            visited.lock().unwrap().push(item);
        });
        assert_eq!(panicked, 1);
        let mut seen = visited.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 3, 4]);
    }

    /// Runs items `0..count` the way the compute phase does: admitted by index and weight, then `work(idx, weight)`.
    fn weighted_phase(
        count: usize,
        budget: u64,
        threads: usize,
        weigh: &(dyn Fn(usize) -> u64 + Sync),
        work: &(impl Fn(usize, u64) + Sync),
    ) -> usize {
        let gate = super::WeightGate::new(budget);
        let items: Vec<usize> = (0..count).collect();
        run_phase("test-weighted", &items, threads, |_| ("test", &[]), &|&idx| {
            let permit = gate.admit(idx, || weigh(idx));
            work(idx, permit.weight);
        })
    }

    #[test]
    fn weight_gate_never_exceeds_the_budget_except_for_a_solo_oversize_item() {
        let weights = [500u64, 60, 50, 40, 30, 30, 20, 10, 10, 10, 90, 70, 500, 25];
        let running = AtomicU64::new(0);
        let violations = Mutex::new(Vec::new());
        let panicked = weighted_phase(weights.len(), 100, 6, &|i| weights[i], &|_, w| {
            let now = running.fetch_add(w, Ordering::SeqCst) + w;
            if now > 100 && now != w {
                violations.lock().unwrap().push((w, now));
            }
            std::thread::sleep(std::time::Duration::from_millis(4));
            running.fetch_sub(w, Ordering::SeqCst);
        });
        assert_eq!(panicked, 0);
        assert_eq!(violations.into_inner().unwrap(), Vec::<(u64, u64)>::new());
        within_deadline(|| {
            let gate = super::WeightGate::new(100);
            let small = [60, 30, 10].map(|w| gate.admit(100 - w as usize, || w));
            assert_eq!(small.map(|p| p.active), [1, 2, 3], "items that fit together hold their permits at once");
        });
    }

    /// The gate orders what waits in it, so all eight wait before the first place is free, queued in another order than their own.
    #[test]
    fn weight_gate_admits_in_item_order_and_runs_an_item_over_any_budget() {
        within_deadline(|| {
            for budget in [10u64, 0] {
                let gate = super::WeightGate::new(budget);
                let gate = &gate;
                let order = Mutex::new(Vec::new());
                let first = gate.admit(0, || 10);
                std::thread::scope(|scope| {
                    for idx in [5, 2, 8, 1, 7, 4, 6, 3] {
                        let order = &order;
                        scope.spawn(move || {
                            let _permit = gate.admit(idx, || 10);
                            order.lock().unwrap().push(idx);
                        });
                        wait_queued(gate, idx);
                    }
                    assert_eq!(gate.lock().queued.len(), 8, "budget={budget}: all wait for item 0");
                    drop(first);
                });
                assert_eq!(order.into_inner().unwrap(), (1..9).collect::<Vec<_>>(), "budget={budget}");
            }
        });
    }

    #[test]
    fn weight_gate_survives_panics_in_work_and_in_weighing() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let weigh_calls = std::sync::atomic::AtomicUsize::new(0);
            let ran_mixed = std::sync::atomic::AtomicUsize::new(0);
            let weigh = |i: usize| {
                weigh_calls.fetch_add(1, Ordering::SeqCst);
                if i == 5 {
                    panic!("injected weigh panic");
                }
                40
            };
            let mixed = weighted_phase(10, 100, 4, &weigh, &|i, _| {
                if i == 2 {
                    panic!("injected work panic");
                }
                ran_mixed.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(2));
            });
            let _ = tx.send((mixed, ran_mixed.load(Ordering::SeqCst), weigh_calls.load(Ordering::SeqCst)));
        });
        let (mixed, ran_mixed, weigh_calls) =
            rx.recv_timeout(std::time::Duration::from_secs(30)).expect("weighted phase deadlocked after a panic");
        assert_eq!(mixed, 2, "one work panic and one weigh panic");
        assert_eq!(ran_mixed, 8);
        assert_eq!(weigh_calls, 10);
    }

    #[test]
    fn mem_available_is_read_from_meminfo_and_limits_the_phase() {
        let meminfo = "MemTotal:       64955240 kB\nMemFree:        20000000 kB\nMemAvailable:   25775760 kB\nBuffers: 1 kB\n";
        assert_eq!(super::parse_mem_available_bytes(meminfo), Some(25_775_760 * 1024));
        assert_eq!(super::parse_mem_available_bytes("MemTotal: 1 kB\n"), None);
        assert_eq!(super::parse_mem_available_bytes("MemAvailable: lots kB\n"), None);
        #[cfg(target_os = "linux")]
        assert!(super::Budget::ask().unwrap().bytes() < u64::MAX);
    }

    #[test]
    fn compute_weight_is_the_spirv_size_times_the_rss_factor() {
        let words = vec![0u32; 1000];
        let cs = translated_shader_with_words("compute", "weight_cs", vec![], vec![], SpirvCapabilities::default(), words);
        let job = crate::pipeline::interface::tests::pending(vec![cs], None);
        assert_eq!(super::compute_weight(&job), 4000 * super::RSS_PER_SPIRV_BYTE);
        let empty = translated_shader("compute", "weight_cs_empty", vec![], vec![], SpirvCapabilities::default());
        assert_eq!(super::compute_weight(&crate::pipeline::interface::tests::pending(vec![empty], None)), 0);
        let mut cs = translated_shader("compute", "weight_detached", vec![], vec![], SpirvCapabilities::default());
        let tr = Arc::get_mut(&mut cs).unwrap().translated.get_mut().unwrap().as_mut().unwrap();
        tr.spirv_bytes = Some(crate::pipeline::translate::SpirvBytes::cached(
            vec![0; 4000].into(), false, false, Default::default(), None,
        ));
        cs.let_go_code();
        assert_eq!(super::compute_weight(&crate::pipeline::interface::tests::pending(vec![cs], None)), 4000 * super::RSS_PER_SPIRV_BYTE);
    }

    #[test]
    fn rss_factor_follows_the_v2_giant_calibration() {
        assert_eq!(super::RSS_PER_SPIRV_BYTE, 380);
    }

    /// Runs `scenario` on its own thread and fails instead of hanging when it deadlocks.
    fn within_deadline(scenario: impl FnOnce() + Send + 'static) {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            scenario();
            let _ = tx.send(());
        });
        match rx.recv_timeout(std::time::Duration::from_secs(30)) {
            Ok(()) => handle.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                std::panic::resume_unwind(handle.join().expect_err("scenario ended without finishing"))
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("gate scenario deadlocked"),
        }
    }

    /// Blocks until item `idx` sits in the gate's queue; it must be one that cannot be admitted yet.
    fn wait_queued(gate: &super::WeightGate, idx: usize) {
        let state = gate.lock();
        let _state = gate.changed.wait_while(state, |s| !s.queued.contains_key(&idx)).unwrap_or_else(|e| e.into_inner());
    }

    #[test]
    fn weight_gate_backfills_small_items_past_a_giant_blocked_by_budget() {
        within_deadline(|| {
            let gate = super::WeightGate::with_max_backfills(100, 8);
            let gate = &gate;
            let first = gate.admit(0, || 60);
            assert_eq!(first.active, 1);
            std::thread::scope(|scope| {
                let giant = scope.spawn(move || gate.admit(1, || 90).active);
                wait_queued(gate, 1);
                let small_a = gate.admit(2, || 20);
                let small_b = gate.admit(3, || 20);
                assert_eq!((small_a.active, small_b.active), (2, 3), "backfills run beside the active item");
                {
                    let state = gate.lock();
                    assert_eq!(state.in_use, 100);
                    assert_eq!(state.head_backfills, 2);
                    assert_eq!(state.tracked_head, Some(1));
                    assert!(state.queued.contains_key(&1), "the giant still waits for budget");
                }
                assert!(!giant.is_finished());
                drop((first, small_a, small_b));
                assert_eq!(giant.join().unwrap(), 1, "the giant enters once the gate drains");
            });
            let state = gate.lock();
            assert_eq!((state.in_use, state.active, state.queued.len()), (0, 0, 0));
        });
    }

    #[test]
    fn weight_gate_bounds_backfills_so_the_blocked_head_is_admitted_first() {
        within_deadline(|| {
            let gate = super::WeightGate::with_max_backfills(100, 2);
            let gate = &gate;
            let first = gate.admit(0, || 50);
            std::thread::scope(|scope| {
                let (release_giant, giant_released) = std::sync::mpsc::channel::<()>();
                let giant = scope.spawn(move || {
                    let permit = gate.admit(1, || 90);
                    let active = permit.active;
                    let _ = giant_released.recv();
                    active
                });
                wait_queued(gate, 1);
                let small_a = gate.admit(2, || 10);
                let small_b = gate.admit(3, || 10);
                let late = scope.spawn(move || gate.admit(4, || 10).active);
                wait_queued(gate, 4);
                {
                    let state = gate.lock();
                    assert_eq!(state.in_use, 70, "item 4 fits but the backfill bound is spent");
                    assert_eq!(state.head_backfills, 2);
                    assert!(state.queued.contains_key(&4));
                }
                drop(first);
                assert!(!late.is_finished());
                drop((small_a, small_b));
                assert_eq!(late.join().unwrap(), 2, "item 4 runs only beside the admitted giant");
                let _ = release_giant.send(());
                let giant_active = giant.join().unwrap();
                assert!((1..=2).contains(&giant_active), "the giant entered beside at most the last small item: {giant_active}");
            });
        });
    }

    #[test]
    fn job_clock_separates_gate_wait_from_post_admit_compile_time() {
        within_deadline(|| {
            let gate = super::WeightGate::with_max_backfills(10, 8);
            let gate = &gate;
            let first = gate.admit(0, || 10);
            std::thread::scope(|scope| {
                let waiter = scope.spawn(move || {
                    let clock = super::JobClock::start(2);
                    let permit = gate.admit(1, || 10);
                    let queued_total_us = clock.compile_us();
                    clock.after_admit(&permit);
                    let compile_us = clock.compile_us();
                    (permit.gate_wait_ms, permit.active, clock.gate_wait_ms.get(), clock.active.get(), queued_total_us, compile_us)
                });
                wait_queued(gate, 1);
                std::thread::sleep(std::time::Duration::from_millis(150));
                drop(first);
                let (gate_wait_ms, active, clock_wait_ms, clock_active, queued_total_us, compile_us) = waiter.join().unwrap();
                assert!(gate_wait_ms >= 100, "gate wait {gate_wait_ms} ms");
                assert_eq!(active, 1, "admitted once the first item left");
                assert_eq!((clock_wait_ms, clock_active), (gate_wait_ms, active));
                assert!(queued_total_us >= 100_000, "the item's clock ran through the wait: {queued_total_us} us");
                assert!(compile_us < 100_000, "compile time restarts at admission: {compile_us} us");
            });
        });
    }

    const SPIRV_HEADER: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 16, 0];

    /// A translated shader whose SPIR-V is fresh in the shader cache and cannot be read again (no container).
    pub(super) fn cached_spirv_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        let mut shader =
            translated_shader_with_words(stage, hash, vec![], vec![], SpirvCapabilities::default(), SPIRV_HEADER.to_vec());
        let tr = Arc::get_mut(&mut shader).unwrap().translated.get_mut().unwrap().as_mut().unwrap();
        let bytes: Vec<u8> = SPIRV_HEADER.iter().flat_map(|w| w.to_le_bytes()).collect();
        tr.spirv_bytes =
            Some(crate::pipeline::translate::SpirvBytes::cached(bytes.into(), false, false, Default::default(), None));
        shader
    }

    fn resident(shader: &Shader) -> bool {
        shader.translated_if_ready().is_some_and(|t| t.has_resident_spirv())
    }

    #[test]
    fn compute_weight_lets_go_of_fresh_code_when_a_shader_does_not_translate() {
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = cached_spirv_shader("compute", "a11c0de0weight01");
        let broken = test_shader("compute", "a11c0de0weight02");
        let _ = broken.translated.set(None);
        assert!(resident(&fresh));
        let job = crate::pipeline::interface::tests::pending(vec![Arc::clone(&fresh), broken], None);
        assert_eq!(super::compute_weight(&job), 0);
        assert!(!resident(&fresh), "an unweighable job must not keep its fresh SPIR-V");

        let whole = cached_spirv_shader("compute", "a11c0de0weight03");
        let job = crate::pipeline::interface::tests::pending(vec![Arc::clone(&whole)], None);
        assert_eq!(super::compute_weight(&job), 20 * super::RSS_PER_SPIRV_BYTE);
        assert!(resident(&whole), "a weighed job keeps its code for the compile");
    }

    #[test]
    fn nested_backend_hold_keeps_code_read_under_the_outer_prepare_hold() {
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let cs = cached_spirv_shader("compute", "a11c0de0nested01");
        let t = cs.translated_if_ready().unwrap();
        assert!(super::nested_code_hold().is_some(), "a standalone compile opens its own hold");
        let outer = super::PrepareCodeHold::begin();
        {
            let inner = super::nested_code_hold();
            assert!(inner.is_none(), "a compile inside a prepare item shares the item's hold");
            assert!(t.code(&cs).is_some());
        }
        assert!(t.has_resident_spirv(), "the compile's code must outlive it for the reopen check");
        assert_eq!(t.stage_memo_len(), 0);
        drop(outer);
        assert!(!t.has_resident_spirv(), "the item's hold is the code's last owner");
    }

    #[test]
    fn prepare_reopens_from_held_code_and_leaves_no_memo_or_resident_spirv() {
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let cs = cached_spirv_shader("compute", "a11c0de0hold0c01");
        let vs = cached_spirv_shader("vertex", "a11c0de0hold0e01");
        let ps = cached_spirv_shader("pixel", "a11c0de0hold0f01");
        let cs_job = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&cs)], None));
        let gfx_job = test_gfx(&vs, Some(&ps), 1);
        let drawn: HashSet<String> = [gfx_job.key().to_owned()].into_iter().collect();
        let mut backend = FakeBackend::gpl();
        backend.read_code_stages = &["compute"];
        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };

        let report = prepare_pipelines_with(&backend, vec![cs_job, gfx_job], &drawn, &HashSet::new(), &opts);

        assert_eq!(report.reopen_failures, 0, "{report:?}");
        assert_eq!((report.failed, report.untranslated), (0, 0), "{report:?}");
        assert_eq!(report.compute_compiled, 1, "the compile read the code the warm check had read: {report:?}");
        assert_eq!(report.pre_rast_compiled, 1, "{report:?}");
        assert_eq!(report.frag_compiled, 1, "{report:?}");
        assert_eq!((report.drawn_total, report.drawn_compiled, report.drawn_aliased), (1, 0, 1), "{report:?}");
        let residency = backend.reopen_residency.lock().unwrap().clone();
        assert!(!residency.is_empty(), "the compute reopen probed its alias");
        assert!(residency.iter().all(|&r| r), "the reopen check found the compiled code gone: {residency:?}");
        for s in [&cs, &vs, &ps] {
            let t = s.translated_if_ready().unwrap();
            assert_eq!(t.stage_memo_len(), 0, "{} stage bytecode memoized during prepare", s.stage);
            assert_eq!(t.pixel_memo_len(), 0, "{} pixel bytecode memoized during prepare", s.stage);
            assert!(!t.has_resident_spirv(), "{} SPIR-V outlived prepare", s.stage);
        }
    }

    #[test]
    fn begin_prepare_session_leaves_no_memo_or_resident_spirv() {
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let cs = cached_spirv_shader("compute", "a11c0de0sess0c01");
        let vs = cached_spirv_shader("vertex", "a11c0de0sess0e01");
        let ps = cached_spirv_shader("pixel", "a11c0de0sess0f01");
        let cs_job = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&cs)], None));
        let gfx_job = test_gfx(&vs, Some(&ps), 1);
        let drawn: HashSet<String> = [gfx_job.key().to_owned()].into_iter().collect();
        let backend = FakeBackend::gpl();
        let plan = super::plan_catalog_prewarm(
            &[cs_job, gfx_job],
            &drawn,
            &HashSet::new(),
            GplPrewarmScope::FullCorpus,
            true,
            &[],
            Vec::new(),
        );
        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };

        let _session = super::begin_prepare_session_with(&backend, plan, opts, &|shader, dual_src| {
            let _ = shader.ps_translated(false, dual_src);
        }).unwrap();

        for s in [&cs, &vs, &ps] {
            let t = s.translated_if_ready().unwrap();
            assert_eq!(t.stage_memo_len(), 0, "{} stage bytecode leaked into final_memo during parent scan", s.stage);
            assert_eq!(t.pixel_memo_len(), 0, "{} pixel bytecode leaked into final_memo during parent scan", s.stage);
            assert!(!t.has_resident_spirv(), "{} SPIR-V stayed resident after parent scan", s.stage);
        }
    }

    #[test]
    fn prepare_pipelines_heals_partial_ps_alias_and_grows_on_new_variant() {
        let vs1 = translated_shader("vertex", "heal_vs_1", vec![], vec![semantic("TEXCOORD", 0, 0, 1, false)], SpirvCapabilities::default());
        let ps_sample = translated_shader(
            "pixel",
            "heal_ps_1",
            vec![semantic("TEXCOORD", 0, 0, 2, false)],
            vec![],
            SpirvCapabilities(SpirvCapabilities::SAMPLE_RATE),
        );

        let mut g_1x = GraphicsState::default();
        g_1x.topology = 3;
        g_1x.samples.count = 1;
        let mut g_4x = g_1x.clone();
        g_4x.samples.count = 4;
        let mut g_8x = g_1x.clone();
        g_8x.samples.count = 8;

        let job_1x = test_gfx_with(&vs1, Some(&ps_sample), g_1x.clone());
        let job_4x = test_gfx_with(&vs1, Some(&ps_sample), g_4x.clone());
        let job_8x = test_gfx_with(&vs1, Some(&ps_sample), g_8x.clone());

        let backend = FakeBackend::gpl();
        let mode = backend.cache_mode();
        let frag_1x = sidecar::FragRequestKey::of(
            job_1x.shaders(),
            job_1x.effective_graphics().unwrap(),
            false,
        )
        .unwrap();
        let frag_4x = sidecar::FragRequestKey::of(
            job_4x.shaders(),
            job_4x.effective_graphics().unwrap(),
            false,
        )
        .unwrap();
        let frag_8x = sidecar::FragRequestKey::of(
            job_8x.shaders(),
            job_8x.effective_graphics().unwrap(),
            false,
        )
        .unwrap();

        let alias_1x = sidecar::frag_stage_alias(&frag_1x, mode);
        let alias_4x = sidecar::frag_stage_alias(&frag_4x, mode);
        let alias_8x = sidecar::frag_stage_alias(&frag_8x, mode);
        backend.insert_stage_alias(alias_1x, backend.frag_stage_sidecar(&alias_1x, &alias_1x, &job_1x, &g_1x));

        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };
        let report_heal = prepare_pipelines_with(
            &backend,
            vec![Arc::clone(&job_1x), Arc::clone(&job_4x)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!(report_heal.frag_total, 2);
        assert_eq!(report_heal.frag_skipped, 1);
        assert_eq!(report_heal.frag_compiled, 1);
        assert_eq!(report_heal.frag_persisted, 1);

        let ps_alias = sidecar::frag_ps_alias(Some(&name_of_ps("heal_ps_1")), mode);
        let mut expected_two = vec![alias_1x, alias_4x];
        expected_two.sort_unstable();
        assert_eq!(backend.alias_keys(&ps_alias), Some(expected_two));
        let cov_two = sidecar::frag_ps_coverage_sidecar(
            Some(&name_of_ps("heal_ps_1")),
            vec![
                sidecar::frag_coverage_entry_of(job_1x.shaders(), &g_1x).unwrap().1,
                sidecar::frag_coverage_entry_of(job_4x.shaders(), &g_4x).unwrap().1,
            ],
        );
        assert_eq!(backend.get_sidecar(&ps_alias).as_deref(), Some(cov_two.as_slice()));

        let binds_after_heal = backend.bind_keys_calls.load(Ordering::Relaxed);
        let report_warm = prepare_pipelines_with(
            &backend,
            vec![Arc::clone(&job_1x), Arc::clone(&job_4x)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!(report_warm.frag_skipped, 2);
        assert_eq!(report_warm.frag_compiled, 0);
        assert_eq!(backend.bind_keys_calls.load(Ordering::Relaxed), binds_after_heal);

        let report_grow = prepare_pipelines_with(
            &backend,
            vec![Arc::clone(&job_1x), Arc::clone(&job_4x), Arc::clone(&job_8x)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!(report_grow.frag_total, 3);
        assert_eq!(report_grow.frag_skipped, 2);
        assert_eq!(report_grow.frag_compiled, 1);
        assert_eq!(report_grow.frag_persisted, 1);

        let mut expected_three = vec![alias_1x, alias_4x, alias_8x];
        expected_three.sort_unstable();
        assert_eq!(backend.alias_keys(&ps_alias), Some(expected_three));
        let cov_three = sidecar::frag_ps_coverage_sidecar(
            Some(&name_of_ps("heal_ps_1")),
            vec![
                sidecar::frag_coverage_entry_of(job_1x.shaders(), &g_1x).unwrap().1,
                sidecar::frag_coverage_entry_of(job_4x.shaders(), &g_4x).unwrap().1,
                sidecar::frag_coverage_entry_of(job_8x.shaders(), &g_8x).unwrap().1,
            ],
        );
        assert_eq!(backend.get_sidecar(&ps_alias).as_deref(), Some(cov_three.as_slice()));
    }

    #[test]
    fn producer_translation_failure_withholds_ps_alias_certification() {
        let vs_ok = translated_shader(
            "vertex",
            "taint_vs_ok",
            vec![],
            vec![semantic("TEXCOORD", 0, 0, 1, false)],
            SpirvCapabilities::default(),
        );
        let vs_failed = test_shader("vertex", "taint_vs_failed");
        let _ = vs_failed.translated.set(None);
        let ps = translated_shader(
            "pixel",
            "taint_ps",
            vec![semantic("TEXCOORD", 0, 0, 2, false)],
            vec![],
            SpirvCapabilities::default(),
        );
        let job_ok = test_gfx(&vs_ok, Some(&ps), 1);
        let job_failed = test_gfx(&vs_failed, Some(&ps), 1);

        let backend = FakeBackend::gpl();
        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };
        let report = prepare_pipelines_with(
            &backend,
            vec![Arc::clone(&job_ok), Arc::clone(&job_failed)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!(report.frag_compiled, 2);
        let mode = backend.cache_mode();
        let ps_alias = sidecar::frag_ps_alias(Some(&name_of_ps("taint_ps")), mode);
        assert!(!backend.has_alias(&ps_alias), "failed producer translation must withhold ps_alias certification");

        let frag_ok = sidecar::FragRequestKey::of(
            job_ok.shaders(),
            job_ok.effective_graphics().unwrap(),
            false,
        )
        .unwrap();
        assert!(backend.has_alias(&sidecar::frag_stage_alias(&frag_ok, mode)));
    }

    #[test]
    fn depth_only_frag_without_binary_is_warm_and_never_recompiled() {
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let vs_bytes = sidecar::test_containers::minimal_vs_container();
        let vs_hash = short_hash(&vs_bytes);
        let make_job = || {
            let vs = Arc::new(Shader {
                stage: "vertex",
                hash: vs_hash.clone(),
                container: Arc::new(vs_bytes.clone()),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records("vertex", &vs_hash.clone()),
            });
            (Arc::clone(&vs), test_gfx(&vs, None, 1))
        };
        let mut backend = FakeBackend::gpl();
        backend.depth_only_unbound = true;
        let opts = PrepareOptions { threads: Some(2), conservative_variants: false, game_dir: None, ..Default::default() };

        let (_, cold_job) = make_job();
        let cold = prepare_pipelines_with(&backend, vec![cold_job], &HashSet::new(), &HashSet::new(), &opts);
        assert_eq!(cold.pre_rast_compiled, 1);
        assert_eq!(cold.frag_total, 1);
        assert_eq!(cold.frag_compiled, 0);
        assert_eq!(cold.frag_skipped, 1);
        assert_eq!(cold.failed, 0);

        let (warm_vs, warm_job) = make_job();
        let warm = prepare_pipelines_with(&backend, vec![warm_job], &HashSet::new(), &HashSet::new(), &opts);
        assert!(warm_vs.translated.get().is_none(), "a warm depth-only job must not translate");
        assert_eq!(warm.pre_rast_skipped, 1);
        assert_eq!(warm.frag_compiled, 0);
        assert_eq!(warm.frag_skipped, 1);
        assert_eq!(warm.failed, 0);
        assert!(backend.frag_calls.lock().unwrap().is_empty());
    }

    #[test]
    fn warm_prefilter_probes_each_unique_alias_once() {
        let vs_a = translated_shader("vertex", "probe_vs_a", vec![], vec![], SpirvCapabilities::default());
        let vs_b = translated_shader("vertex", "probe_vs_b", vec![], vec![], SpirvCapabilities::default());
        let ps_a = translated_shader("pixel", "probe_ps_a", vec![], vec![], SpirvCapabilities::default());
        let ps_b = translated_shader("pixel", "probe_ps_b", vec![], vec![], SpirvCapabilities::default());
        let jobs = vec![
            test_gfx(&vs_a, Some(&ps_a), 1),
            test_gfx(&vs_a, Some(&ps_a), 2),
            test_gfx(&vs_a, Some(&ps_b), 1),
            test_gfx(&vs_b, Some(&ps_a), 1),
            test_gfx(&vs_b, None, 1),
        ];
        let mut with_dups = jobs.clone();
        with_dups.extend(jobs.iter().cloned());
        let drawn: HashSet<String> = jobs.iter().map(|j| j.key().to_owned()).collect();

        let backend = FakeBackend::gpl();
        let mode = backend.cache_mode();
        let plan = super::plan_catalog_prewarm(&with_dups, &drawn, &HashSet::new(), GplPrewarmScope::FullCorpus, true, &[], Vec::new());
        let stage_jobs = plan.stage_jobs();
        let coverage = super::collect_frag_coverage(&stage_jobs);
        let frag_stages = super::collect_frag_jobs(&stage_jobs, mode).0.iter().filter(|j| j.ps_hash.is_some()).count();
        backend.probes.lock().unwrap().clear();
        let missing = super::warm_jobs_to_resolve(&backend, &plan, &backend.caps, mode, &coverage, false, 4);
        assert_eq!(missing.len(), jobs.len(), "an empty store leaves every distinct job to resolve once");

        let probes = backend.probes.lock().unwrap().clone();
        let unique: HashSet<_> = probes.iter().copied().collect();
        assert_eq!(unique.len(), probes.len(), "every (call, alias) pair is probed once: {probes:?}");
        let count = |kind: &str| probes.iter().filter(|(k, _)| *k == kind).count();
        assert_eq!(
            count("alias_keys"),
            2 + frag_stages + 2 + jobs.len() * 2,
            "pre-rast stages of vs_a and vs_b, each fragment stage with a PS, ps_a and ps_b, then one mono and one primary alias per drawn job"
        );
        assert!(probes.iter().all(|(k, _)| *k != "get_sidecar"), "no alias is stored, so no sidecar is read");

        let non_gpl = FakeBackend::new();
        let plan = super::plan_catalog_prewarm(&with_dups, &drawn, &HashSet::new(), GplPrewarmScope::FullCorpus, false, &[], Vec::new());
        let missing = super::warm_jobs_to_resolve(&non_gpl, &plan, &non_gpl.caps, mode, &HashMap::new(), false, 4);
        assert_eq!(missing.len(), jobs.len());
        let probes = non_gpl.probes.lock().unwrap().clone();
        assert_eq!(probes.len(), jobs.len() * 2, "without GPL only the executable aliases are probed: {probes:?}");
    }

    #[test]
    fn untranslatable_shaders_count_apart_from_backend_failures() {
        let vs_failed = test_shader("vertex", "acct_vs_failed");
        let _ = vs_failed.translated.set(None);
        let vs_ok = translated_shader("vertex", "acct_vs_ok", vec![], vec![], SpirvCapabilities::default());
        let ps_failed = test_shader("pixel", "acct_ps_failed");
        let _ = ps_failed.translated.set(None);
        let ps_ok = translated_shader("pixel", "acct_ps", vec![], vec![], SpirvCapabilities::default());
        let cs_failed = test_shader("compute", "acct_cs_failed");
        let _ = cs_failed.translated.set(None);
        let cs_ok = test_shader("compute", "acct_cs_ok");

        let job_untranslated = test_gfx(&vs_failed, Some(&ps_ok), 1);
        let job_backend = test_gfx(&vs_ok, Some(&ps_ok), 1);
        let cs_untranslated = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&cs_failed)], None));
        let cs_backend = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&cs_ok)], None));
        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };

        let drawn = HashSet::from([job_untranslated.key().to_owned(), job_backend.key().to_owned()]);
        let mut backend = FakeBackend::gpl();
        backend.untranslated_keys.insert(job_untranslated.key().to_owned());
        backend.untranslated_keys.insert(cs_untranslated.key().to_owned());
        let report = prepare_pipelines_with(
            &backend,
            vec![Arc::clone(&job_untranslated), Arc::clone(&job_backend), Arc::clone(&cs_untranslated), Arc::clone(&cs_backend)],
            &drawn,
            &HashSet::new(),
            &opts,
        );
        assert_eq!(report.untranslated, 4, "compute, pre-rast, frag and the monolithic executable of the untranslated jobs");
        assert_eq!(report.failed, 0);
        assert!(!report.is_complete(), "untranslated pipelines leave the run incomplete");

        let mut backend = FakeBackend::gpl();
        backend.fail_keys.insert(job_backend.key().to_owned());
        backend.fail_keys.insert(cs_backend.key().to_owned());
        let report = prepare_pipelines_with(
            &backend,
            vec![Arc::clone(&job_backend), Arc::clone(&cs_backend)],
            &drawn,
            &HashSet::new(),
            &opts,
        );
        assert_eq!(report.untranslated, 0);
        assert_eq!(report.failed, 4, "a backend failure on cleanly translated shaders stays failed");

        let real_vs_bytes = sidecar::test_containers::minimal_vs_container();
        let real_vs = Arc::new(Shader {
            under: crate::pipeline::interface::tests::on_records("vertex", &short_hash(&real_vs_bytes)),
            stage: "vertex",
            hash: short_hash(&real_vs_bytes),
            container: Arc::new(real_vs_bytes),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
        });
        let real_ps_bytes = sidecar::test_containers::minimal_ps_dual_target_container();
        let real_ps = Arc::new(Shader {
            under: crate::pipeline::interface::tests::on_records("pixel", &short_hash(&real_ps_bytes)),
            stage: "pixel",
            hash: short_hash(&real_ps_bytes),
            container: Arc::new(real_ps_bytes),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
        });

        let store = Arc::new(PersistedBinaryStore::default());
        let mut pre_fail = StatefulHostBackend::new(Arc::clone(&store), true);
        pre_fail.fail_stage = Some(vesuvite_gpu_abi::GraphicsPrecompileStage::PreRast);
        let vs_ok_ps_bad = test_gfx(&real_vs, Some(&ps_failed), 1);
        let pre_report = prepare_pipelines_with(
            &pre_fail as &dyn HostBackend,
            vec![Arc::clone(&vs_ok_ps_bad)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!(pre_report.failed, 1, "failed pixel translation must not mask a pre-rast Vulkan error");
        assert_eq!(pre_report.untranslated, 1, "frag stage still reports untranslated pixel shader");

        let store = Arc::new(PersistedBinaryStore::default());
        let mut frag_fail = StatefulHostBackend::new(Arc::clone(&store), true);
        frag_fail.fail_stage = Some(vesuvite_gpu_abi::GraphicsPrecompileStage::Frag);
        let vs_bad_ps_ok = test_gfx(&vs_failed, Some(&real_ps), 1);
        let frag_report = prepare_pipelines_with(
            &frag_fail as &dyn HostBackend,
            vec![Arc::clone(&vs_bad_ps_ok)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!(
            frag_report.failed, 0,
            "frag stage must refuse to compile unlinked pixel SPIR-V when producer translation failed (P0-14)"
        );
        assert_eq!(
            frag_report.untranslated, 2,
            "both pre-rast and frag stages report untranslated when producer translation failed"
        );

        let store_valid = Arc::new(PersistedBinaryStore::default());
        let mut frag_fail_valid = StatefulHostBackend::new(Arc::clone(&store_valid), true);
        frag_fail_valid.fail_stage = Some(vesuvite_gpu_abi::GraphicsPrecompileStage::Frag);
        let vs_ok_ps_ok = test_gfx(&real_vs, Some(&real_ps), 1);
        let frag_valid_report = prepare_pipelines_with(
            &frag_fail_valid as &dyn HostBackend,
            vec![Arc::clone(&vs_ok_ps_ok)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!(
            frag_valid_report.failed, 1,
            "backend frag Vulkan error on cleanly translated producer+pixel stays counted as failed"
        );
        assert_eq!(frag_valid_report.untranslated, 0);
    }

    #[test]
    fn graphics_translation_panic_counts_as_failed_and_caches_miss() {
        let vs_bytes = sidecar::test_containers::minimal_vs_container();
        let ps_bytes = sidecar::test_containers::minimal_ps_dual_target_container();
        let vs = Arc::new(Shader {
            under: crate::pipeline::interface::tests::on_records("vertex", &short_hash(&vs_bytes)),
            stage: "vertex",
            hash: short_hash(&vs_bytes),
            container: Arc::new(vs_bytes),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
        });
        let ps = Arc::new(Shader {
            under: crate::pipeline::interface::tests::on_records("pixel", &short_hash(&ps_bytes)),
            stage: "pixel",
            hash: short_hash(&ps_bytes),
            container: Arc::new(ps_bytes),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
        });
        let job = test_gfx(&vs, Some(&ps), 1);
        let store = Arc::new(PersistedBinaryStore::default());
        let backend = StatefulHostBackend::new(store, true);
        let caps = HostBackend::capabilities(&backend);
        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };
        let report = super::prepare_pipelines_with_resolver(
            &backend as &dyn HostBackend,
            vec![Arc::clone(&job)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
            &|shader, dual_src| {
                if shader.stage == "pixel" {
                    panic!("injected pixel translator panic");
                }
                let _device = crate::shader_cache::test_device::with_test_device(&caps);
                let _ = shader.ps_translated(false, dual_src);
            },
        );
        assert!(matches!(ps.translated.get(), Some(None)), "panicked shader must cache None to prevent retry");
        assert_eq!(report.failed, 1, "graphics translation panic must stay in report.failed");
    }

    #[test]
    fn phases_start_the_largest_containers_first() {
        let sized = |stage: &'static str, hash: &str, len: usize| {
            Arc::new(Shader {
                stage,
                hash: hash.to_owned(),
                container: Arc::new(vec![0u8; len]),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records(stage, &hash),
            })
        };
        let small = Arc::new(crate::pipeline::interface::tests::pending(vec![sized("compute", "lpt_cs_small", 8)], None));
        let large = Arc::new(crate::pipeline::interface::tests::pending(vec![sized("compute", "lpt_cs_large", 4096)], None));
        let medium = Arc::new(crate::pipeline::interface::tests::pending(vec![sized("compute", "lpt_cs_medium", 512)], None));
        let backend = FakeBackend::new();
        let opts = PrepareOptions { threads: Some(1), conservative_variants: false, game_dir: None, ..Default::default() };
        let report = super::prepare_pipelines_with_resolver(
            &backend,
            vec![Arc::clone(&small), Arc::clone(&large), Arc::clone(&medium)],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
            // Made-up containers: nobody translates them, and three equal translations would be one job.
            &|_, _| {},
        );
        assert_eq!(report.compute_compiled, 3);
        let order = backend.compute_calls.lock().unwrap().clone();
        assert_eq!(order, vec![large.key().to_owned(), medium.key().to_owned(), small.key().to_owned()]);
    }

    #[test]
    fn phase_counters_separate_persisted_binary_from_alias_bound() {
        let counters = super::PhaseCounters::default();
        counters.record(&PrecompileResult {
            outcome: PrecompileOutcome::Compiled,
            binary_key: Some([0x11u8; 32]),
            alias_bound: false,
        });
        assert_eq!(counters.compiled.load(Ordering::Relaxed), 1);
        assert_eq!(counters.persisted.load(Ordering::Relaxed), 1);
        assert_eq!(counters.aliased.load(Ordering::Relaxed), 0);
        assert_eq!(counters.skipped.load(Ordering::Relaxed), 0);

        let ro_counters = super::PhaseCounters::default();
        ro_counters.record(&PrecompileResult {
            outcome: PrecompileOutcome::AlreadyStored,
            binary_key: Some([0x22u8; 32]),
            alias_bound: false,
        });
        assert_eq!(ro_counters.compiled.load(Ordering::Relaxed), 0);
        assert_eq!(ro_counters.persisted.load(Ordering::Relaxed), 0);
        assert_eq!(ro_counters.aliased.load(Ordering::Relaxed), 0);
        assert_eq!(ro_counters.skipped.load(Ordering::Relaxed), 1);

        ro_counters.record(&PrecompileResult {
            outcome: PrecompileOutcome::AlreadyStored,
            binary_key: Some([0x33u8; 32]),
            alias_bound: true,
        });
        assert_eq!(ro_counters.aliased.load(Ordering::Relaxed), 1);
        assert_eq!(ro_counters.skipped.load(Ordering::Relaxed), 1);
    }

    const SIDECAR_V2_VERSION: u8 = 2;
    const ALIAS_KIND_COMPUTE: u8 = 1;
    const ALIAS_KIND_GPL: u8 = 2;
    const ALIAS_KIND_MONOLITHIC: u8 = 3;

    fn mock_content_key<T: vesuvite_gpu_abi::identity::IdentityDigest>(
        kind_tag: u8,
        id: &T,
        mode: vesuvite_gpu_abi::identity::CacheModeSet,
    ) -> [u8; 32] {
        mock_content_key_of_digest(kind_tag, &vesuvite_gpu_abi::identity::digest(id, mode))
    }

    fn mock_content_key_of_digest(kind_tag: u8, digest: &[u8; 32]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"vesuvite-pbin-content-v3");
        h.update(&[kind_tag]);
        h.update(digest);
        *h.finalize().as_bytes()
    }

    fn mock_sidecar_arity_matches(sidecar: &[u8], key_count: usize, has_stage0: bool) -> bool {
        if sidecar.len() < 2 || sidecar[0] != SIDECAR_V2_VERSION {
            return true;
        }
        match sidecar[1] {
            ALIAS_KIND_COMPUTE | ALIAS_KIND_MONOLITHIC => key_count == 1,
            ALIAS_KIND_GPL => sidecar::decode(sidecar)
                .is_some_and(|sc| sc.kind.keys_valid(key_count, has_stage0, sc.has_ps())),
            _ => false,
        }
    }

    #[derive(Default)]
    pub(crate) struct PersistedBinaryStore {
        binaries: Mutex<HashMap<[u8; 32], Vec<u8>>>,
        aliases: Mutex<HashMap<[u8; 32], (Vec<[u8; 32]>, Vec<u8>)>>,
    }

    impl PersistedBinaryStore {
        pub(crate) fn put_binary(&self, key: [u8; 32], blob: Vec<u8>) -> bool {
            let mut map = self.binaries.lock().unwrap();
            let is_new = !map.contains_key(&key);
            map.entry(key).or_insert(blob);
            is_new
        }

        pub(crate) fn contains(&self, key: &[u8; 32]) -> bool {
            self.binaries.lock().unwrap().contains_key(key)
        }

        pub(crate) fn put_alias_checked(
            &self,
            alias: [u8; 32],
            keys: &[[u8; 32]],
            sidecar: &[u8],
            has_stage0: bool,
        ) -> bool {
            if keys.is_empty()
                || !mock_sidecar_arity_matches(sidecar, keys.len(), has_stage0)
                || !keys.iter().all(|k| self.contains(k))
            {
                return false;
            }
            self.aliases
                .lock()
                .unwrap()
                .insert(alias, (keys.to_vec(), sidecar.to_vec()));
            true
        }

        pub(crate) fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
            let aliases = self.aliases.lock().unwrap();
            let (keys, _) = aliases.get(alias)?;
            let bins = self.binaries.lock().unwrap();
            (!keys.is_empty() && keys.iter().all(|k| bins.contains_key(k))).then(|| keys.clone())
        }

        pub(crate) fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
            self.aliases.lock().unwrap().get(alias).map(|(_, sc)| sc.clone())
        }

        pub(crate) fn corrupt_sidecar_first_id(&self, alias: &[u8; 32]) {
            let mut map = self.aliases.lock().unwrap();
            let (_, sc_bytes) = map.get_mut(alias).expect("alias must exist before corruption");
            let mut decoded = sidecar::decode(sc_bytes).expect("existing sidecar must decode");
            decoded.ids[0][0] ^= 0xff;
            *sc_bytes = sidecar::encode(&decoded);
        }

        /// Drops every alias `keep` refuses and keeps all binaries, as a new translator build finds the store.
        pub(super) fn retain_aliases(&self, keep: impl Fn(&[u8; 32]) -> bool) {
            self.aliases.lock().unwrap().retain(|alias, _| keep(alias));
        }

        pub(super) fn merge_from(&self, other: &Self) {
            let bins: Vec<([u8; 32], Vec<u8>)> = other
                .binaries
                .lock()
                .unwrap()
                .iter()
                .map(|(k, v)| (*k, v.clone()))
                .collect();
            let aliases: Vec<([u8; 32], (Vec<[u8; 32]>, Vec<u8>))> = other
                .aliases
                .lock()
                .unwrap()
                .iter()
                .map(|(k, v)| (*k, v.clone()))
                .collect();
            self.binaries.lock().unwrap().extend(bins);
            self.aliases.lock().unwrap().extend(aliases);
        }
    }

    pub(crate) struct StatefulHostBackend {
        caps: DeviceCapabilities,
        store: Arc<PersistedBinaryStore>,
        pipelines: Mutex<HashMap<u64, Vec<[u8; 32]>>>,
        next_pipeline: std::sync::atomic::AtomicU32,
        last_from_binary: std::sync::atomic::AtomicBool,
        pub(crate) compute_compiles: AtomicU64,
        pub(crate) pre_rast_compiles: AtomicU64,
        pub(crate) frag_compiles: AtomicU64,
        pub(crate) mono_compiles: AtomicU64,
        pub(crate) precompile_calls: AtomicU64,
        pub(crate) live_compute_creates: AtomicU64,
        pub(crate) live_compute_restores: AtomicU64,
        pub(crate) live_graphics_creates: AtomicU64,
        pub(crate) live_graphics_restores: AtomicU64,
        pub(crate) fail_stage: Option<vesuvite_gpu_abi::GraphicsPrecompileStage>,
        pub(crate) on_compile: Option<Box<dyn Fn(&'static str) + Send + Sync>>,
        /// Any graphics create or precompile carrying a geometry stage fails.
        pub(crate) fail_when_gs: bool,
        /// Any graphics create or precompile carrying a quad-masked pixel stage fails.
        pub(crate) fail_quad_ps: bool,
        /// Claims to hold every identity, as a store whose index names binaries it cannot serve.
        pub(super) claims_every_identity: bool,
        /// Its sets lie in descriptor buffers, and whether the records' final set is a plain one all the same.
        pub(super) plain_final_set: Option<bool>,
        /// What it says of its memory and of our share, and how often it was asked.
        pub(crate) memory: Option<(vesuvite_gpu_abi::VideoMemoryInfo, vesuvite_gpu_abi::RamTaken)>,
        pub(crate) memory_asked: Arc<AtomicU64>,
    }

    impl StatefulHostBackend {
        fn injected_failure(&self, desc: &vesuvite_gpu_abi::GraphicsPipelineDesc) -> Option<vesuvite_gpu_abi::BackendError> {
            let gs = self.fail_when_gs && desc.gs.is_some();
            let quad_ps = self.fail_quad_ps && desc.ps.is_some() && desc.quad_mask.is_some();
            (gs || quad_ps).then(|| vesuvite_gpu_abi::BackendError::Other("injected GS/PS failure".into()))
        }
    }

    impl StatefulHostBackend {
        pub(crate) fn new(store: Arc<PersistedBinaryStore>, gpl: bool) -> Self {
            Self {
                caps: DeviceCapabilities {
                    eds3_depth_clip: true,
                    eds3_polygon_mode: true,
                    graphics_pipeline_library: gpl,
                    conservative_raster_tier: 3,
                    null_descriptor: true,
                    ..Default::default()
                },
                store,
                pipelines: Mutex::new(HashMap::new()),
                next_pipeline: std::sync::atomic::AtomicU32::new(1),
                last_from_binary: std::sync::atomic::AtomicBool::new(false),
                compute_compiles: AtomicU64::new(0),
                pre_rast_compiles: AtomicU64::new(0),
                frag_compiles: AtomicU64::new(0),
                mono_compiles: AtomicU64::new(0),
                precompile_calls: AtomicU64::new(0),
                live_compute_creates: AtomicU64::new(0),
                live_compute_restores: AtomicU64::new(0),
                live_graphics_creates: AtomicU64::new(0),
                live_graphics_restores: AtomicU64::new(0),
                fail_stage: None,
                on_compile: None,
                fail_when_gs: false,
                fail_quad_ps: false,
                claims_every_identity: false,
                plain_final_set: None,
                memory: None,
                memory_asked: Arc::default(),
            }
        }

        fn cache_mode(&self) -> vesuvite_gpu_abi::identity::CacheModeSet {
            sidecar::cache_mode_of(self)
        }

        fn alloc_pipeline(&self, stored_keys: Vec<[u8; 32]>) -> vesuvite_gpu_abi::PipelineId {
            let idx = self.next_pipeline.fetch_add(1, Ordering::Relaxed);
            let id = vesuvite_gpu_abi::PipelineId::from_parts(idx, 1);
            self.pipelines.lock().unwrap().insert(id.raw(), stored_keys);
            id
        }
    }

    impl vesuvite_gpu_abi::HostBackend for StatefulHostBackend {
        fn capabilities(&self) -> DeviceCapabilities {
            self.caps
        }

        fn format_supports_rt_uav(&self, _format: DxgiFormat) -> bool {
            false
        }

        fn format_supports_typed_uav_load(&self, _format: DxgiFormat) -> bool {
            false
        }

        fn video_memory_info(&self) -> Option<vesuvite_gpu_abi::VideoMemoryInfo> {
            self.memory_asked.fetch_add(1, Ordering::Relaxed);
            self.memory.map(|(info, _)| info)
        }

        fn ram_taken(&self) -> Option<vesuvite_gpu_abi::RamTaken> {
            self.memory.map(|(_, taken)| taken)
        }

        fn device_removed_reason(&self) -> Option<String> {
            None
        }

        fn set_buffer_debug_name(&self, _buffer: vesuvite_gpu_abi::BufferId, _name: &str) {}
        fn set_image_debug_name(&self, _image: vesuvite_gpu_abi::ImageId, _name: &str) {}
        fn set_pipeline_debug_name(&self, _pipeline: vesuvite_gpu_abi::PipelineId, _name: &str) {}
        fn flush_debug_messages(&self) {}
        fn wait_idle(&self) {}

        fn create_heap(
            &self,
            _kind: vesuvite_gpu_abi::MemoryKind,
            _pool: vesuvite_gpu_abi::MemoryPool,
            _size: u64,
            _allow_textures: bool,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::HeapId> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn destroy_heap(&self, _heap: vesuvite_gpu_abi::HeapId) {}

        fn create_buffer(
            &self,
            _kind: vesuvite_gpu_abi::MemoryKind,
            _pool: vesuvite_gpu_abi::MemoryPool,
            _size: u64,
            _uav: bool,
            _accel_struct: bool,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn create_placed_buffer(
            &self,
            _heap: vesuvite_gpu_abi::HeapId,
            _offset: u64,
            _size: u64,
            _uav: bool,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn create_reserved_buffer(
            &self,
            _size: u64,
            _initial_state: u32,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn destroy_buffer(&self, _buffer: vesuvite_gpu_abi::BufferId) {}
        fn buffer_gpu_address(&self, _buffer: vesuvite_gpu_abi::BufferId) -> u64 {
            0
        }
        fn buffer_mapped_ptr(&self, _buffer: vesuvite_gpu_abi::BufferId) -> Option<*mut u8> {
            None
        }
        fn buffer_desc(&self, _buffer: vesuvite_gpu_abi::BufferId) -> vesuvite_gpu_abi::ResourceDesc {
            Default::default()
        }

        fn queue_bind_sparse(
            &self,
            _queue: vesuvite_gpu_abi::QueueKind,
            _ops: &[vesuvite_gpu_abi::SparseBindOp],
            _wait_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>,
            _signal_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }

        fn create_image(
            &self,
            _pool: vesuvite_gpu_abi::MemoryPool,
            _desc: &vesuvite_gpu_abi::ResourceDesc,
            _initial_layout: u32,
            _castable_formats: &[DxgiFormat],
            _clear_value: Option<vesuvite_gpu_abi::ClearValue>,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn create_placed_image(
            &self,
            _heap: vesuvite_gpu_abi::HeapId,
            _offset: u64,
            _desc: &vesuvite_gpu_abi::ResourceDesc,
            _initial_layout: u32,
            _castable_formats: &[DxgiFormat],
            _clear_value: Option<vesuvite_gpu_abi::ClearValue>,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn alloc_streamed_image(
            &self,
            _desc: &vesuvite_gpu_abi::ResourceDesc,
            _initial_state: u32,
            _may_grow: bool,
        ) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::StreamedAllocInfo)> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn streamed_allocator_stats(&self) -> Option<vesuvite_gpu_abi::StreamedStats> {
            None
        }
        fn destroy_image(&self, _image: vesuvite_gpu_abi::ImageId) {}
        fn image_desc(&self, _image: vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::ResourceDesc {
            Default::default()
        }
        fn resource_allocation_info(&self, _desc: &vesuvite_gpu_abi::ResourceDesc) -> (u64, u64) {
            (0, 0)
        }
        fn alias_requirements(
            &self,
            _desc: &vesuvite_gpu_abi::ResourceDesc,
            _castable_formats: &[DxgiFormat],
        ) -> Option<(u64, u64, u32)> {
            None
        }
        fn copyable_footprints(
            &self,
            _desc: &vesuvite_gpu_abi::ResourceDesc,
            _first_sub: u32,
            _num_subs: u32,
            _base_offset: u64,
            _out: &mut [vesuvite_gpu_abi::PlacedSubresourceFootprint],
        ) -> u64 {
            0
        }

        fn create_descriptor_heap(
            &self,
            _kind: vesuvite_gpu_abi::DescHeapKind,
            _count: u32,
        ) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::DescHeapHandle, vesuvite_gpu_abi::DescHeapInfo)> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn destroy_descriptor_heap(&self, _heap: vesuvite_gpu_abi::DescHeapHandle) {}
        fn write_cbv(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::CbvDesc) {}
        fn write_srv_buffer(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _buffer: vesuvite_gpu_abi::BufferId,
            _desc: &vesuvite_gpu_abi::BufferSrvDesc,
        ) {}
        fn write_srv_image(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _image: vesuvite_gpu_abi::ImageId,
            _desc: &vesuvite_gpu_abi::ImageSrvDesc,
        ) {}
        fn write_srv_accel_struct(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _tlas_gpu_va: u64,
        ) -> bool {
            false
        }
        fn write_uav_buffer(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _buffer: vesuvite_gpu_abi::BufferId,
            _desc: &vesuvite_gpu_abi::BufferUavDesc,
        ) {}
        fn write_uav_image(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _image: vesuvite_gpu_abi::ImageId,
            _desc: &vesuvite_gpu_abi::ImageUavDesc,
        ) {}
        fn write_null_srv(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _dimension: u32,
            _format: DxgiFormat,
        ) {}
        fn write_null_uav(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _dimension: u32,
            _format: DxgiFormat,
        ) {}
        fn write_sampler(
            &self,
            _heap: vesuvite_gpu_abi::DescHeapHandle,
            _slot: u32,
            _desc: &vesuvite_gpu_abi::SamplerDesc,
        ) {}

        fn create_graphics_pipeline(
            &self,
            desc: &vesuvite_gpu_abi::GraphicsPipelineDesc,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> {
            if let Some(e) = self.injected_failure(desc) {
                return Err(e);
            }
            let mode = self.cache_mode();
            let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&self.caps);
            let gfx_id = vesuvite_gpu_abi::identity::GraphicsId::of(desc, &icaps);
            let mono_key = mock_content_key(2, &gfx_id, mode);
            let (stored_keys, restored) = if self.caps.graphics_pipeline_library {
                if self.store.contains(&mono_key) {
                    (vec![mono_key], true)
                } else {
                    let pre_key = mock_content_key(3, &gfx_id.pre, mode);
                    let frag_key = mock_content_key(4, &gfx_id.frag, mode);
                    let pre_hit = !self.store.put_binary(pre_key, vec![0x11; 16]);
                    let frag_hit = !self.store.put_binary(frag_key, vec![0x22; 16]);
                    (vec![pre_key, frag_key], pre_hit && frag_hit)
                }
            } else {
                let hit = !self.store.put_binary(mono_key, vec![0x33; 24]);
                (vec![mono_key], hit)
            };
            if restored {
                self.live_graphics_restores.fetch_add(1, Ordering::Relaxed);
            } else {
                self.live_graphics_creates.fetch_add(1, Ordering::Relaxed);
                if let Some(note) = &self.on_compile {
                    note("graphics");
                }
            }
            self.last_from_binary.store(restored, Ordering::Relaxed);
            Ok(self.alloc_pipeline(stored_keys))
        }

        fn precompile_graphics_stage(
            &self,
            desc: &vesuvite_gpu_abi::GraphicsPipelineDesc,
            stage: vesuvite_gpu_abi::GraphicsPrecompileStage,
            aliases: &[(&[u8; 32], &[u8])],
        ) -> vesuvite_gpu_abi::BackendResult<PrecompileResult> {
            self.precompile_calls.fetch_add(1, Ordering::Relaxed);
            if self.fail_stage == Some(stage) {
                return Err(vesuvite_gpu_abi::BackendError::Other("injected stage failure".into()));
            }
            if let Some(e) = self.injected_failure(desc) {
                return Err(e);
            }
            let mode = self.cache_mode();
            let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&self.caps);
            let (key, blob, compile_counter) = match stage {
                vesuvite_gpu_abi::GraphicsPrecompileStage::PreRast => (
                    mock_content_key(3, &vesuvite_gpu_abi::identity::PreRastId::of(desc, &icaps), mode),
                    vec![0x11; 16],
                    &self.pre_rast_compiles,
                ),
                vesuvite_gpu_abi::GraphicsPrecompileStage::Frag => (
                    mock_content_key(4, &vesuvite_gpu_abi::identity::FragId::of(desc), mode),
                    vec![0x22; 16],
                    &self.frag_compiles,
                ),
                vesuvite_gpu_abi::GraphicsPrecompileStage::Monolithic => (
                    mock_content_key(2, &vesuvite_gpu_abi::identity::GraphicsId::of(desc, &icaps), mode),
                    vec![0x33; 24],
                    &self.mono_compiles,
                ),
            };
            let is_new = self.store.put_binary(key, blob);
            let mut alias_bound = !aliases.is_empty();
            for &(alias, sc) in aliases {
                if !self.store.put_alias_checked(*alias, &[key], sc, false) {
                    alias_bound = false;
                }
            }
            if is_new {
                compile_counter.fetch_add(1, Ordering::Relaxed);
                if let Some(note) = &self.on_compile {
                    note(match stage {
                        vesuvite_gpu_abi::GraphicsPrecompileStage::PreRast => "pre-rast",
                        vesuvite_gpu_abi::GraphicsPrecompileStage::Frag => "frag",
                        vesuvite_gpu_abi::GraphicsPrecompileStage::Monolithic => "monolithic",
                    });
                }
            }

            Ok(PrecompileResult {
                outcome: if is_new { PrecompileOutcome::Compiled } else { PrecompileOutcome::AlreadyStored },
                binary_key: Some(key),
                alias_bound,
            })
        }

        fn create_compute_pipeline(
            &self,
            desc: &vesuvite_gpu_abi::ComputePipelineDesc,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> {
            let mode = self.cache_mode();
            let key = mock_content_key(1, &vesuvite_gpu_abi::identity::ComputeId::of(desc), mode);
            let restored = !self.store.put_binary(key, desc.cs.bytes().to_vec());
            if restored {
                self.live_compute_restores.fetch_add(1, Ordering::Relaxed);
            } else {
                self.live_compute_creates.fetch_add(1, Ordering::Relaxed);
            }
            self.last_from_binary.store(restored, Ordering::Relaxed);
            Ok(self.alloc_pipeline(vec![key]))
        }

        fn precompile_compute_pipeline(
            &self,
            desc: &vesuvite_gpu_abi::ComputePipelineDesc,
            aliases: &[(&[u8; 32], &[u8])],
        ) -> vesuvite_gpu_abi::BackendResult<PrecompileResult> {
            self.precompile_calls.fetch_add(1, Ordering::Relaxed);
            let mode = self.cache_mode();
            let key = mock_content_key(1, &vesuvite_gpu_abi::identity::ComputeId::of(desc), mode);
            let is_new = self.store.put_binary(key, desc.cs.bytes().to_vec());
            let mut alias_bound = !aliases.is_empty();
            for &(alias, sc) in aliases {
                if !self.store.put_alias_checked(*alias, &[key], sc, false) {
                    alias_bound = false;
                }
            }
            if is_new {
                self.compute_compiles.fetch_add(1, Ordering::Relaxed);
                if let Some(note) = &self.on_compile {
                    note("compute");
                }
            }

            Ok(PrecompileResult {
                outcome: if is_new { PrecompileOutcome::Compiled } else { PrecompileOutcome::AlreadyStored },
                binary_key: Some(key),
                alias_bound,
            })
        }

        fn destroy_pipeline(&self, pipeline: vesuvite_gpu_abi::PipelineId) {
            self.pipelines.lock().unwrap().remove(&pipeline.raw());
        }

        fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
        fn pipeline_cache_flush(&self) {}

        fn pipeline_cache_uuid_hex(&self) -> Option<String> {
            use vesuvite_gpu_abi::identity::{CacheModeBit, CacheModeSet, CacheTail};
            let mode = CacheModeSet::EMPTY.with_bit(CacheModeBit::Descbuf, self.plain_final_set.is_some());
            Some(mode.with_tail(CacheTail::Pbin).key("0123456789abcdef0123456789abcdef"))
        }

        fn plain_records(&self) -> bool {
            self.plain_final_set == Some(true)
        }

        fn pipeline_binary_active(&self) -> bool {
            true
        }

        fn pipeline_binary_stores_identity(&self, kind: vesuvite_gpu_abi::PipelineBinaryKind, digest: &[u8; 32]) -> bool {
            let kind_tag = match kind {
                vesuvite_gpu_abi::PipelineBinaryKind::Compute => 1,
                vesuvite_gpu_abi::PipelineBinaryKind::Monolithic => 2,
                vesuvite_gpu_abi::PipelineBinaryKind::PreRast => 3,
                vesuvite_gpu_abi::PipelineBinaryKind::Frag => 4,
            };
            self.claims_every_identity || self.store.contains(&mock_content_key_of_digest(kind_tag, digest))
        }

        fn pipeline_binary_has_alias(&self, alias: &[u8; 32]) -> bool {
            self.store.alias_keys(alias).is_some()
        }

        fn pipeline_binary_bind_alias(
            &self,
            pipeline: vesuvite_gpu_abi::PipelineId,
            alias: &[u8; 32],
            sidecar: &[u8],
        ) {
            let Some(keys) = self.pipelines.lock().unwrap().get(&pipeline.raw()).cloned() else {
                return;
            };
            self.store.put_alias_checked(*alias, &keys, sidecar, true);
        }

        fn pipeline_binary_bind_alias_desc(
            &self,
            desc: &vesuvite_gpu_abi::GraphicsPipelineDesc,
            alias: &[u8; 32],
            sidecar: &[u8],
        ) {
            let mode = self.cache_mode();
            let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&self.caps);
            let has_stage0 = desc.vs.is_some() || desc.ms.is_some();
            let keys = if self.caps.graphics_pipeline_library {
                let mut out = Vec::with_capacity(2);
                if has_stage0 {
                    out.push(mock_content_key(
                        3,
                        &vesuvite_gpu_abi::identity::PreRastId::of(desc, &icaps),
                        mode,
                    ));
                }
                if desc.ps.is_some() {
                    out.push(mock_content_key(4, &vesuvite_gpu_abi::identity::FragId::of(desc), mode));
                }
                out
            } else {
                vec![mock_content_key(
                    2,
                    &vesuvite_gpu_abi::identity::GraphicsId::of(desc, &icaps),
                    mode,
                )]
            };
            self.store.put_alias_checked(*alias, &keys, sidecar, has_stage0);
        }

        fn pipeline_binary_bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
            self.store.put_alias_checked(*alias, keys, sidecar, false);
        }

        fn pipeline_binary_get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
            self.store.get_sidecar(alias)
        }

        fn pipeline_binary_alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
            self.store.alias_keys(alias)
        }

        fn last_pipeline_from_binary(&self) -> bool {
            self.last_from_binary.load(Ordering::Relaxed)
        }

        fn create_command_signature(
            &self,
            _kind: vesuvite_gpu_abi::IndirectKind,
            _byte_stride: u32,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdSigHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn destroy_command_signature(&self, _sig: vesuvite_gpu_abi::CmdSigHandle) {}

        fn create_cmd_list(
            &self,
            _queue: vesuvite_gpu_abi::QueueKind,
            _initially_open: bool,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdListHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn open_cmd_list(&self, _cmd: vesuvite_gpu_abi::CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }
        fn close_cmd_list(&self, _cmd: vesuvite_gpu_abi::CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }
        fn destroy_cmd_list(&self, _cmd: vesuvite_gpu_abi::CmdListHandle) {}

        fn create_helper_cmd_list(
            &self,
            _queue: vesuvite_gpu_abi::QueueKind,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdListHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }

        fn open_helper_cmd_list(&self, _cmd: vesuvite_gpu_abi::CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }

        fn create_fence(&self, _initial_value: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FenceHandle> {
            let id = self.next_pipeline.fetch_add(1, Ordering::Relaxed);
            Ok(vesuvite_gpu_abi::FenceHandle::from_parts(id, 1))
        }

        fn destroy_fence(&self, _fence: vesuvite_gpu_abi::FenceHandle) {}
        fn fence_completed_value(&self, _fence: vesuvite_gpu_abi::FenceHandle) -> u64 {
            0
        }
        fn fence_wait_cpu(
            &self,
            _fence: vesuvite_gpu_abi::FenceHandle,
            _value: u64,
            _timeout_ns: u64,
        ) -> vesuvite_gpu_abi::BackendResult<bool> {
            Ok(false)
        }
        fn queue_submit(
            &self,
            _queue: vesuvite_gpu_abi::QueueKind,
            _lists: &[vesuvite_gpu_abi::CmdListHandle],
            _waits: &[(vesuvite_gpu_abi::FenceHandle, u64)],
            _signals: &[(vesuvite_gpu_abi::FenceHandle, u64)],
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }
        fn queue_signal(
            &self,
            _queue: vesuvite_gpu_abi::QueueKind,
            _fence: vesuvite_gpu_abi::FenceHandle,
            _value: u64,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }
        fn queue_wait(
            &self,
            _queue: vesuvite_gpu_abi::QueueKind,
            _fence: vesuvite_gpu_abi::FenceHandle,
            _value: u64,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }
        fn queue_clock(&self, _queue: vesuvite_gpu_abi::QueueKind) -> Option<(u64, u64)> {
            None
        }
        fn submitted_values(&self) -> [u64; 3] {
            [0; 3]
        }
        fn completed_values(&self) -> [u64; 3] {
            [0; 3]
        }

        fn cmd_barrier(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _globals: &[vesuvite_gpu_abi::GlobalBarrier],
            _textures: &[vesuvite_gpu_abi::TextureBarrier],
            _buffers: &[vesuvite_gpu_abi::BufferBarrier],
        ) {}
        fn cmd_legacy_barriers(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _barriers: &[vesuvite_gpu_abi::LegacyBarrier]) {}
        fn cmd_set_render_targets(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _color: &[(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::RtvDesc)],
            _depth: Option<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::DsvDesc)>,
        ) {}
        fn cmd_clear_rtv(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _image: vesuvite_gpu_abi::ImageId,
            _desc: &vesuvite_gpu_abi::RtvDesc,
            _rgba: [f32; 4],
            _rects: &[vesuvite_gpu_abi::Rect],
        ) {}
        fn cmd_clear_dsv(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _image: vesuvite_gpu_abi::ImageId,
            _desc: &vesuvite_gpu_abi::DsvDesc,
            _flags: u32,
            _depth: f32,
            _stencil: u8,
            _rects: &[vesuvite_gpu_abi::Rect],
        ) {}
        fn cmd_set_viewports(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _viewports: &[vesuvite_gpu_abi::Viewport]) {}
        fn cmd_set_scissors(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _rects: &[vesuvite_gpu_abi::Rect]) {}
        fn cmd_set_blend_factor(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _factor: [f32; 4]) {}
        fn cmd_set_stencil_ref(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _reference: u32) {}
        fn cmd_set_depth_bounds(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _min: f32, _max: f32) {}
        fn cmd_set_primitive_topology(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _topology: u32) {}
        fn cmd_set_pipeline(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _pipeline: vesuvite_gpu_abi::PipelineId) {}
        fn cmd_set_descriptor_heaps(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _view_heap: Option<vesuvite_gpu_abi::DescHeapHandle>,
            _sampler_heap: Option<vesuvite_gpu_abi::DescHeapHandle>,
        ) {}
        fn cmd_set_root_constants(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _compute: bool,
            _param_idx: u32,
            _values: &[u32],
            _dest_offset: u32,
        ) {}
        fn cmd_set_vertex_buffers(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _start_slot: u32,
            _views: &[vesuvite_gpu_abi::VertexBufferView],
        ) {}
        fn cmd_set_index_buffer(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _view: Option<vesuvite_gpu_abi::IndexBufferView>) {}
        fn cmd_draw_instanced(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _vertex_count: u32,
            _instance_count: u32,
            _start_vertex: u32,
            _start_instance: u32,
        ) -> bool {
            false
        }
        fn cmd_draw_indexed_instanced(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _index_count: u32,
            _instance_count: u32,
            _start_index: u32,
            _base_vertex: i32,
            _start_instance: u32,
        ) -> bool {
            false
        }
        fn cmd_dispatch(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _x: u32, _y: u32, _z: u32) {}
        fn cmd_dispatch_mesh(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool {
            false
        }
        fn cmd_execute_indirect(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _sig: vesuvite_gpu_abi::CmdSigHandle,
            _max_count: u32,
            _arg_buf: vesuvite_gpu_abi::BufferId,
            _arg_offset: u64,
            _count_buf: Option<(vesuvite_gpu_abi::BufferId, u64)>,
        ) {}
        fn cmd_copy_buffer_region(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _dst: vesuvite_gpu_abi::BufferId,
            _dst_offset: u64,
            _src: vesuvite_gpu_abi::BufferId,
            _src_offset: u64,
            _bytes: u64,
        ) {}
        fn cmd_copy_image_whole(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _dst: vesuvite_gpu_abi::ImageId, _src: vesuvite_gpu_abi::ImageId) {}
        fn cmd_copy_buffer_whole(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _dst: vesuvite_gpu_abi::BufferId, _src: vesuvite_gpu_abi::BufferId) {}
        fn cmd_copy_texture_region(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _dst: &vesuvite_gpu_abi::TextureCopyLocation,
            _dst_xyz: [u32; 3],
            _src: &vesuvite_gpu_abi::TextureCopyLocation,
            _src_box: Option<vesuvite_gpu_abi::Box3d>,
        ) {}
        fn cmd_resolve_subresource(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _dst: vesuvite_gpu_abi::ImageId,
            _dst_sub: u32,
            _src: vesuvite_gpu_abi::ImageId,
            _src_sub: u32,
            _format: DxgiFormat,
        ) {}
        fn cmd_write_buffer_immediate(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _buffer: vesuvite_gpu_abi::BufferId,
            _offset: u64,
            _value: u32,
            _bottom_of_pipe: bool,
        ) {}
        fn create_query_pool(
            &self,
            _kind: vesuvite_gpu_abi::QueryKind,
            _count: u32,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::QueryPoolHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn destroy_query_pool(&self, _pool: vesuvite_gpu_abi::QueryPoolHandle) {}
        fn cmd_begin_query(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
        fn cmd_end_query(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
        fn cmd_write_timestamp(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _index: u32) {}
        fn cmd_resolve_query_data(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _pool: vesuvite_gpu_abi::QueryPoolHandle,
            _kind: vesuvite_gpu_abi::QueryKind,
            _start: u32,
            _count: u32,
            _dst: vesuvite_gpu_abi::BufferId,
            _dst_offset: u64,
        ) {}
        fn cmd_sum_counts(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _dst: vesuvite_gpu_abi::BufferId,
            _sums: &[vesuvite_gpu_abi::CountSum],
            _pieces: &[vesuvite_gpu_abi::CountPiece],
        ) -> bool {
            false
        }
        fn query_refusals(&self) -> vesuvite_gpu_abi::QueryRefusals {
            Default::default()
        }
        fn cmd_begin_event(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _name: &str) {}
        fn cmd_end_event(&self, _cmd: vesuvite_gpu_abi::CmdListHandle) {}
        fn cmd_set_marker(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _name: &str) {}
        fn cmd_clamp_indirect(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _params: &vesuvite_gpu_abi::IndirectClampParams,
            _src_args_va: u64,
            _count_va: u64,
            _dst_args_va: u64,
            _budget_va: u64,
        ) {}
        fn cmd_card_compare(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _desc: &vesuvite_gpu_abi::CardComparePassDesc) {}
        fn cmd_card_fetch(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _desc: &vesuvite_gpu_abi::CardFetchPassDesc) {}
        fn cmd_draw_depth_plane(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _twin: vesuvite_gpu_abi::ImageId,
            _depth: vesuvite_gpu_abi::ImageId,
            _depth_format: DxgiFormat,
            _sixteen_bit_steps: bool,
        ) {}
        fn cmd_present_plane(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _back: vesuvite_gpu_abi::ImageId,
            _back_size: [u32; 2],
            _back_format: DxgiFormat,
            _src: vesuvite_gpu_abi::ImageId,
            _src_format: DxgiFormat,
            _blend: bool,
            _exposure_mul: f32,
            _paper_white_nits: f32,
            _flags: u32,
        ) {}
        fn cmd_nis_sharpen(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _src: vesuvite_gpu_abi::ImageId,
            _dst: vesuvite_gpu_abi::ImageId,
            _format: DxgiFormat,
            _config_words: &[u32; 28],
            _width: u32,
            _height: u32,
            _hdr: bool,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Ok(())
        }
        fn cmd_rt_decode_indices(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _triangles: u32, _swap: bool, _bias: u32, _src_va: u64, _dst_va: u64) {}
        fn cmd_rt_decode_positions(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _vertices: u32, _stride: u32, _header_va: u64, _src_va: u64, _dst_va: u64) {}
        fn cmd_rt_build_instances(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _params: &vesuvite_gpu_abi::RtInstancesPassDesc) {}
        fn cmd_rt_copy_triangles(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _params: &vesuvite_gpu_abi::RtTrianglesPassDesc) {}
        fn cmd_rt_copy_pool(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _dst_offset: u32, _src_offset: u32, _dwords: u32, _pool_va: u64) {}
        fn rt_prebuild_info(
            &self,
            _inputs: &vesuvite_gpu_abi::AccelStructInputs,
            _flags: u32,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructPrebuildInfo> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn create_accel_struct(
            &self,
            _level: vesuvite_gpu_abi::AccelStructLevel,
            _buffer: vesuvite_gpu_abi::BufferId,
            _offset: u64,
            _size: u64,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn destroy_accel_struct(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) -> u64 {
            0
        }
        fn cmd_build_accel_struct(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _dst: vesuvite_gpu_abi::AccelStructHandle,
            _src: Option<vesuvite_gpu_abi::AccelStructHandle>,
            _inputs: &vesuvite_gpu_abi::AccelStructInputs,
            _flags: u32,
            _scratch_va: u64,
            _postbuild: Option<(vesuvite_gpu_abi::BufferId, u64)>,
        ) {}
        fn cmd_copy_accel_struct(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _dst: vesuvite_gpu_abi::AccelStructHandle,
            _src: vesuvite_gpu_abi::AccelStructHandle,
            _mode: vesuvite_gpu_abi::AccelStructCopyMode,
        ) {}
        fn cmd_emit_accel_struct_postbuild_info(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _accel: vesuvite_gpu_abi::AccelStructHandle,
            _kind: vesuvite_gpu_abi::RtPostbuildInfoKind,
            _dst: vesuvite_gpu_abi::BufferId,
            _dst_offset: u64,
        ) {}
        fn cmd_build_accel_structs(&self, _cmd: vesuvite_gpu_abi::CmdListHandle, _builds: &[vesuvite_gpu_abi::AccelStructBuild<'_>]) {}
        fn cmd_write_accel_struct_compacted_sizes(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _accels: &[vesuvite_gpu_abi::AccelStructHandle],
            _dst: vesuvite_gpu_abi::BufferId,
            _dst_offset: u64,
        ) {}
        fn hdr_display_info(&self) -> Option<[f32; 3]> {
            None
        }
        fn create_swapchain(
            &self,
            _width: u32,
            _height: u32,
            _format: DxgiFormat,
            _hdr10: bool,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::SwapchainHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn resize_swapchain(
            &self,
            _swapchain: vesuvite_gpu_abi::SwapchainHandle,
            _width: u32,
            _height: u32,
            _format: DxgiFormat,
            _hdr10: bool,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn destroy_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
        fn swapchain_acquire_next(
            &self,
            _swapchain: vesuvite_gpu_abi::SwapchainHandle,
        ) -> vesuvite_gpu_abi::BackendResult<(u32, vesuvite_gpu_abi::ImageId)> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn swapchain_bind_writer(
            &self,
            _swapchain: vesuvite_gpu_abi::SwapchainHandle,
            _image_index: u32,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn swapchain_present(
            &self,
            _swapchain: vesuvite_gpu_abi::SwapchainHandle,
            _image_index: u32,
            _tearing: bool,
            _frame_id: u64,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PresentStatus> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn swapchain_client_size(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<[u32; 2]> {
            None
        }
        fn swapchain_dpi(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<(u32, u32)> {
            None
        }
        fn swapchain_toggle_fullscreen(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
        fn upscaler_prepare(&self) -> vesuvite_gpu_abi::UpscalerCaps {
            Default::default()
        }
        fn upscaler_create(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _desc: &vesuvite_gpu_abi::UpscalerCreateDesc,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::UpscalerHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn upscaler_evaluate(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _handle: vesuvite_gpu_abi::UpscalerHandle,
            _eval: &vesuvite_gpu_abi::UpscalerEvalDesc,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn upscaler_destroy(&self, _handle: vesuvite_gpu_abi::UpscalerHandle) {}
        fn framegen_caps(&self) -> vesuvite_gpu_abi::FrameGenCaps {
            Default::default()
        }
        fn framegen_create(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _desc: &vesuvite_gpu_abi::FrameGenCreateDesc,
        ) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FrameGenHandle> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn framegen_evaluate(
            &self,
            _cmd: vesuvite_gpu_abi::CmdListHandle,
            _handle: vesuvite_gpu_abi::FrameGenHandle,
            _eval: &vesuvite_gpu_abi::FrameGenEvalDesc,
        ) -> vesuvite_gpu_abi::BackendResult<()> {
            Err(vesuvite_gpu_abi::BackendError::Unsupported("mock".into()))
        }
        fn framegen_destroy(&self, _handle: vesuvite_gpu_abi::FrameGenHandle) {}
        fn reflex_set_sleep_mode(
            &self,
            _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>,
            _low_latency: bool,
            _boost: bool,
            _min_interval_us: u32,
        ) -> bool {
            false
        }
        fn reflex_sleep(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64) -> bool {
            false
        }
        fn reflex_set_marker(
            &self,
            _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>,
            _frame_id: u64,
            _kind: vesuvite_gpu_abi::LatencyMarkerKind,
        ) -> bool {
            false
        }
    }

    #[test]
    fn t11_warm_boot_with_populated_alias_v2_performs_zero_translations() {
        use vesuvite_gpu_abi::HostBackend;

        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let cs_bytes = sidecar::test_containers::minimal_cs_container();
        let vs_bytes = sidecar::test_containers::minimal_vs_container();
        let ps_bytes = sidecar::test_containers::minimal_ps_dual_target_container();
        let cs_hash = short_hash(&cs_bytes);
        let vs_hash = short_hash(&vs_bytes);
        let ps_hash = short_hash(&ps_bytes);

        let make_fresh_jobs = || {
            let cs = Arc::new(Shader {
                stage: "compute",
                hash: cs_hash.clone(),
                container: Arc::new(cs_bytes.clone()),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records("compute", &cs_hash.clone()),
            });
            let vs = Arc::new(Shader {
                stage: "vertex",
                hash: vs_hash.clone(),
                container: Arc::new(vs_bytes.clone()),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records("vertex", &vs_hash.clone()),
            });
            let ps = Arc::new(Shader {
                stage: "pixel",
                hash: ps_hash.clone(),
                container: Arc::new(ps_bytes.clone()),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records("pixel", &ps_hash.clone()),
            });
            let cs_job = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&cs)], None));
            let gfx_job = test_gfx(&vs, Some(&ps), 1);
            (cs, vs, ps, cs_job, gfx_job)
        };

        let store = Arc::new(PersistedBinaryStore::default());
        let opts = PrepareOptions {
            threads: Some(1),
            conservative_variants: false,
            game_dir: None,
            ..Default::default()
        };

        let (cs_cold, vs_cold, ps_cold, cs_job_cold, gfx_job_cold) = make_fresh_jobs();
        let drawn: HashSet<String> = [gfx_job_cold.key().to_owned()].into_iter().collect();

        let cold_backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let _device = crate::shader_cache::test_device::with_test_device(&cold_backend.capabilities());
        let mode = cold_backend.cache_mode();
        let cold_report = prepare_pipelines_with(
            &cold_backend as &dyn HostBackend,
            vec![Arc::clone(&cs_job_cold), Arc::clone(&gfx_job_cold)],
            &drawn,
            &HashSet::new(),
            &opts,
        );
        assert_eq!(cold_report.compute_compiled, 1);
        assert_eq!(cold_report.pre_rast_compiled, 1);
        assert_eq!(cold_report.frag_compiled, 1);
        assert_eq!(cold_report.drawn_compiled, 0);
        assert_eq!(cold_report.drawn_aliased, 1);
        assert_eq!(cold_report.failed, 0);
        assert!(cs_cold.translated.get().is_some());
        assert!(vs_cold.translated.get().is_some());
        assert!(ps_cold.translated.get().is_some());

        let g_cold = gfx_job_cold.effective_graphics().unwrap();
        let cs_alias = sidecar::alias_of_pending(cs_job_cold.key(), cs_job_cold.shaders(), None, false, mode);
        let primary_gfx_alias = sidecar::alias_of_pending(gfx_job_cold.key(), gfx_job_cold.shaders(), Some(g_cold), false, mode);
        let mono_key = format!("{}:mono", gfx_job_cold.key());
        let mono_alias = sidecar::alias_of_pending(&mono_key, gfx_job_cold.shaders(), Some(g_cold), false, mode);

        let offline_gpl = sidecar::decode(&store.get_sidecar(&primary_gfx_alias).expect("offline GPL binds the primary alias"))
            .expect("valid v2 gpl");
        assert_eq!(offline_gpl.kind, sidecar::AliasKind::Gpl, "the primary alias holds the GPL link, never the monolithic sidecar");
        assert_eq!(store.alias_keys(&primary_gfx_alias).map(|k| k.len()), Some(2));
        assert_eq!(cold_report.reopen_failures, 0);
        assert!(cold_report.is_complete());

        let cold_live_gfx = super::HostPipeline::build_with_backend(
            &cold_backend,
            cold_backend.capabilities(),
            gfx_job_cold.shaders(),
            gfx_job_cold.effective_graphics_arc(),
            false,
            Some(gfx_job_cold.key()),
        );
        assert!(cold_live_gfx.is_some());
        assert!(cold_backend.last_pipeline_from_binary());

        let cs_sidecar = sidecar::decode(&store.get_sidecar(&cs_alias).expect("cs sidecar")).expect("valid v2 cs");
        assert_eq!(cs_sidecar.kind, sidecar::AliasKind::Compute);
        assert_eq!(cs_sidecar.ids.len(), 1);
        assert_eq!(store.alias_keys(&cs_alias).map(|k| k.len()), Some(1));

        let gpl_sidecar = sidecar::decode(&store.get_sidecar(&primary_gfx_alias).expect("gpl sidecar")).expect("valid v2 gpl");
        assert_eq!(gpl_sidecar.kind, sidecar::AliasKind::Gpl);
        assert_eq!(gpl_sidecar.ids.len(), 3);
        assert_eq!(store.alias_keys(&primary_gfx_alias).map(|k| k.len()), Some(2));

        assert!(store.get_sidecar(&mono_alias).is_none(), "default GPL alias sealing skips monolithic drawn compiles");
        assert!(store.alias_keys(&mono_alias).is_none());

        let (cs_warm, vs_warm, ps_warm, cs_job_warm, gfx_job_warm) = make_fresh_jobs();
        let warm_backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let misses_before = sidecar::thread_alias_miss_count();

        let warm_report = prepare_pipelines_with(
            &warm_backend as &dyn HostBackend,
            vec![Arc::clone(&cs_job_warm), Arc::clone(&gfx_job_warm)],
            &drawn,
            &HashSet::new(),
            &opts,
        );
        assert!(cs_warm.translated.get().is_none(), "compute shader must not translate on warm reopen");
        assert!(vs_warm.translated.get().is_none(), "vertex shader must not translate on warm reopen");
        assert!(ps_warm.translated.get().is_none(), "pixel shader must not translate on warm reopen");
        assert!(ps_warm.quad.get().is_none());
        assert!(ps_warm.dual_src.get().is_none());
        assert!(ps_warm.quad_dual_src.get().is_none());
        assert_eq!(warm_backend.compute_compiles.load(Ordering::Relaxed), 0);
        assert_eq!(warm_backend.pre_rast_compiles.load(Ordering::Relaxed), 0);
        assert_eq!(warm_backend.frag_compiles.load(Ordering::Relaxed), 0);
        assert_eq!(warm_backend.mono_compiles.load(Ordering::Relaxed), 0);
        assert_eq!(warm_backend.precompile_calls.load(Ordering::Relaxed), 0);
        assert_eq!(sidecar::thread_alias_miss_count(), misses_before);
        assert_eq!(warm_report.compute_skipped, 1);
        assert_eq!(warm_report.pre_rast_skipped, 1);
        assert_eq!(warm_report.frag_skipped, 1);
        assert_eq!(warm_report.drawn_skipped, 1);
        assert_eq!(warm_report.failed, 0);

        let gpl_warm_resolved = sidecar::resolve_warm_alias(
            &primary_gfx_alias,
            sidecar::AliasKind::Gpl,
            |a| warm_backend.pipeline_binary_alias_keys(a),
            |a| warm_backend.pipeline_binary_get_sidecar(a),
        )
        .expect("primary GPL alias must resolve with 2 keys on warm boot");
        sidecar::record_warm_alias_bound(&gpl_warm_resolved);
        assert_eq!(sidecar::thread_alias_miss_count(), misses_before);

        let cs_mismatch_before = sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Compute);
        let mono_mismatch_before = sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Mono);
        let pre_mismatch_before = sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Pre);
        let frag_mismatch_before = sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Frag);
        let out_mismatch_before = sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Out);

        let live_cs = super::HostPipeline::build_with_backend(
            &warm_backend,
            warm_backend.capabilities(),
            cs_job_warm.shaders(),
            None,
            false,
            Some(cs_job_warm.key()),
        );
        assert!(live_cs.is_some());
        assert!(warm_backend.last_pipeline_from_binary());
        assert_eq!(warm_backend.live_compute_restores.load(Ordering::Relaxed), 1);
        assert_eq!(warm_backend.live_compute_creates.load(Ordering::Relaxed), 0);

        let live_gfx = super::HostPipeline::build_with_backend(
            &warm_backend,
            warm_backend.capabilities(),
            gfx_job_warm.shaders(),
            gfx_job_warm.effective_graphics_arc(),
            false,
            Some(gfx_job_warm.key()),
        );
        assert!(live_gfx.is_some());
        assert!(warm_backend.last_pipeline_from_binary());
        assert_eq!(warm_backend.live_graphics_restores.load(Ordering::Relaxed), 1);
        assert_eq!(warm_backend.live_graphics_creates.load(Ordering::Relaxed), 0);

        assert_eq!(sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Compute), cs_mismatch_before);
        assert_eq!(sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Mono), mono_mismatch_before);
        assert_eq!(sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Pre), pre_mismatch_before);
        assert_eq!(sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Frag), frag_mismatch_before);
        assert_eq!(sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Out), out_mismatch_before);

        store.corrupt_sidecar_first_id(&cs_alias);
        store.corrupt_sidecar_first_id(&primary_gfx_alias);

        let (cs_reopen, vs_reopen, ps_reopen, cs_job_reopen, gfx_job_reopen) = make_fresh_jobs();
        let reopen_backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let reopen_report = prepare_pipelines_with(
            &reopen_backend as &dyn HostBackend,
            vec![Arc::clone(&cs_job_reopen), Arc::clone(&gfx_job_reopen)],
            &drawn,
            &HashSet::new(),
            &opts,
        );
        assert!(cs_reopen.translated.get().is_some(), "v3 evidence rejects the tampered compute ids offline and rebuilds");
        assert!(vs_reopen.translated.get().is_some(), "v3 evidence rejects the tampered GPL ids offline and re-seals");
        assert!(ps_reopen.translated.get().is_some());
        assert_eq!((reopen_report.compute_skipped, reopen_report.drawn_skipped), (0, 0), "{reopen_report:?}");
        assert_eq!((reopen_report.drawn_compiled, reopen_report.drawn_aliased), (0, 1), "{reopen_report:?}");
        assert_eq!((reopen_report.failed, reopen_report.reopen_failures), (0, 0), "{reopen_report:?}");
        assert!(reopen_report.is_complete(), "{reopen_report:?}");
        for (alias, want) in [(&cs_alias, &cs_sidecar), (&primary_gfx_alias, &gpl_sidecar)] {
            let rebuilt = sidecar::decode(&store.get_sidecar(alias).unwrap()).unwrap();
            assert_eq!(rebuilt.ids, want.ids);
            assert!(rebuilt.has_valid_evidence(alias, &store.alias_keys(alias).unwrap()), "rebuilt with v3 evidence");
        }
        assert_eq!(store.alias_keys(&primary_gfx_alias).map(|k| k.len()), Some(2));

        let (cs_clean, vs_clean, ps_clean, cs_job_clean, gfx_job_clean) = make_fresh_jobs();
        let clean_backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let clean_report = prepare_pipelines_with(
            &clean_backend as &dyn HostBackend,
            vec![Arc::clone(&cs_job_clean), Arc::clone(&gfx_job_clean)],
            &drawn,
            &HashSet::new(),
            &opts,
        );
        assert_eq!(clean_report.compute_skipped, 1);
        assert_eq!(clean_report.drawn_skipped, 1);
        assert!(cs_clean.translated.get().is_none() && vs_clean.translated.get().is_none() && ps_clean.translated.get().is_none());
        assert_eq!(clean_backend.precompile_calls.load(Ordering::Relaxed), 0);

        assert!(super::HostPipeline::build_with_backend(
            &clean_backend,
            clean_backend.capabilities(),
            cs_job_clean.shaders(),
            None,
            false,
            Some(cs_job_clean.key()),
        )
        .is_some());
        assert!(clean_backend.last_pipeline_from_binary());

        assert!(super::HostPipeline::build_with_backend(
            &clean_backend,
            clean_backend.capabilities(),
            gfx_job_clean.shaders(),
            gfx_job_clean.effective_graphics_arc(),
            false,
            Some(gfx_job_clean.key()),
        )
        .is_some());
        assert!(clean_backend.last_pipeline_from_binary());

        assert_eq!(sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Compute), cs_mismatch_before);
        assert_eq!(sidecar::thread_alias_identity_mismatch_count(sidecar::IdentityKind::Mono), mono_mismatch_before);
    }

    const RECT_TOPOLOGY: u32 = 19;

    fn request_keys(requests: &[super::PlannedGraphicsRequest]) -> Vec<(String, bool)> {
        requests.iter().map(|r| (r.job.key().to_owned(), r.quad)).collect()
    }

    #[test]
    fn planner_full_corpus_selects_every_eligible_job_once_and_bounded_keeps_its_filter() {
        use crate::pipeline::created::CatalogDefect;
        let cs = |hash| Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", hash)], None));
        let gfx = |vs, ps| test_gfx(&test_shader("vertex", vs), Some(&test_shader("pixel", ps)), 1);
        let cs_used = cs("plan_cs_used");
        let cs_unused = cs("plan_cs_unused");
        let drawn = gfx("plan_vs_drawn", "plan_ps_drawn");
        let undrawn = gfx("plan_vs_undrawn", "plan_ps_undrawn");
        let quad_req = gfx("plan_vs_quadreq", "plan_ps_quadreq");
        let explicit = gfx("plan_vs_explicit", "plan_ps_explicit");
        let explicit_quad = Arc::new(Pending::quad_of(&explicit));
        let excluded = gfx("plan_vs_excluded", "plan_ps_excluded");
        let jobs = vec![
            cs_unused.clone(),
            cs_used.clone(),
            undrawn.clone(),
            drawn.clone(),
            quad_req.clone(),
            explicit.clone(),
            explicit_quad.clone(),
            excluded.clone(),
            cs_used.clone(),
            undrawn.clone(),
        ];
        let stale = "f".repeat(32);
        let used = HashSet::from([cs_used.key().to_owned(), drawn.key().to_owned(), "e".repeat(32)]);
        let quads = HashSet::from([quad_req.key().to_owned(), explicit.key().to_owned(), "d".repeat(32)]);
        let exclusions = [
            super::CatalogExclusion { key: excluded.key().to_owned(), reason: "reviewed".into() },
            super::CatalogExclusion { key: stale.clone(), reason: "gone".into() },
        ];
        let plan = |scope, gpl| super::plan_catalog_prewarm(&jobs, &used, &quads, scope, gpl, &exclusions, Vec::new());
        let k = |j: &Arc<Pending>, quad| (j.key().to_owned(), quad);
        let sorted = |mut v: Vec<(String, bool)>| {
            v.sort();
            v
        };

        let full = plan(GplPrewarmScope::FullCorpus, false);
        assert_eq!(full.compute_jobs.iter().map(|j| j.key()).collect::<Vec<_>>(), [cs_used.key(), cs_unused.key()]);
        let every = sorted(vec![
            k(&drawn, false),
            k(&undrawn, false),
            k(&quad_req, false),
            k(&quad_req, true),
            k(&explicit, false),
            k(&explicit_quad, true),
        ]);
        assert_eq!(sorted(request_keys(&full.all_graphics_for_stages)), every);
        assert_eq!(sorted(request_keys(&full.monolithic_executables)), every, "without GPL every graphics job gets its executable");
        let mut prioritized = request_keys(&full.monolithic_executables);
        prioritized.truncate(3);
        assert_eq!(sorted(prioritized), sorted(vec![k(&drawn, false), k(&quad_req, true), k(&explicit_quad, true)]), "drawn and quad first");
        assert_eq!(full.stage_jobs().len(), 4);
        assert!(full.deferred.is_empty());
        assert_eq!(full.excluded, [super::CatalogExclusion { key: excluded.key().to_owned(), reason: "reviewed".into() }]);
        assert_eq!(
            full.defects,
            [
                CatalogDefect::UnmatchedQuadRequest { key: "d".repeat(32) },
                CatalogDefect::StaleExclusion { key: stale },
            ]
        );
        assert_eq!((full.matched_ordinals, full.total_raw_entries), (9, 9));

        let full_gpl = plan(GplPrewarmScope::FullCorpus, true);
        assert_eq!(sorted(request_keys(&full_gpl.all_graphics_for_stages)), every, "GPL still prepares every stage");
        assert_eq!(
            sorted(request_keys(&full_gpl.monolithic_executables)),
            sorted(vec![k(&drawn, false), k(&quad_req, true), k(&explicit_quad, true)]),
            "GPL bakes only drawn and quad executables; the rest fast-link from stages"
        );

        let bounded = plan(GplPrewarmScope::BoundedStartup, false);
        assert_eq!(bounded.compute_jobs.iter().map(|j| j.key()).collect::<Vec<_>>(), [cs_used.key()]);
        assert_eq!(
            sorted(bounded.deferred.iter().map(|j| (j.key().to_owned(), false)).collect()),
            sorted(vec![k(&cs_unused, false), k(&undrawn, false)])
        );
        assert_eq!(
            sorted(request_keys(&bounded.monolithic_executables)),
            sorted(vec![k(&drawn, false), k(&quad_req, true), k(&explicit_quad, true)])
        );
        assert_eq!(
            sorted(bounded.stage_jobs().iter().map(|j| (j.key().to_owned(), false)).collect()),
            sorted(vec![k(&drawn, false), k(&quad_req, false), k(&explicit, false)])
        );
    }

    #[test]
    fn gpl_full_corpus_prepares_every_stage_but_bakes_only_drawn_and_quad_executables() {
        let vs_a = translated_shader("vertex", "scope_vs_a", vec![], vec![], SpirvCapabilities::default());
        let ps_a = translated_shader("pixel", "scope_ps_a", vec![], vec![], SpirvCapabilities::default());
        let vs_b = translated_shader("vertex", "scope_vs_b", vec![], vec![], SpirvCapabilities::default());
        let ps_b = translated_shader("pixel", "scope_ps_b", vec![], vec![], SpirvCapabilities::default());
        let drawn = test_gfx(&vs_a, Some(&ps_a), 1);
        let undrawn = test_gfx(&vs_b, Some(&ps_b), 1);
        let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "scope_cs")], None));
        let used = HashSet::from([drawn.key().to_owned(), cs.key().to_owned()]);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        for gpl in [true, false] {
            let backend = if gpl { FakeBackend::gpl() } else { FakeBackend::new() };
            let report =
                prepare_pipelines_with(&backend, vec![cs.clone(), drawn.clone(), undrawn.clone()], &used, &HashSet::new(), &opts);
            assert_eq!((report.compute_total, report.compute_compiled), (1, 1), "gpl {gpl}: compute always prepares");
            let stages = if gpl { 2 } else { 0 };
            assert_eq!((report.pre_rast_total, report.pre_rast_compiled), (stages, stages), "gpl {gpl}: pre-raster stages only with GPL");
            assert_eq!((report.frag_total, report.frag_compiled), (stages, stages), "gpl {gpl}: fragment stages only with GPL");
            assert_eq!(backend.pre_rast_calls.lock().unwrap().len(), stages);
            assert_eq!(backend.frag_calls.lock().unwrap().len(), stages);
            let mono: Vec<String> = backend.mono_calls.lock().unwrap().iter().map(|(k, _)| k.clone()).collect();
            if gpl {
                assert_eq!((report.drawn_total, report.drawn_compiled, report.drawn_aliased), (1, 0, 1));
                assert!(mono.is_empty(), "GPL + binary_active seals drawn primary alias without monolithic compile");
                assert_eq!(*backend.seal_gpl_calls.lock().unwrap(), [drawn.key().to_owned()]);
            } else {
                assert_eq!((report.drawn_total, report.drawn_compiled), (2, 2));
                assert!(mono.contains(&undrawn.key().to_owned()), "without GPL the undrawn executable is compiled too");
            }
            assert_eq!(report.reopen_failures, 0);
            assert!(report.is_complete(), "gpl {gpl}: {report:?}");
        }

        let backend = FakeBackend::new();
        let bounded = super::prepare_catalog(
            &backend, vec![cs.clone(), drawn.clone(), undrawn.clone()], &used, &HashSet::new(), &opts, GplPrewarmScope::BoundedStartup,
        );
        assert_eq!((bounded.pre_rast_total, bounded.frag_total), (0, 0), "{bounded:?}");
        assert_eq!((bounded.compute_compiled, bounded.drawn_total, bounded.drawn_compiled), (1, 1, 1), "{bounded:?}");
        assert!(backend.pre_rast_calls.lock().unwrap().is_empty() && backend.frag_calls.lock().unwrap().is_empty());
        assert_eq!(*backend.mono_calls.lock().unwrap(), [(drawn.key().to_owned(), false)]);
        assert!(bounded.is_complete(), "{bounded:?}");
    }

    fn catalog_file(records: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"VICPSOS1".to_vec();
        for body in records {
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
        }
        out
    }

    fn compute_record(short: &str) -> Vec<u8> {
        let mut body = vec![1, 5];
        body.extend_from_slice(&u64::from_str_radix(short, 16).unwrap().to_le_bytes());
        body.push(0);
        body
    }

    #[test]
    fn snapshot_reconciliation_fails_completion_on_damaged_catalog_even_when_jobs_succeed() {
        if !crate::pipeline::interface::tests::alone_in_a_run("pipeline::prepare::tests::snapshot_reconciliation_fails_completion_on_damaged_catalog_even_when_jobs_succeed") {
            return;
        }
        use crate::pipeline::created::parse_catalog_snapshot;
        let a: &[u8] = b"reconcile compute container a";
        let b: &[u8] = b"reconcile compute container b";
        let shaders = make_shader_blob(&[a, b]);
        let (ra, rb) = (compute_record(&short_hash(a)), compute_record(&short_hash(b)));
        let missing = compute_record(&short_hash(b"reconcile container never stored"));
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let run = |catalog: &[u8], shaders: &[u8], exclusions: &[super::CatalogExclusion]| {
            let snapshot = parse_catalog_snapshot(Some(catalog), Some(shaders), Some(""), Some(""));
            let backend = FakeBackend::new();
            let report = super::prepare_snapshot(&backend, &snapshot, shaders, &opts, GplPrewarmScope::FullCorpus, exclusions).unwrap();
            assert_eq!(report.failed, 0, "{report:?}");
            report
        };

        let clean = run(&catalog_file(&[ra.clone(), rb.clone()]), &shaders, &[]);
        assert_eq!(clean.compute_compiled, 2);
        assert!(clean.is_complete(), "{clean:?}");

        let mut torn_catalog = catalog_file(&[ra.clone(), rb.clone()]);
        torn_catalog.extend_from_slice(&40u32.to_le_bytes());
        torn_catalog.extend_from_slice(&[1, 5, 0]);
        let mut torn_shaders = shaders.clone();
        torn_shaders.extend_from_slice(&64u32.to_le_bytes());
        torn_shaders.push(9);
        let stale = [super::CatalogExclusion { key: "c".repeat(32), reason: "removed".into() }];
        for (why, catalog, shader_store, exclusions, defects, unresolved) in [
            ("truncated catalog suffix", torn_catalog, shaders.clone(), &[][..], 1, 0),
            ("truncated shader store", catalog_file(&[ra.clone(), rb.clone()]), torn_shaders, &[][..], 1, 0),
            ("unresolved shader", catalog_file(&[ra.clone(), missing.clone(), rb.clone()]), shaders.clone(), &[][..], 0, 1),
            ("duplicate record", catalog_file(&[ra.clone(), rb.clone(), ra.clone()]), shaders.clone(), &[][..], 1, 0),
            ("stale exclusion", catalog_file(&[ra.clone(), rb.clone()]), shaders.clone(), &stale[..], 1, 0),
        ] {
            let report = run(&catalog, &shader_store, exclusions);
            assert_eq!((report.compute_total, report.compute_compiled), (2, 2), "{why}: remaining jobs still succeed");
            assert_eq!((report.catalog_defects, report.unresolved_shaders), (defects, unresolved), "{why}");
            assert!(!report.is_complete(), "{why}");
        }

        let backend = FakeBackend::new();
        let missing_catalog = parse_catalog_snapshot(None, Some(&shaders), None, None);
        let report = super::prepare_snapshot(&backend, &missing_catalog, &shaders, &opts, GplPrewarmScope::FullCorpus, &[]).unwrap();
        assert!(report.catalog_missing && !report.is_complete());
        let empty = parse_catalog_snapshot(Some(b"VICPSOS1"), Some(&shaders), None, None);
        let report = super::prepare_snapshot(&backend, &empty, &shaders, &opts, GplPrewarmScope::FullCorpus, &[]).unwrap();
        assert!(report.catalog_empty && !report.is_complete());
    }

    #[test]
    fn stale_warm_alias_missing_required_gs_or_ps_is_rejected_and_rebuilt_on_gpl_and_mono() {
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let vs = translated_shader("vertex", "stale_vs", vec![], vec![], SpirvCapabilities::default());
        let ps = translated_shader("pixel", "stale_ps", vec![], vec![], SpirvCapabilities::default());
        let mut rect_state = GraphicsState::default();
        rect_state.topology = RECT_TOPOLOGY;
        rect_state.targets.num_render_targets = 1;
        let rect = test_gfx_with(&vs, Some(&ps), rect_state);
        let vs_only = test_gfx(&vs, None, 1);
        let used = HashSet::from([rect.key().to_owned(), vs_only.key().to_owned()]);
        let quads = HashSet::from([vs_only.key().to_owned()]);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        for gpl in [false, true] {
            let backend = if gpl { FakeBackend::gpl() } else { FakeBackend::new() };
            let mode = backend.cache_mode();
            let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&backend.caps);
            let aliases = |job: &Arc<Pending>, quad| {
                super::ExecutableAliases::of(job, job.effective_graphics().unwrap(), quad, gpl, mode, &icaps)
            };
            let requests = [(&rect, false), (&vs_only, true)];
            for &(job, quad) in &requests {
                for (alias, want) in aliases(job, quad).checks() {
                    let stale = if quad {
                        assert!(want.has_ps && want.quad_stage, "a quad request needs the synthetic PS");
                        sidecar::ExpectedStageIdentity { has_ps: false, quad_stage: false, ..want }
                    } else {
                        assert!(want.rects, "a rectangle request needs the GS");
                        sidecar::ExpectedStageIdentity { rects: false, ..want }
                    };
                    backend.insert_graphics_alias(alias, &stale);
                    assert!(
                        sidecar::check_warm_alias(&alias, want.kind, |a| backend.alias_keys(a), |a| backend.get_sidecar(a)).is_some(),
                        "legacy admission would have skipped the stale alias"
                    );
                }
            }
            let report = prepare_pipelines_with(&backend, vec![rect.clone(), vs_only.clone()], &used, &quads, &opts);
            let want_drawn = if gpl { (3, 0, 1, 2) } else { (3, 0, 3, 0) };
            assert_eq!(
                (report.drawn_total, report.drawn_skipped, report.drawn_compiled, report.drawn_aliased),
                want_drawn,
                "gpl {gpl}: {report:?}"
            );
            let mono = backend.mono_calls.lock().unwrap().clone();
            if gpl {
                assert!(mono.contains(&(vs_only.key().to_owned(), true)));
                assert!(backend.seal_gpl_calls.lock().unwrap().contains(&rect.key().to_owned()));
            } else {
                assert!(mono.contains(&(rect.key().to_owned(), false)) && mono.contains(&(vs_only.key().to_owned(), true)));
            }
            for &(job, quad) in &requests {
                let rebuilt = aliases(job, quad);
                let ok = if gpl && !quad {
                    super::miss_of(&backend, &rebuilt.checks()[1]).is_none()
                } else {
                    rebuilt.resolve(&backend).is_some()
                };
                assert!(ok, "gpl {gpl}: rebuilt aliases hold the exact stages");
            }
            assert!(report.is_complete(), "gpl {gpl}: {report:?}");
            let warm = prepare_pipelines_with(&backend, vec![rect.clone(), vs_only.clone()], &used, &quads, &opts);
            assert_eq!((warm.drawn_skipped, warm.drawn_compiled, warm.drawn_aliased), (3, 0, 0), "gpl {gpl}: exact aliases now admit warm");
        }
    }

    #[test]
    fn offline_reopen_rejects_a_missing_or_gs_less_live_alias() {
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let vs = translated_shader("vertex", "reopen_vs", vec![], vec![], SpirvCapabilities::default());
        let ps = translated_shader("pixel", "reopen_ps", vec![], vec![], SpirvCapabilities::default());
        let plain = test_gfx(&vs, Some(&ps), 1);
        let mut rect_state = GraphicsState::default();
        rect_state.topology = RECT_TOPOLOGY;
        let rect = test_gfx_with(&vs, Some(&ps), rect_state);
        let used = HashSet::from([plain.key().to_owned(), rect.key().to_owned()]);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let run = |backend: &FakeBackend| {
            prepare_pipelines_with(backend, vec![plain.clone(), rect.clone()], &used, &HashSet::new(), &opts)
        };

        for gpl in [true, false] {
            let backend = if gpl { FakeBackend::gpl() } else { FakeBackend::new() };
            let report = run(&backend);
            assert_eq!((report.drawn_compiled + report.drawn_aliased, report.reopen_failures, report.failed), (2, 0, 0));
            assert!(report.is_complete(), "gpl {gpl}: {report:?}");
        }

        let mut unbound = FakeBackend::gpl();
        unbound.skip_primary_bind = true;
        let report = run(&unbound);
        assert_eq!((report.drawn_compiled + report.drawn_aliased, report.reopen_failures, report.failed), (0, 2, 2), "{report:?}");
        assert!(!report.is_complete());

        for gpl in [true, false] {
            let mut gs_less = if gpl { FakeBackend::gpl() } else { FakeBackend::new() };
            gs_less.realize_without_gs = true;
            let report = run(&gs_less);
            assert_eq!((report.drawn_compiled + report.drawn_aliased, report.reopen_failures, report.failed), (1, 1, 1), "gpl {gpl}: {report:?}");
            assert!(!report.is_complete());
        }

        let mut gs_refused = FakeBackend::new();
        gs_refused.fail_gs = true;
        let report = run(&gs_refused);
        assert_eq!((report.drawn_compiled, report.reopen_failures, report.failed), (1, 0, 1), "{report:?}");
        assert!(!report.is_complete());
    }

    #[test]
    fn injected_gs_and_quad_ps_failures_fail_reconciliation_while_other_jobs_succeed() {
        use vesuvite_gpu_abi::HostBackend;
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let real = |stage: &'static str, bytes: Vec<u8>| {
            Arc::new(Shader {
                under: crate::pipeline::interface::tests::on_records(stage, &short_hash(&bytes)),
                stage,
                hash: short_hash(&bytes),
                container: Arc::new(bytes),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
            })
        };
        let jobs = || {
            let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![real("compute", sidecar::test_containers::minimal_cs_container())], None));
            let vs = real("vertex", sidecar::test_containers::minimal_vs_container());
            let ps = real("pixel", sidecar::test_containers::minimal_ps_dual_target_container());
            let plain = test_gfx(&vs, Some(&ps), 1);
            let mut rect_state = GraphicsState::default();
            rect_state.topology = RECT_TOPOLOGY;
            rect_state.targets.num_render_targets = 1;
            let rect = test_gfx_with(&vs, Some(&ps), rect_state);
            (cs, plain, rect)
        };
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let run = |gpl: bool, fail_when_gs: bool, fail_quad_ps: bool| {
            let (cs, plain, rect) = jobs();
            let used = HashSet::from([plain.key().to_owned(), rect.key().to_owned()]);
            let quads = HashSet::from([plain.key().to_owned()]);
            let mut backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
            let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
            backend.fail_when_gs = fail_when_gs;
            backend.fail_quad_ps = fail_quad_ps;
            prepare_pipelines_with(&backend as &dyn HostBackend, vec![cs, plain, rect], &used, &quads, &opts)
        };
        for gpl in [true, false] {
            let control = run(gpl, false, false);
            assert!(control.is_complete(), "gpl {gpl}: the same catalog prepares cleanly without injection: {control:?}");
            assert_eq!(control.drawn_compiled + control.drawn_aliased, 3, "gpl {gpl}: plain, rect and the plain quad variant");
            if gpl {
                assert_eq!((control.drawn_compiled, control.drawn_aliased), (1, 2), "only the quad variant compiles monolithically under GPL");
            }
            for (why, gs, quad_ps) in [("geometry stage", true, false), ("quad pixel stage", false, true)] {
                let report = run(gpl, gs, quad_ps);
                assert_eq!(report.compute_compiled, 1, "gpl {gpl} {why}: compute still succeeds");
                assert!(report.failed > 0, "gpl {gpl} {why}: {report:?}");
                assert!(report.drawn_compiled + report.drawn_aliased >= 1, "gpl {gpl} {why}: unaffected executables still prepare");
                assert!(!report.is_complete(), "gpl {gpl} {why}");
            }
        }
    }

    fn pixel_without_quad(hash: &str) -> Arc<Shader> {
        let ps = translated_shader("pixel", hash, vec![], vec![], SpirvCapabilities::default());
        ps.note_refused(true, false, "helper lanes");
        ps
    }

    #[test]
    fn defective_records_fail_completion_while_valid_siblings_compile_under_both_scopes() {
        use crate::pipeline::created::CatalogDefect;
        let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "f302_cs")], None));
        let vs = test_shader("vertex", "f302_vs");
        let valid = test_gfx(&vs, Some(&test_shader("pixel", "f302_ps")), 1);
        let replaced = pixel_without_quad("f302_replaced_ps");
        let quad_base = test_gfx(&test_shader("vertex", "f302_quad_vs"), Some(&replaced), 1);
        let explicit_quad = Arc::new(Pending::quad_of(&quad_base));
        let requested_base = test_gfx(&test_shader("vertex", "f302_req_vs"), Some(&replaced), 1);
        let mut g = GraphicsState::default();
        g.topology = 3;
        let shaderless = Arc::new(crate::pipeline::interface::tests::pending(Vec::new(), Some(Box::new(g))));
        let stateless = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("vertex", "f302_nostate_vs"), test_shader("pixel", "f302_nostate_ps")], None));
        let used = HashSet::from([cs.key().to_owned(), valid.key().to_owned()]);
        let unplanned = |job: &Arc<Pending>| CatalogDefect::UnplannedSkip { key: job.key().to_owned() };
        let unbuildable = |job: &Arc<Pending>| CatalogDefect::UnbuildableQuadVariant { key: job.key().to_owned() };
        let cases: [(&str, Vec<Arc<Pending>>, HashSet<String>, CatalogDefect, usize); 5] = [
            ("shaderless record", vec![shaderless.clone()], HashSet::new(), unplanned(&shaderless), 0),
            ("missing graphics state", vec![stateless.clone()], HashSet::new(), unplanned(&stateless), 0),
            ("explicit unbuildable quad", vec![quad_base.clone(), explicit_quad.clone()], HashSet::new(), unbuildable(&quad_base), 1),
            (
                "requested unbuildable quad",
                vec![requested_base.clone()],
                HashSet::from([requested_base.key().to_owned()]),
                unbuildable(&requested_base),
                1,
            ),
            ("unbuildable quad without its base", vec![explicit_quad.clone()], HashSet::new(), unbuildable(&quad_base), 1),
        ];
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        for scope in [GplPrewarmScope::FullCorpus, GplPrewarmScope::BoundedStartup] {
            for (why, defective, quads, defect, unbuildable_variants) in &cases {
                let mut jobs = vec![cs.clone(), valid.clone()];
                jobs.extend(defective.iter().cloned());
                let plan = super::plan_catalog_prewarm(&jobs, &used, quads, scope, true, &[], Vec::new());
                assert_eq!(plan.defects, [defect.clone()], "{scope:?} {why}: the record is accounted before any bounded filter");
                assert!(plan.excluded.is_empty(), "{scope:?} {why}: never hidden as an exclusion");
                let hidden = [&shaderless, &stateless, &explicit_quad];
                assert!(!plan.deferred.iter().any(|j| hidden.iter().any(|h| h.key() == j.key())), "{scope:?} {why}: never deferred");
                assert_eq!(plan.unbuildable_variants.len(), *unbuildable_variants, "{scope:?} {why}");

                let backend = FakeBackend::gpl();
                let report = super::prepare_catalog(&backend, jobs.clone(), &used, quads, &opts, scope);
                assert_eq!(report.compute_compiled, 1, "{scope:?} {why}: {report:?}");
                assert!(report.drawn_compiled + report.drawn_aliased >= 1 && report.pre_rast_compiled >= 1, "{scope:?} {why}: {report:?}");
                assert_eq!((report.failed, report.untranslated, report.reopen_failures), (0, 0, 0), "{scope:?} {why}: {report:?}");
                assert_eq!((report.catalog_defects, report.unbuildable_variants), (1, *unbuildable_variants), "{scope:?} {why}");
                assert!(!report.is_complete(), "{scope:?} {why}: {report:?}");
                assert!(
                    !backend.mono_calls.lock().unwrap().iter().any(|(k, quad)| *quad && *k == explicit_quad.key()),
                    "{scope:?} {why}: the unbuildable variant is never compiled"
                );
            }
        }

        let reviewed = [
            super::CatalogExclusion { key: shaderless.key().to_owned(), reason: "reviewed".into() },
            super::CatalogExclusion { key: stateless.key().to_owned(), reason: "reviewed".into() },
            super::CatalogExclusion { key: explicit_quad.key().to_owned(), reason: "reviewed".into() },
        ];
        let jobs = vec![cs.clone(), valid.clone(), shaderless.clone(), stateless.clone(), quad_base.clone(), explicit_quad.clone()];
        let plan = super::plan_catalog_prewarm(&jobs, &used, &HashSet::new(), GplPrewarmScope::FullCorpus, true, &reviewed, Vec::new());
        assert!(plan.defects.is_empty() && plan.unbuildable_variants.is_empty(), "{:?}", plan.defects);
        assert_eq!(plan.excluded, reviewed, "only reviewed exclusions are excluded");
    }

    #[test]
    fn same_shape_wrong_digest_alias_is_rejected_and_rebuilt_on_gpl_and_monolithic() {
        use vesuvite_gpu_abi::HostBackend;
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let real = |stage: &'static str, bytes: Vec<u8>| {
            Arc::new(Shader {
                under: crate::pipeline::interface::tests::on_records(stage, &short_hash(&bytes)),
                stage,
                hash: short_hash(&bytes),
                container: Arc::new(bytes),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
            })
        };
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        for gpl in [true, false] {
            let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![real("compute", sidecar::test_containers::minimal_cs_container())], None));
            let vs = real("vertex", sidecar::test_containers::minimal_vs_container());
            let ps = real("pixel", sidecar::test_containers::minimal_ps_dual_target_container());
            let gfx = test_gfx(&vs, Some(&ps), 1);
            let drawn = HashSet::from([gfx.key().to_owned()]);
            let store = Arc::new(PersistedBinaryStore::default());
            let backend = StatefulHostBackend::new(Arc::clone(&store), gpl);
            let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
            let run = || prepare_pipelines_with(&backend as &dyn HostBackend, vec![cs.clone(), gfx.clone()], &drawn, &HashSet::new(), &opts);
            let cold = run();
            assert!(cold.is_complete(), "gpl {gpl}: {cold:?}");
            assert!(ps.translated.get().is_some_and(Option::is_some), "the cold run translated the shaders");

            let mode = backend.cache_mode();
            let g = gfx.effective_graphics().unwrap();
            let cs_alias = sidecar::alias_of_pending(cs.key(), cs.shaders(), None, false, mode);
            let primary = sidecar::alias_of_pending(gfx.key(), gfx.shaders(), Some(g), false, mode);
            let mono = sidecar::alias_of_pending(&format!("{}:mono", gfx.key()), gfx.shaders(), Some(g), false, mode);
            let mut cases = vec![("compute", cs_alias), ("primary", primary)];
            if !gpl {
                cases.push(("mono", mono));
            }
            for (what, alias) in cases {
                let exact = store.get_sidecar(&alias).expect("bound alias");
                store.corrupt_sidecar_first_id(&alias);
                let stale = sidecar::decode(&store.get_sidecar(&alias).unwrap()).unwrap();
                assert_eq!(stale.ids.len(), sidecar::decode(&exact).unwrap().ids.len(), "same shape, wrong digest");
                let report = run();
                let rebuilt = if what == "compute" {
                    (report.compute_skipped, report.compute_compiled + report.compute_aliased)
                } else {
                    (report.drawn_skipped, report.drawn_compiled + report.drawn_aliased)
                };
                assert_eq!(rebuilt, (0, 1), "gpl {gpl} {what}: the wrong-digest alias is rejected and rebuilt: {report:?}");
                assert_eq!(store.get_sidecar(&alias), Some(exact), "gpl {gpl} {what}: the exact sidecar is restored");
                assert!(report.is_complete(), "gpl {gpl} {what}: {report:?}");
                let warm = run();
                assert_eq!((warm.compute_skipped, warm.drawn_skipped), (1, 1), "gpl {gpl} {what}: {warm:?}");
            }
        }
    }

    #[test]
    fn legacy_or_gs_less_pre_rast_stage_alias_is_rejected_and_rebuilt_without_translations() {
        let vs = test_shader("vertex", "f303b_vs");
        let mut rect_state = GraphicsState::default();
        rect_state.topology = RECT_TOPOLOGY;
        let rect = test_gfx_with(&vs, None, rect_state);
        let used = HashSet::from([rect.key().to_owned()]);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let pre_alias = |backend: &FakeBackend| {
            let key = sidecar::PreRastRequestKey::of(rect.shaders(), rect.effective_graphics().unwrap(), &backend.caps).unwrap();
            sidecar::pre_stage_alias(&key, backend.cache_mode())
        };
        let gs_less_meta = sidecar::PreRastStageSidecar { mesh: false, rects: false, pre_rast_id: [7u8; 32] };
        let gs_less = |alias: &[u8; 32]| sidecar::encode_pre_rast_stage_sidecar_bound(alias, &gs_less_meta, alias);
        let stale_of: [(&str, &dyn Fn(&[u8; 32]) -> Vec<u8>); 3] = [
            ("legacy empty sidecar", &|_| Vec::new()),
            ("unbound v1 sidecar", &|_| sidecar::encode_pre_rast_stage_sidecar(&gs_less_meta)),
            ("bound GS-less sidecar", &gs_less),
        ];
        for (why, stale_of) in stale_of {
            let backend = FakeBackend::gpl();
            let cold = prepare_pipelines_with(&backend, vec![rect.clone()], &used, &HashSet::new(), &opts);
            assert!(cold.is_complete(), "{why}: {cold:?}");
            let plan = super::plan_catalog_prewarm(&[rect.clone()], &used, &HashSet::new(), GplPrewarmScope::FullCorpus, true, &[], Vec::new());
            let stage_jobs = plan.stage_jobs();
            let coverage = super::collect_frag_coverage(&stage_jobs);
            let to_resolve = || super::warm_jobs_to_resolve(&backend, &plan, &backend.caps, backend.cache_mode(), &coverage, true, 1);
            assert!(to_resolve().is_empty(), "{why}: the cold run left every alias exact");
            let alias = pre_alias(&backend);
            backend.insert_stage_alias(alias, stale_of(&alias));
            assert!(backend.has_alias(&alias), "{why}: the stale alias still names a stored key");
            assert_eq!(to_resolve().iter().map(|j| j.key()).collect::<Vec<_>>(), [rect.key()], "{why}: never skipped during resolution");

            let report = prepare_pipelines_with(&backend, vec![rect.clone()], &used, &HashSet::new(), &opts);
            assert_eq!(report.pre_rast_skipped, 0, "{why}: {report:?}");
            assert_eq!(backend.pre_rast_calls.lock().unwrap().len(), 2, "{why}: rebuilt");
            let meta = sidecar::decode_pre_rast_stage_sidecar(&backend.get_sidecar(&alias).unwrap()).expect("rebuilt sidecar");
            assert!(meta.rects && !meta.mesh, "{why}: {meta:?}");
            assert!(report.is_complete(), "{why}: {report:?}");
            assert!(vs.translated.get().is_none(), "{why}: no shader was translated");
            let warm = prepare_pipelines_with(&backend, vec![rect.clone()], &used, &HashSet::new(), &opts);
            assert_eq!(warm.pre_rast_skipped, 1, "{why}: {warm:?}");
        }

        let mut realizes_gs_less = FakeBackend::gpl();
        realizes_gs_less.pre_rast_without_gs = true;
        let report = prepare_pipelines_with(&realizes_gs_less, vec![rect.clone()], &used, &HashSet::new(), &opts);
        assert_eq!((report.pre_rast_compiled, report.reopen_failures, report.failed), (0, 1, 1), "{report:?}");
        assert!(!report.is_complete());
    }

    #[test]
    fn f302_pixel_only_graphics_record_fails_reconciliation_alongside_valid_compute() {
        use crate::pipeline::created::CatalogDefect;
        let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "f302p_cs")], None));
        let mut g = GraphicsState::default();
        g.topology = 3;
        g.targets.num_render_targets = 1;
        let pixel_only = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("pixel", "f302p_ps")], Some(Box::new(g.clone()))));
        let hull = Arc::new(crate::pipeline::interface::tests::pending(
            vec![test_shader("vertex", "f302p_hs_vs"), test_shader("hull", "f302p_hs"), test_shader("pixel", "f302p_hs_ps")],
            Some(Box::new(g)),
        ));
        assert!(pixel_only.effective_graphics().is_some() && hull.effective_graphics().is_some(), "both carry valid graphics state");
        let used = HashSet::from([cs.key().to_owned()]);
        let quads = HashSet::new();
        let jobs = vec![cs.clone(), pixel_only.clone(), hull.clone()];
        let defective = [&pixel_only, &hull];
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        for gpl in [true, false] {
            for scope in [GplPrewarmScope::FullCorpus, GplPrewarmScope::BoundedStartup] {
                let plan = super::plan_catalog_prewarm(&jobs, &used, &quads, scope, gpl, &[], Vec::new());
                let want: Vec<CatalogDefect> =
                    defective.iter().map(|j| CatalogDefect::UnplannedSkip { key: j.key().to_owned() }).collect();
                assert_eq!(plan.defects, want, "gpl {gpl} {scope:?}: accounted before any bounded filter");
                let planned = |j: &Arc<Pending>| {
                    plan.all_graphics_for_stages.iter().chain(&plan.monolithic_executables).any(|r| r.job.key() == j.key())
                        || plan.deferred.iter().chain(&plan.compute_jobs).any(|p| p.key() == j.key())
                };
                assert!(!defective.iter().any(|j| planned(*j)),"gpl {gpl} {scope:?}: never planned, deferred or staged");
                assert!(plan.excluded.is_empty(), "gpl {gpl} {scope:?}: never hidden as an exclusion");
                assert_eq!(plan.compute_jobs.len(), 1, "gpl {gpl} {scope:?}");

                let backend = if gpl { FakeBackend::gpl() } else { FakeBackend::new() };
                let report = super::prepare_catalog(&backend, jobs.clone(), &used, &quads, &opts, scope);
                assert_eq!(report.compute_compiled, 1, "gpl {gpl} {scope:?}: the valid compute still compiles: {report:?}");
                assert_eq!((report.failed, report.untranslated, report.reopen_failures), (0, 0, 0), "gpl {gpl} {scope:?}: {report:?}");
                assert_eq!(report.catalog_defects, 2, "gpl {gpl} {scope:?}: {report:?}");
                assert!(!report.is_complete(), "gpl {gpl} {scope:?}: {report:?}");
                assert!(backend.mono_calls.lock().unwrap().is_empty(), "gpl {gpl} {scope:?}: no executable for a producerless record");
                assert!(backend.pre_rast_calls.lock().unwrap().is_empty() && backend.frag_calls.lock().unwrap().is_empty());
            }
        }

        let reviewed: Vec<super::CatalogExclusion> = defective
            .iter()
            .map(|j| super::CatalogExclusion { key: j.key().to_owned(), reason: "reviewed".into() })
            .collect();
        let plan = super::plan_catalog_prewarm(&jobs, &used, &quads, GplPrewarmScope::FullCorpus, true, &reviewed, Vec::new());
        assert!(plan.defects.is_empty(), "{:?}", plan.defects);
        assert_eq!(plan.excluded, reviewed, "only a reviewed exclusion leaves a producerless record out cleanly");
    }

    #[test]
    fn f303_fresh_process_rejects_swapped_binary_key_or_legacy_v2_or_copied_alias_and_rebuilds() {
        use vesuvite_gpu_abi::HostBackend;
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let real = |stage: &'static str, hash: String, bytes: Vec<u8>| {
            Arc::new(Shader {
                under: crate::pipeline::interface::tests::on_records(stage, &hash),
                stage,
                hash,
                container: Arc::new(bytes),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
            })
        };
        let fresh = |tag: &str| {
            let cs = real("compute", format!("f3030000{tag}0c50"), sidecar::test_containers::minimal_cs_container());
            let vs = real("vertex", format!("f3030000{tag}0e50"), sidecar::test_containers::minimal_vs_container());
            let ps = real("pixel", format!("f3030000{tag}0f50"), sidecar::test_containers::minimal_ps_dual_target_container());
            (Arc::new(crate::pipeline::interface::tests::pending(vec![cs], None)), test_gfx(&vs, Some(&ps), 1))
        };
        let untranslated = |jobs: &[&Arc<Pending>]| jobs.iter().flat_map(|j| j.shaders()).all(|s| s.translated.get().is_none());
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        for gpl in [true, false] {
            let store = Arc::new(PersistedBinaryStore::default());
            let backend = StatefulHostBackend::new(Arc::clone(&store), gpl);
            let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
            let mode = backend.cache_mode();
            let run = |cs: &Arc<Pending>, gfx: &Arc<Pending>, extra: Vec<Arc<Pending>>| {
                let mut drawn = HashSet::from([gfx.key().to_owned()]);
                drawn.extend(extra.iter().filter(|j| !j.is_compute()).map(|j| j.key().to_owned()));
                let mut jobs = vec![cs.clone(), gfx.clone()];
                jobs.extend(extra);
                prepare_pipelines_with(&backend as &dyn HostBackend, jobs, &drawn, &HashSet::new(), &opts)
            };
            let (cs_a, gfx_a) = fresh("aaaa");
            let (cs_b, gfx_b) = fresh("bbbb");
            let cold = run(&cs_a, &gfx_a, vec![cs_b.clone(), gfx_b.clone()]);
            assert!(cold.is_complete(), "gpl {gpl}: {cold:?}");

            let aliases_of = |cs: &Arc<Pending>, gfx: &Arc<Pending>| {
                let g = gfx.effective_graphics().unwrap();
                let mut list = vec![
                    ("compute", sidecar::alias_of_pending(cs.key(), cs.shaders(), None, false, mode)),
                    ("primary", sidecar::alias_of_pending(gfx.key(), gfx.shaders(), Some(g), false, mode)),
                ];
                if !gpl {
                    list.push(("mono", sidecar::alias_of_pending(&format!("{}:mono", gfx.key()), gfx.shaders(), Some(g), false, mode)));
                }
                list
            };
            let targets = aliases_of(&cs_a, &gfx_a);
            let twins = aliases_of(&cs_b, &gfx_b);
            let exact: Vec<(Vec<[u8; 32]>, Vec<u8>)> = targets
                .iter()
                .map(|(what, a)| {
                    (
                        store.alias_keys(a).unwrap_or_else(|| panic!("gpl {gpl} {what}: bound keys")),
                        store.get_sidecar(a).unwrap_or_else(|| panic!("gpl {gpl} {what}: bound sidecar")),
                    )
                })
                .collect();
            let all_keys: Vec<[u8; 32]> = exact.iter().flat_map(|(k, _)| k.iter().copied()).collect();

            for (((what, alias), (_, twin)), (keys, bytes)) in targets.iter().zip(&twins).zip(&exact) {
                let decoded = sidecar::decode(bytes).expect("bound sidecar decodes");
                assert!(decoded.has_valid_evidence(alias, keys), "gpl {gpl} {what}: the cold run seals v3 evidence");
                assert_ne!(alias, twin, "gpl {gpl} {what}: distinct same-shape pipelines");
                let other = all_keys.iter().copied().find(|k| !keys.contains(k)).expect("another persisted binary key");
                let mut swapped = keys.clone();
                swapped[0] = other;
                let legacy = sidecar::encode(&sidecar::PipelineSidecar { evidence: None, ..decoded.clone() });
                let copied = store.get_sidecar(twin).expect("twin alias bound");
                assert_ne!(&copied, bytes, "gpl {gpl} {what}: the twin's evidence names the twin alias");
                let mut forged = decoded.clone();
                forged.ids[0][0] ^= 0xff;
                let tampered = sidecar::encode(&forged);
                let cases = [
                    ("swapped binary key", swapped, bytes.clone()),
                    ("legacy v2 sidecar", keys.clone(), legacy),
                    ("copied twin sidecar", keys.clone(), copied),
                    ("tampered ids", keys.clone(), tampered),
                ];
                for (case, case_keys, case_bytes) in cases {
                    let label = format!("gpl {gpl} {what} {case}");
                    let (cs_f, gfx_f) = fresh("aaaa");
                    let gf = gfx_f.effective_graphics().unwrap();
                    let primary_kind = if gpl { sidecar::AliasKind::Gpl } else { sidecar::AliasKind::Monolithic };
                    let want = match *what {
                        "compute" => sidecar::ExpectedStageIdentity::compute(),
                        "primary" => sidecar::ExpectedStageIdentity::graphics(primary_kind, gfx_f.shaders(), gf, false),
                        _ => sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Monolithic, gfx_f.shaders(), gf, false),
                    };
                    let classify = || sidecar::classify_warm_alias_exact(alias, &want, |a| store.alias_keys(a), |a| store.get_sidecar(a));
                    assert!(classify().is_ok(), "{label}: the exact alias admits a fresh shape-only probe");
                    assert!(store.put_alias_checked(*alias, &case_keys, &case_bytes, true), "{label}: tamper stored");
                    assert!(classify().is_err(), "{label}: rejected before any translation");
                    assert!(untranslated(&[&cs_f, &gfx_f]), "{label}: fresh process");

                    let report = run(&cs_f, &gfx_f, Vec::new());
                    let rebuilt = if *what == "compute" {
                        (report.compute_skipped, report.compute_compiled + report.compute_aliased)
                    } else {
                        (report.drawn_skipped, report.drawn_compiled + report.drawn_aliased)
                    };
                    assert_eq!(rebuilt, (0, 1), "{label}: rejected and rebuilt: {report:?}");
                    assert_eq!((report.failed, report.reopen_failures), (0, 0), "{label}: {report:?}");
                    assert!(report.is_complete(), "{label}: {report:?}");
                    assert_eq!(store.alias_keys(alias).as_ref(), Some(keys), "{label}: exact keys restored");
                    assert_eq!(store.get_sidecar(alias).as_ref(), Some(bytes), "{label}: exact v3 evidence restored");

                    let (cs_w, gfx_w) = fresh("aaaa");
                    let warm = run(&cs_w, &gfx_w, Vec::new());
                    assert_eq!((warm.compute_skipped, warm.drawn_skipped), (1, 1), "{label}: {warm:?}");
                    assert!(untranslated(&[&cs_w, &gfx_w]), "{label}: a genuine warm boot translates nothing");
                }
            }
        }
    }

    #[test]
    fn gpl_only_alias_sealing_preserves_full_corpus_no_binary_monolithic_and_quads() {
        let vs = translated_shader_with_words("vertex", "w6a_vs", vec![], vec![], SpirvCapabilities::default(), SPIRV_HEADER.to_vec());
        let ps = translated_shader_with_words("pixel", "w6a_ps", vec![], vec![], SpirvCapabilities::default(), SPIRV_HEADER.to_vec());
        let g1 = test_gfx(&vs, Some(&ps), 1);
        let g2 = test_gfx(&vs, None, 0);
        let drawn = HashSet::from([g1.key().to_owned(), g2.key().to_owned()]);
        let quads = HashSet::from([g1.key().to_owned()]);
        let jobs = vec![Arc::clone(&g1), Arc::clone(&g2)];

        // 1. Live FullCorpus plan_catalog_prewarm still schedules every drawn + quad executable unchanged.
        let plan = super::plan_catalog_prewarm(&jobs, &drawn, &quads, GplPrewarmScope::FullCorpus, true, &[], Vec::new());
        assert_eq!(plan.monolithic_executables.len(), 3, "FullCorpus plan keeps drawn + quad executables intact");

        // 2. Default GPL + pipeline_binary: seals non-quad drawn aliases directly (0 monolithic), compiles only quad monolithically.
        let gpl_bin = FakeBackend::gpl();
        let default_opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let rep = prepare_pipelines_with(&gpl_bin, jobs.clone(), &drawn, &quads, &default_opts);
        assert!(rep.is_complete(), "{rep:?}");
        assert_eq!((rep.drawn_total, rep.drawn_compiled, rep.drawn_aliased), (3, 1, 2));
        assert_eq!(*gpl_bin.mono_calls.lock().unwrap(), [(g1.key().to_owned(), true)]);
        assert_eq!(gpl_bin.seal_gpl_calls.lock().unwrap().len(), 2);

        // 3. Explicit --monolithic opt-in compiles all 3 monolithically.
        let gpl_mono = FakeBackend::gpl();
        let mono_opts = PrepareOptions { threads: Some(1), monolithic: true, ..Default::default() };
        let rep_mono = prepare_pipelines_with(&gpl_mono, jobs.clone(), &drawn, &quads, &mono_opts);
        assert!(rep_mono.is_complete(), "{rep_mono:?}");
        assert_eq!((rep_mono.drawn_total, rep_mono.drawn_compiled, rep_mono.drawn_aliased), (3, 3, 0));
        assert_eq!(gpl_mono.mono_calls.lock().unwrap().len(), 3);
        assert!(gpl_mono.seal_gpl_calls.lock().unwrap().is_empty());

        // 4. GPL without pipeline_binary (!binary_active) compiles all 3 monolithically.
        let mut gpl_no_bin = FakeBackend::gpl();
        gpl_no_bin.binary_active = false;
        let rep_no_bin = prepare_pipelines_with(&gpl_no_bin, jobs.clone(), &drawn, &quads, &default_opts);
        assert!(rep_no_bin.is_complete(), "{rep_no_bin:?}");
        assert_eq!((rep_no_bin.drawn_total, rep_no_bin.drawn_compiled), (3, 3));
        assert_eq!(gpl_no_bin.mono_calls.lock().unwrap().len(), 3);

        // 5. !gpl compiles all 3 monolithically.
        let non_gpl = FakeBackend::new();
        let rep_non_gpl = prepare_pipelines_with(&non_gpl, jobs, &drawn, &quads, &default_opts);
        assert!(rep_non_gpl.is_complete(), "{rep_non_gpl:?}");
        assert_eq!((rep_non_gpl.drawn_total, rep_non_gpl.drawn_compiled), (3, 3));
        assert_eq!(non_gpl.mono_calls.lock().unwrap().len(), 3);
    }

    #[test]
    fn canonical_stage_key_pre_dedup_compiles_once_and_binds_all_aliases() {
        use vesuvite_gpu_abi::HostBackend;
        let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let real = |stage: &'static str, hash: &str, bytes: Vec<u8>| {
            Arc::new(Shader {
                stage,
                hash: hash.to_owned(),
                container: Arc::new(bytes),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records(stage, &hash),
            })
        };
        // Two distinct shader hashes with identical container/SPIR-V produce distinct request aliases but identical canonical stage IDs.
        let cs_a = Arc::new(crate::pipeline::interface::tests::pending(vec![real("compute", "dedup_cs_aaaa0001", sidecar::test_containers::minimal_cs_container())], None));
        let cs_b = Arc::new(crate::pipeline::interface::tests::pending(vec![real("compute", "dedup_cs_bbbb0002", sidecar::test_containers::minimal_cs_container())], None));
        let vs_a = real("vertex", "dedup_vs_aaaa0001", sidecar::test_containers::minimal_vs_container());
        let vs_b = real("vertex", "dedup_vs_bbbb0002", sidecar::test_containers::minimal_vs_container());
        let ps_a = real("pixel", "dedup_ps_aaaa0001", sidecar::test_containers::minimal_ps_dual_target_container());
        let ps_b = real("pixel", "dedup_ps_bbbb0002", sidecar::test_containers::minimal_ps_dual_target_container());
        let gfx_a = test_gfx(&vs_a, Some(&ps_a), 1);
        let gfx_b = test_gfx(&vs_b, Some(&ps_b), 1);

        let store = Arc::new(PersistedBinaryStore::default());
        let backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let opts = PrepareOptions { threads: Some(2), ..Default::default() };
        let report = prepare_pipelines_with(
            &backend as &dyn HostBackend,
            vec![cs_a.clone(), cs_b.clone(), gfx_a.clone(), gfx_b.clone()],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert!(report.is_complete(), "{report:?}");
        assert_eq!((report.compute_total, report.compute_compiled, report.compute_aliased), (2, 1, 1));
        assert_eq!((report.pre_rast_total, report.pre_rast_compiled, report.pre_rast_aliased), (2, 1, 1));
        assert_eq!((report.frag_total, report.frag_compiled, report.frag_aliased), (2, 1, 1));
        // Only 3 backend precompile calls total (1 compute + 1 pre-rast + 1 frag), proving zero duplicate dispatch!
        assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 3);

        // Warm second run skips every alias (both primary and deduplicated extras).
        let warm = prepare_pipelines_with(
            &backend as &dyn HostBackend,
            vec![cs_a, cs_b, gfx_a, gfx_b],
            &HashSet::new(),
            &HashSet::new(),
            &opts,
        );
        assert_eq!((warm.compute_skipped, warm.pre_rast_skipped, warm.frag_skipped), (2, 2, 2));
        assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn giant_concurrency_cap_and_interleaving_bound_active_giants_and_keep_small_jobs_flowing() {
        for total_shards in 1..=16 {
            let sum: usize = (0..total_shards).map(|i| super::giant_cap_for_shard(i, total_shards)).sum();
            assert!(sum <= super::MAX_CONCURRENT_GIANTS_HOST, "shards={total_shards} sum={sum}");
            for i in 0..total_shards {
                let cap = super::giant_cap_for_shard(i, total_shards);
                assert!(cap <= super::MAX_CONCURRENT_GIANTS_PER_SHARD);
                if total_shards <= super::MAX_CONCURRENT_GIANTS_HOST {
                    assert!(cap >= 1, "shards={total_shards} i={i} cap={cap}");
                }
            }
        }
        assert_eq!(super::GIANT_SPIRV_BYTES, 768 * 1024);
        assert_eq!(super::giant_cap_for_shard(8, 8), 0);
        // Explicit/env shard requests scale past MAX_CONCURRENT_GIANTS_HOST up to MAX_SHARDS.
        assert_eq!(super::plan_shards(Some(8), None, None, 16, 100, None).shards, 8);
        assert_eq!(super::plan_shards(None, Some("12"), None, 16, 100, None).shards, 12);
        assert_eq!(super::plan_shards(Some(96), None, None, 16, 100, None).shards, super::MAX_SHARDS);

        // Interleaving places at most `giant_cap` giants at the front then interleaves small jobs.
        let ordered = super::interleave_giants(
            vec![("g1", true), ("g2", true), ("g3", true), ("g4", true), ("s1", false), ("s2", false), ("s3", false), ("s4", false)],
            |(_, g)| *g,
            2,
            4,
        );
        assert_eq!(ordered[0].0, "g1");
        assert_eq!(ordered[1].0, "g2");
        assert!(!ordered[2].1 && !ordered[3].1, "small jobs must interleave right after initial giant_cap: {ordered:?}");

        // WeightGate with giant cap=2 never allows >2 concurrent giants while letting small jobs pass.
        let gate = Arc::new(super::WeightGate::with_giant_cap(u64::MAX, 2));
        let active_giants = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_giants_seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let small_ran_during_giants = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let jobs: Vec<(usize, u64, bool)> = vec![
            (0, 100, true),
            (1, 100, true),
            (2, 100, true),
            (3, 100, true),
            (4, 10, false),
            (5, 10, false),
        ];
        std::thread::scope(|scope| {
            for (idx, w, is_giant) in jobs {
                let gate = Arc::clone(&gate);
                let active_giants = Arc::clone(&active_giants);
                let max_giants_seen = Arc::clone(&max_giants_seen);
                let small_ran_during_giants = Arc::clone(&small_ran_during_giants);
                scope.spawn(move || {
                    let _permit = gate.admit_weighted(idx, || (w, is_giant));
                    if is_giant {
                        let cur = active_giants.fetch_add(1, Ordering::SeqCst) + 1;
                        max_giants_seen.fetch_max(cur, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(15));
                        active_giants.fetch_sub(1, Ordering::SeqCst);
                    } else if active_giants.load(Ordering::SeqCst) > 0 {
                        small_ran_during_giants.store(true, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!(max_giants_seen.load(Ordering::SeqCst) <= 2, "concurrent giants exceeded cap=2");
    }

    #[test]
    fn shard_plan_saturates_cores_and_worker_plan_result_v2_roundtrip() {
        // Conservative fallback when OS available RAM is unknown, always N x 1 when sharded.
        assert_eq!(super::plan_shards(None, None, None, 24, 100, None), super::ShardPlan { shards: 12, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(None, None, None, 16, 100, None), super::ShardPlan { shards: 8, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(None, None, None, 12, 100, None), super::ShardPlan { shards: 6, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(None, None, None, 8, 100, None), super::ShardPlan { shards: 4, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(None, None, None, 6, 100, None), super::ShardPlan { shards: 3, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(None, None, None, 4, 100, None), super::ShardPlan { shards: 1, threads_per_shard: 4 });
        // SMT-aware N x 1 scaling on 12C/24T with 768 MiB per shard + 3 GiB host reserve.
        assert_eq!(
            super::plan_shards(None, None, None, 24, 10_000, Some(45 << 30)),
            super::ShardPlan { shards: 23, threads_per_shard: 1 }
        );
        assert_eq!(
            super::plan_shards(None, None, None, 24, 10_000, Some(21 << 30)),
            super::ShardPlan { shards: 23, threads_per_shard: 1 }
        );
        assert_eq!(
            super::plan_shards(None, None, None, 24, 10_000, Some(20 << 30)),
            super::ShardPlan { shards: 22, threads_per_shard: 1 }
        );
        assert_eq!(
            super::plan_shards(None, None, None, 24, 10_000, Some(18 << 30)),
            super::ShardPlan { shards: 20, threads_per_shard: 1 }
        );
        assert_eq!(
            super::plan_shards(None, None, None, 24, 10_000, Some(17 << 30)),
            super::ShardPlan { shards: 18, threads_per_shard: 1 }
        );
        assert_eq!(
            super::plan_shards(None, None, None, 24, 10_000, Some(12 << 30)),
            super::ShardPlan { shards: 12, threads_per_shard: 1 }
        );
        assert_eq!(
            super::plan_shards(None, None, None, 24, 10_000, Some(4 << 30)),
            super::ShardPlan { shards: 1, threads_per_shard: 12 }
        );
        assert_eq!(
            super::plan_shards(None, None, None, 32, 10_000, Some(64 << 30)),
            super::ShardPlan { shards: 31, threads_per_shard: 1 }
        );
        for logical in [6, 7, 8, 12, 16, 24, 32, 64, 96, 128] {
            for avail in [None, Some(12 << 30), Some(48 << 30), Some(128 << 30)] {
                let plan = super::plan_shards(None, None, None, logical, 10_000, avail);
                assert!(plan.shards <= super::MAX_SHARDS, "logical={logical} avail={avail:?} {plan:?}");
                if plan.shards > 1 {
                    assert_eq!(plan.threads_per_shard, 1, "sharded auto plan must be N x 1: {plan:?}");
                }
                if let Some(bytes) = avail {
                    let usable = bytes.saturating_sub(super::HOST_RAM_SAFETY_RESERVE_BYTES);
                    let max_by_ram = (usable / super::MIN_AVAIL_BYTES_PER_SHARD).max(1) as usize;
                    assert!(plan.shards <= max_by_ram, "logical={logical} avail={bytes} {plan:?}");
                }
            }
        }
        // --shards=1 forces in-process regardless of env override; --jobs caps auto shards; explicit --shards + --jobs splits threads.
        assert_eq!(super::plan_shards(Some(1), Some("4"), Some(6), 16, 100, None), super::ShardPlan { shards: 1, threads_per_shard: 6 });
        assert_eq!(super::plan_shards(Some(4), None, Some(16), 16, 100, None), super::ShardPlan { shards: 4, threads_per_shard: 4 });
        assert_eq!(super::plan_shards(None, None, Some(8), 24, 1000, Some(48 << 30)), super::ShardPlan { shards: 8, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(None, None, Some(1), 24, 1000, Some(48 << 30)), super::ShardPlan { shards: 1, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(None, Some("3"), None, 16, 100, None), super::ShardPlan { shards: 3, threads_per_shard: 1 });
        assert_eq!(super::plan_shards(Some(4), None, None, 16, 1, None).shards, 1);
        assert_eq!(super::plan_shards(None, None, None, 16, 2, None), super::ShardPlan { shards: 2, threads_per_shard: 1 });

        assert_eq!(super::host_giant_cap_for_ram(23, 12, Some(30 << 30)), 23);
        assert_eq!(super::host_giant_cap_for_ram(23, 12, Some(20 << 30)), 22);
        assert_eq!(super::host_giant_cap_for_ram(23, 12, Some(18 << 30)), 20);
        assert_eq!(super::host_giant_cap_for_ram(22, 12, Some(17 << 30)), 18);
        assert_eq!(super::host_giant_cap_for_ram(22, 12, Some(16 << 30)), 17);
        assert_eq!(super::host_giant_cap_for_ram(13, 8, Some(16 << 30)), 13);
        assert_eq!(super::host_giant_cap_for_ram(22, 12, Some(10 << 30)), 12);
        assert_eq!(super::host_giant_cap_for_ram(22, 12, None), 22);
        assert_eq!(super::host_giant_cap_for_ram(2, 12, Some(25 << 30)), 2);
        assert_eq!(super::host_giant_cap_for_ram(0, 12, Some(25 << 30)), 1);
        let live_cap = super::host_giant_cap(23, 12);
        assert!((12..=23).contains(&live_cap), "live host_giant_cap out of floor..=shards: {live_cap}");

        let dir = std::env::temp_dir().join(format!("vesuvite-shard-ipc-v3-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let plan = super::ShardWorkerPlan {
            shard_index: 1,
            total_shards: 4,
            threads: 4,
            host_giant_cap: 6,
            budget_bytes: 2 << 30,
            conservative_variants: true,
            monolithic: false,
            expected_fingerprint: [0xab; 32],
            catalog_dir: dir.join("cat"),
            shader_cache_dir: dir.join("shaders"),
            shard_store_dir: dir.join("store"),
            result_path: dir.join("result.txt"),
            work_queue_path: dir.join("work-queue.txt"),
            work_state_path: dir.join("work-queue.state"),
        };
        let plan_path = dir.join("plan.txt");
        plan.write_to_file(&plan_path).expect("write plan");
        assert_eq!(super::ShardWorkerPlan::read_from_file(&plan_path).expect("read plan"), plan);

        let result = super::ShardWorkerResult {
            shard_index: 1,
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 560,
            driver_id: 4,
            pipeline_cache_uuid: [0x12; 16],
            driver_uuid: [0x34; 16],
            device_uuid: [0x56; 16],
            luid: Some([0x78; 8]),
            global_key: vec![0x9a; 20],
            cache_mode_bits: 3,
            subgroup_size: 32,
            fingerprint: [0xab; 32],
            store_root: dir.join("store/pipeline-binaries/abababababababab"),
            report: PrepareReport { compute_compiled: 1, pre_rast_compiled: 2, failed: 3, untranslated: 1, ..PrepareReport::default() },
            unverified_compute_keys: vec!["cs:key:1".to_owned()],
            unverified_pre_rast_aliases: vec![[0x11; 32]],
            unverified_frag_aliases: vec![[0x22; 32], [0x23; 32]],
            unverified_drawn_mono_keys: vec![("quad:key".to_owned(), true), ("mono".to_owned(), false)],
        };
        result.write_to_file(&plan.result_path).expect("write result");
        let read = super::ShardWorkerResult::read_from_file(&plan.result_path).expect("read result");
        assert_eq!(read, result);
        assert_eq!(read.unverified().drawn_mono_keys, result.unverified_drawn_mono_keys);

        // Corrupt headers, V2 files, unknown/duplicate keys, bad flags and inconsistent sizing all fail closed.
        let good = std::fs::read_to_string(&plan_path).unwrap();
        for corrupt in [
            "BAD-MAGIC\n".to_owned(),
            good.replace("VSV-SHARD-PLAN-V5", "VSV-SHARD-PLAN-V4"),
            format!("{good}C=legacy_static_key\n"),
            format!("{good}threads=4\n"),
            good.replace("monolithic=0", "monolithic=yes"),
            good.replace("monolithic=0\n", ""),
            format!("{good}records=1\n"),
            good.replace("shard_index=1", "shard_index=4"),
            good.replace("threads=4", "threads=0"),
            good.replace("host_giant_cap=6", "host_giant_cap=0"),
            good.replace("budget_bytes=2147483648", "budget_bytes=0"),
            good.lines().filter(|l| !l.starts_with("work_state_path")).collect::<Vec<_>>().join("\n"),
        ] {
            std::fs::write(&plan_path, &corrupt).unwrap();
            assert!(super::ShardWorkerPlan::read_from_file(&plan_path).is_err(), "{corrupt}");
        }
        let good_result = std::fs::read_to_string(&plan.result_path).unwrap();
        for corrupt in [
            good_result.replace("VSV-SHARD-RESULT-V2", "VSV-SHARD-RESULT-V1"),
            format!("{good_result}UM=key:2\n"),
            format!("{good_result}UP=abcd\n"),
            format!("{good_result}UC=\n"),
        ] {
            std::fs::write(&plan.result_path, &corrupt).unwrap();
            assert!(super::ShardWorkerResult::read_from_file(&plan.result_path).is_err(), "{corrupt}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_work_queue_and_state_roundtrip_and_claim_each_unit_once_across_mappings() {
        let dir = std::env::temp_dir().join(format!("vesuvite-work-queue-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let queue = super::SharedWorkQueue {
            compute_groups: vec![vec!["c0".to_owned(), "c0b".to_owned()], vec!["c1".to_owned()]],
            pre_rast_groups: vec![vec![[1; 32]]],
            frag_groups: vec![vec![[2; 32], [3; 32]]],
            drawn_mono: vec![("d:0".to_owned(), true), ("d1".to_owned(), false)],
            giant_counts: [1, 0, 1, 0],
        };
        let queue_path = dir.join("work-queue.txt");
        queue.write_to_file(&queue_path).unwrap();
        assert_eq!(super::SharedWorkQueue::read_from_file(&queue_path).unwrap(), queue);
        assert_eq!((queue.units(super::QueuePhase::Compute), queue.items(super::QueuePhase::Compute)), (2, 3));
        assert_eq!(queue.giant_units(super::QueuePhase::Compute), 1);
        for corrupt in [
            "VSV-WORK-QUEUE-V1\n",
            "VSV-WORK-QUEUE-V2\nX=1\n",
            "VSV-WORK-QUEUE-V2\nG=0,0,0,0\nP=zz\n",
            "VSV-WORK-QUEUE-V2\nG=0,0,0,0\nM=k:7\n",
            "VSV-WORK-QUEUE-V2\nG=5,0,0,0\nC=c0\n",
            "VSV-WORK-QUEUE-V2\nC=c0\n",
        ] {
            std::fs::write(&queue_path, corrupt).unwrap();
            assert!(super::SharedWorkQueue::read_from_file(&queue_path).is_err(), "{corrupt}");
        }
        let bad_key = super::SharedWorkQueue { compute_groups: vec![vec!["tab\tkey".to_owned()]], ..Default::default() };
        assert!(bad_key.write_to_file(&queue_path).is_err());
        let bad_giants = super::SharedWorkQueue { giant_counts: [2, 0, 0, 0], ..Default::default() };
        assert!(bad_giants.write_to_file(&queue_path).is_err());

        let state_path = dir.join("work-queue.state");
        let parent = super::SharedWorkQueueState::create(&state_path).unwrap();
        assert_eq!(std::fs::metadata(&state_path).unwrap().len(), 4096);
        // Independent opens stand in for separate worker processes sharing one state file.
        let workers: Vec<_> = (0..4).map(|_| super::SharedWorkQueueState::open(&state_path).unwrap()).collect();
        let claimed = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for state in &workers {
                let claimed = &claimed;
                scope.spawn(move || loop {
                    let idx = state.claim_next(super::QueuePhase::Frag);
                    if idx >= 1000 {
                        break;
                    }
                    claimed.lock().unwrap().push(idx);
                    state.record_done(super::QueuePhase::Frag, 1, 2);
                });
            }
        });
        let mut claimed = claimed.into_inner().unwrap();
        claimed.sort_unstable();
        assert_eq!(claimed, (0..1000).collect::<Vec<u64>>(), "every unit claimed exactly once");
        workers[0].record_panic(super::QueuePhase::Frag);
        let snap = parent.snapshot();
        assert_eq!(snap.done_units, [0, 0, 1000, 0]);
        assert_eq!(snap.done_items, [0, 0, 2000, 0]);
        assert_eq!(snap.panicked, [0, 0, 1, 0]);
        drop(workers);
        drop(parent);

        std::fs::write(&state_path, vec![0u8; 4096]).unwrap();
        assert!(super::SharedWorkQueueState::open(&state_path).is_err(), "zeroed magic must fail closed");
        std::fs::write(&state_path, vec![0u8; 64]).unwrap();
        assert!(super::SharedWorkQueueState::open(&state_path).is_err(), "short state must fail closed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_work_queue_enforces_host_giant_cap_zero_wait_non_giant_stealing_and_raii_release() {
        within_deadline(|| {
            use std::sync::atomic::{AtomicBool, AtomicUsize};
            use std::time::{Duration, Instant};

            let dir = std::env::temp_dir().join(format!("vesuvite-giant-cap-queue-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let state_path = dir.join("work-queue.state");
            let parent = super::SharedWorkQueueState::create(&state_path).unwrap();

            // Bypass WeightGate in single-threaded shards never blocks and reports zero gate wait.
            let bypass_gate = super::WeightGate::bypass(1024);
            let permit = bypass_gate.admit_weighted(0, || panic!("bypass gate must not weigh or wait"));
            assert_eq!(permit.gate_wait_ms, 0);
            assert_eq!(permit.active, 1);
            drop(permit);

            // 6 giants (indices 0..6) + 18 non-giants (indices 6..24), host giant cap = 2 across 6 workers.
            let workers: Vec<_> = (0..6).map(|_| super::SharedWorkQueueState::open(&state_path).unwrap()).collect();
            let active_giants_observed = AtomicUsize::new(0);
            let max_giants_observed = AtomicUsize::new(0);
            let non_giants_while_capped = AtomicUsize::new(0);
            let claimed_indices = Mutex::new(Vec::new());
            let phase = super::QueuePhase::Compute;

            std::thread::scope(|scope| {
                for state in &workers {
                    let active_giants_observed = &active_giants_observed;
                    let max_giants_observed = &max_giants_observed;
                    let non_giants_while_capped = &non_giants_while_capped;
                    let claimed_indices = &claimed_indices;
                    scope.spawn(move || {
                        while let Some(unit) = state.claim_unit(phase, 6, 24, 2) {
                            claimed_indices.lock().unwrap().push(unit.index);
                            if unit.is_giant {
                                let cur = active_giants_observed.fetch_add(1, Ordering::SeqCst) + 1;
                                max_giants_observed.fetch_max(cur, Ordering::SeqCst);
                                assert!(state.active_giants(phase) <= 2, "shared active_giants exceeded cap=2");
                                std::thread::sleep(Duration::from_millis(25));
                                active_giants_observed.fetch_sub(1, Ordering::SeqCst);
                            } else if state.active_giants(phase) >= 2 {
                                non_giants_while_capped.fetch_add(1, Ordering::SeqCst);
                            }
                            drop(unit);
                            state.record_done(phase, 1, 1);
                        }
                    });
                }
            });

            let mut claimed = claimed_indices.into_inner().unwrap();
            claimed.sort_unstable();
            assert_eq!(claimed, (0..24).collect::<Vec<usize>>(), "every giant and non-giant claimed exactly once");
            assert!(max_giants_observed.load(Ordering::SeqCst) <= 2, "concurrent giants exceeded host cap=2");
            assert!(non_giants_while_capped.load(Ordering::SeqCst) > 0, "non-giants must steal immediately while giant cap is saturated");
            assert_eq!(parent.active_giants(phase), 0, "all giant slots released on completion");

            // RAII release on panic unwind restores active_giants to 0.
            let panic_phase = super::QueuePhase::PreRast;
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let unit = parent.claim_unit(panic_phase, 2, 2, 1).expect("claim giant");
                assert!(unit.is_giant);
                assert_eq!(parent.active_giants(panic_phase), 1);
                panic!("simulated worker panic");
            }));
            assert!(panicked.is_err());
            assert_eq!(parent.active_giants(panic_phase), 0, "RAII GiantSlotGuard must release slot on unwind");

            // Leaked giant slot never deadlocks: bounded stall timeout claims remaining giant without underflowing active_giants.
            let stall_phase = super::QueuePhase::Frag;
            let leaked = parent.claim_unit(stall_phase, 2, 2, 1).expect("claim first giant");
            assert_eq!(parent.active_giants(stall_phase), 1);
            std::mem::forget(leaked);
            let began = Instant::now();
            let recovered = parent
                .claim_unit_with_wait(stall_phase, 2, 2, 1, Duration::from_millis(5), Duration::from_millis(25))
                .expect("stalled worker must fall back and claim remaining giant");
            assert_eq!(recovered.index, 1);
            assert!(recovered.is_giant);
            assert!(began.elapsed() >= Duration::from_millis(20));
            drop(recovered);
            assert_eq!(parent.active_giants(stall_phase), 1, "fallback claim without guard must not underflow leaked slot");
            assert!(parent.claim_unit(stall_phase, 2, 2, 1).is_none());

            // `hold` lives past this claim, so a steal that waited for the saturated giants would never return.
            let fast_phase = super::QueuePhase::DrawnMono;
            let hold = parent.claim_unit(fast_phase, 2, 3, 1).expect("claim giant");
            assert_eq!(hold.index, 0);
            let non_giant = parent.claim_unit(fast_phase, 2, 3, 1).expect("claim non-giant immediately");
            assert!(!non_giant.is_giant);
            assert_eq!(non_giant.index, 2);
            let saw_release = AtomicBool::new(false);
            drop(hold);
            if parent.active_giants(fast_phase) == 0 {
                saw_release.store(true, Ordering::SeqCst);
            }
            assert!(saw_release.load(Ordering::SeqCst));

            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn release_heavy_state_for_shard_wait_preserves_totals_and_fresh_reader_verification() {
        let (parent_jobs, parent_plan) = work_stealing_catalog("w16rel", 2, 1);
        let parent = FakeBackend::gpl();
        let mut session = super::begin_prepare_session_with(
            &parent,
            parent_plan,
            PrepareOptions { threads: Some(1), monolithic: true, ..Default::default() },
            &fake_translate,
        )
        .unwrap();
        let totals_before = session.scheduled_totals();
        let cold_before = session.cold_compile_work_count();
        let root = std::env::temp_dir().join(format!("vesuvite-release-heavy-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        let _evicted = session.release_heavy_state_for_shard_wait();
        assert_eq!(session.release_heavy_state_for_shard_wait(), 0, "second release must be an idempotent no-op");
        assert_eq!(session.scheduled_totals(), totals_before);
        assert_eq!(session.cold_compile_work_count(), cold_before);

        let (queue, state_path, plans) = session
            .build_work_stealing_plans(2, 1, [0x22; 32], &root, &root, &root)
            .expect("build plans must work after releasing heavy state");
        assert_eq!(plans.len(), 2);
        assert!(plans[0].host_giant_cap >= 1);

        let worker = FakeBackend::gpl();
        let (_, worker_plan) = work_stealing_catalog("w16rel", 2, 1);
        let state = super::SharedWorkQueueState::open(&state_path).unwrap();
        let outcome = super::run_work_stealing_with(
            &worker,
            &worker_plan,
            &queue,
            &state,
            &PrepareOptions { threads: Some(1), monolithic: true, ..Default::default() },
            u64::MAX,
            plans[0].host_giant_cap,
            &fake_translate,
        );
        parent.stored_binaries.lock().unwrap().extend(worker.stored_binaries.lock().unwrap().iter().copied());
        parent.aliases.lock().unwrap().extend(worker.aliases.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));
        parent.sidecars.lock().unwrap().extend(worker.sidecars.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));

        let reload = |keys: &[&str]| -> Vec<Arc<Pending>> {
            keys.iter()
                .filter_map(|&k| parent_jobs.iter().find(|j| j.key() == k).cloned())
                .collect()
        };
        let (report, exclusions) = session.finalize_with_reloader(&parent, std::slice::from_ref(&outcome), reload);
        assert!(report.is_complete(), "{report:?}");
        assert!(exclusions.is_empty());
        let reader_keys = |a: &[u8; 32]| parent.stored_alias_keys(a);
        let reader_sidecar = |a: &[u8; 32]| parent.sidecars.lock().unwrap().get(a).cloned();
        assert_eq!(session.verify_aliases_with_reader_excluding(&exclusions, reader_keys, reader_sidecar), 0);

        let lost_alias = sidecar::alias_of_pending(parent_jobs[0].key(), parent_jobs[0].shaders(), None, false, parent.cache_mode());
        parent.aliases.lock().unwrap().remove(&lost_alias);
        assert_eq!(session.verify_aliases_with_reader_excluding(&exclusions, reader_keys, reader_sidecar), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gpl_seal_after_heavy_release_reseals_stale_digest_and_fails_closed_on_missing_reload() {
        let _spirv_serial =
            crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _device = crate::shader_cache::test_device::with_test_device(&FakeBackend::gpl().caps);
        let make_plan = || {
            let real = |stage: &'static str, bytes: Vec<u8>| {
                Arc::new(Shader {
                    under: crate::pipeline::interface::tests::on_records(stage, &short_hash(&bytes)),
                    stage,
                    hash: short_hash(&bytes),
                    container: Arc::new(bytes),
                    translated: OnceLock::new(),
                    quad: OnceLock::new(),
                    dual_src: OnceLock::new(),
                    quad_dual_src: OnceLock::new(),
                })
            };
            let vs = real("vertex", sidecar::test_containers::minimal_vs_container());
            let ps = real("pixel", sidecar::test_containers::minimal_ps_dual_target_container());
            let gfx = test_gfx(&vs, Some(&ps), 1);
            let drawn = HashSet::from([gfx.key().to_owned()]);
            let jobs = vec![gfx];
            let plan = super::plan_catalog_prewarm(&jobs, &drawn, &HashSet::new(), GplPrewarmScope::FullCorpus, true, &[], Vec::new());
            (jobs, plan)
        };
        let real_translate = |s: &Shader, dual_src: bool| {
            let _ = s.ps_translated(false, dual_src);
        };
        let (_parent_jobs, parent_plan) = make_plan();
        let mut parent = FakeBackend::gpl();
        parent.translate_on_seal = true;
        let mut session = super::begin_prepare_session_with(
            &parent,
            parent_plan,
            PrepareOptions { threads: Some(1), monolithic: false, ..Default::default() },
            &real_translate,
        )
        .unwrap();
        assert!(session.gpl_seal);
        let drawn_entry = &session.verify.drawn[0];
        let drawn_key = drawn_entry.key.clone();
        let primary_alias = drawn_entry.primary;
        let stale_want = drawn_entry.primary_want.with_ids(vec![[0x11; 32], [0x22; 32]]);
        assert!(drawn_entry.primary_want.expected_ids.is_some(), "verify entry must capture exact expected_ids");
        parent.insert_graphics_alias(primary_alias, &stale_want);

        let root = std::env::temp_dir().join(format!("vesuvite-gpl-seal-stale-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (queue, state_path, plans) = session
            .build_work_stealing_plans(1, 1, [0x33; 32], &root, &root, &root)
            .expect("build plans");
        let _evicted = session.release_heavy_state_for_shard_wait();

        let worker = FakeBackend::gpl();
        let (_, worker_plan) = make_plan();
        let state = super::SharedWorkQueueState::open(&state_path).unwrap();
        let outcome = super::run_work_stealing_with(
            &worker,
            &worker_plan,
            &queue,
            &state,
            &PrepareOptions { threads: Some(1), monolithic: false, ..Default::default() },
            u64::MAX,
            plans[0].host_giant_cap,
            &real_translate,
        );
        parent.stored_binaries.lock().unwrap().extend(worker.stored_binaries.lock().unwrap().iter().copied());
        parent.aliases.lock().unwrap().extend(worker.aliases.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));
        parent.sidecars.lock().unwrap().extend(worker.sidecars.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));

        // First: reloader returns empty -> fail-closed (never silently drop missing seal keys).
        let (bad_report, bad_exclusions) = session.finalize_with_reloader(&parent, std::slice::from_ref(&outcome), |_| Vec::new());
        assert_eq!(bad_report.failed, 1);
        assert!(!bad_report.is_complete());
        assert!(bad_exclusions.drawn_keys.iter().any(|(k, q)| k == &drawn_key && !q));

        // Second: reloader returns freshly constructed shaders with uninitialized OnceLocks -> must re-seal stale alias!
        let (fresh_jobs, _) = make_plan();
        assert!(fresh_jobs[0].shaders().iter().all(|s| s.translated_if_ready().is_none()));
        let reload = |keys: &[&str]| -> Vec<Arc<Pending>> {
            assert_eq!(keys, &[drawn_key.as_str()]);
            fresh_jobs.iter().filter(|j| j.key() == drawn_key).cloned().collect()
        };
        let (report, exclusions) = session.finalize_with_reloader(&parent, std::slice::from_ref(&outcome), reload);
        assert!(report.is_complete(), "{report:?}");
        assert_eq!(report.drawn_skipped, 0, "stale-digest primary alias must be re-sealed, not skipped");
        assert_eq!(parent.seal_gpl_calls.lock().unwrap().as_slice(), &[drawn_key.as_str()]);
        assert!(exclusions.is_empty());
        let reader_keys = |a: &[u8; 32]| parent.stored_alias_keys(a);
        let reader_sidecar = |a: &[u8; 32]| parent.sidecars.lock().unwrap().get(a).cloned();
        assert_eq!(session.verify_aliases_with_reader_excluding(&exclusions, reader_keys, reader_sidecar), 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_shaders_start_largest_containers_first_on_every_logical_thread() {
        let sized = |hash: &str, len: usize| {
            Arc::new(Shader {
                stage: "pixel",
                hash: hash.to_owned(),
                container: Arc::new(vec![0u8; len]),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: crate::pipeline::interface::tests::on_records("pixel", &hash),
            })
        };
        let mut unique = vec![
            (sized("small", 8), false),
            (sized("tie_b", 512), false),
            (sized("large", 4096), false),
            (sized("tie_a", 512), true),
            (sized("tie_a", 512), false),
        ];
        super::sort_resolve_shaders_lpt(&mut unique);
        let order: Vec<(&str, bool)> = unique.iter().map(|(s, d)| (s.hash.as_str(), *d)).collect();
        assert_eq!(order, vec![("large", false), ("tie_a", false), ("tie_a", true), ("tie_b", false), ("small", false)]);

        assert_eq!(super::resolve_worker_count_with(None, 32), 32, "default uses every SMT thread");
        assert_eq!(super::resolve_worker_count_with(Some(6), 32), 6, "--jobs wins");
        assert_eq!(super::resolve_worker_count_with(Some(0), 32), 1);
        assert_eq!(super::resolve_worker_count_with(None, 0), 1);
    }

    /// Stands in for a shard's disk-cache translation: every shader translates to an empty host shader.
    pub(super) fn fake_translate(shader: &Shader, _dual_src: bool) {
        let hw_stage = match shader.stage {
            "pixel" => vesuvite_shader::HwStage::Ps,
            "compute" => vesuvite_shader::HwStage::Cs,
            "mesh" => vesuvite_shader::HwStage::Ms,
            _ => vesuvite_shader::HwStage::Vs,
        };
        let _ = shader.translated.set(Some(Translated {
            host: HostShader {
                stage: hw_stage,
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
            },
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            spirv: None,
            spirv_bytes: None,
            final_memo: crate::pipeline::FinalBytecodeMemo::default(),
            layout: crate::pipeline::interface::tests::stage_layout(hw_stage),
            roots: Vec::new(),
        }));
    }

    /// A fresh copy of the same catalog, as each worker process loads its own.
    pub(super) fn work_stealing_catalog(prefix: &str, compute: usize, graphics: usize) -> (Vec<Arc<Pending>>, super::CatalogPlan) {
        let cold = |stage: &'static str, hash: String| {
            Arc::new(Shader {
                under: crate::pipeline::interface::tests::on_records(stage, &hash),
                stage,
                hash,
                container: Arc::new(vec![0x44, 0x58, 0x42, 0x43, 0x01, 0x02, 0x03, 0x04]),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
            })
        };
        let mut jobs: Vec<Arc<Pending>> = (0..compute)
            .map(|i| Arc::new(crate::pipeline::interface::tests::pending(vec![cold("compute", format!("{prefix}_cs_{i}"))], None)))
            .collect();
        for i in 0..graphics {
            let vs = cold("vertex", format!("{prefix}_vs_{i}"));
            let ps = cold("pixel", format!("{prefix}_ps_{i}"));
            jobs.push(test_gfx(&vs, Some(&ps), 1));
        }
        let drawn: HashSet<String> = jobs.iter().filter(|j| !j.is_compute()).map(|j| j.key().to_owned()).collect();
        let plan = super::plan_catalog_prewarm(&jobs, &drawn, &HashSet::new(), GplPrewarmScope::FullCorpus, true, &[], Vec::new());
        (jobs, plan)
    }

    #[test]
    fn work_stealing_workers_execute_every_unit_once_and_steal_from_a_stalled_worker() {
        within_deadline(|| {
            let parent = FakeBackend { binary_active: false, ..FakeBackend::gpl() };
            let (_, parent_plan) = work_stealing_catalog("w13ws", 12, 4);
            let opts = PrepareOptions { threads: Some(2), monolithic: true, ..Default::default() };
            let session = super::begin_prepare_session_with(&parent, parent_plan, opts, &fake_translate).unwrap();
            let totals = session.scheduled_totals();
            assert_eq!((totals.compute, totals.pre_rast, totals.frag, totals.drawn_mono), (12, 4, 4, 4));
            assert!(!totals.gpl_seal, "monolithic opt-in keeps every drawn executable in the workers");

            let root = std::env::temp_dir().join(format!("vesuvite-work-stealing-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let (queue, state_path, plans) = session
                .build_work_stealing_plans(2, 1, [0x5a; 32], &root.join("cat"), &root.join("shaders"), &root)
                .expect("build work-stealing plans");
            assert_eq!(plans.len(), 2);
            assert!(plans.iter().all(|p| p.work_state_path == state_path && p.work_queue_path == root.join("work-queue.txt")));
            assert_eq!(super::SharedWorkQueue::read_from_file(&plans[0].work_queue_path).unwrap(), queue);
            assert_eq!(queue.items(super::QueuePhase::Compute), 12);
            assert_eq!(queue.units(super::QueuePhase::Compute), 12, "placeholder translations carry no canonical id to dedup on");
            assert_eq!(queue.units(super::QueuePhase::DrawnMono), 4);

            let stalled = FakeBackend::gpl();
            let stealer = FakeBackend::gpl();
            let worker_opts = PrepareOptions { threads: Some(1), monolithic: true, ..Default::default() };
            let run = |backend: &FakeBackend, prefix_stall: bool| {
                let (_, plan) = work_stealing_catalog("w13ws", 12, 4);
                let state = super::SharedWorkQueueState::open(&state_path).unwrap();
                let translate = |shader: &Shader, dual_src: bool| {
                    if prefix_stall {
                        std::thread::sleep(std::time::Duration::from_millis(150));
                    }
                    fake_translate(shader, dual_src);
                };
                super::run_work_stealing_with(backend, &plan, &queue, &state, &worker_opts, u64::MAX, 1, &translate)
            };
            let (outcome_a, outcome_b) = std::thread::scope(|scope| {
                let a = scope.spawn(|| run(&stalled, true));
                let b = scope.spawn(|| run(&stealer, false));
                (a.join().unwrap(), b.join().unwrap())
            });

            let mut compute_calls: Vec<String> = stalled.compute_calls.lock().unwrap().clone();
            compute_calls.extend(stealer.compute_calls.lock().unwrap().iter().cloned());
            let mut expected: Vec<String> = queue.compute_groups.iter().flatten().cloned().collect();
            compute_calls.sort();
            expected.sort();
            assert_eq!(compute_calls, expected, "every compute unit compiled exactly once across workers");
            let stalled_units = stalled.compute_calls.lock().unwrap().len();
            assert!(stalled_units < 12 - stalled_units, "stealer must take the stalled worker's share: stalled={stalled_units}");
            let calls = |b: &FakeBackend| (b.pre_rast_calls.lock().unwrap().len(), b.frag_calls.lock().unwrap().len(), b.mono_calls.lock().unwrap().len());
            let (a, b) = (calls(&stalled), calls(&stealer));
            assert_eq!((a.0 + b.0, a.1 + b.1, a.2 + b.2), (4, 4, 4), "no duplicated or dropped graphics unit");

            let snap = super::SharedWorkQueueState::open(&state_path).unwrap().snapshot();
            for phase in super::QueuePhase::ALL {
                let p = phase as usize;
                assert_eq!(snap.done_units[p], queue.units(phase) as u64, "{phase:?}");
                assert_eq!(snap.done_items[p], queue.items(phase) as u64, "{phase:?}");
                assert_eq!(snap.panicked[p], 0, "{phase:?}");
            }
            for outcome in [&outcome_a, &outcome_b] {
                assert_eq!((outcome.report.failed, outcome.report.untranslated, outcome.report.reopen_failures), (0, 0, 0));
                assert_eq!(outcome.unverified, super::ShardUnverifiedItems::default());
            }
            let compiled = outcome_a.report.compute_compiled + outcome_b.report.compute_compiled;
            assert_eq!(compiled, 12);
            let _ = std::fs::remove_dir_all(&root);
        });
    }

    #[test]
    fn merge_verify_skips_already_failed_items_but_still_catches_a_missing_compiled_alias() {
        let (parent_jobs, parent_plan) = work_stealing_catalog("w13mv", 2, 1);
        let failing_cs = parent_jobs[1].key().to_owned();
        let drawn_key = parent_jobs[2].key().to_owned();
        let parent = FakeBackend { untranslated_keys: HashSet::from([drawn_key.clone()]), ..FakeBackend::gpl() };
        let session = super::begin_prepare_session_with(&parent, parent_plan, PrepareOptions { threads: Some(1), ..Default::default() }, &fake_translate).unwrap();
        assert!(session.scheduled_totals().gpl_seal);

        let root = std::env::temp_dir().join(format!("vesuvite-merge-verify-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (queue, state_path, _) = session
            .build_work_stealing_plans(1, 1, [0; 32], &root, &root, &root)
            .expect("build work-stealing plans");
        let worker = FakeBackend { fail_keys: HashSet::from([failing_cs.clone()]), ..FakeBackend::gpl() };
        let (_, worker_plan) = work_stealing_catalog("w13mv", 2, 1);
        let state = super::SharedWorkQueueState::open(&state_path).unwrap();
        let worker_opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let outcome = super::run_work_stealing_with(&worker, &worker_plan, &queue, &state, &worker_opts, u64::MAX, 1, &fake_translate);
        assert_eq!(outcome.report.failed, 1);
        assert_eq!(outcome.unverified.compute_keys, vec![failing_cs.clone()]);

        // The authoritative store takes every alias and binary the shard wrote, as `merge_shards` does.
        parent.stored_binaries.lock().unwrap().extend(worker.stored_binaries.lock().unwrap().iter().copied());
        parent.aliases.lock().unwrap().extend(worker.aliases.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));
        parent.sidecars.lock().unwrap().extend(worker.sidecars.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));

        let (report, exclusions) = session.finalize_with(&parent, std::slice::from_ref(&outcome));
        assert_eq!(report.failed, 1, "the shard's compute failure is counted once: {report:?}");
        assert_eq!(report.untranslated, 1, "the parent's untranslated GPL seal is counted once: {report:?}");
        assert_eq!(report.reopen_failures, 0);
        assert_eq!(exclusions.len(), 2, "failed compute + untranslated drawn seal: {exclusions:?}");

        let reader_keys = |a: &[u8; 32]| parent.stored_alias_keys(a);
        let reader_sidecar = |a: &[u8; 32]| parent.sidecars.lock().unwrap().get(a).cloned();
        assert_eq!(session.verify_aliases_with_reader_excluding(&exclusions, reader_keys, reader_sidecar), 0, "no spurious reopen failure");
        assert_eq!(
            session.verify_aliases_with_reader(reader_keys, reader_sidecar),
            2,
            "without exclusions the already-failed items would double count"
        );

        let ok_alias = sidecar::alias_of_pending(parent_jobs[0].key(), parent_jobs[0].shaders(), None, false, parent.cache_mode());
        parent.aliases.lock().unwrap().remove(&ok_alias);
        assert_eq!(
            session.verify_aliases_with_reader_excluding(&exclusions, reader_keys, reader_sidecar),
            1,
            "a compiled alias lost in the merge is still a reopen failure"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parallel_map_steal_and_grouped_code_hold_preserve_order_and_group_shared_keys() {
        let empty: Vec<usize> = super::parallel_map_steal(&[], 4, &|x: &usize| *x * 2);
        assert!(empty.is_empty());
        assert_eq!(super::parallel_map_steal(&[7usize], 4, &|x| x + 1), vec![8]);
        let nums: Vec<usize> = (0..257).collect();
        let stolen = super::parallel_map_steal(&nums, 4, &|x| x * 3 + 1);
        assert_eq!(stolen, nums.iter().map(|x| x * 3 + 1).collect::<Vec<_>>());

        assert!(!super::PrepareCodeHold::active());
        let items: Vec<(usize, usize)> = (0..120).map(|i| (i % 7, i)).collect();
        let threads_by_key: Mutex<HashMap<usize, HashSet<std::thread::ThreadId>>> = Mutex::new(HashMap::new());
        let grouped = super::parallel_map_grouped_code_hold(
            &items,
            4,
            |&(key, idx)| (key, idx + 1),
            &|&(key, idx)| {
                assert!(super::PrepareCodeHold::active(), "grouped eval must run under PrepareCodeHold");
                threads_by_key.lock().unwrap().entry(key).or_default().insert(std::thread::current().id());
                idx * 5 + key
            },
        );
        assert!(!super::PrepareCodeHold::active(), "PrepareCodeHold must drop after grouped eval");
        assert_eq!(grouped, items.iter().map(|&(key, idx)| idx * 5 + key).collect::<Vec<_>>());
        let map = threads_by_key.into_inner().unwrap();
        assert_eq!(map.len(), 7);
        for (key, tids) in map {
            assert_eq!(tids.len(), 1, "shared key {key} should evaluate on one thread under one code hold");
        }
    }
}

#[cfg(test)]
#[path = "prepare_layout_tests.rs"]
mod prepare_layout_tests;
#[cfg(test)]
#[path = "prepare_shard_tests.rs"]
mod prepare_shard_tests;
