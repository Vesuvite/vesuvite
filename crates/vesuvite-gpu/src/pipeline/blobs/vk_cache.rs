#[allow(unused_imports)]
use super::*;
use vesuvite_gpu_abi::backend::PipelineCacheFlush;
use std::sync::atomic::AtomicU8;

pub(super) const VK_CACHE_FILE: &str = "vk-pipeline-cache.bin";
#[cfg(test)]
pub(super) const VK_WARMED_FILE: &str = "vk-warmed-names.txt";
pub(super) static LINUX_WARMED: OnceLock<RwLock<WarmedNames>> = OnceLock::new();
pub(super) static LINUX_WARMED_DIRTY: AtomicBool = AtomicBool::new(false);

static LINUX_UNFLUSHED: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

static FLUSH_LOCK: Mutex<()> = Mutex::new(());

fn linux_unflushed() -> &'static Mutex<HashMap<String, u64>> {
    LINUX_UNFLUSHED.get_or_init(Default::default)
}

pub(super) fn unflushed() -> std::sync::MutexGuard<'static, HashMap<String, u64>> {
    linux_unflushed().lock().unwrap_or_else(|e| e.into_inner())
}

fn current_cache_epoch() -> u64 {
    crate::backend::backend().map_or(0, |b| b.pipeline_cache_epoch())
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct WarmedNames {
    pub(super) trusted: HashMap<String, Option<[u8; 16]>>,
    pub(super) candidates: HashMap<String, [u8; 16]>,
}

pub(super) fn fp_hex(fp: &[u8; 16]) -> String {
    use std::fmt::Write as _;
    fp.iter().fold(String::with_capacity(32), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn parse_fp(hex: &str) -> Option<[u8; 16]> {
    if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut fp = [0u8; 16];
    for (i, byte) in fp.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(fp)
}

#[cfg(test)]
impl WarmedNames {
    pub(super) fn is_empty(&self) -> bool {
        self.trusted.is_empty() && self.candidates.is_empty()
    }
}

impl WarmedNames {
    pub(super) fn parse(text: &str, expected_build: &str) -> Option<Self> {
        let mut lines = text.lines();
        let same_build = lines.next()?.trim().strip_prefix("#build=") == Some(expected_build);
        let mut names = Self::default();
        for line in lines.map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (key, fp) = match line.split_once('\t') {
                Some((key, fp)) => (key.trim(), parse_fp(fp.trim())),
                None => (line, None),
            };
            if key.is_empty() {
                continue;
            }
            if same_build {
                names.trusted.insert(key.to_owned(), fp);
            } else if let Some(fp) = fp {
                names.candidates.insert(key.to_owned(), fp);
            }
        }
        Some(names)
    }

    pub(super) fn render(&self, build_hex: &str) -> String {
        let mut keys: Vec<&String> = self.trusted.keys().collect();
        keys.sort_unstable();
        let mut out = format!("#build={build_hex}\n#v=2\n");
        for key in keys {
            out.push_str(key);
            if let Some(fp) = self.trusted[key] {
                out.push('\t');
                out.push_str(&fp_hex(&fp));
            }
            out.push('\n');
        }
        out
    }

    pub(super) fn note(&mut self, key: &str, fp: Option<[u8; 16]>) -> bool {
        self.candidates.remove(key);
        match self.trusted.get_mut(key) {
            Some(old) if fp.is_some() && *old != fp => {
                *old = fp;
                true
            }
            Some(_) => false,
            None => {
                self.trusted.insert(key.to_owned(), fp);
                true
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CacheIdentity {
    uuid: [u8; 16],
    hex: String,
}

impl CacheIdentity {
    pub(super) fn parse(hex: &str) -> Option<Self> {
        let uuid = vesuvite_gpu_abi::parse_vk_cache_uuid(hex)?;
        Some(Self { uuid, hex: hex.to_owned() })
    }
}

pub(super) trait AsCacheIdentity {
    fn hex(&self) -> &str;
    fn uuid(&self) -> Option<[u8; 16]>;
}

impl AsCacheIdentity for CacheIdentity {
    fn hex(&self) -> &str {
        &self.hex
    }

    fn uuid(&self) -> Option<[u8; 16]> {
        Some(self.uuid)
    }
}

impl AsCacheIdentity for str {
    fn hex(&self) -> &str {
        self
    }

    fn uuid(&self) -> Option<[u8; 16]> {
        vesuvite_gpu_abi::parse_vk_cache_uuid(self)
    }
}

impl AsCacheIdentity for String {
    fn hex(&self) -> &str {
        self
    }

    fn uuid(&self) -> Option<[u8; 16]> {
        vesuvite_gpu_abi::parse_vk_cache_uuid(self)
    }
}

pub(super) fn vk_cache_identity() -> Option<CacheIdentity> {
    crate::backend::backend()
        .and_then(|b| b.pipeline_cache_uuid_hex())
        .and_then(|hex| CacheIdentity::parse(&hex))
}

fn cache_file(dir: &Path, hex: &str) -> PathBuf {
    dir.join(format!("vk-pipeline-cache-{hex}.bin"))
}

fn warmed_file(dir: &Path, hex: &str) -> PathBuf {
    dir.join(format!("vk-warmed-names-{hex}.txt"))
}

#[cfg(test)]
pub(super) fn vk_cache_path<I: AsCacheIdentity + ?Sized>(dir: &Path, id: Option<&I>) -> PathBuf {
    cache_file(dir, id.expect("a cache path needs an identity").hex())
}

#[cfg(test)]
pub(super) fn vk_warmed_path<I: AsCacheIdentity + ?Sized>(dir: &Path, id: Option<&I>) -> PathBuf {
    warmed_file(dir, id.expect("a warmed-names path needs an identity").hex())
}

pub(super) fn strip_mode_suffixes(u: &str) -> &str {
    vesuvite_gpu_abi::strip_vk_cache_mode_suffixes(u)
}

pub(super) fn vk_cache_file_matches<I: AsCacheIdentity + ?Sized>(path: &Path, id: Option<&I>) -> bool {
    use std::io::Read;
    let Some(expected) = id.and_then(I::uuid) else {
        return false;
    };
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(file_len) = file.metadata().map(|m| m.len()) else {
        return false;
    };
    if file_len <= 32 {
        return false;
    }
    let mut hdr = [0u8; 32];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    let header_size = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if header_size < 32 || u64::from(header_size) > file_len || ver != 1 {
        return false;
    }
    hdr[16..32] == expected
}

pub(super) fn vk_cache_valid_for<I: AsCacheIdentity + ?Sized>(dir: &Path, id: Option<&I>) -> bool {
    let Some(id) = id else {
        return false;
    };
    if id.uuid().is_none() {
        return false;
    }
    let hex = id.hex();
    if hex.ends_with(vesuvite_gpu_abi::identity::CacheModeBit::DriverCache.suffix())
        || hex.ends_with(vesuvite_gpu_abi::identity::CacheModeBit::PipelineBinary.suffix())
    {
        return true;
    }
    if vk_cache_file_matches(&cache_file(dir, hex), Some(id)) {
        return true;
    }
    let legacy_allowed = hex == strip_mode_suffixes(hex);
    legacy_allowed && vk_cache_file_matches(&dir.join(VK_CACHE_FILE), Some(id))
}

pub(super) fn load_warmed_names_from_uuid<I: AsCacheIdentity + ?Sized>(
    dir: &Path,
    expected_build: &str,
    id: Option<&I>,
) -> WarmedNames {
    let Some(id) = id else {
        return WarmedNames::default();
    };
    let path = warmed_file(dir, id.hex());
    if !vk_cache_valid_for(dir, Some(id)) {
        let _ = std::fs::remove_file(&path);
        return WarmedNames::default();
    }
    let Ok(text) = std::fs::read_to_string(&path) else {
        return WarmedNames::default();
    };
    WarmedNames::parse(&text, expected_build).unwrap_or_else(|| {
        let _ = std::fs::remove_file(&path);
        WarmedNames::default()
    })
}

pub(super) fn load_warmed_names_from(dir: &Path, expected_build: &str) -> WarmedNames {
    load_warmed_names_from_uuid(dir, expected_build, vk_cache_identity().as_ref())
}

pub(super) fn save_warmed_names_to_uuid<I: AsCacheIdentity + ?Sized>(
    dir: &Path,
    build_hex: &str,
    names: &WarmedNames,
    id: Option<&I>,
) -> std::io::Result<()> {
    use std::io::Write;
    let Some(id) = id else {
        return Ok(());
    };
    let path = warmed_file(dir, id.hex());
    if !vk_cache_valid_for(dir, Some(id)) {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("vk-warmed-names.{}.tmp", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        writer.write_all(names.render(build_hex).as_bytes())?;
        writer.flush()?;
        drop(writer);
        std::fs::rename(&tmp, &path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

pub(super) fn linux_warmed() -> &'static RwLock<WarmedNames> {
    LINUX_WARMED.get_or_init(|| {
        let build_hex = crate::shader_cache::build_hash_hex();
        RwLock::new(DIR.get().map_or_else(WarmedNames::default, |d| load_warmed_names_from(d, build_hex)))
    })
}

pub(super) fn linux_on_disk(name: &str) -> bool {
    linux_warmed().read().unwrap_or_else(|e| e.into_inner()).trusted.contains_key(name)
}

pub(crate) fn linux_key_warmed(key: &str) -> bool {
    linux_on_disk(key)
}

pub(crate) fn linux_count_passed_over() {
    PASSED_OVER.fetch_add(1, Relaxed);
}

pub(crate) fn linux_note_warmed(name: &str) {
    note_warmed(name, None);
}

pub(crate) fn linux_invalidate_warmed(key: &str) {
    let mut names = linux_warmed().write().unwrap_or_else(|e| e.into_inner());
    names.trusted.remove(key);
    names.candidates.remove(key);
    unflushed().remove(key);
}

fn note_warmed(key: &str, fp: Option<[u8; 16]>) {
    note_key_warmed_in(linux_warmed(), key, fp);
}

pub(super) fn note_key_warmed_in(state: &RwLock<WarmedNames>, key: &str, fp: Option<[u8; 16]>) {
    let known = state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .trusted
        .get(key)
        .is_some_and(|old| fp.is_none() || *old == fp);
    if known {
        return;
    }
    note_tagged(state, key, fp, current_cache_epoch());
}

fn note_tagged(state: &RwLock<WarmedNames>, key: &str, fp: Option<[u8; 16]>, epoch: u64) {
    let mut names = state.write().unwrap_or_else(|e| e.into_inner());
    if names.note(key, fp) {
        unflushed().insert(key.to_owned(), epoch);
        LINUX_WARMED_DIRTY.store(true, Relaxed);
    }
}

pub(crate) fn linux_note_key_warmed_fp(key: &str, fp: Option<[u8; 16]>) {
    note_warmed(key, fp);
    if NOTED.fetch_add(1, Relaxed) & 1023 == 0 {
        save_soon();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WarmCheck {
    Trusted,
    Verified,
    Compile,
}

/// Trusted and Verified need a driver cache probe; on a device that cannot probe they select Compile.
pub(crate) fn linux_warm_check(key: &str, fp: impl FnOnce() -> Option<[u8; 16]>) -> WarmCheck {
    warm_check_in(linux_warmed(), key, fp, PROBE_SUPPORT.load(Relaxed) == PROBE_UNSUPPORTED_DEVICE)
}

pub(super) fn warm_check_in(
    state: &RwLock<WarmedNames>,
    key: &str,
    fp: impl FnOnce() -> Option<[u8; 16]>,
    unprobeable: bool,
) -> WarmCheck {
    let expected = {
        let names = state.read().unwrap_or_else(|e| e.into_inner());
        if unprobeable {
            if names.trusted.contains_key(key) || names.candidates.contains_key(key) {
                PROBE_UNSUPPORTED.fetch_add(1, Relaxed);
            }
            return WarmCheck::Compile;
        }
        if names.trusted.contains_key(key) {
            return WarmCheck::Trusted;
        }
        names.candidates.get(key).copied()
    };
    let Some(expected) = expected else { return WarmCheck::Compile };
    match fp() {
        Some(actual) if actual == expected => {
            note_tagged(state, key, Some(actual), 0);
            WarmCheck::Verified
        }
        _ => WarmCheck::Compile,
    }
}

pub(crate) struct CompileScopeGuard(vesuvite_gpu_abi::pipeline::CompileScope);

impl CompileScopeGuard {
    pub(crate) fn new(scope: vesuvite_gpu_abi::pipeline::CompileScope) -> Self {
        let prev = crate::backend::backend().map_or_else(Default::default, |b| b.set_compile_scope(scope));
        Self(prev)
    }
}

impl Drop for CompileScopeGuard {
    fn drop(&mut self) {
        if let Some(b) = crate::backend::backend() {
            b.set_compile_scope(self.0);
        }
    }
}

static NOTED: AtomicU64 = AtomicU64::new(0);

static PROBE_HITS: AtomicU64 = AtomicU64::new(0);

static PROBE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Keys warmed in an earlier run that were compiled because the device cannot probe its cache.
static PROBE_UNSUPPORTED: AtomicU64 = AtomicU64::new(0);

const PROBE_SUPPORT_UNKNOWN: u8 = 0;
const PROBE_SUPPORTED_DEVICE: u8 = 1;
const PROBE_UNSUPPORTED_DEVICE: u8 = 2;

/// Whether the device can probe its pipeline cache, asked of the backend once ([`probe_entry`]).
static PROBE_SUPPORT: AtomicU8 = AtomicU8::new(PROBE_SUPPORT_UNKNOWN);

pub(crate) fn linux_count_warm_compiled() {
    MADE.fetch_add(1, Relaxed);
    save_soon();
}

pub(crate) fn linux_probe_counts() -> (u64, u64) {
    (PROBE_HITS.load(Relaxed), PROBE_MISSES.load(Relaxed))
}

/// Turns the probe on through `enter` unless `support` already says the device cannot; the previous probe state.
pub(super) fn probe_entry(support: &AtomicU8, enter: impl FnOnce() -> Option<bool>) -> Option<bool> {
    if support.load(Relaxed) == PROBE_UNSUPPORTED_DEVICE {
        return None;
    }
    let prev = enter();
    support.store(if prev.is_some() { PROBE_SUPPORTED_DEVICE } else { PROBE_UNSUPPORTED_DEVICE }, Relaxed);
    prev
}

thread_local! {
    static PROBING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) enum Probe<T> {
    Hit(T),
    Miss,
    Unsupported,
}

/// The most keys warmed in earlier runs that boot probes to tell whether the driver's cache was wiped.
pub(crate) const WIPE_SAMPLE: usize = 16;

/// Boot probes of keys warmed in earlier runs ([`WIPE_SAMPLE`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WipeSample {
    pub(crate) hits: u32,
    pub(crate) misses: u32,
    pub(crate) unsupported: u32,
}

impl WipeSample {
    pub(crate) fn add<T>(&mut self, probe: &Probe<T>) {
        match probe {
            Probe::Hit(_) => self.hits += 1,
            Probe::Miss => self.misses += 1,
            Probe::Unsupported => self.unsupported += 1,
        }
    }

    /// More misses than hits: the driver lost what earlier runs left in its cache, so every listed key is warmed.
    pub(crate) fn wiped(&self) -> bool {
        self.misses > self.hits
    }
}

pub(crate) fn linux_probing() -> bool {
    PROBING.with(std::cell::Cell::get)
}

pub(crate) fn linux_probe<T>(f: impl FnOnce() -> Option<T>) -> Probe<T> {
    struct Guard {
        backend: &'static dyn vesuvite_gpu_abi::HostBackend,
        prev_backend: bool,
        prev_tls: bool,
        prev_warming: (bool, bool),
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.backend.set_compile_probe(self.prev_backend);
            PROBING.with(|p| p.set(self.prev_tls));
            WARMING.set(self.prev_warming);
        }
    }
    let Some(backend) = crate::backend::backend() else {
        return Probe::Unsupported;
    };
    let Some(prev_backend) = probe_entry(&PROBE_SUPPORT, || backend.set_compile_probe(true)) else {
        PROBE_UNSUPPORTED.fetch_add(1, Relaxed);
        return Probe::Unsupported;
    };
    let prev_tls = PROBING.with(|p| p.replace(true));
    let prev_warming = WARMING.get();
    WARMING.set((false, false));
    let _guard = Guard { backend, prev_backend, prev_tls, prev_warming };
    match f() {
        Some(v) => {
            PROBE_HITS.fetch_add(1, Relaxed);
            Probe::Hit(v)
        }
        None => {
            PROBE_MISSES.fetch_add(1, Relaxed);
            Probe::Miss
        }
    }
}

static LAST_FLUSH_MS: AtomicU64 = AtomicU64::new(0);

pub(super) fn last_flush_ms() -> u64 {
    LAST_FLUSH_MS.load(Relaxed)
}

fn flushed_bound(flushed: PipelineCacheFlush) -> u64 {
    match flushed {
        PipelineCacheFlush::Complete => u64::MAX,
        PipelineCacheFlush::Partial { flushed_before_epoch } => flushed_before_epoch,
        PipelineCacheFlush::Skipped => 0,
    }
}

fn persistable(mut names: WarmedNames, tags: &HashMap<String, u64>, bound: u64) -> (WarmedNames, Vec<(String, u64)>) {
    let mut confirmed = Vec::new();
    names.trusted.retain(|key, _| match tags.get(key) {
        Some(&tag) if tag >= bound => false,
        Some(&tag) => {
            confirmed.push((key.clone(), tag));
            true
        }
        None => true,
    });
    (names, confirmed)
}

fn confirm_flushed(pending: &Mutex<HashMap<String, u64>>, dirty: &AtomicBool, confirmed: &[(String, u64)]) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    for (key, tag) in confirmed {
        if pending.get(key) == Some(tag) {
            pending.remove(key);
        }
    }
    dirty.store(!pending.is_empty(), Relaxed);
}

pub(super) struct FlushState<'a> {
    pub(super) lock: &'a Mutex<()>,
    pub(super) warmed: &'a RwLock<WarmedNames>,
    pub(super) pending: &'a Mutex<HashMap<String, u64>>,
    pub(super) dirty: &'a AtomicBool,
}

pub(super) fn flush_linux_cache_with<F, S>(
    state: &FlushState<'_>,
    final_: bool,
    dir: Option<&Path>,
    flush_backend: F,
    save_names: S,
) -> PipelineCacheFlush
where
    F: FnOnce(bool) -> PipelineCacheFlush,
    S: FnOnce(&Path, &str, &WarmedNames) -> std::io::Result<()>,
{
    let _guard = if final_ {
        state.lock.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match state.lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return PipelineCacheFlush::Skipped,
        }
    };
    let (snapshot, tags) = {
        let names = state.warmed.read().unwrap_or_else(|e| e.into_inner());
        let tags = state.pending.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let snapshot = WarmedNames {
            trusted: names.trusted.clone(),
            candidates: HashMap::new(),
        };
        (snapshot, tags)
    };
    let began = Instant::now();
    let flushed = flush_backend(final_);
    if flushed == PipelineCacheFlush::Skipped {
        return flushed;
    }
    LAST_FLUSH_MS.store(began.elapsed().as_millis() as u64, Relaxed);
    let Some(dir) = dir else {
        return PipelineCacheFlush::Skipped;
    };
    let (safe, confirmed) = persistable(snapshot, &tags, flushed_bound(flushed));
    if confirmed.is_empty() {
        return flushed;
    }
    let build_hex = crate::shader_cache::build_hash_hex();
    match save_names(dir, build_hex, &safe) {
        Ok(()) => {
            confirm_flushed(state.pending, state.dirty, &confirmed);
            flushed
        }
        Err(e) => {
            tracing::warn!(error = %e, "pipeline blobs: failed to save vk-warmed-names.txt");
            PipelineCacheFlush::Skipped
        }
    }
}

pub(super) fn flush_linux_cache(final_: bool) -> PipelineCacheFlush {
    let Some(b) = crate::backend::backend() else {
        return PipelineCacheFlush::Skipped;
    };
    if final_ {
        let (hits, misses) = (PROBE_HITS.load(Relaxed), PROBE_MISSES.load(Relaxed));
        let unsupported = PROBE_UNSUPPORTED.load(Relaxed);
        if hits + misses + unsupported > 0 {
            tracing::info!(hits, misses, unsupported, "pipeline blobs: driver cache probe");
        }
    }
    let state = FlushState {
        lock: &FLUSH_LOCK,
        warmed: linux_warmed(),
        pending: linux_unflushed(),
        dirty: &LINUX_WARMED_DIRTY,
    };
    flush_linux_cache_with(
        &state,
        final_,
        DIR.get().map(PathBuf::as_path),
        |is_final| {
            if is_final {
                b.pipeline_cache_flush_final()
            } else {
                b.pipeline_cache_flush_opportunistic()
            }
        },
        |dir, build_hex, names| {
            let id = vk_cache_identity();
            if !vk_cache_valid_for(dir, id.as_ref()) {
                if let Some(id) = &id {
                    let _ = std::fs::remove_file(warmed_file(dir, id.hex()));
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pipeline cache missing or mismatched",
                ));
            }
            save_warmed_names_to_uuid(dir, build_hex, names, id.as_ref())
        },
    )
}

#[cfg(test)]
mod epoch_tests {
    use super::*;

    fn names(keys: &[&str]) -> WarmedNames {
        WarmedNames {
            trusted: keys.iter().map(|k| ((*k).to_owned(), None)).collect(),
            candidates: HashMap::new(),
        }
    }

    fn tags(pairs: &[(&str, u64)]) -> HashMap<String, u64> {
        pairs.iter().map(|(k, t)| ((*k).to_owned(), *t)).collect()
    }

    fn sorted_keys(names: &WarmedNames) -> Vec<&str> {
        let mut keys: Vec<&str> = names.trusted.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn partial_persists_only_names_before_the_epoch() {
        let tags = tags(&[("old", 1), ("busy", 2), ("late", 3)]);
        let (safe, confirmed) = persistable(names(&["disk", "old", "busy", "late"]), &tags, 2);
        assert_eq!(sorted_keys(&safe), vec!["disk", "old"]);
        assert_eq!(confirmed, vec![("old".to_owned(), 1)]);
    }

    #[test]
    fn complete_persists_every_name() {
        let tags = tags(&[("a", 1), ("b", 7)]);
        let (safe, confirmed) = persistable(names(&["disk", "a", "b"]), &tags, flushed_bound(PipelineCacheFlush::Complete));
        assert_eq!(sorted_keys(&safe), vec!["a", "b", "disk"]);
        assert_eq!(confirmed.len(), 2);
    }

    #[test]
    fn partial_with_nothing_before_the_epoch_confirms_nothing() {
        let tags = tags(&[("a", 4)]);
        let (safe, confirmed) = persistable(names(&["disk", "a"]), &tags, 4);
        assert_eq!(sorted_keys(&safe), vec!["disk"]);
        assert!(confirmed.is_empty());
    }

    #[test]
    fn confirm_keeps_names_renoted_since_the_snapshot() {
        let (stale, renoted, held) = ("epoch_stale_key", "epoch_renoted_key", "epoch_held_key");
        {
            let mut pending = unflushed();
            pending.insert(stale.to_owned(), 1);
            pending.insert(renoted.to_owned(), 5);
            pending.insert(held.to_owned(), 9);
        }
        confirm_flushed(linux_unflushed(), &LINUX_WARMED_DIRTY, &[(stale.to_owned(), 1), (renoted.to_owned(), 1)]);
        let pending = unflushed();
        assert!(!pending.contains_key(stale));
        assert_eq!(pending.get(renoted), Some(&5));
        assert_eq!(pending.get(held), Some(&9));
        assert!(LINUX_WARMED_DIRTY.load(Relaxed));
    }
}

#[cfg(test)]
mod probe_support_tests {
    use super::*;

    #[test]
    fn an_unsupported_device_is_asked_once() {
        let support = AtomicU8::new(PROBE_SUPPORT_UNKNOWN);
        let asked = std::cell::Cell::new(0);
        let ask = |answer| {
            asked.set(asked.get() + 1);
            answer
        };
        assert_eq!(probe_entry(&support, || ask(None)), None);
        assert_eq!(probe_entry(&support, || ask(Some(false))), None);
        assert_eq!(asked.get(), 1);
        let support = AtomicU8::new(PROBE_SUPPORT_UNKNOWN);
        assert_eq!(probe_entry(&support, || Some(false)), Some(false));
        assert_eq!(probe_entry(&support, || Some(true)), Some(true));
        assert_eq!(support.load(Relaxed), PROBE_SUPPORTED_DEVICE);
    }

    #[test]
    fn an_unprobeable_device_selects_compile_and_counts_known_keys() {
        let state = RwLock::new(WarmedNames::default());
        state.write().unwrap().trusted.insert("ps_trusted".to_owned(), None);
        state.write().unwrap().candidates.insert("ps_candidate".to_owned(), [7; 16]);
        assert_eq!(warm_check_in(&state, "ps_trusted", || None, false), WarmCheck::Trusted);
        let before = PROBE_UNSUPPORTED.load(Relaxed);
        let no_fp = || -> Option<[u8; 16]> { panic!("no fingerprint without a probe") };
        assert_eq!(warm_check_in(&state, "ps_trusted", no_fp, true), WarmCheck::Compile);
        assert_eq!(warm_check_in(&state, "ps_candidate", no_fp, true), WarmCheck::Compile);
        assert_eq!(warm_check_in(&state, "ps_unknown", no_fp, true), WarmCheck::Compile);
        assert!(PROBE_UNSUPPORTED.load(Relaxed) >= before + 2);
        assert!(state.read().unwrap().candidates.contains_key("ps_candidate"));
    }

    #[test]
    fn a_wipe_is_more_misses_than_hits() {
        let mut s = WipeSample::default();
        assert!(!s.wiped());
        s.add(&Probe::<()>::Unsupported);
        assert!(!s.wiped());
        s.add(&Probe::<()>::Miss);
        assert!(s.wiped());
        s.add(&Probe::Hit(()));
        assert!(!s.wiped());
        s.add(&Probe::<()>::Miss);
        assert!(s.wiped());
        assert_eq!(s, WipeSample { hits: 1, misses: 2, unsupported: 1 });
    }
}
