//! Compiled Vulkan pipelines and creation lists kept on disk.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

/// The cache folder for compiled pipelines and creation lists (`super::created`).
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and creation lists in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    if let Some(b) = crate::backend::backend() {
        b.pipeline_cache_set_dir(&dir);
    }
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// Appends the title's creations missing from disk (`super::created::save`).
pub(crate) fn save_created() {
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
}

pub(crate) fn prepare_host() {
    if let (Some(dir), Some(b)) = (DIR.get(), crate::backend::backend()) {
        b.pipeline_cache_set_dir(dir);
    }
}

/// Host pipelines made, and created from cached blobs, since startup.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// Active pipeline creations: thread, action, pipeline label, and start timestamp (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(
    u32,
    u64,
    #[allow(dead_code)] vesuvite_tracy::Zone,
    #[allow(dead_code)] Option<CompileScopeGuard>,
);

fn call(what: &'static str, name: &str) -> Call {
    let foreground = foreground_scope_if_waited();
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = vesuvite_tracy::Zone::at(match what {
        "load" => vesuvite_tracy::location!("pipeline: load"),
        _ => vesuvite_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone, foreground)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// Formats active pipeline creations for device-removal diagnostics.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of its host description.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

thread_local! {
    /// Tracks whether this thread is warming only (`unless_on_disk`) and whether creation was passed over.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// Tracks whether this thread is compiling a pipeline a title thread waited for (`in_play`).
    static IN_PLAY_NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Live title-thread waiter count and sticky was-waited latch of the make job this thread is running (`for_job`).
    static JOB_WAITERS: std::cell::RefCell<Option<JobWaits>> = const { std::cell::RefCell::new(None) };
}

/// A make job's live waiter count and its sticky latch set once any title thread joined.
type JobWaits = (Arc<AtomicU32>, Arc<AtomicBool>);

/// Whether a title thread is waiting right now on the make job this thread is running.
fn job_has_live_waiters() -> bool {
    JOB_WAITERS.with(|cell| cell.borrow().as_ref().is_some_and(|(live, _)| live.load(Ordering::Acquire) > 0))
}

/// Whether a title thread waited on the make job this thread is running, even if it has since left.
pub(crate) fn job_was_waited() -> bool {
    JOB_WAITERS.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|(live, waited)| waited.load(Ordering::Acquire) || live.load(Ordering::Acquire) > 0)
    })
}

/// A foreground compile scope while a title thread is waiting on this thread's make job.
pub(crate) fn foreground_scope_if_waited() -> Option<CompileScopeGuard> {
    job_has_live_waiters().then(|| CompileScopeGuard::new(vesuvite_gpu_abi::pipeline::CompileScope::Foreground))
}

/// Runs `f` as the make job whose live title-thread waiters are counted in `waiters` and latched in `waited`.
pub(crate) fn for_job<R>(waiters: &Arc<AtomicU32>, waited: &Arc<AtomicBool>, f: impl FnOnce() -> R) -> R {
    /// Restores the thread's earlier job, even on unwind.
    struct Restore(Option<JobWaits>);
    impl Drop for Restore {
        fn drop(&mut self) {
            JOB_WAITERS.with(|cell| *cell.borrow_mut() = self.0.take());
        }
    }
    let job = (Arc::clone(waiters), Arc::clone(waited));
    let _restore = Restore(JOB_WAITERS.with(|cell| cell.borrow_mut().replace(job)));
    f()
}

/// Runs `make` with optional warmup skipping when the entry is already cached, returning `(result, passed_over)`.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            WARMING.set((false, false));
        }
    }
    WARMING.set((warming, false));
    let _reset = Reset;
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether the last pipeline creation on this thread was passed over because it was already cached.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Runs `f` while attributing pipeline creations to in-play foreground waits.
pub(crate) fn in_play<R>(f: impl FnOnce() -> R) -> R {
    /// Restores the thread's earlier in-play state, even on unwind.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_PLAY_NOW.with(|now| now.set(self.0));
        }
    }
    let _restore = Restore(IN_PLAY_NOW.with(|now| now.replace(true)));
    f()
}

/// Records driver creation time toward in-play counters when running inside [`in_play`].
fn note_in_play(from_blob: bool, driver: Duration) {
    if !in_play_now() {
        return;
    }
    let counts = if from_blob {
        &COUNTS.in_play_from_blob
    } else {
        &COUNTS.in_play_compiled
    };
    counts.add(driver);
}

/// Whether this thread is inside [`in_play`] or running a make job a title thread ever waited on.
fn in_play_now() -> bool {
    IN_PLAY_NOW.with(std::cell::Cell::get) || job_was_waited()
}

/// Library warm stage time of in-play jobs, kept apart from the pipeline creation counters.
static IN_PLAY_WARM_NS: AtomicU64 = AtomicU64::new(0);
static IN_PLAY_WARM_COUNT: AtomicU64 = AtomicU64::new(0);

/// Records one library warm stage toward the in-play warm totals when this thread is in play.
pub(crate) fn note_in_play_warm_compiled(elapsed: Duration) {
    if !in_play_now() {
        return;
    }
    IN_PLAY_WARM_COUNT.fetch_add(1, Relaxed);
    IN_PLAY_WARM_NS.fetch_add(elapsed.as_nanos() as u64, Relaxed);
}

/// In-play library warm stages compiled: count and total nanoseconds.
pub(crate) fn in_play_warm_stats() -> (u64, u64) {
    (IN_PLAY_WARM_COUNT.load(Relaxed), IN_PLAY_WARM_NS.load(Relaxed))
}

/// Aggregated microsecond timings: count, total, and maximum.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// Formats as "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The pipeline kinds accepted by [`pipeline`].
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    absent: AtomicU64,
    damaged: AtomicU64,
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    queue: AtomicU64,
    queue_peak: AtomicU64,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    with_blob: [Timed; 3],
    without: [Timed; 3],
    in_play_from_blob: Timed,
    in_play_compiled: Timed,
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    in_play_from_blob: Timed::new(),
    in_play_compiled: Timed::new(),
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// In-play creation count and driver-time summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InPlay {
    pub(crate) n: u64,
    pub(crate) total_ms: f64,
    pub(crate) longest_ms: f64,
}

/// In-play creations from cache and compiled fresh ([`in_play`]).
pub(crate) fn in_play_counts() -> (InPlay, InPlay) {
    let one = |timed: &Timed| InPlay {
        n: timed.n(),
        total_ms: timed.0[1].load(Relaxed) as f64 / 1e3,
        longest_ms: timed.0[2].load(Relaxed) as f64 / 1e3,
    };
    (one(&COUNTS.in_play_from_blob), one(&COUNTS.in_play_compiled))
}

/// Blobs refused by the host at creation, keyed by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines skipped during warmup because their entry was already cached ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

mod vk_cache;
#[allow(unused_imports)]
pub use vk_cache::*;

mod lookup;
#[allow(unused_imports)]
pub use lookup::*;

mod disk;
#[allow(unused_imports)]
pub use disk::*;

#[cfg(test)]
mod vk_cache_tests;

#[cfg(test)]
pub(crate) fn in_play_counts_lock() -> std::sync::MutexGuard<'static, ()> {
    tests::IN_PLAY_COUNTS_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests that read the global in-play counters.
    pub(super) static IN_PLAY_COUNTS_LOCK: Mutex<()> = Mutex::new(());

    fn test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vesuvite-blobs-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_valid_vk_cache(dir: &Path) {
        let mut bytes = vec![0u8; 64];
        bytes[0..4].copy_from_slice(&32u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(dir.join(VK_CACHE_FILE), bytes).unwrap();
    }

    #[test]
    fn warmed_names_round_trip_with_valid_vk_cache() {
        let dir = test_dir("roundtrip");
        let id = CacheIdentity::parse("00000000000000000000000000000000").unwrap();
        let warmed = vk_warmed_path(&dir, Some(&id));
        write_valid_vk_cache(&dir);
        let names = WarmedNames {
            trusted: [("aaaa1111bbbb2222", None), ("cccc3333dddd4444", Some([7u8; 16]))]
                .into_iter()
                .map(|(k, fp)| (k.to_owned(), fp))
                .collect(),
            candidates: HashMap::new(),
        };
        save_warmed_names_to_uuid(&dir, "build_v1", &names, Some(&id)).unwrap();
        assert!(warmed.is_file());
        assert!(!dir.join("vk-warmed-names.txt.tmp").exists());
        let loaded = load_warmed_names_from_uuid(&dir, "build_v1", Some(&id));
        assert_eq!(loaded, names);
        let other_build = load_warmed_names_from_uuid(&dir, "build_v2", Some(&id));
        assert!(other_build.trusted.is_empty());
        assert_eq!(other_build.candidates.len(), 1);
        assert!(warmed.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warmed_names_invalidated_when_vk_cache_missing_or_invalid() {
        let dir = test_dir("invalidate");
        let id = CacheIdentity::parse("00000000000000000000000000000000").unwrap();
        let warmed = vk_warmed_path(&dir, Some(&id));
        std::fs::write(&warmed, "#build=b1\ndeadbeef01234567\n").unwrap();
        assert!(load_warmed_names_from_uuid(&dir, "b1", Some(&id)).is_empty());
        assert!(!warmed.exists());

        std::fs::write(dir.join(VK_CACHE_FILE), vec![0u8; 16]).unwrap();
        std::fs::write(&warmed, "#build=b1\ndeadbeef01234567\n").unwrap();
        assert!(load_warmed_names_from_uuid(&dir, "b1", Some(&id)).is_empty());
        assert!(!warmed.exists());

        let mut bad_ver = vec![0u8; 64];
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        std::fs::write(dir.join(VK_CACHE_FILE), bad_ver).unwrap();
        std::fs::write(&warmed, "#build=b1\ndeadbeef01234567\n").unwrap();
        assert!(load_warmed_names_from_uuid(&dir, "b1", Some(&id)).is_empty());
        assert!(!warmed.exists());

        let mut names = WarmedNames::default();
        names.note("should_not_write", None);
        save_warmed_names_to_uuid(&dir, "b1", &names, Some(&id)).unwrap();
        assert!(!warmed.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_pipeline_passed_over_when_warmed() {
        let name = "compute_warm_skip_test_0001";
        linux_note_warmed(name);
        let before = PASSED_OVER.load(Relaxed);
        let mut called = false;
        let (res, passed) = unless_on_disk(true, || {
            let r = pipeline(name, "compute", || {
                called = true;
                Ok(vesuvite_gpu_abi::PipelineId::from_parts(1, 1))
            });
            assert!(passed_over());
            r
        });
        assert!(res.is_err());
        assert!(passed);
        assert!(!called);
        assert!(PASSED_OVER.load(Relaxed) > before);

        let (res2, passed2) = unless_on_disk(false, || {
            pipeline(name, "compute", || {
                called = true;
                Ok(vesuvite_gpu_abi::PipelineId::from_parts(1, 1))
            })
        });
        assert!(res2.is_ok());
        assert!(!passed2);
        assert!(called);
    }

    #[test]
    fn worker_make_with_title_waiter_counts_in_play() {
        let _guard = IN_PLAY_COUNTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let make = |name: &str| {
            let ok = lookup::pipeline_with_restore_check(
                name,
                "graphics",
                || Ok(vesuvite_gpu_abi::PipelineId::from_parts(4, 1)),
                || false,
            );
            assert!(ok.is_ok());
        };
        let (_, before) = in_play_counts();
        let live = Arc::new(AtomicU32::new(1));
        let live_latch = Arc::new(AtomicBool::new(true));
        for_job(&live, &live_latch, || {
            assert!(foreground_scope_if_waited().is_some());
            make("worker_live_waiter_in_play_test");
        });
        let (_, after_live) = in_play_counts();
        assert!(after_live.n >= before.n + 1);

        let gone = Arc::new(AtomicU32::new(1));
        let gone_latch = Arc::new(AtomicBool::new(true));
        let warm_before = in_play_warm_stats();
        for_job(&gone, &gone_latch, || {
            gone.fetch_sub(1, Ordering::AcqRel);
            assert!(foreground_scope_if_waited().is_none());
            assert!(job_was_waited());
            make("worker_timed_out_waiter_in_play_test");
            note_in_play_warm_compiled(Duration::from_millis(5));
        });
        let (_, after_gone) = in_play_counts();
        let warm_gone = in_play_warm_stats();
        assert!(after_gone.n >= after_live.n + 1);
        assert!(warm_gone.0 >= warm_before.0 + 1);
        assert!(warm_gone.1 >= warm_before.1 + 5_000_000);

        let unwaited = Arc::new(AtomicU32::new(0));
        let unwaited_latch = Arc::new(AtomicBool::new(false));
        for_job(&unwaited, &unwaited_latch, || {
            assert!(foreground_scope_if_waited().is_none());
            make("worker_no_waiter_in_play_test");
            note_in_play_warm_compiled(Duration::from_millis(5));
        });
        let (_, after_unwaited) = in_play_counts();
        assert_eq!(after_unwaited.n, after_gone.n);
        assert_eq!(in_play_warm_stats(), warm_gone);

        assert!(!job_was_waited());
        assert!(foreground_scope_if_waited().is_none());
    }

    #[test]
    fn in_play_binary_store_restore_counts_under_from_blob_not_compiled() {
        let _guard = IN_PLAY_COUNTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // `MADE` counts every test's makes: a try during which another test made one says nothing, so it is repeated.
        let mut restored_without_a_make = false;
        for _ in 0..200 {
            let (before_blob, before_comp) = in_play_counts();
            let (before_loaded, before_made) = (LOADED.load(Relaxed), MADE.load(Relaxed));
            in_play(|| {
                let ok = lookup::pipeline_with_restore_check(
                    "pbin_restore_in_play_test",
                    "graphics",
                    || Ok(vesuvite_gpu_abi::PipelineId::from_parts(2, 1)),
                    || true,
                );
                assert!(ok.is_ok());
            });
            let (blob, comp) = in_play_counts();
            assert!(blob.n >= before_blob.n + 1);
            assert_eq!(comp.n, before_comp.n);
            assert!(LOADED.load(Relaxed) >= before_loaded + 1);
            if MADE.load(Relaxed) == before_made {
                restored_without_a_make = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(restored_without_a_make, "a restored pipeline counts as made");
        let ((mid_blob, mid_comp), before_made) = (in_play_counts(), MADE.load(Relaxed));

        in_play(|| {
            let ok = lookup::pipeline_with_restore_check(
                "pbin_compile_in_play_test",
                "graphics",
                || Ok(vesuvite_gpu_abi::PipelineId::from_parts(3, 1)),
                || false,
            );
            assert!(ok.is_ok());
        });
        let (after_blob, after_comp) = in_play_counts();
        assert_eq!(after_blob.n, mid_blob.n);
        assert!(after_comp.n >= mid_comp.n + 1);
        assert!(MADE.load(Relaxed) >= before_made + 1);
    }

    #[test]
    fn unless_on_disk_resets_warming_on_panic() {
        let res = std::panic::catch_unwind(|| {
            unless_on_disk(true, || {
                WARMING.set((true, true));
                panic!("simulated warmup panic");
            });
        });
        assert!(res.is_err());
        assert_eq!(WARMING.get(), (false, false));
        assert!(!passed_over());
    }
}
