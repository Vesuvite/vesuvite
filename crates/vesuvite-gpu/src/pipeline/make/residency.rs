#[allow(unused_imports)]
use super::*;

// Warn about high-commit resident workloads at startup without imposing a hard limit.
pub(super) const STARTUP_COMMIT_HEADROOM_BYTES: u64 = 64 << 30;
pub(super) const LOW_COMMIT_HEADROOM_BYTES: u64 = 8 << 30;
/// Pause retaining drawn graphics pipelines once commit headroom (Linux: `MemAvailable`) drops below 4 GiB.
pub(super) const DRAWN_LOW_COMMIT_HEADROOM_BYTES: u64 = 4 << 30;
pub(super) const DRAWN_COMMIT_CHECK_STRIDE: u64 = 64;
pub(super) const COMMIT_SAMPLE_INTERVAL: Duration = Duration::from_secs(30);

pub(super) static DRAWN_COMMIT_LOW: AtomicBool = AtomicBool::new(false);
pub(super) static DRAWN_COMMIT_WARNED: AtomicBool = AtomicBool::new(false);

pub(super) fn parse_keep_drawn_pipelines(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

pub(super) fn keep_drawn_pipelines_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !preload_enabled() && parse_keep_drawn_pipelines(std::env::var("VSV_KEEP_DRAWN_PIPELINES").ok().as_deref())
    })
}

pub(super) fn drawn_commit_headroom_low(headroom_bytes: u64) -> bool {
    headroom_bytes < DRAWN_LOW_COMMIT_HEADROOM_BYTES
}

pub(super) fn refresh_drawn_commit_guard() {
    if DRAWN_COMMIT_LOW.load(Ordering::Relaxed) {
        return;
    }
    if let Some(commit) = SystemCommit::sample()
        && drawn_commit_headroom_low(commit.headroom())
    {
        DRAWN_COMMIT_LOW.store(true, Ordering::Relaxed);
        if !DRAWN_COMMIT_WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                used_mib = commit.used >> 20,
                limit_mib = commit.limit >> 20,
                headroom_mib = commit.headroom() >> 20,
                floor_mib = DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 20,
                "pipelines: system commit headroom fell below 4 GiB; pausing drawn-pipeline and quad mask variant retention to avoid OOM"
            );
        }
    }
}

pub(super) fn drawn_before(key: &str) -> bool {
    static DRAWN: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DRAWN
        .get_or_init(|| {
            refresh_drawn_commit_guard();
            let drawn = super::super::created::drawn();
            tracing::info!(
                count = drawn.len(),
                "pipelines: prior draw and dispatch keys loaded for prewarm"
            );
            drawn
        })
        .contains(key)
}

/// Whether the active backend combines GPL with the persistent pipeline binary store.
pub(super) fn gpl_pbin_active() -> bool {
    crate::host::host()
        .map(|h| h.backend())
        .is_some_and(|b| b.pipeline_binary_active() && b.graphics_pipeline_library())
}

/// Whether a quad mask variant is kept resident once made unless commit headroom is low.
pub(super) fn keeps_quad_variant(is_quad_variant: bool, commit_low: bool) -> bool {
    is_quad_variant && !commit_low
}

/// Whether asking for `p` the first time queues its quad mask variant with it.
pub(super) fn eager_quad_variant(p: &Pending, commit_low: bool, gpl_pbin: bool) -> bool {
    !gpl_pbin && p.base.is_none() && p.graphics.is_some() && !p.computes() && keeps_quad_variant(true, commit_low)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpeculativeQuadWork {
    None,
    QueueVariant,
    QueueFragPrecompile,
}

/// Decides what speculative quad work (if any) a draw ask for `p` should queue.
pub(super) fn speculative_quad_work(
    p: &Pending,
    first_ask: bool,
    commit_low: bool,
    gpl_pbin: bool,
) -> SpeculativeQuadWork {
    if gpl_pbin {
        return SpeculativeQuadWork::None;
    }
    if eager_quad_variant(p, commit_low, gpl_pbin) {
        if first_ask {
            SpeculativeQuadWork::QueueVariant
        } else {
            SpeculativeQuadWork::None
        }
    } else if !p.quad_frag_settled.load(Ordering::Acquire) {
        SpeculativeQuadWork::QueueFragPrecompile
    } else {
        SpeculativeQuadWork::None
    }
}

/// The one quad mask variant of `base` ([`shared`]): the one its title pipeline asks for at a draw (`super::super::quad_pipeline`).
pub(super) fn quad_variant(base: &Arc<Pending>) -> Arc<Pending> {
    shared(Pending::quad_of(base))
}

pub(super) fn keep_drawn_pipeline(key: &str) -> bool {
    keep_drawn_pipelines_enabled() && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) && drawn_before(key)
}

/// Sets the startup policy before any host pipelines are created.
pub fn configure_graphics_pipeline_residency(keep: bool) {
    if KEEP_GRAPHICS_PIPELINES.set(keep).is_ok() {
        tracing::info!(keep_graphics_pipelines = keep, "pipelines: graphics pipeline residency");
        if keep {
            if let Some(commit) = SystemCommit::sample() {
                commit.report(STARTUP_COMMIT_HEADROOM_BYTES, "startup");
            } else {
                tracing::warn!("resident graphics pipelines: could not read system commit");
            }
        }
    }
}

pub(super) fn keep_graphics_pipelines() -> bool {
    KEEP_GRAPHICS_PIPELINES.get().copied().unwrap_or(false)
}

pub(super) struct SystemCommit {
    pub(super) used: u64,
    pub(super) limit: u64,
}

impl SystemCommit {
    #[cfg(windows)]
    pub(super) fn sample() -> Option<Self> {
        use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
        let size = size_of::<PERFORMANCE_INFORMATION>() as u32;
        let mut info = PERFORMANCE_INFORMATION {
            cb: size,
            ..Default::default()
        };
        // SAFETY: the buffer and its size describe a writable PERFORMANCE_INFORMATION.
        if unsafe { K32GetPerformanceInfo(&mut info, size) } == 0 || info.PageSize == 0 || info.CommitLimit == 0 {
            return None;
        }
        Some(Self {
            used: (info.CommitTotal as u64).saturating_mul(info.PageSize as u64),
            limit: (info.CommitLimit as u64).saturating_mul(info.PageSize as u64),
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn sample() -> Option<Self> {
        parse_linux_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    pub(super) fn sample() -> Option<Self> {
        None
    }

    pub(super) fn headroom(&self) -> u64 {
        self.limit.saturating_sub(self.used)
    }

    pub(super) fn report(&self, threshold: u64, phase: &str) {
        let used_mib = self.used >> 20;
        let limit_mib = self.limit >> 20;
        let headroom_mib = self.headroom() >> 20;
        if self.headroom() < threshold {
            tracing::warn!(
                phase, used_mib, limit_mib, headroom_mib,
                warning_below_mib = threshold >> 20,
                "resident graphics pipelines: system commit headroom is low. Close other apps, check the page file or swap, or disable pipeline retention and restart."
            );
        } else {
            tracing::info!(phase, used_mib, limit_mib, headroom_mib, "resident graphics pipelines: system commit");
        }
    }
}

/// Reads a `/proc/meminfo` kB field as bytes.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn meminfo_field_bytes(contents: &str, name: &str) -> Option<u64> {
    let rest = contents.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(':'))?;
    rest.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024)
}

/// Maps `/proc/meminfo` to a commit view: limit is `MemTotal`, so headroom is exactly `MemAvailable`, the memory left before OOM.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
pub(super) fn parse_linux_meminfo(contents: &str) -> Option<SystemCommit> {
    let limit = meminfo_field_bytes(contents, "MemTotal")?;
    let available = meminfo_field_bytes(contents, "MemAvailable")?;
    if limit == 0 {
        return None;
    }
    Some(SystemCommit { used: limit.saturating_sub(available), limit })
}

#[cfg(test)]
mod linux_meminfo_tests {
    use super::*;

    const HIGH_HEADROOM: &str = "MemTotal:       32768000 kB\nMemFree:         1048576 kB\nMemAvailable:   20971520 kB\nBuffers:          262144 kB\nSwapTotal:             0 kB\nCommitLimit:    16384000 kB\nCommitted_AS:   40000000 kB\n";
    const LOW_HEADROOM: &str = "MemTotal:       32768000 kB\nMemFree:          131072 kB\nMemAvailable:    2097152 kB\nBuffers:           65536 kB\nSwapTotal:             0 kB\n";

    #[test]
    fn high_headroom_maps_available_memory_to_commit_headroom() {
        let commit = parse_linux_meminfo(HIGH_HEADROOM).expect("parses");
        assert_eq!(commit.limit, 32768000 << 10);
        assert_eq!(commit.used, (32768000 - 20971520) << 10);
        assert_eq!(commit.headroom(), 20971520 << 10);
        assert!(!drawn_commit_headroom_low(commit.headroom()));
    }

    #[test]
    fn low_headroom_trips_the_drawn_commit_guard() {
        let commit = parse_linux_meminfo(LOW_HEADROOM).expect("parses");
        assert_eq!(commit.headroom(), 2097152 << 10);
        assert!(commit.headroom() < DRAWN_LOW_COMMIT_HEADROOM_BYTES);
        assert!(drawn_commit_headroom_low(commit.headroom()));
    }

    #[test]
    fn guard_threshold_is_exclusive_at_four_gib() {
        let at_floor = format!("MemTotal: 33554432 kB\nMemAvailable: {} kB\n", DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 10);
        let below = format!("MemTotal: 33554432 kB\nMemAvailable: {} kB\n", (DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 10) - 1);
        assert!(!drawn_commit_headroom_low(parse_linux_meminfo(&at_floor).unwrap().headroom()));
        assert!(drawn_commit_headroom_low(parse_linux_meminfo(&below).unwrap().headroom()));
    }

    #[test]
    fn available_above_total_saturates_to_zero_used() {
        let commit = parse_linux_meminfo("MemTotal: 1024 kB\nMemAvailable: 2048 kB\n").expect("parses");
        assert_eq!(commit.used, 0);
        assert_eq!(commit.limit, 1024 << 10);
    }

    #[test]
    fn missing_or_malformed_fields_return_none() {
        assert!(parse_linux_meminfo("").is_none());
        assert!(parse_linux_meminfo("MemTotal: 1024 kB\n").is_none());
        assert!(parse_linux_meminfo("MemAvailable: 1024 kB\n").is_none());
        assert!(parse_linux_meminfo("MemTotal: abc kB\nMemAvailable: 1 kB\n").is_none());
        assert!(parse_linux_meminfo("MemTotal: 1024 kB\nMemAvailable: -5 kB\n").is_none());
        assert!(parse_linux_meminfo("MemTotal: 1024 kB\nMemAvailable:\n").is_none());
        assert!(parse_linux_meminfo("MemTotal: 0 kB\nMemAvailable: 0 kB\n").is_none());
        assert!(parse_linux_meminfo("MemTotal: 18446744073709551615 kB\nMemAvailable: 1 kB\n").is_none());
    }

    #[test]
    fn field_names_match_exactly() {
        assert!(parse_linux_meminfo("MemTotalX: 1024 kB\nMemAvailableY: 1 kB\n").is_none());
        assert!(parse_linux_meminfo("MemTotal 1024 kB\nMemAvailable 1 kB\n").is_none());
    }
}

/// Resident graphics, compute, and released unasked pipeline counters.
pub(super) static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(super) static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
pub(super) static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Signalled whenever a worker has made a pipeline.
pub(super) static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
pub(super) const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    counts_snapshot().waiting
}

pub(super) fn active_waiting() -> u64 {
    let counts = counts_snapshot();
    active_waiting_of(counts.waiting, counts.undrawn, allow_undrawn_now())
}

pub(crate) fn is_bulk_warming() -> bool {
    active_waiting() > 64
}

/// Title threads inside a foreground pipeline burst ([`ForegroundGuard`]).
pub(super) static FOREGROUND: AtomicU64 = AtomicU64::new(0);

/// Marks a title thread as inside a foreground pipeline burst; background workers yield meanwhile.
pub(super) struct ForegroundGuard;

impl ForegroundGuard {
    pub(super) fn enter() -> Self {
        FOREGROUND.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ForegroundGuard {
    fn drop(&mut self) {
        FOREGROUND.fetch_sub(1, Ordering::AcqRel);
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        AVAILABLE.notify_all();
    }
}

/// Records what the first ask of `p` tells the next start: its quad base and its own key.
pub(super) fn note_first_ask(p: &Pending) {
    if let Some(base) = &p.base {
        // The next start makes the variant with its pipeline ([`listed`]).
        super::super::created::note_quad(&base.key);
    }
    super::super::created::note_used(p.key());
}

/// Returns the host pipeline if ready (waiting within budget), queueing it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    let first_ask = p.asked.load(Ordering::Acquire) == u64::MAX && record_first_ask_in(&QUEUE, p, frame);
    if first_ask {
        note_first_ask(p);
    }
    if p.made.get().is_none() {
        let _fg = ForegroundGuard::enter();
        // Each wait asks for it through `start_or_claim`, marking its waiter first.
        match budgeted_wait(p.lasting(), p.dropped_once.load(Ordering::Relaxed), pipeline_wait_budget()) {
            BudgetedWait::Wait(budget) => {
                wait_budgeted(p, frame, budget);
                if p.made.get().is_none() {
                    // Mark once-dropped so the next ask waits in full instead of losing draws forever.
                    p.dropped_once.store(true, Ordering::Relaxed);
                }
            }
            BudgetedWait::DefaultPath => {
                if waits_for_all() {
                    wait_for(p, frame);
                } else {
                    wait(p, frame);
                    if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    // Optional quad work wakes workers only after the base request is published; disabled under GPL+pbin.
    match speculative_quad_work(p, first_ask, DRAWN_COMMIT_LOW.load(Ordering::Relaxed), gpl_pbin_active()) {
        SpeculativeQuadWork::QueueVariant => queue_at(&quad_variant(p), HOT),
        SpeculativeQuadWork::QueueFragPrecompile => queue_quad_frag_precompile(p),
        SpeculativeQuadWork::None => {}
    }
    match p.made.get()? {
        Some(made) => Some(made),
        None => ready(p.second_try()?),
    }
}
