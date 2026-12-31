#[allow(unused_imports)]
use super::*;

/// What the writer is given.
pub(super) enum Job {
    /// Persists the creation list, flushes the Vulkan pipeline cache, and logs counts.
    Created,
}

/// The entries given to the writer and not written yet.
pub(crate) fn queued_writes() -> u64 {
    COUNTS.queue.load(Relaxed)
}

/// Signalled after each entry the writer is done with, under its lock.
static WRITTEN: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());

/// Blocks until the writer's queue differs from `seen` or `timeout` passes; returns the queue count.
pub(crate) fn wait_writes_change(seen: u64, timeout: Duration) -> u64 {
    let (lock, written) = &WRITTEN;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(written.wait_timeout_while(held, timeout, |_| queued_writes() == seen).unwrap_or_else(|e| e.into_inner()));
    queued_writes()
}

pub(super) fn send(job: Job) -> bool {
    static WRITER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, jobs) = channel::<Job>();
        let spawned = std::thread::Builder::new().name("vesuvite-pipeline-blobs".into()).spawn(move || {
            crate::os::set_below_normal_priority();
            for job in jobs {
                match job {
                    Job::Created => {
                        CREATED_QUEUED.store(false, std::sync::atomic::Ordering::Release);
                        save_created();
                        flush_opportunistic();
                        say("a save of the list");
                    }
                }
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "pipeline blobs: no thread to write them, pipelines are not kept");
                None
            }
        }
    });
    writer
        .as_ref()
        .is_some_and(|sender| sender.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok())
}

pub(super) static SAVE_LAST: AtomicU64 = AtomicU64::new(0);
static CREATED_QUEUED: AtomicBool = AtomicBool::new(false);
static FLUSH_LAST_MS: AtomicU64 = AtomicU64::new(0);
static FLUSH_MADE: AtomicU64 = AtomicU64::new(0);

/// Whether the writer should flush the Vulkan pipeline cache now.
pub(super) fn linux_flush_due(now_ms: u64, last_ms: u64, made_since: u64, bulk: bool, last_flush_ms: u64) -> bool {
    if made_since == 0 {
        return false;
    }
    let elapsed = now_ms.saturating_sub(last_ms);
    if !bulk {
        return elapsed >= 60_000;
    }
    elapsed >= 300_000 || (made_since >= 100 && elapsed >= 30_000_u64.max(last_flush_ms.saturating_mul(20)))
}

fn queue_created() {
    use std::sync::atomic::Ordering::{AcqRel, Release};
    if !CREATED_QUEUED.swap(true, AcqRel) && !send(Job::Created) {
        CREATED_QUEUED.store(false, Release);
    }
}

fn flush_opportunistic() {
    let made = MADE.load(Relaxed);
    match flush_linux_cache(false) {
        vesuvite_gpu_abi::PipelineCacheFlush::Complete => {
            FLUSH_MADE.store(made, Relaxed);
            FLUSH_LAST_MS.store(crate::host::now_ms(), Relaxed);
        }
        vesuvite_gpu_abi::PipelineCacheFlush::Partial { .. } | vesuvite_gpu_abi::PipelineCacheFlush::Skipped => {
            FLUSH_LAST_MS.store(crate::host::now_ms(), Relaxed);
        }
    }
}

pub(crate) fn save_soon() {
    let bulk = super::super::make::is_bulk_warming();
    let now = crate::host::now_ms();
    let made_since = MADE.load(Relaxed).saturating_sub(FLUSH_MADE.load(Relaxed));
    let flush_due = linux_flush_due(now, FLUSH_LAST_MS.load(Relaxed), made_since, bulk, last_flush_ms());
    let list_interval_ms: u64 = if bulk { 300_000 } else { 60_000 };
    let prev = SAVE_LAST.load(Relaxed);
    let list_due = super::super::created::waiting() && now >= prev + list_interval_ms;
    if !flush_due && !list_due {
        return;
    }
    if SAVE_LAST.compare_exchange(prev, now, Relaxed, Relaxed).is_err() {
        return;
    }
    queue_created();
}

pub(crate) fn flush_now_async() {
    SAVE_LAST.store(crate::host::now_ms(), Relaxed);
    queue_created();
}

/// Waits up to 2 s for queued writes, performs the final Vulkan pipeline cache flush, and logs counts.
pub(crate) fn end() {
    const LIMIT: Duration = Duration::from_secs(2);
    let began = Instant::now();
    let mut queued = queued_writes();
    while queued > 0 && began.elapsed() < LIMIT {
        queued = wait_writes_change(queued, LIMIT.saturating_sub(began.elapsed()));
    }
    let _ = flush_linux_cache(true);
    say("the end");
}

/// Logs pipeline cache counts at list save, shutdown, or diagnostics report.
pub(super) fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most, and the times: writes, GetCachedBlob, reads, creation \
         with a blob and without by kind, and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}
