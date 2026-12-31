use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use vesuvite_gpu_abi::pipeline::CompileScope;

use super::binary_store::StoredKind;
use super::private_cache::current_compile_scope;

const WINDOW_MS: u64 = 10_000;

type Snapshot = [[(u64, u64); 4]; 2];

struct RestoreWindow {
    counts: Snapshot,
    last_ms: u64,
}

pub(crate) struct RestoreLog {
    window: Mutex<RestoreWindow>,
}

fn kind_idx(kind: StoredKind) -> Option<usize> {
    match kind {
        StoredKind::Compute | StoredKind::ComputeObject => Some(0),
        StoredKind::PreRastLib => Some(1),
        StoredKind::FragLib => Some(2),
        StoredKind::Monolithic => Some(3),
        StoredKind::LtoLink => None,
    }
}

impl RestoreLog {
    pub(crate) const fn new() -> Self {
        Self {
            window: Mutex::new(RestoreWindow {
                counts: [[(0, 0); 4]; 2],
                last_ms: 0,
            }),
        }
    }

    fn window(&self) -> MutexGuard<'_, RestoreWindow> {
        self.window.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn note(&self, kind: StoredKind, play: bool, us: u64) {
        let Some(k) = kind_idx(kind) else { return };
        let cell = &mut self.window().counts[usize::from(play)][k];
        cell.0 = cell.0.saturating_add(us);
        cell.1 += 1;
    }

    pub(crate) fn take_due(&self, now_ms: u64, every_ms: u64) -> Option<Snapshot> {
        let mut window = self.window();
        if now_ms < window.last_ms.saturating_add(every_ms) {
            return None;
        }
        window.last_ms = now_ms;
        Self::drain(&mut window)
    }

    pub(crate) fn take_all(&self) -> Option<Snapshot> {
        Self::drain(&mut self.window())
    }

    fn drain(window: &mut RestoreWindow) -> Option<Snapshot> {
        let snap = std::mem::replace(&mut window.counts, [[(0, 0); 4]; 2]);
        snap.iter().flatten().any(|&(_, n)| n != 0).then_some(snap)
    }
}

pub(crate) static LOG: RestoreLog = RestoreLog::new();

fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub(crate) fn note(kind: StoredKind, acc: &AtomicU64, us: u64) {
    acc.fetch_add(us, Ordering::Relaxed);
    let play = current_compile_scope() != CompileScope::Prewarm;
    LOG.note(kind, play, us);
    if let Some(snap) = LOG.take_due(now_ms(), WINDOW_MS) {
        emit("window", &snap);
    }
}

pub(crate) fn flush(reason: &'static str) {
    if let Some(snap) = LOG.take_all() {
        emit(reason, &snap);
    }
}

fn emit(reason: &'static str, snap: &Snapshot) {
    let [pre, play] = snap;
    tracing::info!(
        reason,
        prewarm_compute_us = pre[0].0,
        prewarm_compute_n = pre[0].1,
        prewarm_pre_rast_us = pre[1].0,
        prewarm_pre_rast_n = pre[1].1,
        prewarm_frag_us = pre[2].0,
        prewarm_frag_n = pre[2].1,
        prewarm_mono_us = pre[3].0,
        prewarm_mono_n = pre[3].1,
        play_compute_us = play[0].0,
        play_compute_n = play[0].1,
        play_pre_rast_us = play[1].0,
        play_pre_rast_n = play[1].1,
        play_frag_us = play[2].0,
        play_frag_n = play[2].1,
        play_mono_us = play[3].0,
        play_mono_n = play[3].1,
        "pipeline binary restores in the last window"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_splits_prewarm_and_play_by_kind() {
        let log = RestoreLog::new();
        log.note(StoredKind::Compute, false, 10);
        log.note(StoredKind::Compute, false, 5);
        log.note(StoredKind::PreRastLib, true, 7);
        log.note(StoredKind::FragLib, false, 3);
        log.note(StoredKind::Monolithic, true, 11);
        log.note(StoredKind::LtoLink, true, 999);
        log.note(StoredKind::LtoLink, false, 999);
        let snap = log.take_all().expect("restores were noted");
        assert_eq!(snap[0], [(15, 2), (0, 0), (3, 1), (0, 0)]);
        assert_eq!(snap[1], [(0, 0), (7, 1), (0, 0), (11, 1)]);
        assert!(log.take_all().is_none());
    }

    #[test]
    fn concurrent_notes_and_drains_never_split_time_from_count() {
        let log = RestoreLog::new();
        let (mut us, mut n) = std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..2_000 {
                        log.note(StoredKind::Compute, false, 3);
                    }
                });
            }
            let drainer = s.spawn(|| {
                let (mut us, mut n) = (0, 0);
                for _ in 0..2_000 {
                    for (u, c) in log.take_all().into_iter().flatten().flatten() {
                        assert_eq!(u, c * 3, "time and count must be drained together");
                        us += u;
                        n += c;
                    }
                }
                (us, n)
            });
            drainer.join().expect("drainer")
        });
        for (u, c) in log.take_all().into_iter().flatten().flatten() {
            us += u;
            n += c;
        }
        assert_eq!((us, n), (24_000, 8_000));
    }

    #[test]
    fn lto_link_alone_yields_no_snapshot() {
        let log = RestoreLog::new();
        log.note(StoredKind::LtoLink, true, 42);
        assert!(log.take_all().is_none());
    }

    #[test]
    fn window_due_once_per_interval_and_resets() {
        let log = RestoreLog::new();
        let total = AtomicU64::new(0);
        let restore = |us: u64| {
            total.fetch_add(us, Ordering::Relaxed);
            log.note(StoredKind::Monolithic, true, us);
        };
        restore(100);
        assert!(log.take_due(9_999, 10_000).is_none());
        let first = log.take_due(10_000, 10_000).expect("window boundary is due");
        assert_eq!(first[1][3], (100, 1));
        assert!(log.take_due(10_000, 10_000).is_none());
        restore(40);
        assert!(log.take_due(19_999, 10_000).is_none());
        let second = log.take_due(20_000, 10_000).expect("next window is due");
        assert_eq!(second[1][3], (40, 1));
        assert_eq!(total.load(Ordering::Relaxed), 140);
        assert!(log.take_due(30_000, 10_000).is_none());
    }
}
