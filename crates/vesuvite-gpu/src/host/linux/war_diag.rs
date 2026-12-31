use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering, fence};
use std::sync::{Mutex, Once, OnceLock};

use vesuvite_gpu_abi::parity::{IncompleteReason, ParitySink, Validator};

const MAX_SUBS: usize = 128;
const MAX_KEYS: usize = 256;

const GATE_UNINIT: u8 = 0;
const GATE_READY: u8 = 1;
const GATE_DIAG: u8 = 2;
const GATE_PARITY: u8 = 4;

#[cold]
fn init_war_gate(state: &AtomicU8, init: &Once) -> u8 {
    init.call_once(|| {
        let mut flags = GATE_READY;
        if std::env::var("VSV_DIAG_WAR").as_deref() == Ok("1") {
            flags |= GATE_DIAG;
        }
        if crate::backend::parity_enabled() {
            flags |= GATE_PARITY;
        }
        state.store(flags, Ordering::Release);
    });
    state.load(Ordering::Acquire)
}

#[inline]
fn war_gate_flags() -> u8 {
    static STATE: AtomicU8 = AtomicU8::new(GATE_UNINIT);
    static INIT: Once = Once::new();
    let s = STATE.load(Ordering::Relaxed);
    if s == GATE_READY {
        return s;
    }
    if s != GATE_UNINIT {
        fence(Ordering::Acquire);
        return s;
    }
    init_war_gate(&STATE, &INIT)
}

#[inline]
pub(crate) fn war_on() -> bool {
    (war_gate_flags() & (GATE_DIAG | GATE_PARITY)) != 0
}

#[inline]
fn war_diag_only_on() -> bool {
    (war_gate_flags() & GATE_DIAG) != 0
}

#[inline]
fn war_parity_on() -> bool {
    (war_gate_flags() & GATE_PARITY) != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WarSpace {
    Title,
    Buffer(vesuvite_gpu_abi::BufferId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WarKind {
    StagingCut,
    CardRing,
    HeapFeed,
    SmallSend,
    PreCopy,
    Back,
    MappedWrite,
    GpuWrite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WarRange {
    pub space: WarSpace,
    pub lo: u64,
    pub hi: u64,
    pub kind: WarKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Collision {
    pub writer: WarKind,
    pub reader: WarKind,
    pub space: WarSpace,
    pub lo: u64,
    pub hi: u64,
    pub writer_sub: u64,
    pub active_reader_sub: u64,
    pub reader_fence: u64,
    pub frame_lag: u64,
}

struct SubReads {
    submission: u64,
    fence_val: u64,
    present_seq: u64,
    reads: Vec<WarRange>,
}

impl SubReads {
    fn is_completed_at(&self, reaped_fence: u64, gpu_completed_fence: u64) -> bool {
        if self.fence_val == 0 {
            return false;
        }
        let has_title = self.reads.iter().any(|r| matches!(r.space, WarSpace::Title));
        let fence_done = if has_title { reaped_fence } else { gpu_completed_fence.max(reaped_fence) };
        self.fence_val <= fence_done
    }
}

type LogKey = (WarKind, WarKind, WarSpace, u64);

#[derive(Default)]
struct WarInner {
    subs: VecDeque<SubReads>,
    evicted_active_reader: bool,
    seen: HashMap<LogKey, u64>,
    logged: u64,
    suppressed: u64,
}

impl WarInner {
    fn prune_completed(&mut self, reaped_fence: u64, gpu_completed_fence: u64) {
        self.subs.retain(|s| !s.is_completed_at(reaped_fence, gpu_completed_fence));
    }
}

pub(crate) struct WarTracker {
    inner: Mutex<WarInner>,
}

impl WarTracker {
    pub(crate) fn new() -> Self {
        Self { inner: Mutex::new(WarInner::default()) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, WarInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn record_reads(&self, submission: u64, present_seq: u64, reads: Vec<WarRange>) {
        self.record_reads_with(submission, present_seq, reads, 0, || 0, None);
    }

    pub(crate) fn record_reads_with(
        &self,
        submission: u64,
        present_seq: u64,
        reads: Vec<WarRange>,
        reaped_fence: u64,
        live_completed: impl FnOnce() -> u64,
        sink: Option<&dyn ParitySink>,
    ) {
        if reads.is_empty() {
            return;
        }
        let evicted = {
            let mut g = self.lock();
            if let Some(sub) = g.subs.iter_mut().rev().find(|s| s.submission == submission) {
                sub.reads.extend(reads);
                return;
            }
            if g.subs.len() >= MAX_SUBS {
                g.prune_completed(reaped_fence, reaped_fence);
            }
            if g.subs.len() >= MAX_SUBS {
                drop(g);
                let live = live_completed().max(reaped_fence);
                g = self.lock();
                if let Some(sub) = g.subs.iter_mut().rev().find(|s| s.submission == submission) {
                    sub.reads.extend(reads);
                    return;
                }
                if g.subs.len() >= MAX_SUBS {
                    g.prune_completed(reaped_fence, live);
                }
            }
            let mut evicted = Vec::new();
            while g.subs.len() >= MAX_SUBS {
                if let Some(old) = g.subs.pop_front() {
                    g.evicted_active_reader = true;
                    evicted.push((old.submission, old.fence_val, old.reads.len()));
                }
            }
            g.subs.push_back(SubReads { submission, fence_val: 0, present_seq, reads });
            evicted
        };
        if let Some(sink) = sink {
            for (evicted_sub, reader_fence, range_count) in evicted {
                sink.record_incomplete(
                    Validator::War,
                    IncompleteReason::HistoryEvicted,
                    &format!(
                        "war reader history full (cap={MAX_SUBS}): evicted active reader_sub={evicted_sub} reader_fence={reader_fence} ranges={range_count} for new_sub={submission}"
                    ),
                );
            }
        }
    }

    pub(crate) fn set_fence(&self, submission: u64, fence_val: u64) {
        let mut g = self.lock();
        if let Some(sub) = g.subs.iter_mut().rev().find(|s| s.submission == submission) {
            sub.fence_val = fence_val;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_write_observed(
        &self,
        writer: WarKind,
        space: WarSpace,
        lo: u64,
        hi: u64,
        writer_sub: u64,
        present_seq: u64,
        completed_fence: u64,
    ) -> (Vec<Collision>, bool) {
        let mut out = Vec::new();
        if lo >= hi {
            return (out, false);
        }
        let g = self.lock();
        let evicted = g.evicted_active_reader;
        for sub in &g.subs {
            if sub.submission == writer_sub || (sub.fence_val != 0 && sub.fence_val <= completed_fence) {
                continue;
            }
            for r in &sub.reads {
                if r.lo < r.hi && r.space == space && lo < r.hi && r.lo < hi {
                    out.push(Collision {
                        writer,
                        reader: r.kind,
                        space,
                        lo: lo.max(r.lo),
                        hi: hi.min(r.hi),
                        writer_sub,
                        active_reader_sub: sub.submission,
                        reader_fence: sub.fence_val,
                        frame_lag: present_seq.saturating_sub(sub.present_seq),
                    });
                }
            }
        }
        (out, evicted)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_write(
        &self,
        writer: WarKind,
        space: WarSpace,
        lo: u64,
        hi: u64,
        writer_sub: u64,
        present_seq: u64,
        completed_fence: u64,
    ) -> Vec<Collision> {
        self.check_write_observed(writer, space, lo, hi, writer_sub, present_seq, completed_fence).0
    }

    pub(crate) fn retire_upto(&self, submission: u64) {
        self.lock().subs.retain(|s| s.submission > submission);
    }

    pub(crate) fn forget(&self, submission: u64) {
        self.lock().subs.retain(|s| s.submission != submission);
    }

    pub(crate) fn should_log(&self, c: &Collision) -> Option<u64> {
        let mut g = self.lock();
        let key = (c.writer, c.reader, c.space, c.lo >> 12);
        let hits = if let Some(hits) = g.seen.get_mut(&key) {
            *hits += 1;
            *hits
        } else if g.seen.len() >= MAX_KEYS {
            g.suppressed += 1;
            return None;
        } else {
            g.seen.insert(key, 1);
            1
        };
        if !hits.is_power_of_two() {
            return None;
        }
        g.logged += 1;
        Some(hits)
    }

    pub(crate) fn totals(&self) -> (u64, u64) {
        let g = self.lock();
        (g.logged, g.suppressed)
    }
}

pub(crate) fn war() -> Option<&'static WarTracker> {
    if !war_on() {
        return None;
    }
    static TRACKER: OnceLock<WarTracker> = OnceLock::new();
    Some(TRACKER.get_or_init(WarTracker::new))
}

static PREP_SUBMISSION: AtomicU64 = AtomicU64::new(0);

pub(crate) struct PrepGuard(bool);

impl Drop for PrepGuard {
    fn drop(&mut self) {
        if self.0 {
            PREP_SUBMISSION.store(0, Ordering::Release);
        }
    }
}

pub(crate) fn preparing(submission: u64) -> PrepGuard {
    if !war_on() {
        return PrepGuard(false);
    }
    PREP_SUBMISSION.store(submission, Ordering::Release);
    PrepGuard(true)
}

fn writer_submission() -> u64 {
    match PREP_SUBMISSION.load(Ordering::Acquire) {
        0 => super::STARTED.load(Ordering::Acquire) + 1,
        prep => prep,
    }
}

fn drop_gpu_completed(found: &mut Vec<Collision>, completed: u64) {
    found.retain(|c| c.reader_fence == 0 || c.reader_fence > completed);
}

#[allow(clippy::too_many_arguments)]
fn validate_war_write(
    writer: WarKind,
    space: WarSpace,
    lo: u64,
    hi: u64,
    writer_sub: u64,
    completed_fence: u64,
    collisions: &[Collision],
    evicted_active_reader: bool,
    sink: &dyn ParitySink,
) {
    if lo >= hi {
        return;
    }
    if !collisions.is_empty() {
        sink.record_witness(Validator::War);
        for c in collisions {
            sink.record_fault(
                Validator::War,
                "war_cpu_write_overlapping_outstanding_reader",
                &format!(
                    "writer={:?} reader={:?} space={:?} write={:#x}..{:#x} overlap={:#x}..{:#x} writer_sub={} active_reader_sub={} reader_fence={} completed_fence={} frame_lag={}",
                    c.writer,
                    c.reader,
                    c.space,
                    lo,
                    hi,
                    c.lo,
                    c.hi,
                    c.writer_sub,
                    c.active_reader_sub,
                    c.reader_fence,
                    completed_fence,
                    c.frame_lag,
                ),
            );
        }
    } else if evicted_active_reader {
        sink.record_incomplete(
            Validator::War,
            IncompleteReason::HistoryEvicted,
            &format!(
                "active reader evicted before write check: writer={writer:?} space={space:?} range={lo:#x}..{hi:#x} writer_sub={writer_sub} completed_fence={completed_fence}"
            ),
        );
    } else {
        sink.record_witness(Validator::War);
    }
}

fn note_cpu_write_inner(writer: WarKind, space: WarSpace, lo: u64, hi: u64, completed_hint: Option<u64>) {
    let Some(t) = war() else {
        return;
    };
    if lo >= hi {
        return;
    }
    let Some(h) = super::host_if_initialized() else {
        return;
    };
    let writer_sub = writer_submission();
    let present_seq = h.present_seq.load(Ordering::Acquire);
    let reaped = h.reaped_fence.load(Ordering::Acquire);
    let mut completed_fence = reaped.max(completed_hint.unwrap_or(0));
    let (mut found, evicted_active_reader) =
        t.check_write_observed(writer, space, lo, hi, writer_sub, present_seq, completed_fence);
    if matches!(space, WarSpace::Buffer(_)) && !found.is_empty() && completed_hint.is_none() {
        completed_fence = h.completed_fence_value().max(reaped);
        drop_gpu_completed(&mut found, completed_fence);
    }
    if war_parity_on()
        && let Some(_lease) = crate::backend::parity_try_lease()
    {
        validate_war_write(
            writer,
            space,
            lo,
            hi,
            writer_sub,
            completed_fence,
            &found,
            evicted_active_reader,
            crate::backend::parity_sink(),
        );
    }
    if !war_diag_only_on() {
        return;
    }
    for c in found {
        let Some(hits) = t.should_log(&c) else {
            continue;
        };
        let (logged, suppressed_keys) = t.totals();
        tracing::warn!(
            target: "vesuvite_gpu::war",
            writer = ?c.writer,
            reader = ?c.reader,
            space = ?c.space,
            title_va = format_args!("{:#x}..{:#x}", c.lo, c.hi),
            writer_sub = c.writer_sub,
            active_reader_sub = c.active_reader_sub,
            reader_fence = c.reader_fence,
            completed_fence,
            frame_lag = c.frame_lag,
            hits,
            logged,
            suppressed_keys,
            "war: CPU write overlaps range still read by in-flight submission"
        );
    }
}

pub(crate) fn note_war_write(writer: WarKind, buf: vesuvite_gpu_abi::BufferId, lo: u64, hi: u64) {
    note_cpu_write_inner(writer, WarSpace::Buffer(buf), lo, hi, None);
}

pub(crate) fn note_war_write_at(writer: WarKind, buf: vesuvite_gpu_abi::BufferId, lo: u64, hi: u64, completed: u64) {
    note_cpu_write_inner(writer, WarSpace::Buffer(buf), lo, hi, Some(completed));
}

pub(crate) fn note_war_title_write(writer: WarKind, lo: u64, hi: u64) {
    note_cpu_write_inner(writer, WarSpace::Title, lo, hi, None);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn title(lo: u64, hi: u64, kind: WarKind) -> WarRange {
        WarRange { space: WarSpace::Title, lo, hi, kind }
    }

    fn hits(t: &WarTracker, lo: u64, hi: u64) -> Vec<Collision> {
        t.check_write(WarKind::PreCopy, WarSpace::Title, lo, hi, 10, 0, 0)
    }

    #[test]
    fn half_open_boundaries() {
        let t = WarTracker::new();
        t.record_reads(1, 0, vec![title(0, 16, WarKind::Back)]);
        assert!(hits(&t, 16, 32).is_empty());
        let c = hits(&t, 15, 32);
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].lo, c[0].hi), (15, 16));
        assert!(hits(&t, 8, 8).is_empty());
        t.record_reads(2, 0, vec![title(8, 8, WarKind::Back)]);
        assert_eq!(hits(&t, 0, 64).len(), 1);
    }

    #[test]
    fn space_must_match() {
        let t = WarTracker::new();
        t.record_reads(1, 0, vec![title(0, 16, WarKind::Back)]);
        let (a, b) = (vesuvite_gpu_abi::BufferId::from_parts(1, 1), vesuvite_gpu_abi::BufferId::from_parts(2, 1));
        let read = WarRange { space: WarSpace::Buffer(a), lo: 0, hi: 16, kind: WarKind::SmallSend };
        t.record_reads(2, 0, vec![read]);
        assert!(t.check_write(WarKind::StagingCut, WarSpace::Buffer(b), 0, 16, 10, 0, 0).is_empty());
        let c = t.check_write(WarKind::StagingCut, WarSpace::Buffer(a), 0, 16, 10, 0, 0);
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].reader, c[0].active_reader_sub), (WarKind::SmallSend, 2));
    }

    #[test]
    fn shadow_buffer_reader_collides_until_gpu_completed_or_retired() {
        let t = WarTracker::new();
        let shadow = vesuvite_gpu_abi::BufferId::from_parts(7, 1);
        let read = WarRange { space: WarSpace::Buffer(shadow), lo: 0, hi: 4096, kind: WarKind::MappedWrite };
        t.record_reads(4, 0, vec![read]);
        let write = |completed| t.check_write(WarKind::MappedWrite, WarSpace::Buffer(shadow), 256, 512, 5, 0, completed);
        let c = write(0);
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].lo, c[0].hi, c[0].active_reader_sub, c[0].reader_fence), (256, 512, 4, 0));
        t.set_fence(4, 9);
        assert_eq!(write(8).len(), 1);
        assert!(write(9).is_empty());
        t.retire_upto(4);
        assert!(write(0).is_empty());
    }

    #[test]
    fn live_completion_drops_only_finished_readers() {
        let t = WarTracker::new();
        let buf = vesuvite_gpu_abi::BufferId::from_parts(3, 1);
        for (sub, fence) in [(1, 5), (2, 8), (3, 0)] {
            let read = WarRange { space: WarSpace::Buffer(buf), lo: 0, hi: 16, kind: WarKind::CardRing };
            t.record_reads(sub, 0, vec![read]);
            t.set_fence(sub, fence);
        }
        let mut found = t.check_write(WarKind::CardRing, WarSpace::Buffer(buf), 0, 16, 10, 0, 4);
        assert_eq!(found.len(), 3);
        drop_gpu_completed(&mut found, 6);
        let left: Vec<u64> = found.iter().map(|c| c.active_reader_sub).collect();
        assert_eq!(left, vec![2, 3]);
    }

    #[test]
    fn prep_submission_names_the_writer_until_guard_drops() {
        PREP_SUBMISSION.store(42, Ordering::Release);
        let guard = PrepGuard(true);
        assert_eq!(writer_submission(), 42);
        drop(guard);
        assert_eq!(PREP_SUBMISSION.load(Ordering::Acquire), 0);
        PREP_SUBMISSION.store(7, Ordering::Release);
        drop(PrepGuard(false));
        assert_eq!(PREP_SUBMISSION.swap(0, Ordering::AcqRel), 7);
    }

    #[test]
    fn gpu_retired_reader_is_ignored() {
        let t = WarTracker::new();
        t.record_reads(1, 0, vec![title(0, 16, WarKind::Back)]);
        t.set_fence(1, 5);
        assert!(t.check_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 10, 0, 5).is_empty());
        assert!(t.check_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 10, 0, 7).is_empty());
        let c = t.check_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 10, 0, 4);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].reader_fence, 5);
    }

    #[test]
    fn pending_submit_counts_as_active() {
        let t = WarTracker::new();
        t.record_reads(3, 0, vec![title(0, 16, WarKind::MappedWrite)]);
        let c = t.check_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 10, 0, u64::MAX);
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].active_reader_sub, c[0].reader_fence), (3, 0));
    }

    #[test]
    fn writers_own_submission_is_ignored() {
        let t = WarTracker::new();
        t.record_reads(10, 0, vec![title(0, 16, WarKind::GpuWrite)]);
        assert!(hits(&t, 0, 16).is_empty());
        assert_eq!(t.check_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 11, 0, 0).len(), 1);
    }

    #[test]
    fn record_reads_merges_same_submission_and_skips_empty() {
        let t = WarTracker::new();
        t.record_reads(1, 0, Vec::new());
        assert!(t.lock().subs.is_empty());
        t.record_reads(1, 0, vec![title(0, 16, WarKind::Back)]);
        t.record_reads(1, 0, vec![title(32, 48, WarKind::Back)]);
        assert_eq!(t.lock().subs.len(), 1);
        assert_eq!(hits(&t, 0, 64).len(), 2);
    }

    #[test]
    fn subs_stay_bounded() {
        let t = WarTracker::new();
        for s in 1..=(MAX_SUBS as u64 + 10) {
            t.record_reads(s, 0, vec![title(0, 16, WarKind::Back)]);
        }
        let g = t.lock();
        assert_eq!(g.subs.len(), MAX_SUBS);
        assert_eq!(g.subs.front().map(|s| s.submission), Some(11));
    }

    #[test]
    fn retire_upto_removes_at_or_below() {
        let t = WarTracker::new();
        for s in 1..=5 {
            t.record_reads(s, 0, vec![title(0, 16, WarKind::Back)]);
        }
        t.retire_upto(3);
        let left: Vec<u64> = t.lock().subs.iter().map(|s| s.submission).collect();
        assert_eq!(left, vec![4, 5]);
    }

    #[test]
    fn forget_removes_only_that_submission() {
        let t = WarTracker::new();
        for s in 1..=3 {
            t.record_reads(s, 0, vec![title(0, 16, WarKind::Back)]);
        }
        t.forget(2);
        let left: Vec<u64> = t.lock().subs.iter().map(|s| s.submission).collect();
        assert_eq!(left, vec![1, 3]);
    }

    #[test]
    fn frame_lag_is_exact() {
        let t = WarTracker::new();
        t.record_reads(1, 7, vec![title(0, 16, WarKind::Back)]);
        t.record_reads(2, 12, vec![title(0, 16, WarKind::Back)]);
        let c = t.check_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 10, 12, 0);
        let lags: Vec<(u64, u64)> = c.iter().map(|c| (c.active_reader_sub, c.frame_lag)).collect();
        assert_eq!(lags, vec![(1, 5), (2, 0)]);
        let c = t.check_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 10, 3, 0);
        assert!(c.iter().all(|c| c.frame_lag == 0));
    }

    #[test]
    fn dedupe_logs_on_powers_of_two() {
        let t = WarTracker::new();
        t.record_reads(1, 0, vec![title(0, 16, WarKind::Back)]);
        let c = hits(&t, 0, 16)[0];
        let logged: Vec<Option<u64>> = (0..8).map(|_| t.should_log(&c)).collect();
        assert_eq!(logged, vec![Some(1), Some(2), None, Some(4), None, None, None, Some(8)]);
        assert_eq!(t.totals(), (4, 0));
    }

    #[test]
    fn distinct_key_cap_suppresses_overflow() {
        let t = WarTracker::new();
        let base = Collision {
            writer: WarKind::PreCopy,
            reader: WarKind::Back,
            space: WarSpace::Title,
            lo: 0,
            hi: 1,
            writer_sub: 10,
            active_reader_sub: 1,
            reader_fence: 0,
            frame_lag: 0,
        };
        for page in 0..MAX_KEYS as u64 {
            let c = Collision { lo: page << 12, hi: (page << 12) + 1, ..base };
            assert_eq!(t.should_log(&c), Some(1));
        }
        let extra = Collision { lo: (MAX_KEYS as u64) << 12, hi: ((MAX_KEYS as u64) << 12) + 1, ..base };
        assert_eq!(t.should_log(&extra), None);
        assert_eq!(t.should_log(&extra), None);
        assert_eq!(t.totals(), (MAX_KEYS as u64, 2));
        let first = Collision { lo: 0, hi: 1, ..base };
        assert_eq!(t.should_log(&first), Some(2));
    }

    #[allow(clippy::too_many_arguments)]
    fn check_parity(
        t: &WarTracker,
        writer: WarKind,
        space: WarSpace,
        lo: u64,
        hi: u64,
        writer_sub: u64,
        present_seq: u64,
        completed_fence: u64,
        sink: &dyn ParitySink,
    ) {
        let (found, evicted) = t.check_write_observed(writer, space, lo, hi, writer_sub, present_seq, completed_fence);
        validate_war_write(writer, space, lo, hi, writer_sub, completed_fence, &found, evicted, sink);
    }

    #[test]
    fn parity_war_disabled_clean_and_violations() {
        use vesuvite_gpu_abi::parity::{ParityGate, RowStatus, TestSink};

        let disabled_gate = ParityGate::with_env("VSV_PARITY_WAR_DISABLED_UNIT_TEST");
        let disabled_sink = TestSink::new();
        disabled_gate.run_if_enabled(
            || panic!("register_local must not run when disabled"),
            || {
                validate_war_write(WarKind::PreCopy, WarSpace::Title, 0, 16, 10, 0, &[], false, &disabled_sink);
                panic!("WAR parity closure must not run when disabled");
            },
        );
        assert_eq!((disabled_sink.witness(Validator::War), disabled_sink.fault_count(Validator::War)), (0, 0));
        assert_eq!(disabled_sink.incomplete_count(Validator::War), 0);

        let buf = vesuvite_gpu_abi::BufferId::from_parts(11, 1);
        let t = WarTracker::new();
        let clean_sink = TestSink::new();

        t.record_reads(1, 0, vec![title(0x1000, 0x2000, WarKind::Back)]);
        check_parity(&t, WarKind::PreCopy, WarSpace::Title, 0x2000, 0x3000, 2, 0, 0, &clean_sink);
        assert_eq!(clean_sink.witness(Validator::War), 1);
        assert_eq!(clean_sink.fault_count(Validator::War), 0);
        assert_eq!(clean_sink.incomplete_count(Validator::War), 0);

        t.set_fence(1, 5);
        check_parity(&t, WarKind::PreCopy, WarSpace::Title, 0x1000, 0x1800, 2, 0, 5, &clean_sink);
        assert_eq!(clean_sink.witness(Validator::War), 2);
        assert_eq!(clean_sink.fault_count(Validator::War), 0);

        t.record_reads(3, 0, vec![WarRange { space: WarSpace::Buffer(buf), lo: 0, hi: 256, kind: WarKind::MappedWrite }]);
        t.retire_upto(3);
        check_parity(&t, WarKind::MappedWrite, WarSpace::Buffer(buf), 64, 128, 4, 0, 0, &clean_sink);
        assert_eq!(clean_sink.witness(Validator::War), 3);

        t.record_reads(5, 0, vec![WarRange { space: WarSpace::Buffer(buf), lo: 0, hi: 256, kind: WarKind::StagingCut }]);
        t.forget(5);
        check_parity(&t, WarKind::StagingCut, WarSpace::Buffer(buf), 0, 128, 6, 0, 0, &clean_sink);
        assert_eq!(clean_sink.witness(Validator::War), 4);
        assert_eq!(clean_sink.fault_count(Validator::War), 0);
        assert_eq!(clean_sink.incomplete_count(Validator::War), 0);
        assert_eq!(clean_sink.report().row(Validator::War).unwrap().status, RowStatus::Clean);

        let fault_sink = TestSink::new();
        t.record_reads(7, 2, vec![WarRange { space: WarSpace::Buffer(buf), lo: 0x400, hi: 0x800, kind: WarKind::MappedWrite }]);
        t.set_fence(7, 12);
        check_parity(&t, WarKind::MappedWrite, WarSpace::Buffer(buf), 0x500, 0x600, 8, 5, 11, &fault_sink);
        assert_eq!(fault_sink.witness(Validator::War), 1);
        assert_eq!(fault_sink.fault_count(Validator::War), 1);
        assert_eq!(fault_sink.incomplete_count(Validator::War), 0);
        let faults = fault_sink.faults(Validator::War);
        assert_eq!(faults[0].0, "war_cpu_write_overlapping_outstanding_reader");
        assert!(faults[0].1.contains("write=0x500..0x600"));
        assert!(faults[0].1.contains("overlap=0x500..0x600"));
        assert!(faults[0].1.contains("writer_sub=8"));
        assert!(faults[0].1.contains("active_reader_sub=7"));
        assert!(faults[0].1.contains("reader_fence=12"));
        assert_eq!(fault_sink.report().row(Validator::War).unwrap().status, RowStatus::Fault);

        let pending_fault_sink = TestSink::new();
        t.record_reads(9, 5, vec![title(0x4000, 0x5000, WarKind::Back)]);
        check_parity(&t, WarKind::PreCopy, WarSpace::Title, 0x4800, 0x5200, 10, 6, u64::MAX, &pending_fault_sink);
        assert_eq!(pending_fault_sink.witness(Validator::War), 1);
        assert_eq!(pending_fault_sink.fault_count(Validator::War), 1);
        assert_eq!(pending_fault_sink.faults(Validator::War)[0].0, "war_cpu_write_overlapping_outstanding_reader");
    }

    #[test]
    fn parity_war_eviction_marks_incomplete() {
        use vesuvite_gpu_abi::parity::{RowStatus, TestSink};

        let buf = vesuvite_gpu_abi::BufferId::from_parts(21, 1);
        let buf_range = |lo: u64, hi: u64| WarRange { space: WarSpace::Buffer(buf), lo, hi, kind: WarKind::MappedWrite };

        let completed_tracker = WarTracker::new();
        let completed_sink = TestSink::new();
        for s in 1..=MAX_SUBS as u64 {
            completed_tracker.record_reads_with(s, 0, vec![buf_range(s * 0x100, s * 0x100 + 0x40)], 0, || 0, Some(&completed_sink));
            completed_tracker.set_fence(s, s);
        }
        let next_sub = MAX_SUBS as u64 + 1;
        completed_tracker.record_reads_with(
            next_sub,
            0,
            vec![buf_range(next_sub * 0x100, next_sub * 0x100 + 0x40)],
            MAX_SUBS as u64,
            || MAX_SUBS as u64,
            Some(&completed_sink),
        );
        assert_eq!(completed_sink.incomplete_count(Validator::War), 0);
        assert!(!completed_tracker.lock().evicted_active_reader);
        assert_eq!(completed_tracker.lock().subs.len(), 1);
        check_parity(&completed_tracker, WarKind::MappedWrite, WarSpace::Buffer(buf), 0x100, 0x140, next_sub + 1, 0, MAX_SUBS as u64, &completed_sink);
        assert_eq!(completed_sink.witness(Validator::War), 1);
        assert_eq!(completed_sink.fault_count(Validator::War), 0);
        assert_eq!(completed_sink.incomplete_count(Validator::War), 0);
        assert_eq!(completed_sink.report().row(Validator::War).unwrap().status, RowStatus::Clean);

        let mixed_tracker = WarTracker::new();
        let mixed_sink = TestSink::new();
        mixed_tracker.record_reads_with(1, 0, vec![buf_range(0x100, 0x200)], 0, || 0, Some(&mixed_sink));
        for s in 2..=MAX_SUBS as u64 {
            mixed_tracker.record_reads_with(s, 0, vec![buf_range(s * 0x1000, s * 0x1000 + 0x40)], 0, || 0, Some(&mixed_sink));
            mixed_tracker.set_fence(s, s);
        }
        mixed_tracker.record_reads_with(
            next_sub,
            0,
            vec![buf_range(next_sub * 0x1000, next_sub * 0x1000 + 0x40)],
            0,
            || MAX_SUBS as u64,
            Some(&mixed_sink),
        );
        assert_eq!(mixed_sink.incomplete_count(Validator::War), 0);
        assert!(!mixed_tracker.lock().evicted_active_reader);
        assert_eq!(mixed_tracker.lock().subs.len(), 2);
        check_parity(&mixed_tracker, WarKind::MappedWrite, WarSpace::Buffer(buf), 0x120, 0x180, next_sub + 1, 0, MAX_SUBS as u64, &mixed_sink);
        assert_eq!(mixed_sink.witness(Validator::War), 1);
        assert_eq!(mixed_sink.fault_count(Validator::War), 1);
        assert_eq!(mixed_sink.faults(Validator::War)[0].0, "war_cpu_write_overlapping_outstanding_reader");

        let unreaped_title_tracker = WarTracker::new();
        let unreaped_title_sink = TestSink::new();
        for s in 1..=MAX_SUBS as u64 {
            unreaped_title_tracker.record_reads_with(s, 0, vec![title(s * 0x1000, s * 0x1000 + 0x100, WarKind::Back)], 0, || 0, Some(&unreaped_title_sink));
            unreaped_title_tracker.set_fence(s, s);
        }
        unreaped_title_tracker.record_reads_with(
            next_sub,
            0,
            vec![title(next_sub * 0x1000, next_sub * 0x1000 + 0x100, WarKind::Back)],
            0,
            || MAX_SUBS as u64,
            Some(&unreaped_title_sink),
        );
        assert!(unreaped_title_tracker.lock().evicted_active_reader);
        assert_eq!(unreaped_title_sink.incompletes(Validator::War).len(), 1);
        assert_eq!(unreaped_title_sink.incompletes(Validator::War)[0].0, IncompleteReason::HistoryEvicted);

        let active_tracker = WarTracker::new();
        let evict_sink = TestSink::new();
        for s in 1..=MAX_SUBS as u64 {
            active_tracker.record_reads_with(s, 0, vec![buf_range(s * 0x1000, s * 0x1000 + 0x100)], 10, || 10, Some(&evict_sink));
            active_tracker.set_fence(s, 1000 + s);
        }
        assert_eq!(evict_sink.incomplete_count(Validator::War), 0);
        active_tracker.record_reads_with(
            next_sub,
            0,
            vec![buf_range(next_sub * 0x1000, next_sub * 0x1000 + 0x100)],
            10,
            || 10,
            Some(&evict_sink),
        );
        assert!(active_tracker.lock().evicted_active_reader);
        assert_eq!(evict_sink.fault_count(Validator::War), 0);
        assert_eq!(evict_sink.incompletes(Validator::War).len(), 1);
        assert_eq!(evict_sink.incompletes(Validator::War)[0].0, IncompleteReason::HistoryEvicted);

        let write_evicted_sink = TestSink::new();
        check_parity(&active_tracker, WarKind::MappedWrite, WarSpace::Buffer(buf), 0x1000, 0x1100, next_sub + 1, 0, 10, &write_evicted_sink);
        assert_eq!(write_evicted_sink.witness(Validator::War), 0);
        assert_eq!(write_evicted_sink.fault_count(Validator::War), 0);
        assert_eq!(write_evicted_sink.incompletes(Validator::War).len(), 1);
        assert_eq!(write_evicted_sink.incompletes(Validator::War)[0].0, IncompleteReason::HistoryEvicted);
        assert_eq!(write_evicted_sink.report().row(Validator::War).unwrap().status, RowStatus::Incomplete);

        let write_active_sink = TestSink::new();
        check_parity(&active_tracker, WarKind::MappedWrite, WarSpace::Buffer(buf), 0x2000, 0x2100, next_sub + 1, 0, 10, &write_active_sink);
        assert_eq!(write_active_sink.witness(Validator::War), 1);
        assert_eq!(write_active_sink.fault_count(Validator::War), 1);
        assert_eq!(write_active_sink.incomplete_count(Validator::War), 0);
        assert_eq!(write_active_sink.faults(Validator::War)[0].0, "war_cpu_write_overlapping_outstanding_reader");
    }
}
