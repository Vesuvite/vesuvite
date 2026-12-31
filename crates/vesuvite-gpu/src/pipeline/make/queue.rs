#[allow(unused_imports)]
use super::*;

use super::super::host::sidecar::FragRequestKey;

/// Where a pipeline stands with the makers.
pub(super) const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
pub(super) const QUEUED: u8 = 1;
/// Created in play, never drawn, with its GPL libraries in the binary store: restored (never compiled) in play, outside `COUNTS` ([`Queue::push_restore`]).
pub(super) const RESTORE: u8 = 2;
/// Listed and drawn with in an earlier run ([`created::drawn`]): ahead of the other queued, behind the asked for.
pub(super) const HOT: u8 = 3;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
pub(super) const REQUESTED: u8 = 4;
pub(super) const MAKING: u8 = 5;

/// Most in-play library restores ever admitted ([`Queue::push_restore`]).
pub(super) const RESTORE_ADMISSION_CAP: u64 = 128;
/// Most quad fragment-stage precompiles queued at once ([`Queue::push_quad_frag`]).
pub(super) const QUAD_FRAG_QUEUE_CAP: usize = 64;

/// Library restores admitted so far, and those queued or being made now.
pub(super) static RESTORE_ADMITTED: AtomicU64 = AtomicU64::new(0);
pub(super) static RESTORE_WAITING: AtomicU64 = AtomicU64::new(0);

/// Quad fragment-stage requests ever admitted ([`Queue::push_quad_frag`]).
static QUAD_FRAG_SEEN: OnceLock<Mutex<HashSet<FragRequestKey>>> = OnceLock::new();

/// How a popped pipeline is accounted when its making ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClaimAccounting {
    /// Counted in `COUNTS.waiting`: finished like any queued pipeline.
    Normal,
    /// An optional library restore ([`RESTORE`]): gives back [`RESTORE_WAITING`] only.
    OptionalRestore,
    /// One-shot stage work never joins the menu or render-phase hold.
    DeferredStage,
}

/// A quad mask variant's fragment-stage library to precompile for an asked base.
#[derive(Clone)]
pub(super) struct QuadFragJob {
    pub(super) base: Arc<Pending>,
    pub(super) alias: [u8; 32],
}

/// What a worker takes off the background queues.
pub(super) enum WorkerPop {
    Pipeline(Arc<Pending>, ClaimAccounting),
    QuadFrag(QuadFragJob),
}

/// What became of a quad fragment-stage request ([`Queue::push_quad_frag`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QuadFragPush {
    Admitted,
    /// Admitted once before, or already stored.
    AlreadySeen,
    /// The queue is full: a later ask retries.
    Capped,
    /// The title is held at its menu: a later ask retries.
    InHold,
}

pub(super) struct Queue {
    /// Blocking GPL stage libraries (stage prewarm jobs pushed at [`HOT`]): made first, and the hot graphics wait for every one.
    pub(super) blocking_stages: VecDeque<Arc<Pending>>,
    /// Blocking stage libraries claimed and not yet ended ([`Pending::end_blocking_stage_locked`]).
    pub(super) blocking_stages_inflight: usize,
    /// The startup listing has not queued its blocking stage libraries yet, so hot and undrawn graphics wait.
    pub(super) listing_stages_pending: bool,
    /// Graphics pipelines draws of earlier runs asked for, made before the compute and the other queued once no blocking stage library is listed or being made.
    pub(super) hot: VecDeque<Arc<Pending>>,
    /// Compute pipelines, made ahead of the graphics variants: the slowest to make start with every worker free.
    pub(super) compute_queued: VecDeque<Arc<Pending>>,
    /// Library restores ([`RESTORE`]), served in play only.
    pub(super) restore: VecDeque<Arc<Pending>>,
    /// Quad fragment-stage precompiles ([`QuadFragJob`]), served in play only.
    pub(super) quad_frag: VecDeque<QuadFragJob>,
    deferred_stages: VecDeque<Arc<Pending>>,
    idle_foreground: usize,
    idle_hold_only: usize,
    pub(super) queued: VecDeque<Arc<Pending>>,
    pub(super) requested: VecDeque<Arc<Pending>>,
    pub(super) undrawn: u64,
}

/// Drop stale entries and leave a published waiter for promotion under the queue lock.
fn pop_in_state(deque: &mut VecDeque<Arc<Pending>>, state: u8) -> Option<Arc<Pending>> {
    let mut index = 0;
    while let Some(p) = deque.get(index) {
        if p.queue_state.load(Ordering::Acquire) != state {
            deque.remove(index);
        } else if cfg!(target_os = "linux") && state != REQUESTED && p.title_waiting.load(Ordering::Acquire) > 0 {
            index += 1;
        } else {
            return claim_at(deque, index);
        }
    }
    None
}

fn claim_at(deque: &mut VecDeque<Arc<Pending>>, index: usize) -> Option<Arc<Pending>> {
    let p = deque.remove(index)?;
    p.claim_gen.fetch_add(1, Ordering::AcqRel);
    p.queue_state.store(MAKING, Ordering::Release);
    Some(p)
}

/// Claims an unqueued, unmade `p` for the calling thread under `queue` (no workers); whether the caller must make it.
pub(super) fn claim_sync_in(queue: &Mutex<Queue>, p: &Arc<Pending>) -> bool {
    let _queue = queue.lock().unwrap_or_else(|e| e.into_inner());
    if p.made.get().is_some() || p.queue_state.load(Ordering::Acquire) != NOT_QUEUED {
        return false;
    }
    p.claim_gen.fetch_add(1, Ordering::AcqRel);
    p.queue_state.store(MAKING, Ordering::Release);
    p.maker.store(MAKER_TITLE, Ordering::Release);
    true
}

impl Queue {
    pub(super) const fn new() -> Self {
        Self {
            blocking_stages: VecDeque::new(),
            blocking_stages_inflight: 0,
            listing_stages_pending: false,
            hot: VecDeque::new(),
            compute_queued: VecDeque::new(),
            restore: VecDeque::new(),
            quad_frag: VecDeque::new(),
            deferred_stages: VecDeque::new(),
            idle_foreground: 0,
            idle_hold_only: 0,
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            undrawn: 0,
        }
    }

    pub(super) fn defer_stages(&mut self, jobs: &[Arc<Pending>]) {
        debug_assert!(jobs.iter().all(|p| p.is_stage_prewarm()));
        self.deferred_stages.extend(jobs.iter().cloned());
    }

    pub(super) fn pop_deferred_stage(&mut self) -> Option<WorkerPop> {
        let p = claim_at(&mut self.deferred_stages, 0)?;
        Some(WorkerPop::Pipeline(p, ClaimAccounting::DeferredStage))
    }

    pub(super) fn note_undrawn_removed(&mut self) {
        self.undrawn = self.undrawn.saturating_sub(1);
    }

    /// Raises `p`'s state to `priority` without listing it in any deque; returns whether it is new to `COUNTS.waiting` (a left restore is), or `None` if nothing changed.
    pub(super) fn stage(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        if prev == QUEUED && !p.computes() {
            self.note_undrawn_removed();
        }
        if prev == RESTORE {
            Self::leave_restore(p);
        }
        p.queue_state.store(priority, Ordering::Release);
        BOOT.join(p, priority, HOLD.load(Ordering::Acquire));
        Some(prev == NOT_QUEUED || prev == RESTORE)
    }

    /// Queues a pipeline, or raises a queued one (hot, or among those asked for); returns whether it is new to `COUNTS.waiting`, or `None` if nothing changed.
    pub(super) fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        debug_assert_ne!(priority, RESTORE, "restores are admitted by push_restore");
        let new = self.stage(p, priority)?;
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if priority == HOT && p.is_stage_prewarm() {
            self.blocking_stages.push_back(p.clone());
        } else if priority == HOT {
            self.hot.push_back(p.clone());
        } else if p.computes() {
            self.compute_queued.push_back(p.clone());
        } else {
            self.undrawn += 1;
            self.queued.push_back(p.clone());
        }
        Some(new)
    }

    /// [`Queue::push_restore_in`] on the process counters, outside the hold and with commit headroom.
    pub(super) fn push_restore(&mut self, p: &Arc<Pending>) -> bool {
        let admitted = self.push_restore_in(
            p,
            HOLD.load(Ordering::Acquire),
            DRAWN_COMMIT_LOW.load(Ordering::Relaxed),
            &RESTORE_ADMITTED,
            &RESTORE_WAITING,
            RESTORE_ADMISSION_CAP,
        );
        if admitted {
            let n = RESTORE_ADMITTED.load(Ordering::Relaxed);
            if n <= 4 || n.is_power_of_two() || n == RESTORE_ADMISSION_CAP {
                tracing::debug!(
                    admitted = n,
                    waiting = RESTORE_WAITING.load(Ordering::Relaxed),
                    cap = RESTORE_ADMISSION_CAP,
                    pso = %p.key(),
                    "pipeline: an undrawn in-play pipeline restores its stored libraries ahead of its first draw"
                );
            }
        }
        admitted
    }

    /// Admits an unqueued, unmade `p` as a libraries-only restore ([`RESTORE`]) under the `admitted` cap; touches neither `BOOT` nor `COUNTS`.
    pub(super) fn push_restore_in(
        &mut self,
        p: &Arc<Pending>,
        in_hold: bool,
        commit_low: bool,
        admitted: &AtomicU64,
        waiting: &AtomicU64,
        cap: u64,
    ) -> bool {
        if in_hold
            || commit_low
            || admitted.load(Ordering::Acquire) >= cap
            || p.queue_state.load(Ordering::Acquire) != NOT_QUEUED
            || p.made.get().is_some()
            || p.asked.load(Ordering::Acquire) != u64::MAX
            || p.warmed.load(Ordering::Acquire)
        {
            return false;
        }
        admitted.fetch_add(1, Ordering::AcqRel);
        waiting.fetch_add(1, Ordering::AcqRel);
        p.restore_only.store(true, Ordering::Release);
        p.queue_state.store(RESTORE, Ordering::Release);
        self.restore.push_back(p.clone());
        true
    }

    /// Gives back a restore's [`RESTORE_WAITING`] place; every exit from a queued or made restore goes through it once.
    pub(super) fn leave_restore(p: &Pending) {
        Self::leave_restore_in(p, &RESTORE_WAITING);
    }

    pub(super) fn leave_restore_in(p: &Pending, waiting: &AtomicU64) {
        waiting.fetch_sub(1, Ordering::AcqRel);
        p.restore_only.store(false, Ordering::Release);
    }

    /// [`Queue::push_quad_frag_with_seen`] on the process-wide seen set and [`QUAD_FRAG_QUEUE_CAP`].
    pub(super) fn push_quad_frag(&mut self, key: FragRequestKey, job: QuadFragJob, in_hold: bool) -> QuadFragPush {
        let mut seen = QUAD_FRAG_SEEN.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
        self.push_quad_frag_with_seen(&mut seen, QUAD_FRAG_QUEUE_CAP, key, job, in_hold)
    }

    /// Queues `job` once per `key`; a full queue or the hold leaves `key` unseen so a later ask retries.
    pub(super) fn push_quad_frag_with_seen(
        &mut self,
        seen: &mut HashSet<FragRequestKey>,
        cap: usize,
        key: FragRequestKey,
        job: QuadFragJob,
        in_hold: bool,
    ) -> QuadFragPush {
        if in_hold {
            return QuadFragPush::InHold;
        }
        if seen.contains(&key) {
            return QuadFragPush::AlreadySeen;
        }
        if self.quad_frag.len() >= cap {
            return QuadFragPush::Capped;
        }
        seen.insert(key);
        self.quad_frag.push_back(job);
        QuadFragPush::Admitted
    }

    #[allow(dead_code)]
    pub(super) fn pop(&mut self) -> Option<Arc<Pending>> {
        self.pop_requested().or_else(|| self.pop_background())
    }

    pub(super) fn idle_count_for(&mut self, index: usize) -> &mut usize {
        if cfg!(target_os = "linux") && index != 0 {
            &mut self.idle_hold_only
        } else {
            &mut self.idle_foreground
        }
    }

    pub(super) fn idle_workers(&self, holding: bool) -> usize {
        // A hold can close before the parked workers have reacquired the queue lock.
        self.idle_foreground + if holding { self.idle_hold_only } else { 0 }
    }

    pub(super) fn pop_requested(&mut self) -> Option<Arc<Pending>> {
        self.pop_requested_for(true)
    }

    pub(super) fn pop_requested_for(&mut self, can_serve_waiter: bool) -> Option<Arc<Pending>> {
        let preferred = self.requested.iter().position(|p| {
            p.queue_state.load(Ordering::Acquire) == REQUESTED
                && (p.title_waiting.load(Ordering::Acquire) != 0) == can_serve_waiter
        });
        if let Some(index) = preferred {
            return claim_at(&mut self.requested, index);
        }
        if can_serve_waiter {
            pop_in_state(&mut self.requested, REQUESTED)
        } else {
            None
        }
    }

    /// Whether hot graphics may start linking: the listing queued its blocking stage libraries and none is listed or being made.
    pub(super) fn hot_gate_open(&self) -> bool {
        !self.listing_stages_pending && self.blocking_stages.is_empty() && self.blocking_stages_inflight == 0
    }

    /// Marks whether the startup listing still has blocking stage libraries to queue; whether this call opened the hot graphics gate.
    pub(super) fn set_listing_stages_pending(&mut self, pending: bool) -> bool {
        let was = std::mem::replace(&mut self.listing_stages_pending, pending);
        was && !pending && self.hot_gate_open()
    }

    /// Ends one claimed blocking stage library; whether that opened the hot graphics gate.
    pub(super) fn finish_blocking_stage(&mut self) -> bool {
        debug_assert!(self.blocking_stages_inflight > 0, "a blocking stage library ended twice");
        self.blocking_stages_inflight = self.blocking_stages_inflight.saturating_sub(1);
        self.hot_gate_open()
    }

    /// Background work in order: blocking stage libraries, hot, compute, then (in play) library restores and quad fragment stages, then undrawn when `allow_undrawn`; hot and undrawn graphics wait until every blocking stage library ended.
    pub(super) fn pop_background_work(&mut self, allow_undrawn: bool, in_hold: bool) -> Option<WorkerPop> {
        if let Some(p) = pop_in_state(&mut self.blocking_stages, HOT) {
            p.blocking_inflight.store(true, Ordering::Release);
            self.blocking_stages_inflight += 1;
            return Some(WorkerPop::Pipeline(p, ClaimAccounting::Normal));
        }
        let gate_open = self.hot_gate_open();
        if gate_open && let Some(p) = pop_in_state(&mut self.hot, HOT) {
            return Some(WorkerPop::Pipeline(p, ClaimAccounting::Normal));
        }
        if let Some(p) = pop_in_state(&mut self.compute_queued, QUEUED) {
            return Some(WorkerPop::Pipeline(p, ClaimAccounting::Normal));
        }
        if !in_hold {
            // The popped restore's RESTORE_WAITING place goes with it to the worker's claim.
            if let Some(p) = pop_in_state(&mut self.restore, RESTORE) {
                return Some(WorkerPop::Pipeline(p, ClaimAccounting::OptionalRestore));
            }
            if let Some(job) = self.quad_frag.pop_front() {
                return Some(WorkerPop::QuadFrag(job));
            }
        }
        if !allow_undrawn || !gate_open {
            return None;
        }
        let p = pop_in_state(&mut self.queued, QUEUED)?;
        self.note_undrawn_removed();
        Some(WorkerPop::Pipeline(p, ClaimAccounting::Normal))
    }

    /// Counted background work only (hot, compute, then undrawn when `allow_undrawn`): never a restore or a quad fragment stage.
    pub(super) fn pop_background_with(&mut self, allow_undrawn: bool) -> Option<Arc<Pending>> {
        match self.pop_background_work(allow_undrawn, true)? {
            WorkerPop::Pipeline(p, _) => Some(p),
            WorkerPop::QuadFrag(_) => None,
        }
    }

    /// Whether any work is claimable; hot and undrawn graphics count only with the gate open, restores and quad fragment stages only outside the hold.
    pub(super) fn has_pending_in(&self, in_hold: bool) -> bool {
        !self.requested.is_empty()
            || !self.blocking_stages.is_empty()
            || (self.hot_gate_open() && (!self.hot.is_empty() || !self.queued.is_empty()))
            || !self.compute_queued.is_empty()
            || !self.deferred_stages.is_empty()
            || (!in_hold && (!self.restore.is_empty() || !self.quad_frag.is_empty()))
    }

    #[allow(dead_code)]
    pub(super) fn has_pending(&self) -> bool {
        self.has_pending_in(false)
    }

    #[allow(dead_code)]
    pub(super) fn pop_background(&mut self) -> Option<Arc<Pending>> {
        self.pop_background_with(true)
    }
}
pub(super) static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
pub(super) static AVAILABLE: Condvar = Condvar::new();

pub(super) fn wake_makers(available: &Condvar) {
    // Linux workers share a condition variable but have different admission rules.
    if cfg!(target_os = "linux") {
        available.notify_all();
    } else {
        available.notify_one();
    }
}

/// Mirrors a queue change into `COUNTS`: the undrawn count, and one more waiting when `new`.
fn note_counts(queue: &Queue, new: bool) {
    let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    counts.undrawn = queue.undrawn;
    if new {
        counts.waiting += 1;
        PEAK.fetch_max(counts.waiting, Ordering::Relaxed);
    }
}

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue changes and worker claims happen under the same lock.
pub(super) fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about to release the pipeline it is making.
    if priority != REQUESTED && p.queue_state.load(Ordering::Acquire) >= priority {
        return;
    }
    if !workers() {
        if claim_sync_in(&QUEUE, p) {
            p.make();
        }
        return;
    }
    let wake = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let changed = queue.push(p, priority);
        if let Some(new) = changed {
            note_counts(&queue, new);
            if priority != QUEUED || p.computes() || allow_undrawn_now() {
                wake_makers(&AVAILABLE);
            }
        }
        changed.is_some()
    };
    if wake {
        wake_done();
    }
}

/// Who makes a pipeline a title thread asked for ([`start_or_claim`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Started {
    /// Claimed for the calling thread, which must make it ([`make_here`]).
    Inline,
    /// A worker has it, or is handed it: the calling thread may wait.
    Worker,
    /// Made already, or left out.
    Made,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ClaimPolicy {
    Inline,
    Worker,
    PreferIdle,
}

pub(super) fn start_or_claim(p: &Arc<Pending>, policy: ClaimPolicy) -> Started {
    let policy = if workers() { policy } else { ClaimPolicy::Inline };
    start_or_claim_in(&QUEUE, &AVAILABLE, p, policy)
}

pub(super) fn start_or_claim_in(
    queue: &Mutex<Queue>,
    available: &Condvar,
    p: &Arc<Pending>,
    policy: ClaimPolicy,
) -> Started {
    let (started, changed) = {
        let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() {
            return Started::Made;
        }
        let mut changed = false;
        let prev_state = p.queue_state.load(Ordering::Acquire);
        match prev_state {
            MAKING => return Started::Worker,
            NOT_QUEUED | RESTORE => {
                if let Some(new) = q.stage(p, REQUESTED) {
                    note_counts(&q, new);
                    changed = true;
                }
            }
            _ => {}
        }
        let state = p.queue_state.load(Ordering::Acquire);
        let inline = match policy {
            ClaimPolicy::Inline => true,
            ClaimPolicy::Worker => false,
            ClaimPolicy::PreferIdle => {
                let holding = holding_input();
                let prefer_inline = !p.computes() || (cfg!(target_os = "linux") && !holding);
                prefer_inline && q.idle_workers(holding) <= q.requested.iter()
                    .filter(|other| !Arc::ptr_eq(other, p) && other.title_waiting.load(Ordering::Acquire) > 0)
                    .count()
            }
        };
        let started = match state {
            QUEUED | HOT | REQUESTED if inline => {
                if state == QUEUED && !p.computes() {
                    q.note_undrawn_removed();
                    note_counts(&q, false);
                    changed = true;
                }
                if state == REQUESTED {
                    q.requested.retain(|other| !Arc::ptr_eq(other, p));
                }
                p.claim_gen.fetch_add(1, Ordering::AcqRel);
                p.queue_state.store(MAKING, Ordering::Release);
                p.maker.store(MAKER_TITLE, Ordering::Release);
                Started::Inline
            }
            QUEUED | HOT | REQUESTED => {
                if let Some(new) = q.stage(p, REQUESTED) {
                    note_counts(&q, new);
                    changed = true;
                }
                // Every move into REQUESTED lists it once; a repeat ask only wakes a worker.
                if prev_state != REQUESTED {
                    q.requested.push_back(p.clone());
                }
                wake_makers(available);
                Started::Worker
            }
            _ => Started::Worker,
        };
        (started, changed)
    };
    if changed {
        wake_done();
    }
    started
}

#[allow(dead_code)]
pub(super) fn next() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop() {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

#[cfg(test)]
mod tests {
    use super::super::workers::next_for_worker_in;
    use super::super::{BlockingStageEnd, batch_priority};
    use super::*;
    use super::super::super::host::GraphicsState;
    use std::sync::mpsc;
    use std::time::Duration;

    fn shader(stage: &'static str, hash: &str) -> Arc<Shader> {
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

    fn gfx(name: &str) -> Arc<Pending> {
        let shaders = vec![shader("vertex", &format!("{name}_vs")), shader("pixel", &format!("{name}_ps"))];
        Arc::new(crate::pipeline::interface::tests::pending(shaders, Some(Box::new(GraphicsState::default()))))
    }

    fn compute(name: &str) -> Arc<Pending> {
        Arc::new(crate::pipeline::interface::tests::pending(vec![shader("compute", name)], None))
    }

    fn pre_rast_stage(source: &Pending, alias: u8) -> Arc<Pending> {
        Arc::new(Pending::stage_pre_rast(source, GraphicsState::default(), [alias; 32]))
    }

    fn frag_stage(source: &Pending, alias: u8) -> Arc<Pending> {
        Arc::new(Pending::stage_frag(source, GraphicsState::default(), [alias; 32], None))
    }

    fn popped(queue: &mut Queue) -> Option<Arc<Pending>> {
        match queue.pop_background_work(false, false)? {
            WorkerPop::Pipeline(p, accounting) => {
                assert_eq!(accounting, ClaimAccounting::Normal);
                Some(p)
            }
            WorkerPop::QuadFrag(_) => panic!("no quad fragment job was listed"),
        }
    }

    fn end_stage(queue: &Mutex<Queue>, available: &Condvar, p: &Pending) {
        drop(BlockingStageEnd::enter_in(p, queue, available));
    }

    #[test]
    fn batch_priority_blocks_graphics_stage_libraries_and_keeps_compute_queued() {
        let drawn = gfx("prio_drawn");
        let undrawn = gfx("prio_undrawn");
        let cs = compute("prio_cs");
        let hot: HashSet<String> = [drawn.key().to_owned()].into_iter().collect();
        assert_eq!(batch_priority(&pre_rast_stage(&undrawn, 1), &hot), HOT);
        assert_eq!(batch_priority(&frag_stage(&undrawn, 2), &hot), HOT);
        assert_eq!(batch_priority(&Pending::stage_compute(&cs, [3; 32]), &hot), QUEUED);
        assert_eq!(batch_priority(&drawn, &hot), HOT);
        assert_eq!(batch_priority(&undrawn, &hot), QUEUED);
        assert_eq!(batch_priority(&cs, &hot), QUEUED);

        let mut queue = Queue::new();
        let stage = pre_rast_stage(&undrawn, 4);
        assert_eq!(queue.push(&stage, batch_priority(&stage, &hot)), Some(true));
        assert_eq!(queue.blocking_stages.len(), 1);
        assert!(queue.hot.is_empty());
        assert_eq!(queue.undrawn, 0, "a blocking stage library is never paused as undrawn");
        assert!(queue.has_pending_in(true));
    }

    #[test]
    fn hot_graphics_wait_until_every_blocking_stage_library_ended() {
        let (queue, available) = (Mutex::new(Queue::new()), Condvar::new());
        let source = gfx("gate_source");
        let (pre, frag) = (pre_rast_stage(&source, 5), frag_stage(&source, 6));
        let hot_exe = gfx("gate_hot");
        let cs = compute("gate_cs");
        {
            let mut q = queue.lock().unwrap();
            assert_eq!(q.push(&hot_exe, HOT), Some(true));
            assert_eq!(q.push(&cs, QUEUED), Some(true));
            assert_eq!(q.push(&pre, HOT), Some(true));
            assert_eq!(q.push(&frag, HOT), Some(true));
            assert!(!q.hot_gate_open());
            assert!(Arc::ptr_eq(&popped(&mut q).expect("first stage"), &pre));
            assert!(Arc::ptr_eq(&popped(&mut q).expect("second stage"), &frag));
            assert_eq!(q.blocking_stages_inflight, 2);
            assert!(Arc::ptr_eq(&popped(&mut q).expect("compute runs beside the stages"), &cs));
            assert!(popped(&mut q).is_none(), "hot graphics must not link while a stage library is in flight");
        }
        end_stage(&queue, &available, &pre);
        end_stage(&queue, &available, &pre);
        {
            let mut q = queue.lock().unwrap();
            assert_eq!(q.blocking_stages_inflight, 1, "a repeated end gives back nothing");
            assert!(popped(&mut q).is_none(), "one stage library is still in flight");
        }
        end_stage(&queue, &available, &frag);
        let mut q = queue.lock().unwrap();
        assert!(q.hot_gate_open());
        assert!(Arc::ptr_eq(&popped(&mut q).expect("hot graphics"), &hot_exe));
    }

    fn popped_undrawn(queue: &mut Queue) -> Option<Arc<Pending>> {
        match queue.pop_background_work(true, true)? {
            WorkerPop::Pipeline(p, accounting) => {
                assert_eq!(accounting, ClaimAccounting::Normal);
                Some(p)
            }
            WorkerPop::QuadFrag(_) => panic!("no quad fragment job was listed"),
        }
    }

    #[test]
    fn queued_and_hot_graphics_wait_for_blocking_stages_while_requested_and_compute_run() {
        let (queue, available) = (Mutex::new(Queue::new()), Condvar::new());
        let source = gfx("f300_source");
        let (pre, frag) = (pre_rast_stage(&source, 9), frag_stage(&source, 10));
        let (hot_exe, queued_exe, asked) = (gfx("f300_hot"), gfx("f300_queued"), gfx("f300_asked"));
        let (cs_listed, cs_inflight) = (compute("f300_cs_listed"), compute("f300_cs_inflight"));
        {
            let mut q = queue.lock().unwrap();
            assert_eq!(q.push(&queued_exe, QUEUED), Some(true));
            assert_eq!(q.push(&hot_exe, HOT), Some(true));
            assert_eq!(q.push(&pre, HOT), Some(true));
            assert_eq!(q.undrawn, 1);
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("first stage"), &pre));
            assert_eq!(q.push(&frag, HOT), Some(true));
            assert_eq!(q.push(&cs_listed, QUEUED), Some(true));
            assert_eq!(q.push(&asked, REQUESTED), Some(true));
            assert!(Arc::ptr_eq(&q.pop_requested().expect("a draw's ask is served while stages are listed"), &asked));
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("second stage"), &frag));
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("compute beside the stages"), &cs_listed));
            assert!(popped_undrawn(&mut q).is_none(), "neither hot nor queued graphics link while stages are in flight");
            assert!(!q.has_pending_in(true), "gated graphics alone leave workers parked");
            assert_eq!(queued_exe.queue_state.load(Ordering::Acquire), QUEUED);
            assert_eq!(hot_exe.queue_state.load(Ordering::Acquire), HOT);
            assert_eq!(q.undrawn, 1);
        }
        end_stage(&queue, &available, &pre);
        let late_ask = gfx("f300_late_ask");
        {
            let mut q = queue.lock().unwrap();
            assert_eq!(q.blocking_stages_inflight, 1);
            assert_eq!(q.push(&cs_inflight, QUEUED), Some(true));
            assert_eq!(q.push(&late_ask, REQUESTED), Some(true));
            assert!(Arc::ptr_eq(&q.pop_requested().expect("a draw's ask is served while a stage is in flight"), &late_ask));
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("compute beside the in-flight stage"), &cs_inflight));
            assert!(popped_undrawn(&mut q).is_none(), "one stage library is still in flight");
        }
        end_stage(&queue, &available, &frag);
        let mut q = queue.lock().unwrap();
        assert!(q.hot_gate_open());
        assert!(q.has_pending_in(true));
        assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("hot graphics"), &hot_exe));
        assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("queued graphics"), &queued_exe));
        assert_eq!(q.undrawn, 0);
        assert!(popped_undrawn(&mut q).is_none());
    }

    #[test]
    fn background_graphics_wait_while_listing_stages_pending_even_before_stages_are_queued() {
        let (queue, available) = (Mutex::new(Queue::new()), Condvar::new());
        let (hot_exe, queued_exe, asked) = (gfx("listing_hot"), gfx("listing_queued"), gfx("listing_asked"));
        let cs = compute("listing_cs");
        let source = gfx("listing_source");
        let stage = pre_rast_stage(&source, 12);
        {
            let mut q = queue.lock().unwrap();
            assert!(!q.set_listing_stages_pending(true), "closing never opens the gate");
            assert!(q.blocking_stages.is_empty());
            assert!(!q.hot_gate_open(), "a pending listing closes the gate before any stage is queued");
            assert_eq!(q.push(&queued_exe, QUEUED), Some(true));
            assert_eq!(q.push(&hot_exe, HOT), Some(true));
            assert_eq!(q.push(&cs, QUEUED), Some(true));
            assert_eq!(q.push(&asked, REQUESTED), Some(true));
            assert!(Arc::ptr_eq(&q.pop_requested().expect("a draw's ask is served while the listing is pending"), &asked));
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("compute runs while the listing is pending"), &cs));
            assert!(popped_undrawn(&mut q).is_none(), "neither hot nor queued graphics link before the listing queued its stages");
            assert!(!q.has_pending_in(true));
            assert_eq!(hot_exe.queue_state.load(Ordering::Acquire), HOT);
            assert_eq!(queued_exe.queue_state.load(Ordering::Acquire), QUEUED);
            assert_eq!(q.push(&stage, HOT), Some(true));
            assert!(!q.set_listing_stages_pending(false), "a queued stage keeps the gate closed");
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("stage"), &stage));
            assert!(popped_undrawn(&mut q).is_none(), "graphics wait while the stage is in flight");
        }
        end_stage(&queue, &available, &stage);
        {
            let mut q = queue.lock().unwrap();
            assert!(q.hot_gate_open());
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("hot graphics"), &hot_exe));
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("queued graphics"), &queued_exe));
        }
        let mut empty = Queue::new();
        let late_hot = gfx("listing_late_hot");
        empty.set_listing_stages_pending(true);
        assert_eq!(empty.push(&late_hot, HOT), Some(true));
        assert!(popped_undrawn(&mut empty).is_none());
        assert!(empty.set_listing_stages_pending(false), "a listing with no stages opens the gate at once");
        assert!(!empty.set_listing_stages_pending(false), "a repeated clear opens nothing");
        assert!(Arc::ptr_eq(&popped_undrawn(&mut empty).expect("hot graphics"), &late_hot));
    }

    #[test]
    fn a_parked_worker_wakes_to_link_queued_graphics_when_the_last_stage_ends() {
        let queue = Arc::new(Mutex::new(Queue::new()));
        let available = Arc::new(Condvar::new());
        let source = gfx("f300_wake_source");
        let stage = pre_rast_stage(&source, 11);
        let queued_exe = gfx("f300_wake_queued");
        {
            let mut q = queue.lock().unwrap();
            q.push(&queued_exe, QUEUED);
            q.push(&stage, HOT);
            assert!(Arc::ptr_eq(&popped_undrawn(&mut q).expect("stage"), &stage));
        }
        let (tx, rx) = mpsc::channel();
        let worker = {
            let (queue, available) = (queue.clone(), available.clone());
            std::thread::spawn(move || {
                let (foreground, busy) = (AtomicU64::new(0), AtomicUsize::new(0));
                let next = next_for_worker_in(&queue, &available, 0, 1, || false, &foreground, &busy, |_| true, |_| {});
                tx.send(next.map(|(p, _)| p)).unwrap();
            })
        };
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err(), "the worker parks while the stage is in flight");
        end_stage(&queue, &available, &stage);
        let woke = rx.recv_timeout(Duration::from_secs(10)).expect("the gate's opening wakes the parked worker");
        assert!(Arc::ptr_eq(&woke.expect("queued graphics"), &queued_exe));
        worker.join().unwrap();
    }

    #[test]
    fn a_claim_that_unwinds_before_its_making_opens_the_gate() {
        let queue = Mutex::new(Queue::new());
        let source = gfx("unwind_source");
        let stage = pre_rast_stage(&source, 7);
        let hot_exe = gfx("unwind_hot");
        {
            let mut q = queue.lock().unwrap();
            q.push(&hot_exe, HOT);
            q.push(&stage, HOT);
            assert!(Arc::ptr_eq(&popped(&mut q).expect("stage"), &stage));
            assert!(popped(&mut q).is_none());
        }
        let claim_gen = stage.claim_gen.load(Ordering::Acquire);
        assert_eq!(stage.terminalize_claim_in(&queue, claim_gen), (true, true));
        assert!(!stage.blocking_inflight.load(Ordering::Acquire));
        let mut q = queue.lock().unwrap();
        assert!(Arc::ptr_eq(&popped(&mut q).expect("hot graphics"), &hot_exe));
    }

    #[test]
    fn a_parked_worker_wakes_to_link_hot_graphics_when_the_last_stage_ends() {
        let queue = Arc::new(Mutex::new(Queue::new()));
        let available = Arc::new(Condvar::new());
        let source = gfx("wake_source");
        let stage = pre_rast_stage(&source, 8);
        let hot_exe = gfx("wake_hot");
        {
            let mut q = queue.lock().unwrap();
            q.push(&hot_exe, HOT);
            q.push(&stage, HOT);
            assert!(Arc::ptr_eq(&popped(&mut q).expect("stage"), &stage));
        }
        let (tx, rx) = mpsc::channel();
        let worker = {
            let (queue, available) = (queue.clone(), available.clone());
            std::thread::spawn(move || {
                let (foreground, busy) = (AtomicU64::new(0), AtomicUsize::new(0));
                let next = next_for_worker_in(&queue, &available, 0, 1, || false, &foreground, &busy, |_| false, |_| {});
                tx.send(next.map(|(p, _)| p)).unwrap();
            })
        };
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err(), "the worker parks while the stage is in flight");
        end_stage(&queue, &available, &stage);
        let woke = rx.recv_timeout(Duration::from_secs(10)).expect("the gate's opening wakes the parked worker");
        assert!(Arc::ptr_eq(&woke.expect("hot graphics"), &hot_exe));
        worker.join().unwrap();
    }
}
