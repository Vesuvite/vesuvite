use std::collections::VecDeque;
use std::thread::JoinHandle;

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EnqueueOutcome {
    Queued,
    Attached,
    AlreadyDone,
    Stopped,
}

pub(super) struct Completion {
    result: Mutex<Option<BackendResult<()>>>,
    cv: Condvar,
}

impl Completion {
    fn new() -> Self {
        Self {
            result: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    pub(super) fn complete(&self, res: BackendResult<()>) {
        let mut slot = self.result.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(res);
            self.cv.notify_all();
        }
    }

    pub(super) fn wait(&self) -> BackendResult<()> {
        let mut slot = self.result.lock().unwrap_or_else(|e| e.into_inner());
        while slot.is_none() {
            slot = self.cv.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
        slot.clone().expect("completion result set")
    }
}

pub(super) enum SyncClaim {
    Execute {
        src: Arc<MonoSource>,
        layout: vk::PipelineLayout,
    },
    Wait(Arc<Completion>),
    AlreadyDone,
}

struct FlightEntry {
    src: Arc<MonoSource>,
    layout: vk::PipelineLayout,
    waiters: Vec<PipelineId>,
    running: bool,
    completion: Arc<Completion>,
}

pub(super) struct UpgradeJob {
    pub(super) id: PipelineId,
    pub(super) src: Arc<MonoSource>,
    pub(super) layout: vk::PipelineLayout,
}

pub(super) struct UpgradeQueue {
    state: Mutex<UpgradeQueueState>,
    work_cv: Condvar,
    stats: OnceLock<Arc<PipelineStats>>,
}

struct UpgradeQueueState {
    queue: VecDeque<ContentKey>,
    in_flight: HashMap<ContentKey, FlightEntry>,
    stopped: bool,
}

fn is_live_waiter(id: PipelineId, table: &HandleTable<PipelineEntry>) -> bool {
    table
        .with(id, pipeline_id_parts, |e| {
            e.lto.load(Ordering::Acquire) != LTO_DONE
        })
        .unwrap_or(false)
}

fn any_live_waiter(waiters: &[PipelineId], table: &HandleTable<PipelineEntry>) -> bool {
    waiters.iter().any(|&id| is_live_waiter(id, table))
}

fn reset_to_pending(entry: &PipelineEntry, stats: Option<&PipelineStats>) {
    reset_state_to_pending(&entry.lto, stats);
}

/// Counts the job pending before `LTO_PENDING` is visible, so a bind that claims it at once never leaves first.
fn reset_state_to_pending(state: &AtomicU8, stats: Option<&PipelineStats>) {
    if let Some(stats) = stats {
        stats.lto_pending_enter();
    }
    let reset = state
        .compare_exchange(LTO_QUEUED, LTO_PENDING, Ordering::AcqRel, Ordering::Acquire)
        .is_ok();
    if !reset && let Some(stats) = stats {
        stats.lto_pending_leave();
    }
}

fn reset_waiters_to_pending(
    table: &HandleTable<PipelineEntry>,
    waiters: &[PipelineId],
    stats: Option<&PipelineStats>,
) {
    for &id in waiters {
        table.with(id, pipeline_id_parts, |e| reset_to_pending(e, stats));
    }
}

impl UpgradeQueue {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(UpgradeQueueState {
                queue: VecDeque::new(),
                in_flight: HashMap::new(),
                stopped: false,
            }),
            work_cv: Condvar::new(),
            stats: OnceLock::new(),
        }
    }

    pub(super) fn stopped() -> Self {
        Self {
            state: Mutex::new(UpgradeQueueState {
                queue: VecDeque::new(),
                in_flight: HashMap::new(),
                stopped: true,
            }),
            work_cv: Condvar::new(),
            stats: OnceLock::new(),
        }
    }

    fn bind_stats(&self, stats: Arc<PipelineStats>) {
        let _ = self.stats.set(stats);
    }

    fn enter_waiter(&self) {
        if let Some(stats) = self.stats.get() {
            stats.lto_live_enter();
        }
    }

    fn register_waiter(&self, entry: &mut FlightEntry, id: PipelineId) {
        if !entry.waiters.contains(&id) {
            entry.waiters.push(id);
            self.enter_waiter();
        }
    }

    fn release_waiters(&self, waiters: usize) {
        if let Some(stats) = self.stats.get() {
            stats.lto_live_leave(waiters);
        }
    }

    pub(super) fn try_enqueue(
        &self,
        id: PipelineId,
        src: Arc<MonoSource>,
        layout: vk::PipelineLayout,
    ) -> EnqueueOutcome {
        let key = src.key;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopped {
            return EnqueueOutcome::Stopped;
        }
        if let Some(entry) = state.in_flight.get_mut(&key) {
            self.register_waiter(entry, id);
            return EnqueueOutcome::Attached;
        }
        self.enter_waiter();
        state.in_flight.insert(
            key,
            FlightEntry {
                src,
                layout,
                waiters: vec![id],
                running: false,
                completion: Arc::new(Completion::new()),
            },
        );
        state.queue.push_back(key);
        self.work_cv.notify_one();
        EnqueueOutcome::Queued
    }

    pub(super) fn pop(&self) -> Option<(ContentKey, Arc<MonoSource>, vk::PipelineLayout)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.stopped {
                return None;
            }
            if let Some(key) = state.queue.pop_front() {
                if let Some(entry) = state.in_flight.get_mut(&key)
                    && !entry.running
                {
                    entry.running = true;
                    return Some((key, Arc::clone(&entry.src), entry.layout));
                }
                continue;
            }
            state = self.work_cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    pub(super) fn try_pop(&self) -> Option<(ContentKey, Arc<MonoSource>, vk::PipelineLayout)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(key) = state.queue.pop_front() {
            if let Some(entry) = state.in_flight.get_mut(&key)
                && !entry.running
            {
                entry.running = true;
                return Some((key, Arc::clone(&entry.src), entry.layout));
            }
        }
        None
    }

    pub(super) fn claim_sync(
        &self,
        id: PipelineId,
        src: Arc<MonoSource>,
        layout: vk::PipelineLayout,
        table: &HandleTable<PipelineEntry>,
    ) -> SyncClaim {
        if !is_live_waiter(id, table) {
            return SyncClaim::AlreadyDone;
        }
        let key = src.key;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = state.in_flight.get_mut(&key) {
            self.register_waiter(entry, id);
            if !entry.running {
                entry.running = true;
                return SyncClaim::Execute {
                    src: Arc::clone(&entry.src),
                    layout: entry.layout,
                };
            }
            return SyncClaim::Wait(Arc::clone(&entry.completion));
        }
        self.enter_waiter();
        state.in_flight.insert(
            key,
            FlightEntry {
                src: Arc::clone(&src),
                layout,
                waiters: vec![id],
                running: true,
                completion: Arc::new(Completion::new()),
            },
        );
        SyncClaim::Execute { src, layout }
    }

    pub(super) fn has_live_waiter(
        &self,
        key: ContentKey,
        table: &HandleTable<PipelineEntry>,
    ) -> bool {
        let waiters = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state
                .in_flight
                .get(&key)
                .map(|e| e.waiters.clone())
                .unwrap_or_default()
        };
        any_live_waiter(&waiters, table)
    }

    fn cancel_if_no_live_waiters(
        &self,
        key: ContentKey,
        table: &HandleTable<PipelineEntry>,
    ) -> Option<Arc<Completion>> {
        let mut checked = 0usize;
        loop {
            let batch = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let entry = state.in_flight.get(&key)?;
                if entry.waiters.len() <= checked {
                    let removed = state.in_flight.remove(&key).expect("flight present");
                    self.release_waiters(removed.waiters.len());
                    return Some(removed.completion);
                }
                let slice = entry.waiters[checked..].to_vec();
                checked = entry.waiters.len();
                slice
            };
            if any_live_waiter(&batch, table) {
                return None;
            }
        }
    }

    pub(super) fn finish_flight(
        &self,
        key: ContentKey,
        table: &HandleTable<PipelineEntry>,
        stats: &PipelineStats,
        res: BackendResult<LtoCompiled>,
    ) {
        let completion = loop {
            let waiters = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(entry) = state.in_flight.get_mut(&key) else {
                    return;
                };
                if entry.waiters.is_empty() {
                    let removed = state.in_flight.remove(&key).expect("flight present");
                    break removed.completion;
                }
                std::mem::take(&mut entry.waiters)
            };
            self.release_waiters(waiters.len());
            match &res {
                Ok(built) => {
                    for id in waiters {
                        if install_lto_with_parity(
                            table,
                            stats,
                            id,
                            Arc::clone(&built.pipe),
                            Some(key),
                            built.observed_output.as_ref().map(Arc::clone),
                            built.caps,
                        )
                        .is_ok()
                        {
                            stats.lto_swapped.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Err(_) => {
                    for id in waiters {
                        if finish_without_lto(table, stats, id, LTO_FAILED) {
                            stats.lto_failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        };
        completion.complete(res.map(|_| ()));
    }

    pub(super) fn stop(&self, table: Option<&HandleTable<PipelineEntry>>) {
        let (dropped_waiters, dropped_completions) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.stopped = true;
            self.work_cv.notify_all();
            state.queue.clear();
            let mut waiters = Vec::new();
            let mut completions = Vec::new();
            state.in_flight.retain(|_, entry| {
                if entry.running {
                    true
                } else {
                    waiters.extend_from_slice(&entry.waiters);
                    completions.push(Arc::clone(&entry.completion));
                    false
                }
            });
            (waiters, completions)
        };
        self.release_waiters(dropped_waiters.len());
        if let Some(table) = table {
            reset_waiters_to_pending(table, &dropped_waiters, self.stats.get().map(|s| &**s));
        }
        for completion in dropped_completions {
            completion.complete(Err(BackendError::DeviceLost(
                "LTO worker stopped".into(),
            )));
        }
    }

    pub(super) fn is_stopped(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).stopped
    }

    #[cfg(test)]
    pub(super) fn waiter_count(&self, key: ContentKey) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_flight
            .get(&key)
            .map_or(0, |e| e.waiters.len())
    }

    #[cfg(test)]
    pub(super) fn has_in_flight(&self, key: ContentKey) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_flight
            .contains_key(&key)
    }
}

struct FlightGuard<'a> {
    queue: &'a UpgradeQueue,
    table: &'a HandleTable<PipelineEntry>,
    key: Option<ContentKey>,
}

impl<'a> FlightGuard<'a> {
    fn new(queue: &'a UpgradeQueue, table: &'a HandleTable<PipelineEntry>, key: ContentKey) -> Self {
        Self {
            queue,
            table,
            key: Some(key),
        }
    }

    fn disarm(&mut self) {
        self.key = None;
    }
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        let Some(key) = self.key.take() else {
            return;
        };
        let removed = {
            let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_flight.remove(&key)
        };
        if let Some(entry) = removed {
            self.queue.release_waiters(entry.waiters.len());
            reset_waiters_to_pending(
                self.table,
                &entry.waiters,
                self.queue.stats.get().map(|s| &**s),
            );
            entry
                .completion
                .complete(Err(BackendError::Other("LTO compile panicked".into())));
        }
    }
}

pub(super) struct LtoCompiled {
    pub(super) pipe: Arc<OwnedPipeline>,
    pub(super) observed_output: Option<Arc<ObservedFragmentOutput>>,
    pub(super) caps: IdentityCaps,
}

pub(super) fn run_flight(
    queue: &UpgradeQueue,
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    key: ContentKey,
    src: &MonoSource,
    layout: vk::PipelineLayout,
    compile: impl FnOnce(&MonoSource, vk::PipelineLayout) -> BackendResult<Arc<OwnedPipeline>>,
) -> BackendResult<()> {
    run_flight_observed(queue, table, stats, key, src, layout, |s, l| {
        compile(s, l).map(|pipe| LtoCompiled {
            pipe,
            observed_output: None,
            caps: IdentityCaps::default(),
        })
    })
}

pub(super) fn run_flight_observed(
    queue: &UpgradeQueue,
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    key: ContentKey,
    src: &MonoSource,
    layout: vk::PipelineLayout,
    compile: impl FnOnce(&MonoSource, vk::PipelineLayout) -> BackendResult<LtoCompiled>,
) -> BackendResult<()> {
    let mut guard = FlightGuard::new(queue, table, key);
    if !queue.has_live_waiter(key, table)
        && let Some(completion) = queue.cancel_if_no_live_waiters(key, table)
    {
        guard.disarm();
        completion.complete(Ok(()));
        return Ok(());
    }
    let res = compile(src, layout);
    let ret = match &res {
        Ok(_) => Ok(()),
        Err(e) => Err(e.clone()),
    };
    queue.finish_flight(key, table, stats, res);
    guard.disarm();
    ret
}

pub(super) const DEFAULT_LTO_BINDS: u32 = 8;

pub(super) fn parse_lto_binds(env: Option<&str>) -> u32 {
    env.and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_LTO_BINDS)
}

fn lto_min_binds_from_env() -> u32 {
    parse_lto_binds(std::env::var("VSV_VK_LTO_BINDS").ok().as_deref())
}

pub(super) struct LtoWorker {
    queue: Arc<UpgradeQueue>,
    table: Option<Arc<HandleTable<PipelineEntry>>>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    link_ns: Arc<AtomicU64>,
    enabled: bool,
    min_binds: u32,
}

impl LtoWorker {
    pub(super) fn disabled(stats: Arc<PipelineStats>) -> Self {
        let queue = Arc::new(UpgradeQueue::stopped());
        queue.bind_stats(stats);
        Self {
            queue,
            table: None,
            threads: Mutex::new(Vec::new()),
            link_ns: Arc::new(AtomicU64::new(0)),
            enabled: false,
            min_binds: DEFAULT_LTO_BINDS,
        }
    }

    pub(super) fn start(
        device: Arc<VkDevice>,
        binary_store: Arc<OnceLock<PipelineBinaryStore>>,
        table: Arc<HandleTable<PipelineEntry>>,
        stats: Arc<PipelineStats>,
        mode: CacheModeSet,
    ) -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let workers = lto_worker_count(cpus);
        let min_binds = lto_min_binds_from_env();
        tracing::info!(workers, min_binds, "Vulkan monolithic upgrade worker started: every pipeline keeps its shader code in memory until it is linked whole");
        let stats_compile = Arc::clone(&stats);
        Self::spawn_observed(workers, min_binds, table, stats, move |src, layout| {
            let capture_parity = PipelineManager::parity_enabled();
            super::compile::build_monolithic_with(
                &device,
                &binary_store,
                &stats_compile,
                mode,
                vk::PipelineCache::null(),
                &src.desc,
                layout,
                src.desc.ms.is_some(),
                false,
                false,
                false,
                capture_parity,
            )
            .map(|built| {
                stats_compile.note_mono_pipeline(built.from_binary);
                LtoCompiled {
                    pipe: naming::own_monolithic(&device, &src.desc, built.pipeline),
                    observed_output: built.observed_output,
                    caps: device_identity_caps(&device),
                }
            })
        })
    }

    pub(super) fn spawn(
        workers: usize,
        table: Arc<HandleTable<PipelineEntry>>,
        stats: Arc<PipelineStats>,
        compile: impl Fn(&MonoSource, vk::PipelineLayout) -> BackendResult<Arc<OwnedPipeline>>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        Self::spawn_observed(workers, DEFAULT_LTO_BINDS, table, stats, move |src, layout| {
            compile(src, layout).map(|pipe| LtoCompiled {
                pipe,
                observed_output: None,
                caps: IdentityCaps::default(),
            })
        })
    }

    fn spawn_observed(
        workers: usize,
        min_binds: u32,
        table: Arc<HandleTable<PipelineEntry>>,
        stats: Arc<PipelineStats>,
        compile: impl Fn(&MonoSource, vk::PipelineLayout) -> BackendResult<LtoCompiled>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        let queue = Arc::new(UpgradeQueue::new());
        queue.bind_stats(Arc::clone(&stats));
        let compile = Arc::new(compile);
        let link_ns = Arc::new(AtomicU64::new(0));
        let mut threads = Vec::with_capacity(workers);
        for i in 0..workers {
            let queue = Arc::clone(&queue);
            let table = Arc::clone(&table);
            let stats = Arc::clone(&stats);
            let compile = Arc::clone(&compile);
            let link_ns = Arc::clone(&link_ns);
            let spawned = std::thread::Builder::new()
                .name(format!("vesuvite-vk-lto-{i}"))
                .spawn(move || worker_loop(&queue, &table, &stats, &link_ns, &*compile));
            match spawned {
                Ok(handle) => threads.push(handle),
                Err(e) => {
                    tracing::warn!(error = %e, "failed to spawn Vulkan upgrade worker thread")
                }
            }
        }
        if threads.is_empty() {
            return Self::disabled(stats);
        }
        Self {
            queue,
            table: Some(table),
            threads: Mutex::new(threads),
            link_ns,
            enabled: true,
            min_binds,
        }
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.enabled && !self.queue.is_stopped()
    }

    /// What the background link will read of a pipeline made from libraries; nothing without one, so its shader code is not held.
    pub(super) fn source_of(&self, desc: &GraphicsPipelineDesc, key: ContentKey) -> Option<Arc<MonoSource>> {
        self.is_enabled().then(|| Arc::new(MonoSource { desc: desc.clone(), key }))
    }

    pub(super) fn min_binds(&self) -> u32 {
        self.min_binds
    }

    pub(super) fn link_ms(&self) -> u64 {
        self.link_ns.load(Ordering::Relaxed) / 1_000_000
    }

    pub(super) fn try_enqueue(&self, job: UpgradeJob) -> EnqueueOutcome {
        if self.queue.is_stopped() {
            return EnqueueOutcome::Stopped;
        }
        if let Some(table) = self.table.as_deref()
            && !is_live_waiter(job.id, table)
        {
            return EnqueueOutcome::AlreadyDone;
        }
        self.queue.try_enqueue(job.id, job.src, job.layout)
    }

    pub(super) fn upgrade_sync(
        &self,
        table: &HandleTable<PipelineEntry>,
        stats: &PipelineStats,
        id: PipelineId,
        compile: impl FnOnce(&MonoSource, vk::PipelineLayout) -> BackendResult<Arc<OwnedPipeline>>,
    ) -> BackendResult<()> {
        self.upgrade_sync_observed(table, stats, id, None, |s, l| {
            compile(s, l).map(|pipe| LtoCompiled {
                pipe,
                observed_output: None,
                caps: IdentityCaps::default(),
            })
        })
    }

    fn upgrade_sync_observed(
        &self,
        table: &HandleTable<PipelineEntry>,
        stats: &PipelineStats,
        id: PipelineId,
        given: Option<Arc<MonoSource>>,
        compile: impl FnOnce(&MonoSource, vk::PipelineLayout) -> BackendResult<LtoCompiled>,
    ) -> BackendResult<()> {
        let Some((src, layout, done)) = table.with(id, pipeline_id_parts, |entry| {
            (
                entry.mono.as_ref().map(Arc::clone),
                entry.layout,
                entry.lto.load(Ordering::Acquire) == LTO_DONE,
            )
        }) else {
            return Ok(());
        };
        if done {
            return Ok(());
        }
        let Some(src) = src.or(given) else {
            return Ok(());
        };
        let key = src.key;
        match self.queue.claim_sync(id, src, layout, table) {
            SyncClaim::Execute { src, layout } => {
                run_flight_observed(&self.queue, table, stats, key, &src, layout, compile)
            }
            SyncClaim::Wait(completion) => {
                let res = completion.wait();
                if res.is_err() && !is_live_waiter(id, table) {
                    Ok(())
                } else {
                    res
                }
            }
            SyncClaim::AlreadyDone => Ok(()),
        }
    }

    pub(super) fn shutdown(&self) {
        self.queue.stop(self.table.as_deref());
        let mut threads = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        for handle in threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(
    queue: &UpgradeQueue,
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    link_ns: &AtomicU64,
    compile: &(impl Fn(&MonoSource, vk::PipelineLayout) -> BackendResult<LtoCompiled> + ?Sized),
) {
    lower_thread_priority();
    while let Some((key, src, layout)) = queue.pop() {
        let began = Instant::now();
        if let Err(err) =
            run_flight_observed(queue, table, stats, key, &src, layout, |s, l| compile(s, l))
        {
            tracing::debug!(error = %err, "Vulkan monolithic upgrade failed");
        }
        link_ns.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[cfg(target_os = "linux")]
fn lower_thread_priority() {
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 10);
    }
}

#[cfg(not(target_os = "linux"))]
fn lower_thread_priority() {}

pub(super) fn lto_worker_count(cpus: usize) -> usize {
    if cpus >= 16 { 2 } else { 1 }
}

pub(super) fn try_claim(state: &AtomicU8) -> bool {
    state
        .compare_exchange(LTO_PENDING, LTO_QUEUED, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

pub(super) fn finish_without_lto(
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    id: PipelineId,
    state: u8,
) -> bool {
    table
        .with_mut(id, pipeline_id_parts, |entry| {
            let prior = entry.lto.load(Ordering::Acquire);
            if prior == LTO_DONE {
                return false;
            }
            entry.lto.store(state, Ordering::Release);
            stats.lto_left_state(prior);
            true
        })
        .unwrap_or(false)
}

pub(super) fn install_lto_with_key(
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    id: PipelineId,
    pipe: Arc<OwnedPipeline>,
    stored_key: Option<ContentKey>,
) -> Result<(), Arc<OwnedPipeline>> {
    install_lto_with_parity(table, stats, id, pipe, stored_key, None, IdentityCaps::default())
}

pub(super) fn install_lto_with_parity(
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    id: PipelineId,
    pipe: Arc<OwnedPipeline>,
    stored_key: Option<ContentKey>,
    observed_output: Option<Arc<ObservedFragmentOutput>>,
    caps: IdentityCaps,
) -> Result<(), Arc<OwnedPipeline>> {
    let mut incoming = Some(pipe);
    let swapped = table.with_mut(id, pipeline_id_parts, |entry| {
        let prior = entry.lto.load(Ordering::Acquire);
        if prior == LTO_DONE {
            return None;
        }
        let next = incoming.take().expect("incoming pipeline present");
        let old_handle = std::mem::replace(&mut entry.handle, PipelineHandle::Graphics(next));
        entry.lto.store(LTO_DONE, Ordering::Release);
        let prev_mono = entry.mono.take();
        let pso_check = if let Some(ref obs_out) = observed_output {
            let topo = prev_mono
                .as_ref()
                .map_or(PrimitiveTopologyType::Triangle, |m| m.desc.topology_type);
            let obs_gfx = ObservedGraphicsState::from_dynamic(
                Some(Arc::clone(obs_out)),
                entry.dyn_state.as_ref(),
                topo,
            );
            if let Some(prev_parity) = entry.parity.as_ref() {
                let mut updated = (**prev_parity).clone();
                updated.creation_path = vesuvite_gpu_abi::parity::CreationPath::Monolithic;
                updated.observed_graphics = Some(obs_gfx.clone());
                entry.parity = Some(Arc::new(updated));
            }
            prev_mono.map(|m| (m, obs_gfx))
        } else {
            None
        };
        stats.lto_left_state(prior);
        if let Some(key) = stored_key {
            let mut stored = entry.stored.lock().unwrap_or_else(|e| e.into_inner());
            if !stored.contains(&key) {
                stored.push(key);
            }
        }
        Some((old_handle, pso_check))
    });
    let Some(Some((old_handle, pso_check))) = swapped else {
        return Err(incoming.expect("incoming pipeline not consumed"));
    };
    drop(old_handle);
    if let Some((src, obs_gfx)) = pso_check
        && let Some(_lease) = PipelineManager::parity_try_lease()
    {
        super::helpers::validate_pso_state(
            &src.desc,
            &obs_gfx,
            caps,
            PipelineManager::parity_sink(),
        );
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn install_lto(
    table: &HandleTable<PipelineEntry>,
    id: PipelineId,
    pipe: Arc<OwnedPipeline>,
) -> Result<(), Arc<OwnedPipeline>> {
    install_lto_with_key(table, &PipelineStats::default(), id, pipe, None)
}

pub(super) fn claim_lto(entry: &PipelineEntry, id: PipelineId, min_binds: u32) -> Option<UpgradeJob> {
    if entry.lto.load(Ordering::Relaxed) != LTO_PENDING {
        return None;
    }
    let threshold = min_binds.max(1);
    if entry.binds.fetch_add(1, Ordering::Relaxed) < threshold - 1 {
        return None;
    }
    if !try_claim(&entry.lto) {
        return None;
    }
    let Some(src) = entry.mono.as_ref().map(Arc::clone) else {
        entry.lto.store(LTO_INELIGIBLE, Ordering::Release);
        return None;
    };
    Some(UpgradeJob {
        id,
        src,
        layout: entry.layout,
    })
}

/// Queues a claimed job, attaches to an active flight, or resets to `LTO_PENDING` if stopped.
pub(super) fn offer_lto(
    lto: &LtoWorker,
    table: &HandleTable<PipelineEntry>,
    stats: &PipelineStats,
    job: UpgradeJob,
) {
    let id = job.id;
    stats.lto_pending_leave();
    if !is_live_waiter(id, table) {
        return;
    }
    match lto.try_enqueue(job) {
        EnqueueOutcome::Queued => {
            stats.lto_queued.fetch_add(1, Ordering::Relaxed);
        }
        EnqueueOutcome::Attached => {
            stats.lto_attached.fetch_add(1, Ordering::Relaxed);
        }
        EnqueueOutcome::AlreadyDone => {}
        EnqueueOutcome::Stopped => {
            table.with(id, pipeline_id_parts, |e| reset_to_pending(e, Some(stats)));
        }
    }
}

impl PipelineManager {
    /// Links `id` whole on this thread, from `src` where the background link keeps none.
    pub(super) fn upgrade_now(&self, id: PipelineId, src: Arc<MonoSource>) -> BackendResult<()> {
        self.lto
            .upgrade_sync_observed(&self.pipelines, &self.stats, id, Some(src), |src, layout| {
                let capture_parity = PipelineManager::parity_enabled();
                let built = self.build_monolithic_graphics_pipeline(
                    &src.desc,
                    layout,
                    src.desc.ms.is_some(),
                    false,
                    capture_parity,
                )?;
                Ok(LtoCompiled {
                    pipe: naming::own_monolithic(&self.device, &src.desc, built.pipeline),
                    observed_output: built.observed_output,
                    caps: device_identity_caps(&self.device),
                })
            })
    }

    /// Runs `bind` with the pipeline `id`, under its entry's lock: call it inside the command list's lock, never around it.
    pub(crate) fn with_bound<R>(&self, id: PipelineId, bind: impl FnOnce(BoundPipeline<'_>) -> R) -> Option<R> {
        let min_binds = self.lto.min_binds();
        let (done, job) = self.pipelines.with(id, pipeline_id_parts, |entry| {
            (bind(entry.bound()), claim_lto(entry, id, min_binds))
        })?;
        if let Some(job) = job {
            offer_lto(&self.lto, &self.pipelines, &self.stats, job);
        }
        Some(done)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use super::*;
    use vesuvite_gpu_abi::{BlendDesc, RasterizerDesc};

    fn test_desc() -> GraphicsPipelineDesc {
        GraphicsPipelineDesc {
            vs: None,
            ms: None,
            ps: None,
            gs: None,
            stage0_schema: Default::default(),
            ps_schema: Default::default(),
            blend: BlendDesc::default(),
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc::default(),
            depth_stencil: Default::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats: Default::default(),
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: Default::default(),
            quad_mask: None,
            cache_key: 0,
        }
    }

    fn key_for(tag: u32) -> ContentKey {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(&tag.to_le_bytes());
        ContentKey(bytes)
    }

    fn key_tag(key: ContentKey) -> u32 {
        u32::from_le_bytes(key.0[..4].try_into().unwrap())
    }

    fn mono_source(tag: u32) -> Arc<MonoSource> {
        Arc::new(MonoSource {
            desc: test_desc(),
            key: key_for(tag),
        })
    }

    fn test_pipe(raw: u64, destroyed: Arc<Mutex<Vec<u64>>>) -> Arc<OwnedPipeline> {
        Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(raw), move |p| {
            destroyed.lock().unwrap().push(p.as_raw());
        }))
    }

    fn entry_with(raw: u64, lto: u8, destroyed: Arc<Mutex<Vec<u64>>>) -> PipelineEntry {
        PipelineEntry {
            handle: PipelineHandle::Graphics(test_pipe(raw, destroyed)),
            layout: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1: None,
            set2: None,
            is_mesh: false,
            dual_src_blend: false,
            color_attachment_limit: 8,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: None,
            stored: Mutex::new(Vec::new()),
            mono: None,
            lto: AtomicU8::new(lto),
            binds: AtomicU32::new(0),
            parity: None,
        }
    }

    fn entry(raw: u64, lto: u8) -> PipelineEntry {
        entry_with(raw, lto, Arc::new(Mutex::new(Vec::new())))
    }

    fn entry_mono(raw: u64, lto: u8, src: Arc<MonoSource>) -> PipelineEntry {
        let mut e = entry(raw, lto);
        e.mono = Some(src);
        e
    }

    fn job(id: PipelineId, tag: u32) -> UpgradeJob {
        UpgradeJob {
            id,
            src: mono_source(tag),
            layout: vk::PipelineLayout::null(),
        }
    }

    #[test]
    fn try_claim_allows_only_one_winner_across_threads() {
        for _ in 0..64 {
            let state = AtomicU8::new(LTO_PENDING);
            let barrier = Barrier::new(8);
            let winners = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        barrier.wait();
                        if try_claim(&state) {
                            winners.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            assert_eq!(winners.load(Ordering::Relaxed), 1);
            assert_eq!(state.load(Ordering::Acquire), LTO_QUEUED);
        }
    }

    #[test]
    fn try_claim_rejects_ineligible_and_terminal_states() {
        for s in [LTO_INELIGIBLE, LTO_QUEUED, LTO_DONE, LTO_FAILED] {
            let state = AtomicU8::new(s);
            assert!(!try_claim(&state), "state {s} must not be claimable");
            assert_eq!(state.load(Ordering::Acquire), s);
        }
    }

    #[test]
    fn claim_lto_uses_mono_source_or_marks_ineligible() {
        let mut with_mono = entry(100, LTO_PENDING);
        with_mono.mono = Some(mono_source(42));
        let id = make_pipeline_id(7, 1);
        let claimed = claim_lto(&with_mono, id, 1).expect("mono entry should be claimable");
        assert_eq!(claimed.id, id);
        assert_eq!(claimed.src.key, key_for(42));
        assert_eq!(with_mono.lto.load(Ordering::Acquire), LTO_QUEUED);
        assert!(claim_lto(&with_mono, id, 1).is_none());

        let without_mono = entry(200, LTO_PENDING);
        assert!(claim_lto(&without_mono, id, 1).is_none());
        assert_eq!(without_mono.lto.load(Ordering::Acquire), LTO_INELIGIBLE);
    }

    #[test]
    fn install_lto_swaps_live_entry_and_defers_old_destroy_while_bound() {
        let table = HandleTable::<PipelineEntry>::new();
        let stats = PipelineStats::default();
        let destroyed = Arc::new(Mutex::new(Vec::new()));
        let mut initial = entry_with(100, LTO_QUEUED, Arc::clone(&destroyed));
        initial.dual_src_blend = true;
        initial.color_attachment_limit = 1;
        let id = table.insert(make_pipeline_id, initial);
        let bound = table
            .with(id, pipeline_id_parts, PipelineEntry::bound_pipeline)
            .expect("entry present");
        assert_eq!(bound.info.pipeline.as_raw(), 100);
        assert!(bound.info.dual_src_blend);
        assert_eq!(bound.info.color_attachment_limit, 1);
        let key = key_for(9);
        assert!(
            install_lto_with_key(&table, &stats, id, test_pipe(200, Arc::clone(&destroyed)), Some(key))
                .is_ok()
        );
        table
            .with(id, pipeline_id_parts, |e| {
                assert_eq!(e.handle.raw().as_raw(), 200);
                assert!(e.dual_src_blend);
                assert_eq!(e.color_attachment_limit, 1);
                assert_eq!(e.binding_info().color_attachment_limit, 1);
                assert_eq!(e.stored.lock().unwrap().as_slice(), &[key]);
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
            })
            .expect("entry present");
        assert!(destroyed.lock().unwrap().is_empty());
        let rejected =
            install_lto_with_key(&table, &stats, id, test_pipe(300, Arc::clone(&destroyed)), Some(key))
                .expect_err("already done");
        assert_eq!(rejected.raw().as_raw(), 300);
        drop(rejected);
        assert_eq!(destroyed.lock().unwrap().as_slice(), &[300]);
        drop(bound);
        assert_eq!(destroyed.lock().unwrap().as_slice(), &[300, 100]);
    }

    #[test]
    fn install_lto_over_null_pipeline_destroys_nothing() {
        let table = HandleTable::<PipelineEntry>::new();
        let destroyed = Arc::new(Mutex::new(Vec::new()));
        let id = table.insert(make_pipeline_id, entry_with(0, LTO_QUEUED, Arc::clone(&destroyed)));
        assert!(install_lto(&table, id, test_pipe(200, Arc::clone(&destroyed))).is_ok());
        assert!(destroyed.lock().unwrap().is_empty());
    }

    #[test]
    fn install_lto_returns_err_for_removed_or_reused_slot() {
        let table = HandleTable::<PipelineEntry>::new();
        let destroyed = Arc::new(Mutex::new(Vec::new()));
        let id = table.insert(make_pipeline_id, entry_with(100, LTO_QUEUED, Arc::clone(&destroyed)));
        assert!(table.remove(id, pipeline_id_parts).is_some());
        assert_eq!(destroyed.lock().unwrap().as_slice(), &[100]);
        let err = install_lto(&table, id, test_pipe(200, Arc::clone(&destroyed)))
            .expect_err("removed slot");
        assert_eq!(err.raw().as_raw(), 200);
        drop(err);

        let reused = table.insert(
            make_pipeline_id,
            entry_with(300, LTO_PENDING, Arc::clone(&destroyed)),
        );
        assert_eq!(reused.index(), id.index());
        assert_ne!(reused.generation(), id.generation());
        let err = install_lto(&table, id, test_pipe(201, Arc::clone(&destroyed)))
            .expect_err("stale generation");
        assert_eq!(err.raw().as_raw(), 201);
        drop(err);
        table
            .with(reused, pipeline_id_parts, |e| {
                assert_eq!(e.handle.raw().as_raw(), 300);
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_PENDING);
            })
            .expect("reused entry present");
    }

    #[test]
    fn finish_without_lto_sets_terminal_state_and_ignores_stale_id() {
        let table = HandleTable::<PipelineEntry>::new();
        let stats = PipelineStats::default();
        for state in [LTO_INELIGIBLE, LTO_FAILED] {
            let id = table.insert(make_pipeline_id, entry(100, LTO_QUEUED));
            assert!(finish_without_lto(&table, &stats, id, state));
            table
                .with(id, pipeline_id_parts, |e| {
                    assert_eq!(e.lto.load(Ordering::Acquire), state);
                    assert_eq!(e.handle.raw().as_raw(), 100);
                })
                .expect("entry present");
            assert!(table.remove(id, pipeline_id_parts).is_some());
            assert!(!finish_without_lto(&table, &stats, id, state));
        }
    }

    #[test]
    fn concurrent_install_lto_serializes_per_entry_and_never_clobbers_done_with_failed() {
        for round in 0..64u64 {
            let table = HandleTable::<PipelineEntry>::new();
            let destroyed = Arc::new(Mutex::new(Vec::new()));
            let id = table.insert(
                make_pipeline_id,
                entry_with(10, LTO_QUEUED, Arc::clone(&destroyed)),
            );
            let stats = PipelineStats::default();
            let barrier = Barrier::new(8);
            let winners = AtomicUsize::new(0);
            let winning_raw = AtomicU64::new(0);
            std::thread::scope(|s| {
                for tid in 0..4u64 {
                    let table = &table;
                    let stats = &stats;
                    let barrier = &barrier;
                    let winners = &winners;
                    let winning_raw = &winning_raw;
                    let destroyed = Arc::clone(&destroyed);
                    s.spawn(move || {
                        let raw = 1000 + round * 10 + tid;
                        let pipe = test_pipe(raw, destroyed);
                        barrier.wait();
                        if install_lto_with_key(table, stats, id, pipe, Some(key_for(round as u32))).is_ok() {
                            winners.fetch_add(1, Ordering::Relaxed);
                            winning_raw.store(raw, Ordering::Release);
                        }
                    });
                }
                for _ in 0..4 {
                    let table = &table;
                    let stats = &stats;
                    let barrier = &barrier;
                    s.spawn(move || {
                        barrier.wait();
                        let _ = finish_without_lto(table, stats, id, LTO_FAILED);
                    });
                }
            });
            assert_eq!(winners.load(Ordering::Relaxed), 1);
            let win = winning_raw.load(Ordering::Acquire);
            assert!(!finish_without_lto(&table, &stats, id, LTO_FAILED));
            table
                .with(id, pipeline_id_parts, |e| {
                    assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
                    assert_eq!(e.handle.raw().as_raw(), win);
                })
                .expect("entry live");
            let dead = destroyed.lock().unwrap();
            assert!(dead.contains(&10));
            assert!(!dead.contains(&win));
            assert_eq!(dead.len(), 4);
        }
    }

    #[test]
    fn lto_worker_count_scales_at_16_cpus() {
        for cpus in 1..16 {
            assert_eq!(lto_worker_count(cpus), 1, "cpus={cpus}");
        }
        for cpus in 16..=64 {
            assert_eq!(lto_worker_count(cpus), 2, "cpus={cpus}");
        }
    }

    #[test]
    fn disabled_worker_rejects_enqueue_and_shutdown_is_clean() {
        let worker = LtoWorker::disabled(Arc::new(PipelineStats::default()));
        assert!(worker.queue.is_stopped());
        assert!(!worker.is_enabled());
        assert_eq!(
            worker.try_enqueue(job(make_pipeline_id(0, 1), 0)),
            EnqueueOutcome::Stopped
        );
        worker.shutdown();
        worker.shutdown();
        assert_eq!(
            worker.try_enqueue(job(make_pipeline_id(0, 1), 0)),
            EnqueueOutcome::Stopped
        );
    }

    #[test]
    fn lto_worker_is_enabled_tracks_spawn_disabled_and_shutdown() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        assert!(!LtoWorker::disabled(Arc::clone(&stats)).is_enabled());
        let zero = LtoWorker::spawn(0, Arc::clone(&table), Arc::clone(&stats), |_, _| {
            Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(1), |_| {})))
        });
        assert!(!zero.is_enabled());
        let worker = LtoWorker::spawn(1, table, stats, |_, _| {
            Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(1), |_| {})))
        });
        assert!(worker.is_enabled());
        worker.shutdown();
        assert!(!worker.is_enabled());
    }

    #[test]
    fn worker_runs_jobs_and_idle_threads_join_on_shutdown() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let ids: Vec<PipelineId> = (0..4u32)
            .map(|i| table.insert(make_pipeline_id, entry_mono(10 + u64::from(i), LTO_QUEUED, mono_source(i))))
            .collect();
        let (done_tx, done_rx) = channel::<u32>();
        let done_tx = Mutex::new(done_tx);
        let worker = LtoWorker::spawn(2, Arc::clone(&table), Arc::clone(&stats), move |src, _| {
            let tag = key_tag(src.key);
            done_tx.lock().unwrap().send(tag).unwrap();
            Ok(Arc::new(OwnedPipeline::for_test(
                vk::Pipeline::from_raw(100 + u64::from(tag)),
                |_| {},
            )))
        });
        assert_eq!(worker.threads.lock().unwrap().len(), 2);
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(worker.try_enqueue(job(id, i as u32)), EnqueueOutcome::Queued);
        }
        let mut seen: Vec<u32> = (0..4).map(|_| done_rx.recv().unwrap()).collect();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3]);
        worker.shutdown();
        assert!(worker.threads.lock().unwrap().is_empty());
        assert_eq!(
            worker.try_enqueue(job(make_pipeline_id(9, 1), 9)),
            EnqueueOutcome::Stopped
        );
    }

    #[test]
    fn stop_drops_queued_jobs_and_dedups_keys() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let id0 = table.insert(make_pipeline_id, entry_mono(10, LTO_QUEUED, mono_source(0)));
        let id1a = table.insert(make_pipeline_id, entry_mono(11, LTO_QUEUED, mono_source(1)));
        let id1b = table.insert(make_pipeline_id, entry_mono(12, LTO_QUEUED, mono_source(1)));
        let id2 = table.insert(make_pipeline_id, entry_mono(13, LTO_QUEUED, mono_source(2)));

        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let ran = Arc::new(AtomicUsize::new(0));
        let ran_in = Arc::clone(&ran);
        let gate = Mutex::new((started_tx, release_rx));
        let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |src, _| {
            ran_in.fetch_add(1, Ordering::AcqRel);
            let g = gate.lock().unwrap();
            g.0.send(()).unwrap();
            g.1.recv().unwrap();
            Ok(Arc::new(OwnedPipeline::for_test(
                vk::Pipeline::from_raw(500 + u64::from(key_tag(src.key))),
                |_| {},
            )))
        });
        assert_eq!(worker.try_enqueue(job(id0, 0)), EnqueueOutcome::Queued);
        started_rx.recv().unwrap();
        assert_eq!(worker.try_enqueue(job(id1a, 1)), EnqueueOutcome::Queued);
        assert_eq!(worker.try_enqueue(job(id2, 2)), EnqueueOutcome::Queued);
        assert_eq!(worker.try_enqueue(job(id1b, 1)), EnqueueOutcome::Attached);
        worker.queue.stop(Some(&table));
        release_tx.send(()).unwrap();
        worker.shutdown();
        assert_eq!(ran.load(Ordering::Acquire), 1);
        assert!(worker.threads.lock().unwrap().is_empty());
        assert_eq!(
            table.with(id0, pipeline_id_parts, |e| e.lto.load(Ordering::Acquire)),
            Some(LTO_DONE)
        );
        for id in [id1a, id1b, id2] {
            assert_eq!(
                table.with(id, pipeline_id_parts, |e| e.lto.load(Ordering::Acquire)),
                Some(LTO_PENDING)
            );
        }
    }

    #[test]
    fn upgrade_now_joins_in_flight_bg_job_without_duplicate_compile() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let shared = mono_source(77);
        let id_a = table.insert(make_pipeline_id, entry_mono(10, LTO_PENDING, Arc::clone(&shared)));
        let id_b = table.insert(make_pipeline_id, entry_mono(11, LTO_PENDING, Arc::clone(&shared)));

        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let bg_compiles = Arc::new(AtomicUsize::new(0));
        let bg_compiles_in = Arc::clone(&bg_compiles);
        let gate = Mutex::new((started_tx, release_rx));
        let worker = Arc::new(LtoWorker::spawn(
            1,
            Arc::clone(&table),
            Arc::clone(&stats),
            move |_, _| {
                bg_compiles_in.fetch_add(1, Ordering::AcqRel);
                let g = gate.lock().unwrap();
                g.0.send(()).unwrap();
                g.1.recv().unwrap();
                Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(999), |_| {})))
            },
        ));

        let job_a = table
            .with(id_a, pipeline_id_parts, |e| claim_lto(e, id_a, 1))
            .unwrap()
            .expect("claimable");
        offer_lto(&worker, &table, &stats, job_a);
        started_rx.recv().unwrap();

        let sync_compiles = Arc::new(AtomicUsize::new(0));
        let sync_compiles_in = Arc::clone(&sync_compiles);
        let (sync_done_tx, sync_done_rx) = channel::<BackendResult<()>>();
        let w = Arc::clone(&worker);
        let t = Arc::clone(&table);
        let s = Arc::clone(&stats);
        let handle = std::thread::spawn(move || {
            let res = w.upgrade_sync(&t, &s, id_b, |_, _| {
                sync_compiles_in.fetch_add(1, Ordering::AcqRel);
                Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(888), |_| {})))
            });
            sync_done_tx.send(res).unwrap();
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while worker.queue.waiter_count(shared.key) < 2 {
            assert!(Instant::now() < deadline, "sync waiter did not attach");
            std::thread::yield_now();
        }
        assert!(sync_done_rx.try_recv().is_err());

        release_tx.send(()).unwrap();
        assert_eq!(sync_done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), Ok(()));
        handle.join().unwrap();
        worker.shutdown();

        assert_eq!(bg_compiles.load(Ordering::Acquire), 1);
        assert_eq!(sync_compiles.load(Ordering::Acquire), 0);
        for id in [id_a, id_b] {
            table
                .with(id, pipeline_id_parts, |e| {
                    assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
                    assert_eq!(e.handle.raw().as_raw(), 999);
                })
                .expect("entry present");
        }
        assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn upgrade_now_steals_queued_unstarted_bg_job_and_upgrades_all_waiters() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let blocker_src = mono_source(1);
        let shared_src = mono_source(2);
        let id_blocker = table.insert(make_pipeline_id, entry_mono(10, LTO_PENDING, blocker_src));
        let id_a = table.insert(
            make_pipeline_id,
            entry_mono(20, LTO_PENDING, Arc::clone(&shared_src)),
        );
        let id_b = table.insert(
            make_pipeline_id,
            entry_mono(21, LTO_PENDING, Arc::clone(&shared_src)),
        );
        let id_c = table.insert(
            make_pipeline_id,
            entry_mono(22, LTO_PENDING, Arc::clone(&shared_src)),
        );

        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let bg_key2_compiles = Arc::new(AtomicUsize::new(0));
        let bg_key2_in = Arc::clone(&bg_key2_compiles);
        let gate = Mutex::new((started_tx, release_rx));
        let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |src, _| {
            let tag = key_tag(src.key);
            if tag == 1 {
                let g = gate.lock().unwrap();
                g.0.send(()).unwrap();
                g.1.recv().unwrap();
            } else if tag == 2 {
                bg_key2_in.fetch_add(1, Ordering::AcqRel);
            }
            Ok(Arc::new(OwnedPipeline::for_test(
                vk::Pipeline::from_raw(500 + u64::from(tag)),
                |_| {},
            )))
        });

        let job_blocker = table
            .with(id_blocker, pipeline_id_parts, |e| claim_lto(e, id_blocker, 1))
            .unwrap()
            .expect("blocker claimable");
        offer_lto(&worker, &table, &stats, job_blocker);
        started_rx.recv().unwrap();

        let job_a = table
            .with(id_a, pipeline_id_parts, |e| claim_lto(e, id_a, 1))
            .unwrap()
            .expect("a claimable");
        offer_lto(&worker, &table, &stats, job_a);
        let job_b = table
            .with(id_b, pipeline_id_parts, |e| claim_lto(e, id_b, 1))
            .unwrap()
            .expect("b claimable");
        offer_lto(&worker, &table, &stats, job_b);
        assert_eq!(worker.queue.waiter_count(shared_src.key), 2);

        let sync_compiles = AtomicUsize::new(0);
        worker
            .upgrade_sync(&table, &stats, id_c, |_, _| {
                sync_compiles.fetch_add(1, Ordering::AcqRel);
                Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(777), |_| {})))
            })
            .expect("sync steal succeeds");

        assert_eq!(sync_compiles.load(Ordering::Acquire), 1);
        for id in [id_a, id_b, id_c] {
            table
                .with(id, pipeline_id_parts, |e| {
                    assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
                    assert_eq!(e.handle.raw().as_raw(), 777);
                })
                .expect("entry present");
        }

        release_tx.send(()).unwrap();
        worker.shutdown();
        assert_eq!(bg_key2_compiles.load(Ordering::Acquire), 0);
    }

    #[test]
    fn upgrade_now_runs_synchronously_when_bg_worker_disabled() {
        let table = HandleTable::<PipelineEntry>::new();
        let stats = Arc::new(PipelineStats::default());
        let worker = LtoWorker::disabled(Arc::clone(&stats));
        assert!(!worker.is_enabled());
        let id = table.insert(make_pipeline_id, entry_mono(10, LTO_INELIGIBLE, mono_source(5)));
        let compiles = AtomicUsize::new(0);
        let saw_in_flight = AtomicU64::new(0);
        worker
            .upgrade_sync(&table, &stats, id, |_, _| {
                compiles.fetch_add(1, Ordering::AcqRel);
                saw_in_flight.store(stats.lto_in_flight(), Ordering::Release);
                Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(555), |_| {})))
            })
            .expect("sync compile succeeds when worker disabled");
        assert_eq!(compiles.load(Ordering::Acquire), 1);
        assert_eq!(saw_in_flight.load(Ordering::Acquire), 1);
        assert_eq!(stats.lto_in_flight(), 0);
        table
            .with(id, pipeline_id_parts, |e| {
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
                assert_eq!(e.handle.raw().as_raw(), 555);
            })
            .expect("entry present");
        assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn flight_guard_wakes_sync_waiters_on_worker_panic() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let shared = mono_source(99);
        let id_a = table.insert(make_pipeline_id, entry_mono(10, LTO_PENDING, Arc::clone(&shared)));
        let id_b = table.insert(make_pipeline_id, entry_mono(11, LTO_PENDING, Arc::clone(&shared)));

        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let gate = Mutex::new((started_tx, release_rx));
        let worker = Arc::new(LtoWorker::spawn(
            1,
            Arc::clone(&table),
            Arc::clone(&stats),
            move |_, _| {
                let g = gate.lock().unwrap();
                g.0.send(()).unwrap();
                g.1.recv().unwrap();
                panic!("simulated worker panic");
            },
        ));

        let job_a = table
            .with(id_a, pipeline_id_parts, |e| claim_lto(e, id_a, 1))
            .unwrap()
            .expect("a claimable");
        offer_lto(&worker, &table, &stats, job_a);
        started_rx.recv().unwrap();

        let (sync_tx, sync_rx) = channel::<BackendResult<()>>();
        let w = Arc::clone(&worker);
        let t = Arc::clone(&table);
        let s = Arc::clone(&stats);
        let waiter = std::thread::spawn(move || {
            let res = w.upgrade_sync(&t, &s, id_b, |_, _| {
                panic!("sync waiter should attach rather than compile");
            });
            sync_tx.send(res).unwrap();
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while worker.queue.waiter_count(shared.key) < 2 {
            assert!(Instant::now() < deadline, "waiter did not attach");
            std::thread::yield_now();
        }

        release_tx.send(()).unwrap();
        let err = sync_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("waiter must wake on worker panic")
            .expect_err("panic must propagate error");
        assert!(matches!(err, BackendError::Other(ref msg) if msg.contains("panicked")));
        waiter.join().unwrap();
        worker.shutdown();

        assert!(!worker.queue.has_in_flight(shared.key));
        assert_eq!(
            table.with(id_a, pipeline_id_parts, |e| e.lto.load(Ordering::Acquire)),
            Some(LTO_PENDING)
        );
    }

    #[test]
    fn lto_worker_concurrent_shutdown_waits_until_threads_join() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let id = table.insert(make_pipeline_id, entry_mono(10, LTO_QUEUED, mono_source(1)));
        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let worker_done = Arc::new(AtomicBool::new(false));
        let worker_done_in = Arc::clone(&worker_done);
        let gate = Mutex::new((started_tx, release_rx));
        let worker = Arc::new(LtoWorker::spawn(
            1,
            Arc::clone(&table),
            Arc::clone(&stats),
            move |_, _| {
                let g = gate.lock().unwrap();
                g.0.send(()).unwrap();
                g.1.recv().unwrap();
                worker_done_in.store(true, Ordering::Release);
                Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(42), |_| {})))
            },
        ));

        assert_eq!(worker.try_enqueue(job(id, 1)), EnqueueOutcome::Queued);
        started_rx.recv().unwrap();

        let (s1_tx, s1_rx) = channel::<bool>();
        let (s2_tx, s2_rx) = channel::<bool>();
        let w1 = Arc::clone(&worker);
        let d1 = Arc::clone(&worker_done);
        let t1 = std::thread::spawn(move || {
            w1.shutdown();
            s1_tx.send(d1.load(Ordering::Acquire)).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !worker.queue.is_stopped() {
            assert!(Instant::now() < deadline, "first shutdown did not stop queue");
            std::thread::yield_now();
        }
        let w2 = Arc::clone(&worker);
        let d2 = Arc::clone(&worker_done);
        let t2 = std::thread::spawn(move || {
            w2.shutdown();
            s2_tx.send(d2.load(Ordering::Acquire)).unwrap();
        });

        std::thread::sleep(Duration::from_millis(25));
        assert!(s1_rx.try_recv().is_err(), "first shutdown returned early");
        assert!(s2_rx.try_recv().is_err(), "concurrent shutdown returned before thread joined");

        release_tx.send(()).unwrap();
        assert!(s1_rx.recv_timeout(Duration::from_secs(2)).unwrap());
        assert!(s2_rx.recv_timeout(Duration::from_secs(2)).unwrap());
        t1.join().unwrap();
        t2.join().unwrap();
    }

    #[test]
    fn install_lto_releases_mono_source_and_leaves_pending() {
        let table = HandleTable::<PipelineEntry>::new();
        let stats = PipelineStats::default();
        let src = mono_source(5);
        let id = table.insert(make_pipeline_id, entry_mono(100, LTO_PENDING, Arc::clone(&src)));
        stats.lto_pending_enter();
        assert_eq!(Arc::strong_count(&src), 2);
        let destroyed = Arc::new(Mutex::new(Vec::new()));
        assert!(install_lto_with_key(&table, &stats, id, test_pipe(200, destroyed), Some(src.key)).is_ok());
        table
            .with(id, pipeline_id_parts, |e| {
                assert!(e.mono.is_none());
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
                assert_eq!(e.stored.lock().unwrap().as_slice(), &[src.key]);
            })
            .expect("entry present");
        assert_eq!(Arc::strong_count(&src), 1);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn reset_to_pending_counts_only_a_queued_job_and_rolls_back_otherwise() {
        let stats = PipelineStats::default();
        for state in [LTO_PENDING, LTO_INELIGIBLE, LTO_DONE, LTO_FAILED] {
            let s = AtomicU8::new(state);
            reset_state_to_pending(&s, Some(&stats));
            assert_eq!(s.load(Ordering::Acquire), state);
            assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);
        }
        let queued = AtomicU8::new(LTO_QUEUED);
        reset_state_to_pending(&queued, Some(&stats));
        assert_eq!(queued.load(Ordering::Acquire), LTO_PENDING);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 1);
        reset_state_to_pending(&queued, Some(&stats));
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn reset_to_pending_never_leaves_a_phantom_count_under_concurrent_claims() {
        let stats = PipelineStats::default();
        let state = AtomicU8::new(LTO_QUEUED);
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let claimer = scope.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    if try_claim(&state) {
                        stats.lto_pending_leave();
                    }
                }
                if try_claim(&state) {
                    stats.lto_pending_leave();
                }
            });
            for _ in 0..200_000 {
                while state.load(Ordering::Acquire) != LTO_QUEUED {
                    std::hint::spin_loop();
                }
                reset_state_to_pending(&state, Some(&stats));
            }
            done.store(true, Ordering::Release);
            claimer.join().expect("claimer thread");
        });
        let pending = u64::from(state.load(Ordering::Acquire) == LTO_PENDING);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), pending);
    }

    #[test]
    fn finish_without_lto_leaves_pending_only_from_pending() {
        let table = HandleTable::<PipelineEntry>::new();
        let stats = PipelineStats::default();
        let pending = table.insert(make_pipeline_id, entry(100, LTO_PENDING));
        let queued = table.insert(make_pipeline_id, entry(101, LTO_QUEUED));
        stats.lto_pending_enter();
        stats.lto_pending_enter();
        assert!(finish_without_lto(&table, &stats, queued, LTO_FAILED));
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 2);
        assert!(finish_without_lto(&table, &stats, pending, LTO_FAILED));
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn stopped_offer_returns_the_claim_to_pending() {
        let table = HandleTable::<PipelineEntry>::new();
        let stats = Arc::new(PipelineStats::default());
        let src = mono_source(6);
        let id = table.insert(make_pipeline_id, entry_mono(100, LTO_PENDING, src));
        stats.lto_pending_enter();
        let claimed = table
            .with(id, pipeline_id_parts, |e| claim_lto(e, id, 1))
            .flatten()
            .expect("pending entry claims");
        offer_lto(&LtoWorker::disabled(Arc::clone(&stats)), &table, &stats, claimed);
        assert_eq!(
            table.with(id, pipeline_id_parts, |e| e.lto.load(Ordering::Acquire)),
            Some(LTO_PENDING)
        );
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 1);
        assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 0);
        assert_eq!(stats.lto_attached.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn lto_counters_track_claim_attach_swap_and_destroy_while_pending() {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let shared = mono_source(7);
        let ids: Vec<PipelineId> = (0..3)
            .map(|i| {
                stats.lto_pending_enter();
                table.insert(make_pipeline_id, entry_mono(10 + i, LTO_PENDING, Arc::clone(&shared)))
            })
            .collect();
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 3);

        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let gate = Mutex::new((started_tx, release_rx));
        let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |_, _| {
            let g = gate.lock().unwrap();
            g.0.send(()).unwrap();
            g.1.recv().unwrap();
            Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(999), |_| {})))
        });

        let claim = |id: PipelineId| {
            table
                .with(id, pipeline_id_parts, |e| claim_lto(e, id, 1))
                .flatten()
                .expect("pending entry claims")
        };
        offer_lto(&worker, &table, &stats, claim(ids[0]));
        started_rx.recv().unwrap();
        assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 1);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 2);
        offer_lto(&worker, &table, &stats, claim(ids[1]));
        assert_eq!(stats.lto_attached.load(Ordering::Relaxed), 1);
        assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 1);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 1);

        let doomed = table.remove(ids[2], pipeline_id_parts).expect("entry present");
        stats.lto_left_state(doomed.lto.load(Ordering::Acquire));
        drop(doomed);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);

        release_tx.send(()).unwrap();
        worker.shutdown();
        assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 2);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);
        for id in &ids[..2] {
            table
                .with(*id, pipeline_id_parts, |e| {
                    assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
                    assert!(e.mono.is_none());
                })
                .expect("entry present");
        }
        assert_eq!(Arc::strong_count(&shared), 1);
    }

    #[test]
    fn in_flight_counts_claimed_jobs_not_never_bound_fast_linked_pipelines() {
        let stats = PipelineStats::default();
        for _ in 0..5 {
            stats.gfx_fast_linked.fetch_add(1, Ordering::Relaxed);
            stats.lto_pending_enter();
        }
        assert_eq!(stats.lto_in_flight(), 0);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 5);
        for _ in 0..2 {
            stats.lto_pending_leave();
        }
        stats.lto_live_enter();
        stats.lto_live_enter();
        assert_eq!(stats.lto_in_flight(), 2);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 3);
        stats.lto_live_leave(1);
        assert_eq!(stats.lto_in_flight(), 1);
        stats.lto_live_leave(5);
        assert_eq!(stats.lto_in_flight(), 0);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 3);
    }

    fn live_pair(tag: u32) -> (Arc<HandleTable<PipelineEntry>>, Arc<PipelineStats>, UpgradeQueue, [PipelineId; 2]) {
        let table = Arc::new(HandleTable::<PipelineEntry>::new());
        let stats = Arc::new(PipelineStats::default());
        let queue = UpgradeQueue::new();
        queue.bind_stats(Arc::clone(&stats));
        let src = mono_source(tag);
        let ids = [0, 1].map(|i| table.insert(make_pipeline_id, entry_mono(10 + i, LTO_QUEUED, Arc::clone(&src))));
        (table, stats, queue, ids)
    }

    fn enqueue_pair(queue: &UpgradeQueue, ids: [PipelineId; 2], tag: u32) {
        assert_eq!(queue.try_enqueue(ids[0], mono_source(tag), vk::PipelineLayout::null()), EnqueueOutcome::Queued);
        assert_eq!(queue.try_enqueue(ids[1], mono_source(tag), vk::PipelineLayout::null()), EnqueueOutcome::Attached);
        assert_eq!(queue.try_enqueue(ids[1], mono_source(tag), vk::PipelineLayout::null()), EnqueueOutcome::Attached);
    }

    fn run_popped(
        queue: &UpgradeQueue,
        table: &HandleTable<PipelineEntry>,
        stats: &PipelineStats,
        compile: impl FnOnce(&MonoSource, vk::PipelineLayout) -> BackendResult<Arc<OwnedPipeline>>,
    ) -> BackendResult<()> {
        let (key, src, layout) = queue.try_pop().expect("queued flight");
        run_flight(queue, table, stats, key, &src, layout, compile)
    }

    #[test]
    fn in_flight_returns_to_zero_after_a_completed_flight() {
        let (table, stats, queue, ids) = live_pair(31);
        enqueue_pair(&queue, ids, 31);
        assert_eq!(stats.lto_in_flight(), 2);
        let res = run_popped(&queue, &table, &stats, |_, _| {
            Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(900), |_| {})))
        });
        assert!(res.is_ok());
        assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 2);
        assert_eq!(stats.lto_in_flight(), 0);
    }

    #[test]
    fn in_flight_returns_to_zero_after_a_failed_flight() {
        let (table, stats, queue, ids) = live_pair(32);
        enqueue_pair(&queue, ids, 32);
        assert_eq!(stats.lto_in_flight(), 2);
        let res = run_popped(&queue, &table, &stats, |_, _| Err(BackendError::Other("link failed".into())));
        assert!(res.is_err());
        assert_eq!(stats.lto_failed.load(Ordering::Relaxed), 2);
        assert_eq!(stats.lto_in_flight(), 0);
    }

    #[test]
    fn in_flight_returns_to_zero_after_a_canceled_flight() {
        let (table, stats, queue, ids) = live_pair(33);
        enqueue_pair(&queue, ids, 33);
        for id in ids {
            assert!(finish_without_lto(&table, &stats, id, LTO_DONE));
        }
        let res = run_popped(&queue, &table, &stats, |_, _| panic!("a canceled flight must not compile"));
        assert!(res.is_ok());
        assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 0);
        assert_eq!(stats.lto_failed.load(Ordering::Relaxed), 0);
        assert_eq!(stats.lto_in_flight(), 0);
    }

    #[test]
    fn in_flight_returns_to_zero_when_a_waiter_is_destroyed_mid_flight() {
        let (table, stats, queue, ids) = live_pair(34);
        enqueue_pair(&queue, ids, 34);
        let doomed = table.remove(ids[1], pipeline_id_parts).expect("entry present");
        drop(doomed);
        let res = run_popped(&queue, &table, &stats, |_, _| {
            Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(901), |_| {})))
        });
        assert!(res.is_ok());
        assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 1);
        assert_eq!(stats.lto_in_flight(), 0);
    }

    #[test]
    fn in_flight_returns_to_zero_after_a_panicking_compile() {
        let (table, stats, queue, ids) = live_pair(35);
        enqueue_pair(&queue, ids, 35);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = run_popped(&queue, &table, &stats, |_, _| panic!("compile blew up"));
        }));
        assert!(unwound.is_err());
        assert_eq!(stats.lto_in_flight(), 0);
    }

    #[test]
    fn in_flight_returns_to_zero_when_stop_drops_queued_flights() {
        let (table, stats, queue, ids) = live_pair(36);
        enqueue_pair(&queue, ids, 36);
        assert_eq!(stats.lto_in_flight(), 2);
        queue.stop(Some(&table));
        assert_eq!(stats.lto_in_flight(), 0);
    }

    #[test]
    fn in_flight_counts_a_sync_claim_until_its_flight_finishes() {
        let (table, stats, queue, ids) = live_pair(37);
        let src = mono_source(37);
        let layout = vk::PipelineLayout::null();
        assert!(matches!(queue.claim_sync(ids[0], Arc::clone(&src), layout, &table), SyncClaim::Execute { .. }));
        assert!(matches!(queue.claim_sync(ids[0], Arc::clone(&src), layout, &table), SyncClaim::Wait(_)));
        assert!(matches!(queue.claim_sync(ids[1], Arc::clone(&src), layout, &table), SyncClaim::Wait(_)));
        assert_eq!(stats.lto_in_flight(), 2);
        let res = run_flight(&queue, &table, &stats, src.key, &src, layout, |_, _| {
            Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(902), |_| {})))
        });
        assert!(res.is_ok());
        assert_eq!(stats.lto_in_flight(), 0);
    }
}
