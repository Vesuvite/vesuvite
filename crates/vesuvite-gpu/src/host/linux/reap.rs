#[allow(unused_imports)]
use super::*;

type Recycle = (Vec<crate::list::Detached>, Vec<usize>);

static FETCH_FAILED: AtomicU64 = AtomicU64::new(0);

pub(super) struct CardFetchPlan {
    pub(super) spans: Vec<CardFetchSpan>,
    pub(super) unspanned: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) total_bytes: u64,
}

pub(super) struct PlacedCardSpan<T> {
    pub(super) item: T,
    pub(super) addr: usize,
    pub(super) len: usize,
    pub(super) from: usize,
    pub(super) n: usize,
    pub(super) off: u64,
}

pub(super) struct CardFetchLayout<T> {
    pub(super) spans: Vec<PlacedCardSpan<T>>,
    pub(super) unspanned: Vec<(T, usize, usize)>,
    pub(super) total_bytes: u64,
}

pub(super) fn plan_card_fetch_entries<T: Clone>(
    entries: &[(T, usize, usize)],
    is_carded: impl Fn(&T) -> bool,
    span_of: impl Fn(&T, usize, usize) -> Option<(usize, usize)>,
) -> CardFetchLayout<T> {
    let mut layout = CardFetchLayout { spans: Vec::new(), unspanned: Vec::new(), total_bytes: 0 };
    for (item, addr, len) in entries.iter().filter(|(item, _, _)| is_carded(item)) {
        if let Some((from, to)) = span_of(item, *addr, addr.saturating_add(*len))
            && to > from
        {
            let n = to - from;
            layout.spans.push(PlacedCardSpan { item: item.clone(), addr: *addr, len: *len, from, n, off: layout.total_bytes });
            layout.total_bytes += n as u64;
        } else {
            layout.unspanned.push((item.clone(), *addr, *len));
        }
    }
    layout
}

pub(super) fn plan_card_fetch(gpu_writes: &[(Arc<crate::shadow::Shadow>, usize, usize)]) -> CardFetchPlan {
    let layout = plan_card_fetch_entries(
        gpu_writes,
        |sh| sh.carded(),
        |sh, addr, end| sh.card_span(addr, end).map(|span| (span.from as usize, span.to as usize)),
    );
    CardFetchPlan {
        spans: layout
            .spans
            .into_iter()
            .map(|p| CardFetchSpan { shadow: p.item, addr: p.addr, len: p.len, from: p.from, n: p.n, off: p.off })
            .collect(),
        unspanned: layout.unspanned,
        total_bytes: layout.total_bytes,
    }
}

pub(super) fn domain_completed(
    fence_val: u64,
    line: u8,
    serial: u64,
    completed_serials: [u64; 3],
    done: u64,
    domain: QueueDomainState,
) -> bool {
    if fence_val == 0 && serial == 0 {
        return true;
    }
    if fence_val > 0 && fence_val <= domain.enqueued && fence_val > domain.processed {
        return false;
    }
    if serial > 0 {
        completed_serials.get(line as usize).copied().unwrap_or(0) >= serial
    } else {
        fence_val <= done || (fence_val > 0 && fence_val >= domain.failed_from)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn flight_completed_fields(
    fence_val: u64,
    line: u8,
    serial: u64,
    copy_fence_value: u64,
    copy_line: u8,
    copy_serial: u64,
    completed_serials: [u64; 3],
    gfx_done: u64,
    copy_done: u64,
    domain: WorkerDomainState,
) -> bool {
    domain_completed(fence_val, line, serial, completed_serials, gfx_done, domain.gfx)
        && domain_completed(copy_fence_value, copy_line, copy_serial, completed_serials, copy_done, domain.copy)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn staging_fences_retired(
    fence_val: u64,
    line: u8,
    serial: u64,
    copy_fence_value: u64,
    copy_line: u8,
    copy_serial: u64,
    completed_serials: [u64; 3],
    gfx_done: u64,
    copy_done: u64,
    domain: WorkerDomainState,
) -> bool {
    let gfx_retired = if fence_val == 0 && serial == 0 {
        true
    } else if fence_val > 0
        && fence_val >= domain.gfx.failed_from
        && fence_val <= domain.gfx.processed
    {
        true
    } else {
        let fence_ok = fence_val == 0 || gfx_done >= fence_val;
        let serial_ok = serial == 0
            || completed_serials.get(line as usize).copied().unwrap_or(0) >= serial;
        fence_ok && serial_ok
    };
    let copy_retired = if copy_fence_value == 0 && copy_serial == 0 {
        true
    } else if copy_fence_value > 0
        && copy_fence_value >= domain.copy.failed_from
        && copy_fence_value <= domain.copy.processed
    {
        true
    } else {
        let fence_ok = copy_fence_value == 0 || copy_done >= copy_fence_value;
        let serial_ok = copy_serial == 0
            || completed_serials.get(copy_line as usize).copied().unwrap_or(0) >= copy_serial;
        fence_ok && serial_ok
    };
    gfx_retired && copy_retired
}

pub(super) fn drain_ready_domain(
    q: &mut InFlightQueue,
    completed_serials: [u64; 3],
    gfx_done: u64,
    copy_done: u64,
    domain: WorkerDomainState,
) -> (Vec<InFlightSubmit>, Vec<(usize, u64)>) {
    let mut out = Vec::new();
    while q.entries.front().is_some_and(|e| {
        flight_completed_fields(
            e.fence_val,
            e.line,
            e.serial,
            e.copy_fence_value,
            e.copy_line,
            e.copy_serial,
            completed_serials,
            gfx_done,
            copy_done,
            domain,
        )
    }) {
        if let Some(entry) = q.entries.pop_front() {
            out.push(entry);
        }
    }
    if out.is_empty() {
        let stray = if !q.reaping && !q.reaping_signals.is_empty() {
            std::mem::take(&mut q.reaping_signals)
        } else {
            Vec::new()
        };
        return (out, stray);
    }
    q.reaping = true;
    q.reaping_writes.clear();
    for e in &mut out {
        q.reaping_writes.extend_from_slice(&e.writes);
        if !e.access.is_built() {
            e.build_access();
        }
    }
    let mut reaping_access = out[0].access.take_index();
    for e in &mut out[1..] {
        reaping_access.merge_from(e.access.take_index());
    }
    q.reaping_ranges = reaping_access;
    (out, Vec::new())
}

#[cfg(test)]
pub(super) fn drain_ready(q: &mut InFlightQueue, done: u64) -> (Vec<InFlightSubmit>, Vec<(usize, u64)>) {
    drain_ready_domain(q, [0; 3], done, 0, WorkerDomainState::idle())
}

pub(super) fn drain_trailing_signals(in_flight: &Mutex<InFlightQueue>, mut set: impl FnMut(usize, u64)) -> bool {
    let mut had_trailing = false;
    loop {
        let trailing = {
            let mut q = in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if q.reaping_signals.is_empty() {
                q.reaping = false;
                q.reaping_writes.clear();
                q.reaping_ranges.clear();
                return had_trailing;
            }
            std::mem::take(&mut q.reaping_signals)
        };
        had_trailing = true;
        for (fence, value) in trailing {
            set(fence, value);
        }
    }
}

pub(super) fn retire_ready(
    in_flight: &Mutex<InFlightQueue>,
    ready: Vec<InFlightSubmit>,
    mut finish: impl FnMut(&mut InFlightSubmit),
    mut set: impl FnMut(usize, u64),
    mut retired: impl FnMut(u64, u64),
) -> (Vec<Recycle>, bool) {
    let mut recycles = Vec::new();
    let mut should_poke = false;
    for mut entry in ready {
        let had_writes = !entry.writes.is_empty();
        finish(&mut entry);
        let signals = std::mem::take(&mut entry.signals);
        if !signals.is_empty() || had_writes {
            should_poke = true;
        }
        for (fence, value) in signals {
            set(fence, value);
        }
        retired(entry.fence_val, entry.submission);
        if let Some(detached) = entry.detached.take() {
            recycles.push(detached);
        }
    }
    should_poke |= drain_trailing_signals(in_flight, set);
    (recycles, should_poke)
}

/// The rectangle a texture read-back copied, laid out the same in its staging buffer and in the title's footprint but for the row pitch: `y_rows` rows of `row_bytes` at `x_bytes` from row `y_start`, in `z_slices` slices from `z_start`, slices `slice_rows` rows apart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BackRows {
    pub(crate) x_bytes: usize,
    pub(crate) row_bytes: usize,
    pub(crate) y_start: usize,
    pub(crate) y_rows: usize,
    pub(crate) z_start: usize,
    pub(crate) z_slices: usize,
    pub(crate) slice_rows: usize,
    pub(crate) src_pitch: usize,
    pub(crate) dst_pitch: usize,
}

impl BackRows {
    /// `rows` whole rows of `row` bytes from the start, staged at the 256-byte pitch and landing at `dst_pitch`.
    #[cfg(test)]
    pub(crate) fn lines(row: usize, rows: usize, dst_pitch: usize) -> Self {
        let src_pitch = row.next_multiple_of(256);
        BackRows { row_bytes: row, y_rows: rows, z_slices: 1, slice_rows: rows, src_pitch, dst_pitch, ..Self::default() }
    }

    fn is_empty(&self) -> bool {
        self.row_bytes == 0 || self.y_rows == 0 || self.z_slices == 0
    }

    fn offset(&self, pitch: usize, z: usize, y: usize) -> usize {
        z.saturating_mul(self.slice_rows).saturating_add(y).saturating_mul(pitch).saturating_add(self.x_bytes)
    }

    /// The title bytes it lands, `dst` its footprint's first: from its first row's first byte to its last row's end, empty at `dst` if it has none.
    pub(crate) fn title_range(&self, dst: usize) -> (usize, usize) {
        if self.is_empty() {
            return (dst, dst);
        }
        let first = self.offset(self.dst_pitch, self.z_start, self.y_start);
        let last = self.offset(self.dst_pitch, self.z_start + self.z_slices - 1, self.y_start + self.y_rows - 1);
        (dst.saturating_add(first), dst.saturating_add(last).saturating_add(self.row_bytes))
    }

    /// The bytes it copies.
    pub(crate) fn bytes(&self) -> usize {
        self.row_bytes.saturating_mul(self.y_rows).saturating_mul(self.z_slices)
    }

    /// Calls `run(staging offset, footprint offset, len)` for each of its rows in order, rows that follow on from each other on both sides joined into one run.
    pub(crate) fn runs(&self, mut run: impl FnMut(usize, usize, usize)) {
        if self.is_empty() {
            return;
        }
        let mut open: Option<(usize, usize, usize)> = None;
        for z in self.z_start..self.z_start + self.z_slices {
            for y in self.y_start..self.y_start + self.y_rows {
                let (src, dst) = (self.offset(self.src_pitch, z, y), self.offset(self.dst_pitch, z, y));
                if let Some((s, d, n)) = open.as_mut()
                    && *s + *n == src
                    && *d + *n == dst
                {
                    *n += self.row_bytes;
                    continue;
                }
                if let Some((s, d, n)) = open.replace((src, dst, self.row_bytes)) {
                    run(s, d, n);
                }
            }
        }
        if let Some((s, d, n)) = open {
            run(s, d, n);
        }
    }
}

/// Lands read-back `rows` from its staging buffer into the title footprint at `dst`: `copy_row(staging offset, title address, len)` per run of rows; the title span it covers.
pub(super) fn land_back_rows<F: FnMut(usize, usize, usize)>(dst: usize, rows: BackRows, mut copy_row: F) -> usize {
    let (lo, hi) = rows.title_range(dst);
    rows.runs(|src, at, n| copy_row(src, dst.saturating_add(at), n));
    hi - lo
}

fn set_fence(fence: usize, value: u64) {
    crate::fence::set(fence as crate::object::This, value);
}

#[cfg(test)]
pub(super) fn pop_retired_cmds<H>(
    retired: &mut VecDeque<(u64, CmdListHandle, Vec<H>)>,
    done: u64,
) -> (Vec<CmdListHandle>, Vec<Vec<H>>) {
    let mut cmds = Vec::new();
    let mut held = Vec::new();
    while retired.front().is_some_and(|(v, _, _)| *v <= done) {
        if let Some((_, cmd, items)) = retired.pop_front() {
            cmds.push(cmd);
            if !items.is_empty() {
                held.push(items);
            }
        }
    }
    (cmds, held)
}

pub(super) fn pop_retired_cmds_domain<H>(
    retired: &mut VecDeque<RetiredCmdEntry<H>>,
    completed_serials: [u64; 3],
    done: u64,
    domain: QueueDomainState,
) -> (Vec<CmdListHandle>, Vec<Vec<H>>, usize) {
    let mut cmds = Vec::new();
    let mut held = Vec::new();
    let mut popped = 0usize;
    while retired.front().is_some_and(|e| {
        domain_completed(
            e.submitted.fence_val,
            e.submitted.line,
            e.submitted.serial,
            completed_serials,
            done,
            domain,
        )
    }) {
        if let Some(entry) = retired.pop_front() {
            popped += 1;
            cmds.push(entry.cmd);
            if !entry.held.is_empty() {
                held.push(entry.held);
            }
        }
    }
    (cmds, held, popped)
}

impl Host {
    pub(crate) fn sweep_retired(&self) {
        if self.is_shutting_down() {
            return;
        }
        let domain = self.submit_worker_domain_state();
        let completed_serials = self.backend.completed_values();
        let done = self.completed_fence_value();
        let copy_done = self.backend.fence_completed_value(self.copy_fence);
        let (drop_cmds, drop_held) = {
            let mut cmds = self.retired_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            let (drop_cmds, drop_held, popped) =
                pop_retired_cmds_domain(&mut cmds.entries, completed_serials, done, domain.gfx);
            if popped > 0 {
                self.retired_pending.fetch_sub(popped, Ordering::AcqRel);
            }
            (drop_cmds, drop_held)
        };
        let (drop_copy_cmds, drop_copy_held) = {
            let mut copy_cmds = self.retired_copy_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            let (drop_copy_cmds, drop_copy_held, popped) =
                pop_retired_cmds_domain(&mut copy_cmds.entries, completed_serials, copy_done, domain.copy);
            if popped > 0 {
                self.retired_pending.fetch_sub(popped, Ordering::AcqRel);
            }
            (drop_copy_cmds, drop_copy_held)
        };
        for cmd in drop_cmds {
            self.release_helper_list(QueueKind::Graphics, cmd);
        }
        for cmd in drop_copy_cmds {
            self.release_helper_list(QueueKind::Copy, cmd);
        }
        drop(drop_held);
        drop(drop_copy_held);
        crate::reclaim::release(crate::reclaim::HOST.reap(self.backend.completed_values()).ready);
        self.poll_quarantined_micro_capture_staging();
        self.drain_deferred_probe_pipelines();
    }

    pub(super) fn mark_confirmed_device_lost(&self) {
        let mut ret = self.micro_capture.lock_retirement();
        ret.confirmed_device_lost = true;
    }

    fn has_non_device_loss_worker_error(&self, already_confirmed_lost: bool) -> bool {
        if already_confirmed_lost {
            return false;
        }
        let Some(worker) = self.submit_worker.get() else {
            return false;
        };
        if !self.terminal_failed_hint.load(Ordering::Acquire) {
            return false;
        }
        let gfx_res = worker.flush_gfx_upto(u64::MAX);
        let copy_res = worker.flush_copy_upto(u64::MAX);
        let saw_true_lost = matches!(gfx_res, Err(vesuvite_gpu_abi::BackendError::DeviceLost(_)))
            || matches!(copy_res, Err(vesuvite_gpu_abi::BackendError::DeviceLost(_)))
            || self.backend.device_removed_reason().is_some();
        let saw_non_lost = matches!(gfx_res, Err(vesuvite_gpu_abi::BackendError::Other(_)))
            || matches!(copy_res, Err(vesuvite_gpu_abi::BackendError::Other(_)));
        saw_non_lost && !saw_true_lost
    }

    fn confirmed_device_lost_under_retirement(&self, ret: &mut micro_capture::RetirementState) -> bool {
        if ret.confirmed_device_lost {
            return true;
        }
        let lost = self.backend.device_removed_reason().is_some()
            || (self.hang_latch.lost_latched() && !self.has_non_device_loss_worker_error(false));
        if lost {
            ret.confirmed_device_lost = true;
        }
        lost
    }

    pub(super) fn confirmed_device_lost(&self) -> bool {
        let mut ret = self.micro_capture.lock_retirement();
        if ret.shutdown_drained {
            return ret.confirmed_device_lost;
        }
        self.confirmed_device_lost_under_retirement(&mut ret)
    }

    pub(super) fn probe_fence_retired(&self, fence_val: u64, line: u8, serial: u64) -> bool {
        if self.confirmed_device_lost() {
            return true;
        }
        staging_fences_retired(
            fence_val,
            line,
            serial,
            0,
            0,
            0,
            self.backend.completed_values(),
            self.completed_fence_value(),
            0,
            self.submit_worker_domain_state(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn retire_or_quarantine_staging_leases(
        &self,
        fence_val: u64,
        line: u8,
        serial: u64,
        copy_fence_value: u64,
        copy_line: u8,
        copy_serial: u64,
        leases: Vec<Arc<micro_capture::StagingLease>>,
    ) {
        if leases.is_empty() {
            return;
        }
        let mut ret = self.micro_capture.lock_retirement();
        if ret.shutdown_drained {
            for lease in &leases {
                lease.disarm_gpu_destroy();
            }
            drop(ret);
            drop(leases);
            return;
        }
        let confirmed_lost = self.confirmed_device_lost_under_retirement(&mut ret);
        let retired = confirmed_lost
            || staging_fences_retired(
                fence_val,
                line,
                serial,
                copy_fence_value,
                copy_line,
                copy_serial,
                self.backend.completed_values(),
                self.completed_fence_value(),
                self.backend.fence_completed_value(self.copy_fence),
                self.submit_worker_domain_state(),
            );
        if retired {
            for lease in leases {
                if let Some(owned) = Arc::into_inner(lease) {
                    owned.retire_gpu_under_retirement_lock(&mut ret);
                }
            }
        } else {
            ret.quarantined.push(micro_capture::QuarantinedStaging {
                fence_val,
                line,
                serial,
                copy_fence_value,
                copy_line,
                copy_serial,
                leases,
            });
            self.micro_capture.set_quarantined_count(ret.quarantined.len());
        }
    }

    pub(super) fn poll_quarantined_micro_capture_staging(&self) {
        self.micro_capture.trim_idle_staging(self.backend);
        if self.micro_capture.quarantined_count() == 0 {
            return;
        }
        let mut ret = self.micro_capture.lock_retirement();
        if ret.shutdown_drained || ret.quarantined.is_empty() {
            self.micro_capture.set_quarantined_count(ret.quarantined.len());
            return;
        }
        let confirmed_lost = self.confirmed_device_lost_under_retirement(&mut ret);
        let (domain, completed_serials, gfx_done, copy_done) = if confirmed_lost {
            (WorkerDomainState::idle(), [0; 3], 0, 0)
        } else {
            (
                self.submit_worker_domain_state(),
                self.backend.completed_values(),
                self.completed_fence_value(),
                self.backend.fence_completed_value(self.copy_fence),
            )
        };
        let mut idx = 0usize;
        while idx < ret.quarantined.len() {
            let ready = confirmed_lost || {
                let q = &ret.quarantined[idx];
                staging_fences_retired(
                    q.fence_val,
                    q.line,
                    q.serial,
                    q.copy_fence_value,
                    q.copy_line,
                    q.copy_serial,
                    completed_serials,
                    gfx_done,
                    copy_done,
                    domain,
                )
            };
            if ready {
                let q = ret.quarantined.swap_remove(idx);
                for lease in q.leases {
                    if let Some(owned) = Arc::into_inner(lease) {
                        owned.retire_gpu_under_retirement_lock(&mut ret);
                    }
                }
            } else {
                idx += 1;
            }
        }
        self.micro_capture.set_quarantined_count(ret.quarantined.len());
    }

    pub(super) fn finalize_micro_capture_shutdown(&self, confirmed_lost_hint: bool) {
        let mut ret = self.micro_capture.wait_backend_ops_idle_locked();
        if ret.shutdown_drained {
            return;
        }
        if confirmed_lost_hint {
            ret.confirmed_device_lost = true;
        }
        if !ret.quarantined.is_empty() {
            let confirmed_lost = self.confirmed_device_lost_under_retirement(&mut ret);
            let (domain, completed_serials, gfx_done, copy_done) = if confirmed_lost {
                (WorkerDomainState::idle(), [0; 3], 0, 0)
            } else {
                (
                    self.submit_worker_domain_state(),
                    self.backend.completed_values(),
                    self.completed_fence_value(),
                    self.backend.fence_completed_value(self.copy_fence),
                )
            };
            let quarantined: Vec<_> = ret.quarantined.drain(..).collect();
            for q in quarantined {
                let ready = confirmed_lost
                    || staging_fences_retired(
                        q.fence_val,
                        q.line,
                        q.serial,
                        q.copy_fence_value,
                        q.copy_line,
                        q.copy_serial,
                        completed_serials,
                        gfx_done,
                        copy_done,
                        domain,
                    );
                for lease in q.leases {
                    if ready {
                        if let Some(owned) = Arc::into_inner(lease) {
                            owned.retire_gpu_under_retirement_lock(&mut ret);
                        }
                    } else {
                        lease.disarm_gpu_destroy();
                    }
                }
            }
            self.micro_capture.set_quarantined_count(0);
        }
        self.micro_capture.destroy_idle_staging_locked(&mut ret);
        self.micro_capture.destroy_probes_locked(self.backend, &mut ret);
        ret.shutdown_drained = true;
    }

    pub(super) fn finalize_micro_capture_on_drop(&self) {
        self.finalize_micro_capture_shutdown(false);
    }

    pub(crate) fn completed_fence_value(&self) -> u64 {
        self.backend.fence_completed_value(self.fence)
    }

    pub(crate) fn edges_landed(&self, edges: [u64; 2]) -> bool {
        let gfx_ok = if edges[0] == 0 || self.reaped_fence.load(Ordering::Acquire) >= edges[0] {
            true
        } else if self.completed_fence_value() < edges[0] {
            false
        } else {
            let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            !q.reaping
                && !q.entries.iter().any(|e| e.fence_val <= edges[0])
                && !q.staged_retiring.iter().any(|s| s.submitted.fence_val <= edges[0])
        };
        let compute_ok = edges[1] == 0 || self.backend.completed_values()[1] >= edges[1];
        gfx_ok && compute_ok
    }

    pub(crate) fn wait_fence(&self, value: u64) -> bool {
        self.wait_fence_lists(value, &[])
    }

    pub(super) fn wait_fence_raw(&self, value: u64) -> bool {
        self.wait_fence_lists(value, &[])
    }

    pub(crate) fn wait_idle(&self) {
        PROF_WAIT_IDLE_CNT.fetch_add(1, Ordering::Relaxed);
        let wt = Instant::now();
        self.flush_submit_worker();
        let cv = self.copy_fence_value.load(Ordering::Acquire);
        if cv > 0 {
            self.wait_copy_fence(cv);
        }
        let v = self.fence_value.load(Ordering::Acquire);
        if v > 0 {
            self.wait_fence_raw(v);
        }
        self.reap_in_flight();
        PROF_WAIT_IDLE_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    pub(super) fn wait_reaped(&self, value: u64) -> bool {
        if value == 0 || self.reaped_fence.load(Ordering::Acquire) >= value {
            return true;
        }
        let ok = self.wait_fence_raw(value);
        self.reap_in_flight();
        ok
    }

    pub(crate) fn reap_in_flight(&self) {
        let (recycles, should_poke) = {
            let guard = self.reap_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.reap_locked(&guard)
        };
        for (d, o) in recycles {
            crate::list::recycle(d, &o);
        }
        crate::uploadheld::after_reap(&*self.backend, self.reaped_fence.load(Ordering::Acquire));
        if should_poke {
            poke_late_helper();
        }
    }

    pub(super) fn try_reap_in_flight(&self) {
        let result = if let Ok(guard) = self.reap_lock.try_lock() {
            Some(self.reap_locked(&guard))
        } else {
            None
        };
        if let Some((recycles, should_poke)) = result {
            for (d, o) in recycles {
                crate::list::recycle(d, &o);
            }
            crate::uploadheld::after_reap(&*self.backend, self.reaped_fence.load(Ordering::Acquire));
            if should_poke {
                poke_late_helper();
            }
        }
    }

    pub(super) fn oldest_in_flight_above(&self, limit: usize) -> Option<u64> {
        let q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if q.entries.len() >= limit {
            q.entries.front().map(|e| e.fence_val)
        } else {
            None
        }
    }

    pub(super) fn publish_in_flight(&self, mut flight: InFlightSubmit) -> bool {
        flight.build_access();
        let late = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if q.closed {
                Some(flight)
            } else {
                q.entries.push_back(flight);
                self.in_flight_notify.notify_one();
                None
            }
        };
        if let Some(flight) = late {
            self.release_shutdown_flight(flight);
            return false;
        }
        true
    }

    pub(super) fn push_staged_retiring(&self, submitted: SubmittedFence, batch: StagedBatch) {
        if batch.cmds.is_empty() && batch.access.is_empty() {
            drop(batch.live);
            return;
        }
        let late = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if q.closed {
                Some(batch)
            } else {
                let fence_val = submitted.fence_val;
                let item = StagedRetiring { submitted, batch, clearing: false };
                if q.staged_retiring.back().is_none_or(|e| e.submitted.fence_val <= fence_val) {
                    q.staged_retiring.push_back(item);
                } else {
                    let pos = q.staged_retiring.partition_point(|e| e.submitted.fence_val <= fence_val);
                    q.staged_retiring.insert(pos, item);
                }
                self.in_flight_notify.notify_one();
                None
            }
        };
        if let Some(mut late) = late {
            late.access.drain_pending_writes();
            drop(late);
        }
    }

    fn release_staged_batch(&self, batch: StagedBatch) {
        for item in batch.cmds {
            self.release_helper_list(QueueKind::Graphics, item.cmd);
            drop(item.held);
        }
        drop(batch.live);
    }

    pub(super) fn release_shutdown_flight(&self, mut entry: InFlightSubmit) {
        let fence_val = entry.fence_val;
        let line = entry.line;
        let serial = entry.serial;
        let copy_fence_value = entry.copy_fence_value;
        let copy_line = entry.copy_line;
        let copy_serial = entry.copy_serial;
        let submission = entry.submission;
        let micro_captures = std::mem::take(&mut entry.micro_captures);
        let mut leases = std::mem::take(&mut entry.micro_capture_leases);
        let probes = std::mem::take(&mut entry.probe_captures);
        if !probes.is_empty() && self.probe_fence_retired(fence_val, line, serial) {
            self.micro_capture.cancel_probes(&probes);
        }
        for mut cap in micro_captures {
            cap.cancel_on_flight_failed();
            if let Some(lease) = cap.staging.take()
                && !leases.iter().any(|existing| Arc::ptr_eq(existing, &lease))
            {
                leases.push(lease);
            }
        }
        if let Some(cf) = entry.card_fetch.take() {
            for s in &cf.spans {
                s.shadow.copy_back_done(&[(s.addr, s.addr.saturating_add(s.len))]);
            }
            for (sh, addr, len) in &cf.unspanned {
                sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
            }
        }
        drain_failed_flight_state(
            &mut entry,
            set_fence,
            |sh, addr, len| sh.copy_back_done(&[(addr, addr.saturating_add(len))]),
        );
        entry.access.drain_pending_writes();
        drop(entry);
        if !leases.is_empty() {
            #[cfg(test)]
            test_gate::pause(test_gate::Site::BeforeReleaseShutdownRetirement);
            self.retire_or_quarantine_staging_leases(
                fence_val,
                line,
                serial,
                copy_fence_value,
                copy_line,
                copy_serial,
                leases,
            );
        }
        if fence_val > 0 {
            self.reaped_fence.fetch_max(fence_val, Ordering::Release);
        }
        if submission > 0 {
            FINISHED.fetch_max(submission, Ordering::Release);
        }
    }

    pub(super) fn notify_reaper(&self) {
        let _q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        self.in_flight_notify.notify_all();
    }

    pub(super) fn release_on_device_lost(&self) {
        let guard = self.reap_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.release_on_device_lost_locked(&guard);
    }

    pub(super) fn drain_for_shutdown(&self, reap_host_epoch: bool) {
        let guard = self.reap_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_all_in_flight_locked(&guard, reap_host_epoch, true);
        drop(guard);
        crate::reclaim::shutdown_drop_worker();
    }

    pub(super) fn release_on_device_lost_locked(&self, _reap_guard: &std::sync::MutexGuard<'_, ()>) {
        self.drain_all_in_flight_locked(_reap_guard, !self.is_shutting_down(), true);
    }

    fn drain_all_in_flight_locked(
        &self,
        _reap_guard: &std::sync::MutexGuard<'_, ()>,
        reap_host_epoch: bool,
        close_queues: bool,
    ) {
        if let Some(worker) = self.submit_worker.get() {
            worker.flush_all();
        }
        let (entries, staged_retiring, reaping_signals) = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if close_queues {
                q.closed = true;
            }
            q.reaping = false;
            q.reaping_writes.clear();
            q.reaping_ranges.clear();
            (
                q.entries.drain(..).collect::<Vec<_>>(),
                q.staged_retiring.drain(..).collect::<Vec<_>>(),
                std::mem::take(&mut q.reaping_signals),
            )
        };
        let retired_cmds: Vec<_> = {
            let mut cmds = self.retired_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            if close_queues {
                cmds.closed = true;
            }
            let drained: Vec<_> = cmds.entries.drain(..).collect();
            if !drained.is_empty() {
                self.retired_pending.fetch_sub(drained.len(), Ordering::AcqRel);
            }
            drained
        };
        let retired_copy_cmds: Vec<_> = {
            let mut copy_cmds = self.retired_copy_cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            if close_queues {
                copy_cmds.closed = true;
            }
            let drained: Vec<_> = copy_cmds.entries.drain(..).collect();
            if !drained.is_empty() {
                self.retired_pending.fetch_sub(drained.len(), Ordering::AcqRel);
            }
            drained
        };
        for entry in entries {
            self.release_shutdown_flight(entry);
        }
        for mut item in staged_retiring {
            item.batch.access.drain_pending_writes();
            if reap_host_epoch {
                for c in item.batch.cmds {
                    self.backend.destroy_cmd_list(c.cmd);
                    drop(c.held);
                }
            }
            drop(item.batch.live);
        }
        for (fence, value) in reaping_signals {
            set_fence(fence, value);
        }
        drop(retired_cmds);
        drop(retired_copy_cmds);
        if reap_host_epoch {
            crate::reclaim::release(crate::reclaim::HOST.reap(self.backend.completed_values()).ready);
        }
        self.poll_quarantined_micro_capture_staging();
        self.notify_reaper();
    }

    pub(super) fn reap_locked(&self, _reap_guard: &std::sync::MutexGuard<'_, ()>) -> (Vec<Recycle>, bool) {
        if self.is_shutting_down() {
            return (Vec::new(), false);
        }
        if self.hang_latch.lost_latched() {
            self.release_on_device_lost_locked(_reap_guard);
            return (Vec::new(), false);
        }
        let domain = self.submit_worker_domain_state();
        let completed_serials = self.backend.completed_values();
        let done = self.completed_fence_value();
        let copy_done = self.backend.fence_completed_value(self.copy_fence);
        let (staged_ready, staged_writes, mut ready, mut stray_signals) = {
            let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let mut count = 0usize;
            let mut writes = Vec::new();
            for item in &mut q.staged_retiring {
                if domain_completed(
                    item.submitted.fence_val,
                    item.submitted.line,
                    item.submitted.serial,
                    completed_serials,
                    done,
                    domain.gfx,
                ) {
                    item.clearing = true;
                    count += 1;
                    writes.extend_from_slice(item.batch.access.raw_gpu_writes());
                } else {
                    break;
                }
            }
            if count == 0 {
                let (ready, stray) = drain_ready_domain(&mut q, completed_serials, done, copy_done, domain);
                (0, Vec::new(), ready, stray)
            } else {
                (count, writes, Vec::new(), Vec::new())
            }
        };
        if staged_ready > 0 {
            for (sh, addr, len) in staged_writes {
                sh.copy_back_done(&[(addr, addr.saturating_add(len))]);
            }
            let staged_popped = {
                let mut q = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                let mut popped = Vec::with_capacity(staged_ready);
                let mut max_staged_fence = 0u64;
                let mut idx = 0usize;
                while idx < q.staged_retiring.len() {
                    if q.staged_retiring[idx].clearing {
                        if let Some(item) = q.staged_retiring.remove(idx) {
                            max_staged_fence = max_staged_fence.max(item.submitted.fence_val);
                            popped.push(item);
                        }
                    } else {
                        idx += 1;
                    }
                }
                if max_staged_fence > 0
                    && q.entries.front().is_none_or(|e| e.fence_val > max_staged_fence)
                    && q.staged_retiring.front().is_none_or(|e| e.submitted.fence_val > max_staged_fence)
                {
                    self.reaped_fence.fetch_max(max_staged_fence, Ordering::Release);
                }
                let drained = drain_ready_domain(&mut q, completed_serials, done, copy_done, domain);
                ready = drained.0;
                stray_signals = drained.1;
                popped
            };
            for item in staged_popped {
                self.release_staged_batch(item.batch);
            }
        }
        let mut recycles = Vec::new();
        let mut should_poke = false;
        let landed = staged_ready > 0 || !ready.is_empty() || !stray_signals.is_empty();
        if !ready.is_empty() {
            let failed_gfx_from = domain.gfx.failed_from;
            let failed_copy_from = domain.copy.failed_from;
            (recycles, should_poke) = retire_ready(
                &self.in_flight,
                ready,
                |entry| {
                    let failed = (entry.fence_val > 0 && entry.fence_val >= failed_gfx_from)
                        || (entry.copy_fence_value > 0 && entry.copy_fence_value >= failed_copy_from);
                    if failed {
                        self.finish_failed_entry_work(entry);
                    } else {
                        self.finish_entry_work(entry);
                    }
                },
                set_fence,
                |fence_val, submission| {
                    self.reaped_fence.fetch_max(fence_val, Ordering::Release);
                    FINISHED.fetch_max(submission, Ordering::Release);
                    if let Some(war) = super::war_diag::war() {
                        war.retire_upto(submission);
                    }
                },
            );
        } else if !stray_signals.is_empty() {
            should_poke = true;
            for (fence, value) in stray_signals {
                set_fence(fence, value);
            }
        }
        if landed {
            should_poke |= crate::queue::landed();
        }
        self.sweep_retired();
        (recycles, should_poke)
    }

    fn diag_backs_landing(&self, snap: DiagBackSnap, submission: u64, span: usize) {
        let mut now = vec![0u8; snap.bytes.len()];
        let readable = read_title(snap.dst as *const u8, &mut now);
        let title_changed = readable && now != snap.bytes;
        let frame_lag = self.present_seq.load(Ordering::Acquire).saturating_sub(snap.present_seq);
        tracing::info!(
            submission,
            dst = snap.dst,
            span,
            snap_bytes = snap.bytes.len(),
            readable,
            title_changed,
            shadowed = crate::shadow::find(snap.dst as u64, span as u64).is_some(),
            heapfed = crate::heapfeed::holds(snap.dst as u64, span as u64),
            region_owned = crate::regions::owned(snap.dst, span),
            frame_lag,
            "diag-backs: landing"
        );
    }

    pub(super) fn record_card_fetch(&self, flight: &mut InFlightSubmit) {
        flight.card_fetch = None;
        let plan = plan_card_fetch(&flight.gpu_writes);
        if plan.spans.is_empty() {
            return;
        }
        let total = plan.total_bytes;
        let Some(rb) = self.read_back_buffer(MemoryPool::Upload, total) else {
            FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                submission = flight.submission,
                total,
                spans = plan.spans.len(),
                "card fetch: readback buffer allocation failed"
            );
            return;
        };
        let cmd = match self.acquire_helper_list(QueueKind::Graphics) {
            Ok(cmd) => cmd,
            Err(e) => {
                FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
                tracing::error!(
                    submission = flight.submission,
                    total,
                    error = ?e,
                    "card fetch: command list creation failed"
                );
                self.backend.destroy_buffer(rb);
                return;
            }
        };
        crate::cardzones::layer_on(crate::cardzones::queue_of(QueueKind::Graphics), cmd, false, "layer: card fetch of the copies the card wrote");
        crate::barriers::wait_cmd(cmd, crate::barriers::Wait::CopyBefore);
        let mut batcher = CopyRegionBatcher::new();
        let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
            self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
        };
        for s in &plan.spans {
            batcher.push(
                rb,
                s.shadow.buffer,
                CopyBufferRegion { dst_offset: s.off, src_offset: s.from as u64, size: s.n as u64 },
                &mut emit,
            );
        }
        batcher.flush(&mut emit);
        crate::cardzones::layer_close(cmd);
        if let Err(e) = self.backend.close_cmd_list(cmd) {
            FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                submission = flight.submission,
                total,
                error = ?e,
                "card fetch: command list close failed"
            );
            self.release_helper_list(QueueKind::Graphics, cmd);
            self.backend.destroy_buffer(rb);
            return;
        }
        if vk_stats_on() {
            COPY_STAT_CARD_FETCH_CNT.fetch_add(plan.spans.len() as u64, Ordering::Relaxed);
            COPY_STAT_CARD_FETCH_BYTES.fetch_add(total, Ordering::Relaxed);
        }
        flight.card_fetch =
            Some(CardFetch { cmd, rb, spans: plan.spans, unspanned: plan.unspanned, fetched_after: 0 });
    }

    pub(super) fn discard_card_fetch(&self, flight: &mut InFlightSubmit, retire_at: Option<SubmittedFence>) {
        if let Some(cf) = flight.card_fetch.take() {
            if let Some(s) = retire_at {
                self.retire_cmds_tracked(s, &[cf.cmd]);
            } else {
                self.release_helper_list(QueueKind::Graphics, cf.cmd);
            }
            self.retire_buffer(cf.rb);
        }
    }

    fn land_card_fetch(&self, cf: CardFetch) {
        if let Some(ptr) = self.backend.buffer_mapped_ptr(cf.rb) {
            let mut title = Vec::new();
            for s in &cf.spans {
                // SAFETY: rb is mapped for the plan's total bytes and the flight's fence has completed.
                let gpu = unsafe { std::slice::from_raw_parts(ptr.add(s.off as usize), s.n) };
                s.shadow.card_merge_relay(s.from, gpu, cf.fetched_after, &mut title);
                s.shadow.copy_back_done(&[(s.addr, s.addr.saturating_add(s.len))]);
            }
        } else {
            FETCH_FAILED.fetch_add(1, Ordering::Relaxed);
            tracing::error!(rb = ?cf.rb, spans = cf.spans.len(), "card fetch: readback buffer not mapped");
            for s in &cf.spans {
                s.shadow.copy_back_done(&[(s.addr, s.addr.saturating_add(s.len))]);
            }
        }
        for (sh, addr, len) in &cf.unspanned {
            sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
        }
        crate::shadow::relay_fetched(cf.fetched_after);
        self.release_helper_list(QueueKind::Graphics, cf.cmd);
        self.retire_buffer(cf.rb);
    }

    pub(super) fn finish_failed_entry_work(&self, entry: &mut InFlightSubmit) {
        crate::cardzones::flight_failed(entry.submission, true);
        if diag_backs_on() {
            diag_backs_take(entry.submission);
        }
        if let Some(war) = war_diag::war() {
            war.forget(entry.submission);
        }
        if let Some(c) = entry.copy_cmd.take() {
            self.release_helper_list(QueueKind::Copy, c);
        }
        for cmd in [entry.side_cmd.take(), entry.behind_cmd.take()].into_iter().flatten().chain(entry.sync_cmds.drain(..)) {
            self.release_helper_list(QueueKind::Graphics, cmd);
        }
        if let Some(cf) = entry.card_fetch.take() {
            for s in &cf.spans {
                s.shadow.copy_back_done(&[(s.addr, s.addr.saturating_add(s.len))]);
            }
            for (sh, addr, len) in &cf.unspanned {
                sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
            }
            self.release_helper_list(QueueKind::Graphics, cf.cmd);
            self.retire_buffer(cf.rb);
        }
        for (sh, addr, len) in std::mem::take(&mut entry.gpu_writes) {
            sh.copy_back_done(&[(addr, addr.saturating_add(len))]);
        }
        entry.access.drain_pending_writes();
        entry.writes.clear();
        entry.backs.clear();
        entry.texture_backs.clear();
        entry.readback_backs.clear();
        for mut cap in std::mem::take(&mut entry.micro_captures) {
            cap.cancel_on_flight_failed();
        }
        entry.micro_capture_leases.clear();
        let failed_probes = std::mem::take(&mut entry.probe_captures);
        if !failed_probes.is_empty()
            && self.probe_fence_retired(entry.fence_val, entry.line, entry.serial)
        {
            self.micro_capture.cancel_probes(&failed_probes);
        }
    }

    pub(super) fn finish_entry_work(&self, entry: &mut InFlightSubmit) {
        self.finish_entry_work_inner(entry, None);
    }

    pub(super) fn retire_settled_micro_captures_on_shutdown(
        &self,
        micro_captures: Vec<micro_capture::PendingMicroCapture>,
        mut leases: Vec<Arc<micro_capture::StagingLease>>,
    ) {
        for mut cap in micro_captures {
            cap.cancel_publication_and_quota();
            if let Some(lease) = cap.staging.take() {
                leases.push(lease);
            }
        }
        {
            let mut ret = self.micro_capture.lock_retirement();
            for lease in &leases {
                if ret.shutdown_drained {
                    lease.disarm_gpu_destroy();
                } else {
                    lease.retire_gpu_under_retirement_lock(&mut ret);
                }
            }
        }
        drop(leases);
    }

    pub(super) fn finish_entry_work_admitted(
        &self,
        entry: &mut InFlightSubmit,
        op_guard: &micro_capture::BackendOpGuard,
    ) {
        self.finish_entry_work_inner(entry, Some(op_guard));
    }

    fn finish_entry_work_inner(
        &self,
        entry: &mut InFlightSubmit,
        admitted: Option<&micro_capture::BackendOpGuard>,
    ) {
        crate::cardzones::flight_landed(entry.submission);
        if let Some(c) = entry.copy_cmd.take() {
            self.release_helper_list(QueueKind::Copy, c);
        }
        for cmd in [entry.side_cmd.take(), entry.behind_cmd.take()].into_iter().flatten().chain(entry.sync_cmds.drain(..)) {
            self.release_helper_list(QueueKind::Graphics, cmd);
        }
        let gpu_writes = std::mem::take(&mut entry.gpu_writes);
        let backs = std::mem::take(&mut entry.backs);
        let writes = std::mem::take(&mut entry.writes);
        let texture_backs = std::mem::take(&mut entry.texture_backs);
        let readback_backs = std::mem::take(&mut entry.readback_backs);
        let micro_captures = std::mem::take(&mut entry.micro_captures);
        let probe_captures = std::mem::take(&mut entry.probe_captures);
        if !gpu_writes.is_empty() {
            let (carded, non_carded): (Vec<_>, Vec<_>) =
                gpu_writes.into_iter().partition(|(sh, _, _)| sh.carded());
            if !non_carded.is_empty() {
                let work: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> =
                    non_carded.iter().map(|(sh, a, l)| (sh.clone(), *a, a.saturating_add(*l))).collect();
                for (sh, from, to) in &work {
                    sh.relay_compared(*from, to - from);
                }
                let found = crate::shadow::find_all(&work);
                let (mut now, mut title) = (Vec::new(), Vec::new());
                for ((sh, from, to), f) in work.iter().zip(found) {
                    for (at, n) in f {
                        sh.relay_merge(at, n, &mut now, &mut title);
                    }
                    sh.copy_back_done(&[(*from, *to)]);
                }
            }
            if let Some(cf) = entry.card_fetch.take() {
                self.land_card_fetch(cf);
            } else {
                for (sh, addr, len) in &carded {
                    sh.copy_back_done(&[(*addr, addr.saturating_add(*len))]);
                }
            }
        } else if let Some(cf) = entry.card_fetch.take() {
            self.land_card_fetch(cf);
        }
        entry.access.drain_pending_writes();
        if vk_stats_on() {
            let mut rb_cnt = 0u64;
            let mut rb_bytes = 0u64;
            for (_, _, rows) in &backs {
                rb_cnt += 1;
                rb_bytes = rb_bytes.saturating_add(rows.bytes() as u64);
            }
            if !readback_backs.is_empty() {
                rb_cnt = rb_cnt.saturating_add(entry.readback_stats.0);
                rb_bytes = rb_bytes.saturating_add(entry.readback_stats.1);
            }
            if rb_cnt > 0 {
                COPY_STAT_READBACK_CNT.fetch_add(rb_cnt, Ordering::Relaxed);
                COPY_STAT_READBACK_BYTES.fetch_add(rb_bytes, Ordering::Relaxed);
            }
        }
        let mut snaps = if diag_backs_on() { diag_backs_take(entry.submission) } else { Vec::new() };
        for (buf, dst, rows) in backs {
            let (lo, hi) = rows.title_range(dst);
            if lo == hi {
                continue;
            }
            let Some(src) = self.backend.buffer_mapped_ptr(buf.id()) else {
                continue;
            };
            if let Some(i) = snaps.iter().position(|s| s.dst == lo) {
                self.diag_backs_landing(snaps.swap_remove(i), entry.submission, hi - lo);
            }
            crate::watch::our_write(lo, hi - lo, || {
                land_back_rows(dst, rows, |src_off, dst_addr, len| {
                    // SAFETY: the readback buffer is mapped and holds the staged rows `rows` describes.
                    write_mapped(dst_addr as *mut u8, unsafe { src.add(src_off) }, len);
                });
            });
        }
        for (dst, what, bytes) in writes {
            what.write(dst as *mut u8, bytes);
        }
        if !texture_backs.is_empty() {
            crate::copyback::ran(texture_backs);
        }
        if !readback_backs.is_empty() {
            crate::copyback::readbacks::land(readback_backs);
        }
        let mut probed = micro_capture::ProbeResults::default();
        if !probe_captures.is_empty() {
            let op_guard = match admitted {
                Some(held) => Some(self.micro_capture.share_backend_op(held)),
                None => self.micro_capture.try_enter_backend_op(),
            };
            match op_guard {
                Some(op_guard) => {
                    if self.micro_capture.device_lost(self.backend) {
                        let _ = self.micro_capture.hang_drain_probes(
                            &op_guard,
                            self.backend,
                            &probe_captures,
                            true,
                        );
                        for probe in &probe_captures {
                            if probe.verify_expected_slots.is_some() {
                                probed.rejected.push(probe.op_token);
                            }
                        }
                    } else {
                        probed = self.micro_capture.complete_probes(self.backend, &probe_captures);
                    }
                }
                None => {
                    for probe in &probe_captures {
                        if probe.verify_expected_slots.is_some() {
                            probed.rejected.push(probe.op_token);
                        }
                    }
                    self.micro_capture.cancel_probes(&probe_captures);
                }
            }
        }
        // A pair may wait for the title's next frame, so any landed submission may complete it.
        if !micro_captures.is_empty() || micro_capture::pairs::active() {
            let mut accepted_captures = Vec::with_capacity(micro_captures.len());
            for mut cap in micro_captures {
                if probed.rejected.contains(&cap.op_token) {
                    micro_capture::reject_unsaved_slots(cap);
                    continue;
                }
                if let Some((_, touched)) = probed.touched.iter().find(|(op, _)| *op == cap.op_token) {
                    let stale = micro_capture::drop_untouched_heap_slots(&mut cap, touched);
                    if stale > 0 {
                        tracing::info!(pipeline = %cap.pipeline_name, stale, "micro_capture: lost heap slots this draw never touched were dropped");
                    }
                }
                cap.sample.submission_id = entry.submission;
                if let Some(link) = &mut cap.sample.pair {
                    link.title_frame = entry.title_frame;
                }
                accepted_captures.push(cap);
            }
            let accepted_captures = self.micro_capture.pair_book.admit(self.backend, accepted_captures);
            let leases = std::mem::take(&mut entry.micro_capture_leases);
            if accepted_captures.is_empty() {
                drop(leases);
            } else {
                let op_guard = match admitted {
                    Some(held) => Some(self.micro_capture.share_backend_op(held)),
                    None => self.micro_capture.try_enter_backend_op(),
                };
                match op_guard {
                    Some(op_guard) => self.micro_capture.enqueue_publish(
                        op_guard,
                        self.backend,
                        entry.submission,
                        accepted_captures,
                        leases,
                    ),
                    None => self.retire_settled_micro_captures_on_shutdown(accepted_captures, leases),
                }
            }
        } else {
            entry.micro_capture_leases.clear();
        }
        self.drain_deferred_probe_pipelines();
    }
}


#[cfg(test)]
mod host_epoch_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use vesuvite_gpu_abi::{BufferId, HeapId, ImageId};

    use super::Unsent;
    use crate::reclaim::{KINDS, ReclaimEpoch, Reclaimed, in_release_order};

    fn epoch() -> ReclaimEpoch<Reclaimed> {
        ReclaimEpoch::with_kinds(Reclaimed::kind)
    }

    fn buffer(n: u32) -> Reclaimed {
        Reclaimed::Buffer(BufferId::from_parts(n, 1))
    }

    fn names(ready: Vec<Reclaimed>) -> Vec<String> {
        in_release_order(ready)
            .iter()
            .map(|r| match r {
                Reclaimed::Buffer(id) => format!("b{}", id.index()),
                Reclaimed::Image(id) => format!("i{}", id.index()),
                Reclaimed::Heap(id) => format!("h{}", id.index()),
                Reclaimed::Object(_) => "o".to_owned(),
                Reclaimed::Pipeline(_) => "p".to_owned(),
                Reclaimed::AccelStruct(_) => "a".to_owned(),
                Reclaimed::Boxed(_) => "x".to_owned(),
            })
            .collect()
    }

    fn retire_on(host: &ReclaimEpoch<Reclaimed>, submitted: [u64; 3], item: Reclaimed) -> Vec<String> {
        names(host.retire_now(submitted, [item]).ready)
    }

    fn reaped(host: &ReclaimEpoch<Reclaimed>, completed: [u64; 3]) -> Vec<String> {
        names(host.reap(completed).ready)
    }

    struct Counted(Arc<AtomicUsize>);

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn a_buffer_waits_for_every_queue_slot_of_its_ticket() {
        for behind in [[2, 4, 5], [3, 3, 5], [3, 4, 4]] {
            let host = epoch();
            let live = host.begin();
            assert!(retire_on(&host, [3, 4, 5], buffer(1)).is_empty());
            assert!(host.end(live).ready.is_empty(), "the queues are behind");
            assert!(reaped(&host, behind).is_empty(), "a slot behind at {behind:?}");
            assert_eq!(host.report().waiting, 1);
            assert_eq!(reaped(&host, [3, 4, 5]), ["b1"]);
            assert_eq!(host.report().waiting, 0);
        }
    }

    #[test]
    fn a_buffer_waits_for_every_live_recording_even_with_idle_queues() {
        let host = epoch();
        let live = host.begin();
        assert!(retire_on(&host, [0; 3], buffer(1)).is_empty());
        for completed in [[0; 3], [9, 9, 9], [99, 99, 99]] {
            assert!(reaped(&host, completed).is_empty(), "live recording still holds b1");
        }
        assert_eq!(names(host.end(live).ready), ["b1"], "its end releases it");
    }

    #[test]
    fn fl1_overlap_never_frees_what_the_frame_in_flight_may_read() {
        let host = epoch();
        let mut submitted = [0u64; 3];
        let mut freed = Vec::new();
        let mut prev_live: Option<u64> = None;
        for frame in 1..=6u32 {
            let live = host.begin();
            freed.extend(retire_on(&host, submitted, buffer(frame)));
            submitted = [submitted[0] + 2, submitted[1] + 1, submitted[2] + 1];
            let behind = [submitted[0] - 2, submitted[1] - 1, submitted[2] - 1];
            if let Some(done_live) = prev_live.replace(live) {
                freed.extend(names(host.end(done_live).ready));
            }
            freed.extend(reaped(&host, behind));
            let expect: Vec<String> = (1..frame).map(|n| format!("b{n}")).collect();
            assert_eq!(freed, expect, "frame {frame}: only buffers retired before the frame now in flight");
        }
        if let Some(last_live) = prev_live {
            freed.extend(names(host.end(last_live).ready));
        }
        freed.extend(reaped(&host, submitted));
        assert_eq!(freed.len(), 6);
    }

    #[test]
    fn a_later_retire_waits_for_its_own_live_recording() {
        let host = epoch();
        let live1 = host.begin();
        assert!(retire_on(&host, [1, 0, 0], buffer(1)).is_empty());
        let live2 = host.begin();
        assert!(retire_on(&host, [2, 0, 0], buffer(2)).is_empty());
        assert!(host.end(live1).ready.is_empty(), "the gfx queue is behind");
        assert_eq!(reaped(&host, [2, 0, 0]), ["b1"]);
        assert!(reaped(&host, [9, 9, 9]).is_empty());
        assert_eq!(names(host.end(live2).ready), ["b2"]);
    }

    #[test]
    fn heaps_go_after_what_is_placed_in_them() {
        let host = epoch();
        let live = host.begin();
        assert!(retire_on(&host, [0; 3], Reclaimed::Heap(HeapId::from_parts(7, 1))).is_empty());
        assert!(retire_on(&host, [0; 3], Reclaimed::Image(ImageId::from_parts(5, 1))).is_empty());
        assert!(retire_on(&host, [0; 3], buffer(3)).is_empty());
        assert_eq!(names(host.end(live).ready), ["b3", "i5", "h7"]);
    }

    fn sweep_replay(behind: [u64; 3]) -> (Vec<String>, Vec<String>) {
        let host = epoch();
        let _ = host.reap(behind);
        let list = host.begin();
        assert!(retire_on(&host, [5, 0, 0], buffer(1)).is_empty());
        let mut freed_while_live = reaped(&host, behind);
        freed_while_live.extend(reaped(&host, [5, 0, 0]));
        assert!(host.is_live(list));
        (freed_while_live, names(host.end(list).ready))
    }

    #[test]
    fn a_sweep_while_no_list_is_live_never_frees_what_a_later_list_names() {
        for behind in [[5, 0, 0], [4, 0, 0]] {
            let (while_live, at_end) = sweep_replay(behind);
            assert!(while_live.is_empty(), "GPU at {behind:?}");
            assert_eq!(at_end, ["b1"], "freed exactly once, when the list ends");
        }
    }

    #[test]
    fn heaps_go_last_when_queued_and_listed_items_come_due_in_one_sweep() {
        let host = epoch();
        assert!(retire_on(&host, [2, 0, 0], Reclaimed::Heap(HeapId::from_parts(7, 1))).is_empty());
        let live = host.begin();
        assert!(retire_on(&host, [0; 3], Reclaimed::Image(ImageId::from_parts(5, 1))).is_empty());
        assert!(retire_on(&host, [0; 3], buffer(3)).is_empty());
        assert_eq!(host.report().kinds, [0, 0, 0, 0, 1, 1, 1]);
        let mut ready = host.end(live).ready;
        ready.extend(host.reap([2, 0, 0]).ready);
        assert_eq!(names(ready), ["b3", "i5", "h7"]);
        assert_eq!(host.report().kinds, [0; KINDS]);
    }

    #[test]
    fn a_retired_object_is_dropped_only_when_due() {
        let dropped = Arc::new(AtomicUsize::new(0));
        let host = epoch();
        let live = host.begin();
        let object = Reclaimed::Object(Unsent(Box::new(Counted(Arc::clone(&dropped)))));
        assert!(retire_on(&host, [2, 0, 1], object).is_empty());
        drop(host.end(live).ready);
        drop(host.reap([2, 0, 0]).ready);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        assert_eq!(host.report().kinds[1], 1);
        drop(host.reap([2, 0, 1]).ready);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert_eq!(host.report().kinds, [0; KINDS]);
    }

    #[test]
    fn a_retired_image_frees_on_ticket_completion() {
        let host = epoch();
        let live1 = host.begin();
        assert!(retire_on(&host, [3, 0, 1], Reclaimed::Image(ImageId::from_parts(9, 1))).is_empty());
        assert!(host.end(live1).ready.is_empty());
        assert!(reaped(&host, [3, 0, 0]).is_empty(), "waits for copy queue slot");
        assert_eq!(reaped(&host, [3, 0, 1]), ["i9"]);
        let live2 = host.begin();
        assert!(retire_on(&host, [4, 0, 2], Reclaimed::Image(ImageId::from_parts(10, 1))).is_empty());
        assert!(reaped(&host, [4, 0, 2]).is_empty(), "waits for live recording");
        assert_eq!(names(host.end(live2).ready), ["i10"]);
    }

    #[test]
    fn what_nothing_holds_is_given_back_by_its_own_retire() {
        let host = epoch();
        assert_eq!(retire_on(&host, [0; 3], buffer(4)), ["b4"]);
        assert_eq!(host.report().kinds, [0; KINDS]);
    }
}

#[cfg(test)]
mod back_rows_tests {
    use super::{BackRows, land_back_rows};

    const SLICE_ROWS: usize = 8;
    const SLICES: usize = 3;

    fn partial_3d(src_pitch: usize, dst_pitch: usize) -> BackRows {
        BackRows {
            x_bytes: 12,
            row_bytes: 20,
            y_start: 2,
            y_rows: 3,
            z_start: 1,
            z_slices: 2,
            slice_rows: SLICE_ROWS,
            src_pitch,
            dst_pitch,
        }
    }

    fn inside(rows: &BackRows, z: usize, y: usize, x: usize) -> bool {
        (rows.z_start..rows.z_start + rows.z_slices).contains(&z)
            && (rows.y_start..rows.y_start + rows.y_rows).contains(&y)
            && (rows.x_bytes..rows.x_bytes + rows.row_bytes).contains(&x)
    }

    fn pattern(z: usize, y: usize, x: usize) -> u8 {
        (0x10 + z * 7 + y * 3 + x) as u8
    }

    fn staged(rows: &BackRows) -> Vec<u8> {
        let pitch = rows.src_pitch;
        (0..SLICES * SLICE_ROWS * pitch)
            .map(|i| {
                let (z, y, x) = (i / (SLICE_ROWS * pitch), i / pitch % SLICE_ROWS, i % pitch);
                if inside(rows, z, y, x) { pattern(z, y, x) } else { 0xBB }
            })
            .collect()
    }

    fn land(rows: BackRows, base: usize, title: &mut [u8]) -> usize {
        let staging = staged(&rows);
        land_back_rows(base, rows, |src, at, n| {
            let at = at - base;
            title[at..at + n].copy_from_slice(&staging[src..src + n]);
        })
    }

    fn assert_only_the_rectangle_landed(rows: &BackRows, title: &[u8]) {
        let pitch = rows.dst_pitch;
        for (i, &b) in title.iter().enumerate() {
            let (z, y, x) = (i / (SLICE_ROWS * pitch), i / pitch % SLICE_ROWS, i % pitch);
            let want = if inside(rows, z, y, x) { pattern(z, y, x) } else { 0xAA };
            assert_eq!(b, want, "byte at slice {z}, row {y}, offset {x}");
        }
    }

    #[test]
    fn a_partial_readback_lands_only_its_rectangle_and_keeps_every_byte_around_it() {
        for (src_pitch, dst_pitch) in [(256, 128), (256, 256), (512, 64)] {
            let rows = partial_3d(src_pitch, dst_pitch);
            let mut title = vec![0xAAu8; SLICES * SLICE_ROWS * dst_pitch];
            let span = land(rows, 0x1_0000, &mut title);
            assert_only_the_rectangle_landed(&rows, &title);
            let (lo, hi) = rows.title_range(0x1_0000);
            assert_eq!(lo, 0x1_0000 + SLICE_ROWS * dst_pitch + 2 * dst_pitch + 12);
            assert_eq!(hi, 0x1_0000 + 2 * SLICE_ROWS * dst_pitch + 4 * dst_pitch + 12 + 20);
            assert_eq!(span, hi - lo);
            assert_eq!(rows.bytes(), 20 * 3 * 2);
        }
    }

    #[test]
    fn whole_rows_of_whole_slices_land_as_one_run() {
        let rows = BackRows { row_bytes: 256, y_rows: SLICE_ROWS, z_slices: 2, slice_rows: SLICE_ROWS, src_pitch: 256, dst_pitch: 256, ..BackRows::default() };
        let mut runs = Vec::new();
        rows.runs(|s, d, n| runs.push((s, d, n)));
        assert_eq!(runs, vec![(0, 0, 2 * SLICE_ROWS * 256)]);
        let partial = BackRows { y_start: 1, y_rows: 2, ..rows };
        let mut runs = Vec::new();
        partial.runs(|s, d, n| runs.push((s, d, n)));
        assert_eq!(runs, vec![(256, 256, 512), (9 * 256, 9 * 256, 512)], "a slice's rows join, slices with rows between them do not");
    }
}
