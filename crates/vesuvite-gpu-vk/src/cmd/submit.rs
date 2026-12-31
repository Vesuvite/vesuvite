use super::*;
use crate::device::{Submit2, SubmitTicket};
use crate::rt::PostbuildRollback;
use crate::device::submit_parts::{Laps, Part};
use vesuvite_gpu_abi::SubmitReservation;

mod init;

type SignalPair = (FenceHandle, u64);

const INLINE_LISTS: usize = 16;

fn prepend_cmd<'a>(
    head: Option<vk::CommandBuffer>,
    bufs: &'a [vk::CommandBuffer],
    stack: &'a mut [vk::CommandBuffer; INLINE_LISTS],
    heap: &'a mut Vec<vk::CommandBuffer>,
) -> &'a [vk::CommandBuffer] {
    let Some(head) = head else {
        return bufs;
    };
    if bufs.len() < INLINE_LISTS {
        stack[0] = head;
        stack[1..=bufs.len()].copy_from_slice(bufs);
        &stack[..=bufs.len()]
    } else {
        heap.reserve(bufs.len() + 1);
        heap.push(head);
        heap.extend_from_slice(bufs);
        heap.as_slice()
    }
}

fn append_extra_pairs<'a, const N: usize>(
    base: &'a [SignalPair],
    extras: [Option<SignalPair>; N],
    stack: &'a mut [SignalPair; INLINE_LISTS],
    heap: &'a mut Vec<SignalPair>,
) -> &'a [SignalPair] {
    let extra_count = extras.iter().flatten().count();
    if extra_count == 0 {
        return base;
    }
    let total = base.len() + extra_count;
    if total <= INLINE_LISTS {
        stack[..base.len()].copy_from_slice(base);
        for (slot, extra) in stack[base.len()..total].iter_mut().zip(extras.into_iter().flatten()) {
            *slot = extra;
        }
        &stack[..total]
    } else {
        heap.reserve(total);
        heap.extend_from_slice(base);
        heap.extend(extras.into_iter().flatten());
        heap.as_slice()
    }
}

struct AcceptedSubmitOrdinal(std::sync::atomic::AtomicU64);

impl AcceptedSubmitOrdinal {
    fn new() -> Self {
        Self(std::sync::atomic::AtomicU64::new(0))
    }

    fn publish(&self, ordinal: u64) -> u64 {
        debug_assert_ne!(ordinal, 0, "QFOT submit ordinal must be non-zero");
        self.0.store(ordinal, std::sync::atomic::Ordering::Release);
        ordinal
    }

    fn load(&self) -> Option<u64> {
        let v = self.0.load(std::sync::atomic::Ordering::Acquire);
        (v != 0).then_some(v)
    }

    fn require_or_fault(
        slot: Option<&Self>,
        sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
        context: &str,
    ) -> Option<u64> {
        if let Some(id) = slot.and_then(Self::load) {
            return Some(id);
        }
        sink.record_witness(vesuvite_gpu_abi::parity::Validator::War);
        sink.record_fault(
            vesuvite_gpu_abi::parity::Validator::War,
            "parity_missing_submit_ordinal",
            context,
        );
        None
    }
}

/// Of a submission's lists, those whose command buffer goes to the queue, those of them with barriers alone, and those with no command, which are left out of it.
#[derive(Default)]
struct ListsHeld {
    sent: usize,
    barriers: usize,
    empty: usize,
}

impl ListsHeld {
    /// The buffer to send, none without a command in it. The list itself is submitted either way: it waits for the submission's signal before it is recorded again, and gives back with it what it held.
    fn sends(&mut self, buf: &ListBuffer) -> Option<vk::CommandBuffer> {
        let holds = buf.holds();
        if holds == Holds::Nothing {
            self.empty += 1;
            return None;
        }
        self.sent += 1;
        self.barriers += usize::from(holds == Holds::Barriers);
        Some(buf.id())
    }
}

pub(super) struct SubmitReservationGuard<'a, F>
where
    F: FnMut(CmdListHandle, cb_state::Signal),
{
    table: &'a CmdSlotTable<CmdListSlot>,
    notify: &'a SubmitNotify,
    lists: &'a [CmdListHandle],
    reserved: usize,
    settled: usize,
    accepted_sig: Option<cb_state::Signal>,
    needs_notify: bool,
    on_commit: F,
    rt: Option<&'a RtManager>,
    postbuild: Vec<PostbuildRollback>,
}

impl<'a, F> SubmitReservationGuard<'a, F>
where
    F: FnMut(CmdListHandle, cb_state::Signal),
{
    pub(super) fn new(
        table: &'a CmdSlotTable<CmdListSlot>,
        notify: &'a SubmitNotify,
        lists: &'a [CmdListHandle],
        on_commit: F,
    ) -> Self {
        Self {
            table,
            notify,
            lists,
            reserved: 0,
            settled: 0,
            accepted_sig: None,
            needs_notify: false,
            on_commit,
            rt: None,
            postbuild: Vec::new(),
        }
    }

    pub(super) fn with_rt(mut self, rt: &'a RtManager) -> Self {
        self.rt = Some(rt);
        self
    }

    pub(super) fn note_reserved(&mut self) {
        self.reserved += 1;
    }

    /// Notes a list `admit_submit` reserved, keeping its postbuild rollback for an aborted batch.
    pub(super) fn note_admitted(&mut self, rollback: Option<PostbuildRollback>) {
        debug_assert!(rollback.is_none() || self.rt.is_some(), "a postbuild rollback needs the RtManager");
        self.postbuild.extend(rollback);
        self.note_reserved();
    }

    pub(super) fn record_accepted(&mut self, sig: cb_state::Signal) {
        self.accepted_sig = Some(sig);
    }

    pub(super) fn commit(mut self) {
        self.settle();
    }

    fn settle(&mut self) {
        while self.settled < self.reserved {
            let h = self.lists[self.settled];
            self.settled += 1;
            self.needs_notify = true;
            if let Some(sig) = self.accepted_sig {
                (self.on_commit)(h, sig);
            } else {
                let (rt, postbuild) = (self.rt, &mut self.postbuild);
                self.table.with_mut(h, cmd_parts, |slot| {
                    if let Some(i) = postbuild.iter().position(|r| r.cmd() == slot.buf.id()) {
                        let rollback = postbuild.swap_remove(i);
                        if let Some(rt) = rt {
                            rt.postbuild_abort_resubmit(rollback);
                        }
                    }
                    slot.cb = slot.cb.abort_submit();
                });
            }
        }
        if std::mem::take(&mut self.needs_notify) {
            self.notify.notify();
        }
    }
}

impl<F> Drop for SubmitReservationGuard<'_, F>
where
    F: FnMut(CmdListHandle, cb_state::Signal),
{
    fn drop(&mut self) {
        self.settle();
    }
}

struct SubmitSettlement<F: FnOnce(bool)> {
    accepted: bool,
    on_settle: Option<F>,
}

impl<F: FnOnce(bool)> SubmitSettlement<F> {
    fn new(on_settle: F) -> Self {
        Self { accepted: false, on_settle: Some(on_settle) }
    }

    fn mark_accepted(&mut self) {
        self.accepted = true;
    }

    fn finish(mut self) {
        if let Some(f) = self.on_settle.take() {
            f(self.accepted);
        }
    }
}

impl<F: FnOnce(bool)> Drop for SubmitSettlement<F> {
    fn drop(&mut self) {
        if let Some(f) = self.on_settle.take() {
            f(self.accepted);
        }
    }
}


impl CmdManager {
    pub fn queue_submit(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.queue_submit_synced(queue, lists, waits, signals, &[], None)
    }

    /// Submits `lists` as one batch on `queue`'s line, tracked on `signals.last()`.
    pub fn queue_submit_synced(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        extra_signal: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::DeviceLost("queue_submit: device shut down".into()));
        };
        let ticket = SubmitTicket::Local(self.device.reserve_batch(queue));
        self.queue_submit_ticket_synced(ticket, lists, waits, signals, bin_waits, extra_signal)
    }

    pub fn queue_submit_reserved(
        &self,
        reserved: Vec<SubmitReservation>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        self.queue_submit_reserved_synced(reserved, lists, waits, signals, &[], None)
    }

    pub(crate) fn queue_submit_reserved_synced(
        &self,
        reserved: Vec<SubmitReservation>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        extra_signal: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        let Some(ticket) = self.device.validate_reserved_batch(reserved)? else {
            if lists.is_empty()
                && waits.is_empty()
                && signals.is_empty()
                && bin_waits.is_empty()
                && extra_signal.is_none()
            {
                return Ok(());
            }
            return Err(BackendError::InvalidArgument(
                "queue_submit_reserved requires at least one reservation".into(),
            ));
        };
        self.queue_submit_ticket_synced(ticket, lists, waits, signals, bin_waits, extra_signal)
    }

    pub(crate) fn queue_submit_ticket_synced(
        &self,
        ticket: SubmitTicket<'_>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        extra_signal: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        self.queue_submit_ticket_synced_with_accept(
            ticket,
            lists,
            waits,
            signals,
            bin_waits,
            extra_signal,
            &mut || {},
        )
    }

    pub(crate) fn queue_submit_ticket_synced_with_accept(
        &self,
        ticket: SubmitTicket<'_>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        bin_waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        extra_signal: Option<(FenceHandle, u64)>,
        on_accepted: &mut dyn FnMut(),
    ) -> BackendResult<()> {
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::DeviceLost("queue_submit: device shut down".into()));
        };
        let mut laps = Laps::start(ticket.handover());
        let queue = ticket.queue();
        let tracked = signals.last().copied();
        let parity_lease = if crate::pipeline::PipelineManager::parity_enabled() {
            crate::pipeline::PipelineManager::parity_try_lease()
        } else {
            None
        };
        let parity_on = parity_lease.is_some();
        self.reap_deferred_retires();
        self.resources.reap_deferred_init_destroys();
        if lists.is_empty() {
            let mut sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
            let mut sig_heap = Vec::new();
            let signals = append_extra_pairs(signals, [extra_signal, None], &mut sig_stack, &mut sig_heap);
            let _ = self.device.diag.record_submit();
            let batch = Submit2 { waits, signals, bin_waits, ..Submit2::default() };
            let res = self.device.submit_ticket_with_accept_parity(
                ticket,
                &batch,
                tracked,
                parity_on,
                || on_accepted(),
            );
            drop(parity_lease);
            return res;
        }
        let mut raw_stack = [vk::CommandBuffer::null(); INLINE_LISTS];
        let mut raw_heap = Vec::new();
        let mut reservation = SubmitReservationGuard::new(
            &self.lists,
            &self.submit_notify,
            lists,
            |h, sig| self.commit_submitted_slot(h, Some(sig)),
        )
        .with_rt(&self.rt);
        let mut first_use = lifecycle::FirstUseBatch::default();
        let mut held = ListsHeld::default();
        let mut frozen_recordings: Vec<(CmdListHandle, std::sync::Arc<RecordingParity>)> = Vec::new();
        if lists.len() > INLINE_LISTS {
            raw_heap.reserve(lists.len());
            for &h in lists {
                let mut slot = self
                    .lock_slot(h)
                    .ok_or(BackendError::InvalidHandle("cmd_list"))?;
                reservation.note_admitted(self.admit_submit(&mut slot, queue, &mut first_use)?);
                if parity_on
                    && let Some(rec) = slot.freeze_parity_evidence()
                {
                    frozen_recordings.push((h, rec));
                }
                raw_heap.extend(held.sends(&slot.buf));
            }
        } else {
            for &h in lists {
                let mut slot = self
                    .lock_slot(h)
                    .ok_or(BackendError::InvalidHandle("cmd_list"))?;
                reservation.note_admitted(self.admit_submit(&mut slot, queue, &mut first_use)?);
                if parity_on
                    && let Some(rec) = slot.freeze_parity_evidence()
                {
                    frozen_recordings.push((h, rec));
                }
                if let Some(buf) = held.sends(&slot.buf) {
                    raw_stack[held.sent - 1] = buf;
                }
            }
        }
        let mut origins_by_cmd: std::collections::HashMap<
            CmdListHandle,
            Vec<vesuvite_gpu_abi::parity::HostTableSlotOrigin>,
        > = std::collections::HashMap::new();
        if parity_on && !frozen_recordings.is_empty() {
            let owner = std::ptr::from_ref(self) as usize;
            for &(h, _) in &frozen_recordings {
                if !origins_by_cmd.contains_key(&h) {
                    let snap = crate::vk_backend::snapshot_host_table_origins_for_cmd(owner, h);
                    if !snap.is_empty() {
                        origins_by_cmd.insert(h, snap);
                    }
                }
            }
        }
        let raw_bufs: &[vk::CommandBuffer] = if lists.len() > INLINE_LISTS {
            raw_heap.as_slice()
        } else {
            &raw_stack[..held.sent]
        };
        let q_idx = queue_index(queue);
        let gfx_q = self.device.queue(QueueKind::Graphics);
        let cur_q = self.device.queue(queue);
        let same_as_gfx = queue == QueueKind::Graphics
            || (cur_q.family == gfx_q.family && cur_q.index == gfx_q.index);
        if !same_as_gfx {
            self.submit_init_on_gfx(parity_on)?;
        }
        laps.end(Part::Lists);
        let turn = self.device.queue_turn(queue);
        laps.end(Part::Turn);
        let used_internal = signals.is_empty() && extra_signal.is_none();
        let mut retired = Vec::new();
        let (auto_sig, taken, init_wait) = {
            let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
            let auto_sig = if used_internal {
                Some((state.fallback_fences[q_idx], state.fallback_seqs[q_idx]))
            } else {
                extra_signal
            };
            let taken = if same_as_gfx {
                self.take_init(&mut state, &mut retired)
            } else {
                None
            };
            let init_wait = (taken.is_none() && state.last_init_seq > state.queue_synced[q_idx])
                .then_some((state.fence, state.last_init_seq));
            (auto_sig, taken, init_wait)
        };
        let init = match taken.map(|t| self.ready_init(t)).transpose() {
            Ok(init) => init,
            Err(e) => {
                drop(turn);
                self.destroy_init_pools(retired);
                return Err(e);
            }
        };
        let mut init_cmd_stack = [vk::CommandBuffer::null(); INLINE_LISTS];
        let mut init_cmd_heap = Vec::new();
        let raw_bufs = prepend_cmd(
            init.as_ref().map(|i| i.buf),
            raw_bufs,
            &mut init_cmd_stack,
            &mut init_cmd_heap,
        );
        let mut eff_sig_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
        let mut eff_sig_heap = Vec::new();
        let eff_signals = append_extra_pairs(
            signals,
            [auto_sig, init.as_ref().map(|i| (i.fence, i.seq))],
            &mut eff_sig_stack,
            &mut eff_sig_heap,
        );
        let mut all_wait_stack = [(FenceHandle::from_parts(0, 0), 0u64); INLINE_LISTS];
        let mut all_wait_heap = Vec::new();
        let waits = append_extra_pairs(waits, [init_wait, None], &mut all_wait_stack, &mut all_wait_heap);
        self.device.diag.record_submit();
        let batch = Submit2 { cmd_bufs: raw_bufs, waits, signals: eff_signals, bin_waits, bin_signals: &[] };
        let accepted_sig = signals.last().copied().or(auto_sig);
        let parity_qfot_barriers: Vec<crate::device::QfotBarrier> = if parity_on {
            let mut out = Vec::new();
            for (_, rec) in &frozen_recordings {
                out.extend(rec.qfot_barriers.iter().copied());
            }
            out
        } else {
            Vec::new()
        };
        let parity_ordinal = parity_on.then(|| std::sync::Arc::new(AcceptedSubmitOrdinal::new()));
        let parity_ordinal_cb = parity_ordinal.as_ref().map(std::sync::Arc::clone);
        let mut post_turn = SubmitSettlement::new(move |accepted| {
            let _lease_guard = parity_lease;
            self.destroy_init_pools(retired);
            if !parity_on {
                return;
            }
            if !accepted {
                drop(frozen_recordings);
                return;
            }
            let sink = crate::pipeline::PipelineManager::parity_sink();
            let ordinal = AcceptedSubmitOrdinal::require_or_fault(
                parity_ordinal.as_deref(),
                sink,
                "admitted parity submit settled without QFOT-assigned submit ordinal",
            );
            if ordinal.is_some() {
                crate::descriptors::note_unobserved_uses(&frozen_recordings, &origins_by_cmd, sink);
            }
        });
        laps.end(Part::Assemble);
        let res = {
            let mut turn = turn;
            let mut in_turn = SubmitSettlement::new(move |accepted| {
                let mut state = self.init_state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(init) = init {
                    self.settle_init(&mut state, init, accepted, q_idx);
                }
                if accepted {
                    if let Some((_, seq)) = init_wait {
                        state.queue_synced[q_idx] = state.queue_synced[q_idx].max(seq);
                    }
                    if used_internal {
                        state.fallback_seqs[q_idx] = state.fallback_seqs[q_idx].saturating_add(1);
                    }
                }
            });
            let qfot_mode = if parity_on {
                crate::device::QfotSubmitMode::Admitted {
                    barriers: parity_qfot_barriers,
                }
            } else {
                crate::device::QfotSubmitMode::Disabled
            };
            let res = turn.submit2_ticket_with_qfot_accept(ticket, &batch, tracked, qfot_mode, |accepted_ordinal| {
                if parity_on {
                    if let Some(submit_id) = accepted_ordinal {
                        if let Some(ref slot) = parity_ordinal_cb {
                            slot.publish(submit_id);
                        }
                    } else {
                        let sink = crate::pipeline::PipelineManager::parity_sink();
                        sink.record_witness(vesuvite_gpu_abi::parity::Validator::War);
                        sink.record_fault(
                            vesuvite_gpu_abi::parity::Validator::War,
                            "parity_missing_submit_ordinal",
                            "admitted parity submit accepted without QFOT-assigned submit ordinal",
                        );
                    }
                }
                in_turn.mark_accepted();
                post_turn.mark_accepted();
                if let Some(sig) = accepted_sig {
                    reservation.record_accepted(sig);
                }
                on_accepted();
            });
            in_turn.finish();
            drop(turn);
            res
        };
        post_turn.finish();
        laps.end(Part::Send);
        self.device.submit_parts.add(&laps);
        if res.is_ok() {
            self.device.submit_counts.lists(held.sent, held.empty, held.barriers);
            reservation.commit();
        } else {
            drop(reservation);
        }
        res
    }
}

#[cfg(test)]
mod tests;
