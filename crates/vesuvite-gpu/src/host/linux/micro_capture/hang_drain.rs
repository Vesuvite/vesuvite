use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use vesuvite_perf_format::recorder;

use super::super::{Host, InFlightQueue, InFlightSubmit};
use super::{
    PendingMicroCapture, PendingProbe, complete_and_publish_hang_drain, is_active,
    release_rejected_pass2_capture,
};

const IN_FLIGHT_LOCK_RETRIES: usize = 50;
pub(super) const PUBLISH_WAIT_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PublishStats {
    pub(crate) samples: u64,
    pub(crate) blobs: u64,
    pub(crate) sessions: Vec<u64>,
}

impl PublishStats {
    pub(crate) fn merge(&mut self, other: PublishStats) {
        self.samples = self.samples.saturating_add(other.samples);
        self.blobs = self.blobs.saturating_add(other.blobs);
        for sid in other.sessions {
            if sid != 0 && !self.sessions.contains(&sid) {
                self.sessions.push(sid);
            }
        }
    }

    pub(crate) fn record_session(&mut self, sid: u64) {
        if sid != 0 && !self.sessions.contains(&sid) {
            self.sessions.push(sid);
        }
    }
}

#[derive(Default)]
pub(crate) struct HangDrainState {
    drained: AtomicBool,
    loss_samples: AtomicU64,
    loss_blobs: AtomicU64,
    loss_sessions: Mutex<Vec<u64>>,
}

impl HangDrainState {
    pub(crate) fn try_begin(&self) -> bool {
        !self.drained.swap(true, Ordering::AcqRel)
    }

    pub(crate) fn record_loss_drain(&self, stats: &PublishStats) {
        if stats.samples > 0 {
            self.loss_samples.fetch_add(stats.samples, Ordering::AcqRel);
        }
        if stats.blobs > 0 {
            self.loss_blobs.fetch_add(stats.blobs, Ordering::AcqRel);
        }
        if !stats.sessions.is_empty() {
            let mut sessions = self.loss_sessions.lock().unwrap_or_else(|e| e.into_inner());
            for &sid in &stats.sessions {
                if sid != 0 && !sessions.contains(&sid) {
                    sessions.push(sid);
                }
            }
        }
    }

    pub(crate) fn take_loss_totals(&self) -> PublishStats {
        let samples = self.loss_samples.swap(0, Ordering::AcqRel);
        let blobs = self.loss_blobs.swap(0, Ordering::AcqRel);
        let sessions = std::mem::take(&mut *self.loss_sessions.lock().unwrap_or_else(|e| e.into_inner()));
        PublishStats { samples, blobs, sessions }
    }
}

#[derive(Default)]
struct InFlightDrain {
    captures: Vec<(u64, Vec<PendingMicroCapture>)>,
    rejected_pass2: Vec<PendingMicroCapture>,
    probes: Vec<PendingProbe>,
}

fn try_take_in_flight_captures(in_flight: &Mutex<InFlightQueue>) -> Option<InFlightDrain> {
    for attempt in 0..IN_FLIGHT_LOCK_RETRIES {
        let mut q = match in_flight.try_lock() {
            Ok(q) => q,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                if attempt < 4 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_millis(1));
                }
                continue;
            }
        };
        let mut drain = InFlightDrain::default();
        for entry in q.entries.iter_mut() {
            take_entry_captures(entry, &mut drain);
        }
        return Some(drain);
    }
    None
}

fn take_entry_captures(entry: &mut InFlightSubmit, out: &mut InFlightDrain) {
    let unverified_pass2_ops: HashSet<u64> = entry
        .probe_captures
        .iter()
        .filter(|p| p.verify_expected_slots.is_some())
        .map(|p| p.op_token)
        .collect();
    if !entry.micro_captures.is_empty() {
        let taken = std::mem::take(&mut entry.micro_captures);
        if unverified_pass2_ops.is_empty() {
            out.captures.push((entry.submission, taken));
        } else {
            let mut accepted = Vec::with_capacity(taken.len());
            for cap in taken {
                if unverified_pass2_ops.contains(&cap.op_token) {
                    out.rejected_pass2.push(cap);
                } else {
                    accepted.push(cap);
                }
            }
            if !accepted.is_empty() {
                out.captures.push((entry.submission, accepted));
            }
        }
    }
    if !entry.probe_captures.is_empty() {
        out.probes.extend(entry.probe_captures.iter().cloned());
    }
}

pub(crate) fn drain_captures_on_device_loss(
    backend: &'static dyn vesuvite_gpu_abi::HostBackend,
    hub: &super::MicroCaptureHub,
    submission_id: u64,
    captures: Vec<PendingMicroCapture>,
) -> PublishStats {
    let had_captures = !captures.is_empty();
    let stats = complete_and_publish_hang_drain(
        backend,
        submission_id,
        captures,
        recorder::submit_reserved_pipeline_inputs,
    );
    hub.record_loss_drain(&stats);
    if had_captures {
        tracing::info!(
            "micro_capture: hang-drained {} in-flight samples (blobs={})",
            stats.samples,
            stats.blobs
        );
    }
    stats
}

impl Host {
    pub(crate) fn hang_drain_micro_captures(&self) {
        let confirmed_device_lost = self.micro_capture.device_lost(self.backend);
        self.hang_drain_micro_captures_with(confirmed_device_lost);
    }

    pub(crate) fn hang_drain_micro_captures_with(&self, confirmed_device_lost: bool) {
        if !self.micro_capture.try_begin_hang_drain() {
            return;
        }
        let mut total = PublishStats::default();
        let active_session_id = recorder::session_id();
        let active_before = is_active();
        match try_take_in_flight_captures(&self.in_flight) {
            Some(drain) => {
                for cap in drain.rejected_pass2 {
                    tracing::warn!(
                        pipeline_id = cap.pipeline_id,
                        pipeline = %cap.pipeline_name,
                        op_token = cap.op_token,
                        "micro_capture: hang_drain skipped unverified pass2 heap capture pipeline={} op_token={}",
                        cap.pipeline_name,
                        cap.op_token
                    );
                    release_rejected_pass2_capture(cap);
                }
                if let Some(op_guard) = self.micro_capture.try_enter_backend_op() {
                    if !drain.probes.is_empty() {
                        let _ = self.micro_capture.hang_drain_probes(
                            &op_guard,
                            self.backend,
                            &drain.probes,
                            confirmed_device_lost,
                        );
                    }
                    for (submission_id, captures) in drain.captures {
                        let batch = complete_and_publish_hang_drain(
                            self.backend,
                            submission_id,
                            captures,
                            recorder::submit_reserved_pipeline_inputs,
                        );
                        total.merge(batch);
                    }
                } else {
                    for (_, captures) in drain.captures {
                        for mut cap in captures {
                            cap.cancel_publication_and_quota();
                        }
                    }
                }
            }
            None => {
                tracing::warn!("micro_capture: hang-drain could not acquire in_flight lock after bounded retries");
            }
        }
        if !self.micro_capture.wait_publish_idle_bounded(PUBLISH_WAIT_TIMEOUT) {
            tracing::warn!(
                timeout_ms = PUBLISH_WAIT_TIMEOUT.as_millis() as u64,
                "micro_capture: hang-drain timed out waiting for in-flight publish jobs"
            );
        }
        total.merge(self.micro_capture.take_loss_drain_totals());
        total.record_session(active_session_id);

        if active_before || total.samples > 0 || !total.sessions.is_empty() {
            tracing::info!(
                "micro_capture: hang-drained {} in-flight samples (blobs={})",
                total.samples,
                total.blobs
            );
        }

        let mut finalized = HashSet::new();
        for sid in total.sessions {
            if !finalized.insert(sid) {
                continue;
            }
            if let Err(err) = recorder::finish_for(sid, "hang_drain") {
                tracing::warn!(session_id = sid, error = %err, "micro_capture: failed to finalize veprof during hang-drain");
            }
        }
    }
}
