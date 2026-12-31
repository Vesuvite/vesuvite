//! Holds a saved draw until its partner is saved too, so that a file gets both or neither.

use std::collections::BTreeMap;
use std::sync::Mutex;

use vesuvite_gpu_abi::HostBackend;
use vesuvite_perf_format::{pair, v1};

use super::super::{PendingMicroCapture, StagedSliceKind, UnsupportedBindingEntry};
use super::{Reason, Verdict};

#[derive(Default)]
pub(crate) struct PairBook {
    held: Mutex<Vec<PendingMicroCapture>>,
}

/// The groups of a dispatch or mesh draw, or a draw's vertices and instances, multiplied; `None` if they cannot be read.
fn work_of(backend: &dyn HostBackend, cap: &PendingMicroCapture) -> Option<u64> {
    use v1::DispatchKind::{Dispatch, DispatchIndirect, DispatchMesh, DispatchMeshIndirect, Draw, DrawIndexed, DrawIndexedIndirect, DrawIndirect};
    let kind = cap.sample.dispatch_kind();
    let counts = match kind {
        Dispatch | DispatchIndirect | DispatchMesh | DispatchMeshIndirect => 3,
        Draw | DrawIndexed | DrawIndirect | DrawIndexedIndirect => 2,
        _ => return None,
    };
    let product = |words: &[u32]| words.iter().take(counts).fold(1u64, |all, &w| all.saturating_mul(u64::from(w)));
    if matches!(kind, Dispatch | DispatchMesh | Draw | DrawIndexed) {
        return Some(product(&cap.sample.dispatch_args));
    }
    let is_args = |i: &usize| cap.sample.bindings[*i].source == v1::BindingSourceKind::IndirectArgs as i32;
    let slice = cap.slices.iter().find(|s| s.binding_indices.iter().any(is_args));
    let Some((StagedSliceKind::Buffer { staging_offset, byte_len }, lease)) = slice.map(|s| &s.kind).zip(cap.staging.as_ref()) else {
        return None;
    };
    let ptr = backend.buffer_mapped_ptr(lease.buffer())?;
    let len = counts * 4;
    if *byte_len < len as u64 || staging_offset.checked_add(*byte_len).is_none_or(|end| end > lease.size_bytes()) {
        return None;
    }
    // Only the first record is looked at: the title draws one per call.
    let words: Vec<u32> = (0..counts)
        // SAFETY: the bounds were checked against the mapped staging buffer, which the lease keeps alive.
        .map(|k| u32::from_le_bytes(unsafe { ptr.add(*staging_offset as usize + 4 * k).cast::<[u8; 4]>().read_unaligned() }))
        .collect();
    Some(product(&words))
}

/// Entries the title filled but the shader was given null for: the draw ran without them, and so does its replay.
const BOUND_NULL: [&str; 2] = ["table_slot_bound_null", super::super::HEAP_SLOT_NULL];

/// The inputs a draw recorded alone has lost, by cause; the contents of its targets are not needed to replay it.
fn lost_inputs(cap: &PendingMicroCapture) -> Option<(String, Reason)> {
    lost(cap.sample.unsupported_bindings.iter().zip(&cap.unsupported_details))
}

/// As [`lost_inputs`], of a draw that is not copied yet: what cannot be saved whatever slots of the heap it touches.
pub(crate) fn lost_already(entries: &[UnsupportedBindingEntry]) -> Option<(String, Reason)> {
    let entries: Vec<(v1::UnsupportedBinding, &String)> = entries
        .iter()
        .filter(|e| e.source != v1::BindingSourceKind::ResourceHeap)
        .map(|e| {
            let (stage, source, reason) = (e.stage as i32, e.source as i32, e.reason as i32);
            (v1::UnsupportedBinding { stage, source, reason, root_slot: e.root_slot, table_slot_offset: e.table_slot_offset, ..Default::default() }, &e.detail)
        })
        .collect();
    lost(entries.iter().map(|(u, detail)| (u, *detail)))
}

fn lost<'a>(entries: impl Iterator<Item = (&'a v1::UnsupportedBinding, &'a String)>) -> Option<(String, Reason)> {
    let mut causes: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let (mut count, mut why) = (0, Reason::LostGeometry);
    for (u, detail) in entries {
        if pair::is_depth_contents(u.source) || BOUND_NULL.contains(&detail.as_str()) {
            continue;
        }
        count += 1;
        if matches!(u.reason(), v1::UnsupportedBindingReason::AccelerationStructure | v1::UnsupportedBindingReason::GlobalAddressSpace) {
            why = Reason::CannotBeSaved;
        }
        let first = || format!("{:?} {:?} {}+{}", u.stage(), u.source(), u.root_slot, u.table_slot_offset);
        causes.entry(format!("{:?} {detail}", u.reason())).or_insert_with(|| (0, first())).0 += 1;
    }
    let causes: Vec<String> = causes.into_iter().map(|(cause, (n, first))| format!("{n}x {cause} (first {first})")).collect();
    (count > 0).then(|| (format!("{count} input(s) could not be saved: {}", causes.join(", ")), why))
}

pub(crate) fn is_dispatch(sample: &v1::PipelineInputSample) -> bool {
    matches!(sample.dispatch_kind(), v1::DispatchKind::Dispatch | v1::DispatchKind::DispatchIndirect)
}

fn refuse(cap: PendingMicroCapture, why: Reason) {
    tracing::info!(
        pipeline = %cap.pipeline_name,
        frame = cap.sample.frame_index,
        lost = ?cap.unsupported_details,
        why = why.text(),
        "pair capture: draw not kept"
    );
    super::fail(cap.op_token, why);
    super::super::release_rejected_pass2_capture(cap);
}

/// Joins the two saved draws of a pair, or says why they do not belong together.
fn join(halves: &mut [PendingMicroCapture; 2], several: bool) -> Result<(), Reason> {
    let geometry_only = halves.iter().any(|c| c.sample.unsupported_bindings.iter().any(|u| !pair::is_depth_contents(u.source)));
    let mut links = halves.iter_mut().filter_map(|c| c.sample.pair.as_mut());
    let (Some(a), Some(b)) = (links.next(), links.next()) else { return Err(Reason::PartnerLost) };
    if a.title_frame == 0 || a.title_frame != b.title_frame {
        return Err(Reason::OtherFrame);
    }
    let found = if several { v1::PairMatch::InstanceData } else { v1::PairMatch::OnlyDraws };
    for link in [a, b] {
        (link.r#match, link.geometry_only) = (found as i32, geometry_only);
    }
    Ok(())
}

impl PairBook {
    /// Passes single captures on, and pairs once both draws are saved, complete and known to belong together.
    pub(crate) fn admit(&self, backend: &dyn HostBackend, saved: Vec<PendingMicroCapture>) -> Vec<PendingMicroCapture> {
        let mut out = Vec::with_capacity(saved.len());
        let mut refused = Vec::new();
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        for cap in saved {
            if cap.cancelled || cap.sample.pair.is_none() {
                out.push(cap);
            } else if cap.sample.pair.as_ref().is_some_and(super::is_single) {
                let work = work_of(backend, &cap);
                let hidden = cap.pixels.as_ref().and_then(|p| p.read(&cap)).is_some_and(|n| !super::shows(cap.op_token, n));
                if cap.peek {
                    let end = match (work, hidden) {
                        (Some(0), _) => super::Outcome::Failed(Reason::EmptyWork),
                        (_, true) => super::Outcome::Failed(Reason::NoPixels),
                        _ => super::Outcome::Worked,
                    };
                    super::settle(cap.op_token, end);
                    super::super::release_rejected_pass2_capture(cap);
                    continue;
                }
                if let Some((lost, why)) = lost_inputs(&cap) {
                    super::note_single(|l| l.note_loss(cap.op_token, lost));
                    refused.push((cap, why));
                } else if work == Some(0) {
                    refused.push((cap, Reason::EmptyWork));
                } else if hidden {
                    refused.push((cap, Reason::NoPixels));
                } else if is_dispatch(&cap.sample) && !cap.sample.bindings.iter().any(|b| b.writable_uav) {
                    refused.push((cap, Reason::NoOutput));
                } else {
                    super::note_single(|l| l.note_work(cap.op_token, work.unwrap_or(0)));
                    out.push(cap);
                }
            } else if pair::lost_geometry(&cap.sample) > 0 {
                refused.push((cap, Reason::LostGeometry));
            } else if work_of(backend, &cap) == Some(0) {
                refused.push((cap, Reason::EmptyWork));
            } else {
                held.push(cap);
            }
        }
        for (cap, why) in refused.drain(..) {
            refuse(cap, why);
        }
        for (id, saved) in by_pair(std::mem::take(&mut *held)) {
            match (super::verdict(id), <[PendingMicroCapture; 2]>::try_from(saved)) {
                (Verdict::Good { several }, Ok(mut halves)) => match join(&mut halves, several) {
                    Ok(()) => {
                        if halves[0].sample.pair.as_ref().is_some_and(|l| l.geometry_only) {
                            super::note_geometry_only(id);
                        }
                        out.extend(halves);
                    }
                    Err(why) => refused.extend(halves.map(|c| (c, why))),
                },
                (Verdict::Dead(why), Ok(halves)) => refused.extend(halves.map(|c| (c, why))),
                (Verdict::Dead(why), Err(half)) => refused.extend(half.into_iter().map(|c| (c, why))),
                (Verdict::Wait, Ok(halves)) => held.extend(halves),
                (Verdict::Wait | Verdict::Good { .. }, Err(half)) => held.extend(half),
            }
        }
        drop(held);
        for (cap, why) in refused {
            refuse(cap, why);
        }
        out
    }

    pub(crate) fn clear(&self) {
        let held = std::mem::take(&mut *self.held.lock().unwrap_or_else(|e| e.into_inner()));
        for cap in held {
            refuse(cap, Reason::StillInFlight);
        }
    }

    #[cfg(test)]
    pub(crate) fn hold_for_test(&self, cap: PendingMicroCapture) {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).push(cap);
    }

    #[cfg(test)]
    pub(crate) fn held_for_test(&self) -> usize {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

fn by_pair(held: Vec<PendingMicroCapture>) -> Vec<(u64, Vec<PendingMicroCapture>)> {
    let mut out: Vec<(u64, Vec<PendingMicroCapture>)> = Vec::new();
    for cap in held {
        let id = cap.sample.pair.as_ref().map_or(0, |l| l.pair_id);
        match out.iter_mut().find(|(i, _)| *i == id) {
            Some((_, halves)) => halves.push(cap),
            None => out.push((id, vec![cap])),
        }
    }
    out
}
