//! Reads the staged copies of finished submissions back, stores their bytes and hands the samples to the recorder.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::HostBackend;
use vesuvite_perf_format::recorder::{self, InputDropReason, PipelineInputSubmission, Publish};
use vesuvite_perf_format::{BlobStore, StoredBlob, v1};

use super::{
    CacheCandidate, PendingMicroCapture, PublishStats, StagedBindingSlice, StagedSliceKind, blob_cache, host_texture_eligible_gen, pairs,
    warn_targeted_skip,
};

/// One sample for the recorder, with the memory it may use there.
pub(super) type Charged = (recorder::InputBacklogGuard, PipelineInputSubmission);

fn readback_slice_bounds_ok(slice: &StagedSliceKind, staging_bytes: u64) -> bool {
    match *slice {
        StagedSliceKind::Buffer { staging_offset, byte_len } => {
            staging_offset.checked_add(byte_len).is_some_and(|end| end <= staging_bytes)
        }
        StagedSliceKind::Texture { staging_offset, rows } => {
            let packed_len = rows.bytes();
            let mut ok = true;
            rows.runs(|src_off, dst_off, len| {
                let src_ok = staging_offset
                    .checked_add(src_off as u64)
                    .and_then(|start| start.checked_add(len as u64))
                    .is_some_and(|end| end <= staging_bytes);
                let dst_ok = dst_off.checked_add(len).is_some_and(|end| end <= packed_len);
                if !src_ok || !dst_ok {
                    ok = false;
                }
            });
            ok
        }
    }
}

fn record_cache_candidate(
    cache: &blob_cache::PersistedBlobCache,
    candidate: &CacheCandidate,
    sha256: [u8; 32],
    store_root: &std::path::Path,
) {
    match candidate {
        CacheCandidate::Texture { key, tex, captured_gen, byte_len } => {
            if let Some(t) = tex.upgrade()
                && host_texture_eligible_gen(&t) == Some(*captured_gen)
            {
                cache.insert_texture(*key, *captured_gen, sha256, *byte_len, store_root);
            }
        }
        CacheCandidate::Buffer { key, captured_gen } => {
            if crate::resource::buffer_dirty_tracker().eligible_generation(key.buffer)
                == Some(*captured_gen)
            {
                cache.insert_buffer(*key, *captured_gen, sha256, store_root);
            }
        }
    }
}

pub(super) fn complete_and_publish_hang_drain(
    backend: &dyn HostBackend,
    submission_id: u64,
    captures: Vec<PendingMicroCapture>,
    submit_fn: impl FnMut(Vec<Charged>) -> Publish,
) -> PublishStats {
    complete_and_publish_inner(backend, None, submission_id, captures, true, submit_fn)
}

pub(super) fn complete_and_publish_with_submit(
    backend: &dyn HostBackend,
    blob_cache: Option<&blob_cache::PersistedBlobCache>,
    submission_id: u64,
    captures: Vec<PendingMicroCapture>,
    submit_fn: impl FnMut(Vec<Charged>) -> Publish,
) {
    let _ = complete_and_publish_inner(backend, blob_cache, submission_id, captures, false, submit_fn);
}

#[derive(Clone, Copy)]
struct SyncConstPtr(*const u8);

// SAFETY: readback_slice_bounds_ok checks every slice read and the staging lease stays alive until std::thread::scope joins.
unsafe impl Send for SyncConstPtr {}
unsafe impl Sync for SyncConstPtr {}

struct SlicePersistResult {
    sha256: [u8; 32],
    inline_blob: Option<v1::PipelineInputBlob>,
    bytes: u64,
    /// What the blob store grew by.
    grew: u64,
}

fn pack_staged_slice(ptr: *const u8, kind: &StagedSliceKind) -> Vec<u8> {
    match *kind {
        StagedSliceKind::Buffer { staging_offset, byte_len } => {
            let len = byte_len as usize;
            let mut buf = vec![0u8; len];
            if len > 0 {
                // SAFETY: readback_slice_bounds_ok verified [staging_offset..+len] within the mapped staging buffer.
                unsafe {
                    std::ptr::copy_nonoverlapping(ptr.add(staging_offset as usize), buf.as_mut_ptr(), len);
                }
            }
            buf
        }
        StagedSliceKind::Texture { staging_offset, rows } => {
            let mut buf = vec![0u8; rows.bytes()];
            rows.runs(|src_off, dst_off, len| {
                // SAFETY: readback_slice_bounds_ok verified every BackRows run lies within staging and packed output buffers.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ptr.add(staging_offset as usize + src_off),
                        buf.as_mut_ptr().add(dst_off),
                        len,
                    );
                }
            });
            buf
        }
    }
}

fn persist_one_slice(
    ptr: *const u8,
    slice: &StagedBindingSlice,
    blob_store: Option<&BlobStore>,
) -> std::io::Result<SlicePersistResult> {
    let packed = pack_staged_slice(ptr, &slice.kind);
    let bytes = packed.len() as u64;
    if let Some(store) = blob_store {
        let StoredBlob { sha256, grew } = store.store(&packed)?;
        Ok(SlicePersistResult {
            sha256,
            inline_blob: None,
            bytes,
            grew,
        })
    } else {
        let blob = v1::PipelineInputBlob::from_bytes(packed);
        let sha256: [u8; 32] = blob.sha256.as_slice().try_into().expect("32-byte sha256");
        Ok(SlicePersistResult { sha256, inline_blob: Some(blob), bytes, grew: 0 })
    }
}

fn persist_slices_parallel(
    ptr: *const u8,
    slices: &[StagedBindingSlice],
    blob_store: Option<&BlobStore>,
) -> Result<Vec<SlicePersistResult>, (usize, std::io::Error)> {
    if slices.is_empty() {
        return Ok(Vec::new());
    }
    let worker_count = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
        .min(slices.len());
    if worker_count == 1 {
        let mut out = Vec::with_capacity(slices.len());
        for (idx, slice) in slices.iter().enumerate() {
            out.push(persist_one_slice(ptr, slice, blob_store).map_err(|err| (idx, err))?);
        }
        return Ok(out);
    }

    let sync_ptr = SyncConstPtr(ptr);
    let next_idx = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let worker_results: Vec<Result<Vec<(usize, SlicePersistResult)>, (usize, std::io::Error)>> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for _ in 0..worker_count {
                let next_idx = &next_idx;
                let failed = &failed;
                handles.push(scope.spawn(move || {
                    let _keep = sync_ptr;
                    let mut local = Vec::new();
                    loop {
                        if failed.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= slices.len() {
                            break;
                        }
                        match persist_one_slice(_keep.0, &slices[idx], blob_store) {
                            Ok(res) => local.push((idx, res)),
                            Err(err) => {
                                failed.store(true, Ordering::Release);
                                return Err((idx, err));
                            }
                        }
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("micro_capture blob publish worker panicked"))
                .collect()
        });

    let mut ordered: Vec<Option<SlicePersistResult>> = (0..slices.len()).map(|_| None).collect();
    for res in worker_results {
        for (idx, item) in res? {
            ordered[idx] = Some(item);
        }
    }
    Ok(ordered
        .into_iter()
        .map(|item| item.expect("every staged slice processed"))
        .collect())
}

/// One capture whose bytes are on disk or inline, ready for the recorder.
struct Prepared {
    guard: recorder::InputBacklogGuard,
    submission: PipelineInputSubmission,
    blobs: u64,
    bytes: u64,
    written: u64,
    grew: u64,
}

/// Heap slots the shader found null are no lost inputs: the sample names them apart, and a replay leaves them null.
fn move_null_slots(cap: &mut PendingMicroCapture) {
    let details = std::mem::take(&mut cap.unsupported_details);
    let entries = std::mem::take(&mut cap.sample.unsupported_bindings);
    for (entry, detail) in entries.into_iter().zip(details) {
        if detail == super::HEAP_SLOT_NULL {
            cap.sample.null_heap_slots.push(entry.table_slot_offset);
        } else {
            cap.sample.unsupported_bindings.push(entry);
            cap.unsupported_details.push(detail);
        }
    }
    cap.sample.null_heap_slots.sort_unstable();
    cap.sample.null_heap_slots.dedup();
}

fn prepare_publication(
    backend: &dyn HostBackend,
    blob_cache: Option<&blob_cache::PersistedBlobCache>,
    submission_id: u64,
    cap: &mut PendingMicroCapture,
    hang_drain: bool,
) -> Option<Prepared> {
    let blob_store = cap.blob_dir.as_deref().map(BlobStore::new);
    let (inline_packed_bytes, inline_blob_count) = if blob_store.is_some() {
        (0u64, 0usize)
    } else {
        let total = cap
            .slices
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.kind.packed_bytes()));
        (total, cap.slices.len())
    };
    let string_bytes = (cap.pipeline_name.len() as u64)
        .saturating_add(
            cap.stage_shader_hashes
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.len() as u64)),
        )
        .saturating_add(
            cap.unsupported_details
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.len() as u64)),
        );
    let charge = recorder::conservative_input_charge_bytes(
        inline_packed_bytes,
        inline_blob_count,
        &cap.sample,
        string_bytes,
    );
    let guard = match recorder::try_reserve_pipeline_input_for(cap.session_id, charge) {
        Ok(g) => g,
        Err(err) => {
            tracing::warn!(
                pipeline_id = cap.pipeline_id,
                pipeline_name = %cap.pipeline_name,
                targeted = cap.targeted,
                hang_drain,
                charge_bytes = charge,
                inline_packed_bytes,
                inline_blob_count,
                bindings = cap.sample.bindings.len(),
                blob_dir_present = blob_store.is_some(),
                err = ?err,
                reason = "host_backlog_full",
                "micro_capture: capture skipped"
            );
            cap.release_quota_slot();
            return None;
        }
    };

    let mut blobs: Vec<v1::PipelineInputBlob> = Vec::new();
    let mut cap_blobs = 0u64;
    let mut cap_bytes = 0u64;
    let mut cap_written = 0u64;
    let mut cap_grew = 0u64;
    if !cap.slices.is_empty() {
        let mapped = cap.staging.as_ref().and_then(|lease| {
            backend
                .buffer_mapped_ptr(lease.buffer())
                .map(|ptr| (ptr as *const u8, lease.size_bytes()))
        });
        let Some((ptr, staging_bytes)) = mapped else {
            tracing::warn!(
                pipeline_id = cap.pipeline_id,
                pipeline_name = %cap.pipeline_name,
                targeted = cap.targeted,
                hang_drain,
                reason = "staging_not_mapped",
                "micro_capture: capture skipped"
            );
            drop(guard);
            cap.release_quota_slot();
            let _ =
                recorder::record_input_drop_for(cap.session_id, InputDropReason::ReadbackFailed);
            return None;
        };
        if !cap
            .slices
            .iter()
            .all(|slice| readback_slice_bounds_ok(&slice.kind, staging_bytes))
        {
            tracing::warn!(
                pipeline_id = cap.pipeline_id,
                pipeline_name = %cap.pipeline_name,
                targeted = cap.targeted,
                hang_drain,
                staging_bytes,
                reason = "staging_bounds_invalid",
                "micro_capture: capture skipped"
            );
            drop(guard);
            cap.release_quota_slot();
            let _ =
                recorder::record_input_drop_for(cap.session_id, InputDropReason::ReadbackFailed);
            return None;
        }
        let listed = cap.sample.pair.as_ref().is_some_and(pairs::is_single);
        if listed && !pairs::has_room(cap.slices.iter().map(|s| s.kind.packed_bytes()).sum()) {
            drop(guard);
            pairs::fail(cap.op_token, pairs::Reason::SizeLimit);
            cap.release_quota_slot();
            let _ = recorder::record_input_drop_for(cap.session_id, InputDropReason::PassCapExceeded);
            return None;
        }
        let persisted = match persist_slices_parallel(ptr, &cap.slices, blob_store.as_ref()) {
            Ok(results) => results,
            Err((slice_idx, err)) => {
                tracing::warn!(
                    pipeline_id = cap.pipeline_id,
                    pipeline_name = %cap.pipeline_name,
                    targeted = cap.targeted,
                    hang_drain,
                    slice_idx,
                    %err,
                    reason = "blob_store_put_failed",
                    "micro_capture: capture skipped"
                );
                drop(guard);
                cap.release_quota_slot();
                let _ = recorder::record_input_drop_for(
                    cap.session_id,
                    InputDropReason::ReadbackFailed,
                );
                return None;
            }
        };
        if listed {
            pairs::note_stored(persisted.iter().map(|p| if p.inline_blob.is_some() { p.bytes } else { p.grew }).sum());
        }
        let mut seen_hashes: HashSet<[u8; 32]> = HashSet::new();
        for (slice, res) in cap.slices.iter().zip(persisted) {
            for &binding_idx in &slice.binding_indices {
                if let Some(binding) = cap.sample.bindings.get_mut(binding_idx) {
                    binding.blob_sha256 = res.sha256.to_vec();
                }
            }
            if seen_hashes.insert(res.sha256) {
                cap_blobs = cap_blobs.saturating_add(1);
                if let Some(blob) = res.inline_blob {
                    blobs.push(blob);
                }
            }
            if let (Some(store), Some(cache), Some(candidate)) =
                (blob_store.as_ref(), blob_cache, slice.cache_candidate.as_ref())
            {
                record_cache_candidate(cache, candidate, res.sha256, store.root());
            }
            cap_bytes = cap_bytes.saturating_add(res.bytes);
            cap_written = cap_written.saturating_add(u64::from(res.grew > 0));
            cap_grew = cap_grew.saturating_add(res.grew);
        }
        if !hang_drain
            && let Some(lease) = cap.staging.as_ref()
        {
            lease.arm_recycle();
        }
    }

    // A pair's first draw waited for the second and keeps its own submission.
    if cap.sample.submission_id == 0 {
        cap.sample.submission_id = submission_id;
    }
    // A draw recorded alone is an ordinary sample in the file.
    if cap.sample.pair.as_ref().is_some_and(pairs::is_single) {
        cap.sample.pair = None;
    }
    move_null_slots(cap);
    let submission = PipelineInputSubmission {
        pipeline_name: std::mem::take(&mut cap.pipeline_name),
        stage_shader_hashes: std::mem::take(&mut cap.stage_shader_hashes),
        unsupported_details: std::mem::take(&mut cap.unsupported_details),
        sample: std::mem::take(&mut cap.sample),
        blobs,
    };
    Some(Prepared { guard, submission, blobs: cap_blobs, bytes: cap_bytes, written: cap_written, grew: cap_grew })
}

/// The captures in the units they are written in: a pair together, all others alone.
fn units(captures: Vec<PendingMicroCapture>) -> Vec<Vec<PendingMicroCapture>> {
    let mut out: Vec<Vec<PendingMicroCapture>> = Vec::with_capacity(captures.len());
    for cap in captures {
        let id = cap.sample.pair.as_ref().map(|l| l.pair_id);
        let same = |u: &&mut Vec<PendingMicroCapture>| id.is_some() && u[0].sample.pair.as_ref().map(|l| l.pair_id) == id;
        match out.iter_mut().find(same) {
            Some(unit) => unit.push(cap),
            None => out.push(vec![cap]),
        }
    }
    out
}

const FULL_RETRIES: u32 = 100;
const FULL_RETRY_WAIT: Duration = Duration::from_millis(10);

/// Hands a unit over whole; a pair waits for room in the writer's queue, since the title may never draw it so again.
fn hand_over(ready: Vec<Charged>, session_id: u64, is_pair: bool, submit_fn: &mut impl FnMut(Vec<Charged>) -> Publish) -> Publish {
    if !is_pair {
        return submit_fn(ready);
    }
    let submissions: Vec<PipelineInputSubmission> = ready.iter().map(|(_, s)| s.clone()).collect();
    let mut result = submit_fn(ready);
    for _ in 0..FULL_RETRIES {
        if result != Publish::Full {
            break;
        }
        std::thread::sleep(FULL_RETRY_WAIT);
        let reserve = |s: &PipelineInputSubmission| recorder::try_reserve_pipeline_input_for(session_id, recorder::exact_submission_charge_bytes(s));
        result = match submissions.iter().map(reserve).collect::<Result<Vec<_>, _>>() {
            Ok(guards) => submit_fn(guards.into_iter().zip(submissions.iter().cloned()).collect()),
            Err(err) => err,
        };
    }
    result
}

fn complete_and_publish_inner(
    backend: &dyn HostBackend,
    blob_cache: Option<&blob_cache::PersistedBlobCache>,
    submission_id: u64,
    captures: Vec<PendingMicroCapture>,
    hang_drain: bool,
    mut submit_fn: impl FnMut(Vec<Charged>) -> Publish,
) -> PublishStats {
    let started = Instant::now();
    let capture_count = captures.len();
    let mut stats = PublishStats::default();
    let mut total_bytes = 0u64;
    let mut total_written = 0u64;
    let mut total_grew = 0u64;
    for mut unit in units(captures) {
        let is_pair = unit[0].sample.pair.is_some();
        // A hang drain finds draws the pair book has not joined.
        let single = unit[0].sample.pair.as_ref().is_some_and(pairs::is_single);
        let joined = |c: &PendingMicroCapture| c.sample.pair.as_ref().is_some_and(|l| l.title_frame != 0);
        if is_pair && (unit.len() != if single { 1 } else { 2 } || !unit.iter().all(joined)) {
            for cap in &mut unit {
                pairs::fail(cap.op_token, pairs::Reason::PartnerLost);
                cap.release_quota_slot();
            }
            continue;
        }
        let mut ready = Vec::with_capacity(unit.len());
        for cap in &mut unit {
            if cap.cancelled || recorder::session_id() != cap.session_id {
                warn_targeted_skip(
                    cap.targeted || hang_drain,
                    cap.pipeline_id,
                    &cap.pipeline_name,
                    if cap.cancelled { "capture_cancelled" } else { "session_mismatch" },
                );
                cap.release_quota_slot();
                continue;
            }
            ready.extend(prepare_publication(backend, blob_cache, submission_id, cap, hang_drain));
        }
        if ready.len() != unit.len() {
            for cap in unit.iter_mut().filter(|_| is_pair) {
                pairs::fail(cap.op_token, pairs::Reason::NotPublished);
                cap.release_quota_slot();
            }
            continue;
        }
        let mut submissions = Vec::with_capacity(ready.len());
        let mut sizes = Vec::with_capacity(ready.len());
        for Prepared { guard, submission, blobs, bytes, written, grew } in ready {
            total_grew = total_grew.saturating_add(grew);
            let heap = submission.sample.bindings.iter().filter(|b| b.source == v1::BindingSourceKind::ResourceHeap as i32).count();
            let explicit = submission.sample.bindings.len() - heap;
            sizes.push((submission.pipeline_name.clone(), explicit, heap, blobs, bytes, written));
            submissions.push((guard, submission));
        }
        let accepted = hand_over(submissions, unit[0].session_id, is_pair, &mut submit_fn) == Publish::Accepted;
        for (cap, (pipeline_name, explicit_bindings, touched_heap_bindings, blobs, bytes, written)) in unit.iter_mut().zip(sizes) {
            if accepted {
                cap.quota_active = false;
                if is_pair {
                    pairs::settle(cap.op_token, pairs::Outcome::Recorded);
                }
                stats.samples = stats.samples.saturating_add(1);
                stats.blobs = stats.blobs.saturating_add(blobs);
                total_bytes = total_bytes.saturating_add(bytes);
                total_written = total_written.saturating_add(written);
                stats.record_session(cap.session_id);
                tracing::info!(
                    pipeline_id = cap.pipeline_id,
                    pipeline = %pipeline_name,
                    explicit_bindings,
                    touched_heap_bindings,
                    dirty_mib = bytes as f64 / (1024.0 * 1024.0),
                    "micro_capture: snapshot recorded"
                );
            } else {
                if is_pair {
                    pairs::fail(cap.op_token, pairs::Reason::NotPublished);
                }
                tracing::warn!(
                    pipeline_id = cap.pipeline_id,
                    pipeline_name = %pipeline_name,
                    targeted = cap.targeted,
                    hang_drain,
                    reason = "recorder_publish_rejected",
                    "micro_capture: capture skipped"
                );
                cap.release_quota_slot();
            }
        }
    }
    if capture_count > 0 {
        tracing::info!(
            samples = stats.samples,
            blobs = stats.blobs,
            blobs_written = total_written,
            bytes = total_bytes,
            store_grew = total_grew,
            elapsed_ms = started.elapsed().as_millis() as u64,
            hang_drain,
            "micro_capture: published submission batch"
        );
    }
    stats
}
