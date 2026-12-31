#[allow(unused_imports)]
use super::*;
use crate::descriptor::cardrec::patch::{self, Patches};

static SIDE_LIST_FAILED: AtomicU64 = AtomicU64::new(0);

/// The submission's side list was not sent: its texture uploads are back on the queue, and the title lists behind it must not run.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct SideListRefused {
    pub(super) why: &'static str,
}

/// Whether `VSV_DIAG_DROP_COPY_BARRIER`'s value asks for the syncval positive control.
#[cfg(any(feature = "diagnostics", test))]
fn positive_control_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Syncval positive control (diagnostics): the side list leaves out its trailing copy-to-all barrier, which the title's lists after it need, so a validation run that reports it proves submit-time checks across command buffers are live.
#[cfg(feature = "diagnostics")]
fn positive_control_drops_trailing_barrier() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = positive_control_asked(std::env::var("VSV_DIAG_DROP_COPY_BARRIER").ok().as_deref());
        if on {
            tracing::warn!("host: VSV_DIAG_DROP_COPY_BARRIER=1: every side list leaves out its trailing copy barrier (syncval positive control)");
        }
        on
    })
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
const fn positive_control_drops_trailing_barrier() -> bool {
    false
}

/// A side list that did not go out: counted and said, its shadow ops abandoned; returns the failures so far.
fn side_list_failed(
    why: &'static str,
    error: &str,
    batch: &mut SideSendBatch,
    objects: usize,
    readbacks: usize,
) -> u64 {
    let n = SIDE_LIST_FAILED.fetch_add(1, Ordering::Relaxed) + 1;
    let ops = batch.shadow_ops.take().map_or(0, |ops| {
        let len = ops.len();
        ops.abandon(why, false);
        len
    });
    if vesuvite_core::should_warn_pow2(n) {
        tracing::error!(
            why,
            error,
            objects,
            readbacks,
            ops,
            card_seq = batch.card_seq,
            failed = n,
            "host: the graphics side list was not sent; its texture uploads are requeued, its other uploads never ran (counted, logged at power-of-two failures)"
        );
    }
    batch.card_ring_reserve = None;
    batch.card_seq = None;
    batch.object_hosts.clear();
    batch.war_reads.clear();
    batch.retain.reset();
    n
}

fn after_fold_needed(
    fp: &mut CopyBufferFootprint,
    readback: &[crate::shadow::OwnedSend],
    ops: Option<&crate::shadow::ShadowOpBatch>,
) -> bool {
    if readback.iter().any(|s| s.len > 0 && fp.conflicts_with(side(s.copy.buffer, s.dst_offset, s.len), side(s.upload.id(), s.offset, s.len), s.copy.is_pooled())) {
        return true;
    }
    ops.is_some_and(|batch| batch.copy_sides().any(|(dst, src, len)| fp.conflicts_with(side(dst.0, dst.1, len), side(src.0, src.1, len), false)))
}

/// The readback small sends as copy specs: from each send's upload into its copy, pooled when the copy is.
fn readback_copy_specs<S: OwnedSendView>(sends: &[S]) -> Vec<CopySpec> {
    sends.iter().map(CopySpec::from_owned_send).collect()
}

fn partition_object_uploads<T>(
    uploads: Vec<T>,
    failed: &[bool],
    host_of: impl Fn(&T) -> usize,
) -> (Vec<T>, Vec<T>) {
    let mut failed_hosts = std::collections::BTreeSet::new();
    for (u, &is_failed) in uploads.iter().zip(failed) {
        if is_failed {
            failed_hosts.insert(host_of(u));
        }
    }
    if failed_hosts.is_empty() {
        return (uploads, Vec::new());
    }
    let mut surviving = Vec::with_capacity(uploads.len());
    let mut requeued = Vec::new();
    for u in uploads {
        if failed_hosts.contains(&host_of(&u)) {
            requeued.push(u);
        } else {
            surviving.push(u);
        }
    }
    (surviving, requeued)
}

fn commit_shadow_ops_into_flight(side: &mut SideSendBatch, flight: &mut InFlightSubmit) {
    if let Some(ops) = side.shadow_ops.take() {
        ops.commit(&mut side.retain);
    }
    flight.retain(side.retain.flight_ref());
    side.retain.reset();
}

impl Host {
    /// [`Self::record_side_list`] of a submission with no view records.
    #[cfg(test)]
    pub(super) fn record_side_sends(
        &self,
        submission: u64,
        object_uploads: Vec<crate::texevents::ObjectUpload>,
        small_readback: Vec<crate::shadow::OwnedSend>,
        fold: Option<&Uploads>,
        txn: &mut crate::resource::LayoutTxn,
        side_phase: u32,
    ) -> Result<SideSendBatch, SideListRefused> {
        self.record_side_list(submission, object_uploads, small_readback, fold, Patches::default(), txn, side_phase)
    }

    /// The list ahead of the title's: the objects' fills, then every copy between buffers, `patches` last.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_side_list(
        &self,
        submission: u64,
        mut object_uploads: Vec<crate::texevents::ObjectUpload>,
        small_readback: Vec<crate::shadow::OwnedSend>,
        fold: Option<&Uploads>,
        patches: Patches,
        txn: &mut crate::resource::LayoutTxn,
        side_phase: u32,
    ) -> Result<SideSendBatch, SideListRefused> {
        use vesuvite_gpu_abi::{
            BarrierAccess, BarrierLayout, BarrierSync, GlobalBarrier, TextureCopyLocation,
        };
        let mut batch = SideSendBatch { patches, ..SideSendBatch::default() };
        let readbacks = small_readback.len();
        let stage_t0 = Instant::now();
        crate::titleslab::flush_retired();

        let mut ops = crate::shadow::ShadowOpBatch::take(submission);
        if crate::shadow::has_card_dirty() {
            let seq = self.card_send_seq.fetch_add(1, Ordering::AcqRel) + 1;
            let dirty = crate::shadow::card_dirty(seq);
            let total: u64 =
                dirty.iter().flat_map(|(_, ranges)| ranges.iter()).map(|&(a, b)| b.saturating_sub(a) as u64).sum();
            if total == 0 {
                self.card_send_submitted.fetch_max(seq, Ordering::Release);
            } else {
                let mut ring = self.reserve_card_ring(total).map(|(buffer, ptr, res)| {
                    let slice = crate::shadow::RingSlice { buffer, ptr, base: res.offset, len: total, used: 0 };
                    batch.card_ring_reserve = Some(res);
                    slice
                });
                for (shadow, ranges) in dirty {
                    let (cnt, bytes) = ops.stage_card(shadow, ranges, &mut ring);
                    batch.card_sync_stats.0 += cnt;
                    batch.card_sync_stats.1 += bytes;
                }
                if let Some(r) = ring.filter(|r| r.used > 0 && war_diag::war_on()) {
                    batch.war_reads.push(war_diag::WarRange {
                        space: WarSpace::Buffer(r.buffer),
                        lo: r.base,
                        hi: r.base + r.used,
                        kind: WarKind::CardRing,
                    });
                }
                batch.card_seq = Some(seq);
            }
        }
        super::execute::record_prep_subphase(super::execute::PrepPhase::SideStage, stage_t0.elapsed());
        if war_diag::war_on() {
            batch.war_reads.extend(view_records::war_reads(&batch.patches));
            let reads = ops.piece_reads().map(|(buffer, lo, hi)| war_diag::WarRange {
                space: WarSpace::Buffer(buffer),
                lo,
                hi,
                kind: WarKind::StagingCut,
            });
            batch.war_reads.extend(reads);
        }

        let readback_copies = readback_copy_specs(&small_readback);

        let has_objects = !object_uploads.is_empty();
        let has_fold = fold.is_some_and(|up| up.phases() > 0);
        let has_side_copies = !readback_copies.is_empty() || !ops.is_empty();
        let has_patches = !batch.patches.steps().is_empty();
        // `execute` refuses such a submission before it comes here, with nothing of the title's taken.
        if batch.patches.lacks_memory() {
            const WHY: &str = "view_records";
            batch.shadow_ops = Some(ops);
            side_list_failed(WHY, "no upload memory for the changed view records and tables", &mut batch, object_uploads.len(), readbacks);
            crate::texevents::requeue_objects(object_uploads);
            return Err(SideListRefused { why: WHY });
        }
        let has_buf_copies = has_fold || has_side_copies || has_patches;
        if !has_objects && !has_buf_copies {
            if let Some(seq) = batch.card_seq.take() {
                self.card_send_submitted.fetch_max(seq, Ordering::Release);
            }
            return Ok(batch);
        }
        batch.shadow_ops = Some(ops);

        let cmd = match self.acquire_helper_list(QueueKind::Graphics) {
            Ok(cmd) => cmd,
            Err(e) => {
                side_list_failed("create", &e.to_string(), &mut batch, object_uploads.len(), readbacks);
                crate::texevents::requeue_objects(object_uploads);
                return Err(SideListRefused { why: "create" });
            }
        };
        crate::cardzones::layer_on(crate::cardzones::queue_of(QueueKind::Graphics), cmd, false, "layer: uploads and copies of the side list");

        let mut requeued_objects = Vec::new();
        let mut sent_objects = Vec::new();
        let objects_t0 = Instant::now();
        if has_objects {
            let mut retile_upload_idxs = Vec::new();
            let mut retile_jobs = Vec::new();
            for (idx, u) in object_uploads.iter_mut().enumerate() {
                if let Some(job) = u.retile.take() {
                    retile_upload_idxs.push(idx);
                    retile_jobs.push(job);
                }
            }
            let ok = crate::retile::record_jobs(self.backend, cmd, &retile_jobs);
            let mut retile_jobs: Vec<Option<crate::retile::RetileJob>> = retile_jobs.into_iter().map(Some).collect();
            let mut failed_uploads = vec![false; object_uploads.len()];
            let mut extra_held: Vec<OwnedBuffer> = Vec::new();
            for (job_i, &idx) in retile_upload_idxs.iter().enumerate() {
                if ok.get(job_i) {
                    object_uploads[idx].retile = retile_jobs[job_i].take();
                    continue;
                }
                let Some(job) = retile_jobs[job_i].as_ref() else {
                    continue;
                };
                let old_at = job.dst_at();
                let recovered = job.cpu_fallback().and_then(|(cpu_buf, cpu_at)| {
                    rebase_footprints(&mut object_uploads[idx].copies, old_at, cpu_at).then_some(cpu_buf)
                });
                if let Some(cpu_buf) = recovered {
                    let old = std::mem::replace(&mut object_uploads[idx].buffer, cpu_buf);
                    extra_held.push(old);
                } else {
                    failed_uploads[idx] = true;
                    object_uploads[idx].retile = retile_jobs[job_i].take();
                }
            }
            let (kept, requeued) =
                partition_object_uploads(object_uploads, &failed_uploads, |u| Arc::as_ptr(&u.host) as usize);
            object_uploads = kept;
            if !requeued.is_empty() {
                let mut retry_retile = false;
                for u in &requeued {
                    extra_held.push(u.buffer.clone());
                    if let Some(job) = u.retile.as_ref() {
                        extra_held.push(job.upload_buffer());
                        retry_retile = true;
                    }
                }
                if retry_retile {
                    let waw = GlobalBarrier {
                        sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COMPUTE_SHADING.0],
                        access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::UNORDERED_ACCESS.0],
                    };
                    self.backend.cmd_barrier(cmd, &[waw], &[], &[]);
                }
                batch.object_hosts = self.zero_unfilled(cmd, &requeued, txn, &mut extra_held);
                requeued_objects = requeued;
            }
            let retile_jobs: Vec<crate::retile::RetileJob> = retile_jobs.into_iter().flatten().collect();
            if !retile_jobs.is_empty() {
                batch.retain.retain_owned(retile_jobs);
            }
            if !extra_held.is_empty() {
                batch.retain.retain_owned(extra_held);
            }
            if !object_uploads.is_empty() {
                let mut seen = std::collections::BTreeSet::new();
                let mut to_copy = Vec::new();
                let mut to_srv = Vec::new();
                for u in &object_uploads {
                    if !seen.insert(Arc::as_ptr(&u.host) as usize) {
                        continue;
                    }
                    batch.object_hosts.push(u.host.clone());
                    first_fill::copy_brackets(&u.host, txn, &mut to_copy, &mut to_srv);
                }
                if !to_copy.is_empty() {
                    self.backend.cmd_barrier(cmd, &[], &to_copy, &[]);
                }
                debug_assert!(
                    {
                        let mut written = std::collections::BTreeSet::new();
                        object_uploads.iter().all(|u| u.copies.iter().all(|&(sub, _)| written.insert((u.host.image, sub))))
                    },
                    "an (image, subresource) is copied twice in one object upload list"
                );
                for u in &object_uploads {
                    for &(subresource, footprint) in &u.copies {
                        let dst = TextureCopyLocation::SubresourceIndex { image: u.host.image, subresource };
                        let src = TextureCopyLocation::PlacedFootprint { buffer: u.buffer.id(), footprint };
                        self.backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
                        COPY_BYTES.fetch_add(footprint_bytes(&footprint), Ordering::Relaxed);
                    }
                }
                if !to_srv.is_empty() {
                    self.backend.cmd_barrier(cmd, &[], &to_srv, &[]);
                }
                sent_objects = object_uploads;
            }
        }

        super::execute::record_prep_subphase(super::execute::PrepPhase::SideObjects, objects_t0.elapsed());

        let mut plan_refused: Option<String> = None;
        if has_buf_copies {
            let staged = batch.shadow_ops.as_ref().is_some_and(|ops| !ops.is_empty());
            let read = if staged { BarrierAccess::COPY_SOURCE.0 } else { 0 };
            let before = GlobalBarrier {
                sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0 | read],
            };
            self.backend.cmd_barrier(cmd, &[before], &[], &[]);

            'copies: {
                if let Some(up) = fold.filter(|_| has_fold) {
                    let (stats, mut fold_fp) = match self.record_uploads(cmd, up) {
                        Ok(recorded) => recorded,
                        Err(e) => {
                            plan_refused = Some(e.to_string());
                            break 'copies;
                        }
                    };
                    batch.small_send_stats = stats.small_send;
                    if vk_stats_on() && stats.copy_send.0 > 0 {
                        COPY_STAT_COPY_SEND_CNT.fetch_add(stats.copy_send.0, Ordering::Relaxed);
                        COPY_STAT_COPY_SEND_BYTES.fetch_add(stats.copy_send.1, Ordering::Relaxed);
                    }
                    if has_side_copies
                        && after_fold_needed(&mut fold_fp, &small_readback, batch.shadow_ops.as_ref().filter(|_| staged))
                    {
                        let after_fold = GlobalBarrier {
                            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0 | BarrierAccess::COPY_SOURCE.0],
                        };
                        self.backend.cmd_barrier(cmd, &[after_fold], &[], &[]);
                    }
                }

                let small_t0 = Instant::now();
                if !readback_copies.is_empty() {
                    let (cnt, bytes) = self.record_copy_specs(cmd, &readback_copies);
                    batch.small_send_stats.0 += cnt;
                    batch.small_send_stats.1 = batch.small_send_stats.1.saturating_add(bytes);
                    batch.retain.retain_owned(small_readback);
                }

                if let Some(ops) = batch.shadow_ops.as_ref().filter(|_| staged) {
                    let waw = GlobalBarrier {
                        sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                        access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
                    };
                    let (_, bytes) = ops.record(
                        |dst, src, regions: &[CopyBufferRegion]| {
                            self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions)
                        },
                        || self.backend.cmd_barrier(cmd, &[waw], &[], &[]),
                    );
                    COPY_BYTES.fetch_add(bytes, Ordering::Relaxed);
                }

                super::execute::record_prep_subphase(super::execute::PrepPhase::SideSmall, small_t0.elapsed());

                if has_patches {
                    let bytes = patch::timed(|| self.record_view_records(cmd, &batch.patches));
                    COPY_BYTES.fetch_add(bytes, Ordering::Relaxed);
                }

                // For shaders of every stage that read by address, too.
                let trailing = GlobalBarrier {
                    sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
                    access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COMMON.0],
                };
                if !positive_control_drops_trailing_barrier() {
                    self.backend.cmd_barrier(cmd, &[trailing], &[], &[]);
                }
            }
        }

        crate::cardzones::layer_close(cmd);
        let refused = match self.backend.close_cmd_list(cmd) {
            Err(e) => Some(("close", e.to_string())),
            Ok(()) => plan_refused.map(|e| ("copy_plan", e)).or_else(|| {
                self.backend.cmd_fault(cmd).map(|fault| {
                    POISONED_BATCH.hit();
                    ("poisoned", format!("{fault:?}"))
                })
            }),
        };
        if let Some((why, error)) = refused {
            self.backend.discard_cmd_list(cmd);
            self.release_helper_list(QueueKind::Graphics, cmd);
            let objects = batch.object_hosts.len();
            side_list_failed(why, &error, &mut batch, objects, readbacks);
            requeued_objects.append(&mut sent_objects);
            crate::texevents::requeue_objects(requeued_objects);
            return Err(SideListRefused { why });
        }
        crate::texevents::requeue_objects(requeued_objects);
        batch.sent_objects = sent_objects;
        for h in batch.object_hosts.drain(..) {
            h.stage(txn, side_phase, crate::barriers::WHOLE, BarrierLayout::SHADER_RESOURCE.0);
            h.set_on_card();
        }
        batch.cmd = Some(cmd);
        Ok(batch)
    }

    /// The side list went out at graphics timeline value `fence_val`, with `fold`'s uploads when they were recorded into it.
    pub(super) fn commit_side_send(
        &self,
        side: &mut SideSendBatch,
        flight: &mut InFlightSubmit,
        fence_val: u64,
        fold: Option<&Uploads>,
    ) {
        if !side.sent_objects.is_empty() {
            flight.retain_owned(std::mem::take(&mut side.sent_objects));
        }
        if let Some(up) = fold.filter(|up| up.phases() > 0) {
            up.landed();
        }
        if let Some(res) = side.card_ring_reserve.take() {
            let mut guard = self.card_ring.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ring) = guard.as_mut() {
                ring.state.commit(res, fence_val);
            }
        }
        if let Some(seq) = side.card_seq.take() {
            self.card_send_submitted.fetch_max(seq, Ordering::Release);
        }
        let records = side.patches.sent();
        if !records.is_empty() {
            flight.retain_owned(records);
        }
        commit_shadow_ops_into_flight(side, flight);
        if vk_stats_on() {
            if side.small_send_stats.0 > 0 {
                COPY_STAT_SMALL_SEND_CNT.fetch_add(side.small_send_stats.0, Ordering::Relaxed);
                COPY_STAT_SMALL_SEND_BYTES.fetch_add(side.small_send_stats.1, Ordering::Relaxed);
            }
            if side.card_sync_stats.0 > 0 {
                COPY_STAT_CARD_SYNC_CNT.fetch_add(side.card_sync_stats.0, Ordering::Relaxed);
                COPY_STAT_CARD_SYNC_BYTES.fetch_add(side.card_sync_stats.1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn only_one_asks_for_the_syncval_positive_control() {
        assert!(positive_control_asked(Some("1")));
        assert!(positive_control_asked(Some(" 1 ")));
        for off in [None, Some(""), Some("0"), Some("true")] {
            assert!(!positive_control_asked(off), "{off:?}");
        }
    }

    #[cfg(not(feature = "diagnostics"))]
    #[test]
    fn a_release_build_never_drops_the_barrier() {
        const DROPS: bool = positive_control_drops_trailing_barrier();
        assert!(!DROPS);
    }

    #[test]
    fn a_failed_side_list_is_counted_and_its_ops_abandoned() {
        let before = SIDE_LIST_FAILED.load(Ordering::Relaxed);
        let mut batch = SideSendBatch {
            shadow_ops: Some(crate::shadow::test_ops(BufferId::from_parts(0x7201, 1), &[8, 8])),
            card_seq: Some(3),
            ..SideSendBatch::default()
        };
        let n = side_list_failed("close", "test", &mut batch, 1, 2);
        assert!(n > before);
        assert!(SIDE_LIST_FAILED.load(Ordering::Relaxed) > before);
        assert!(batch.shadow_ops.is_none(), "the ops are abandoned, not left to be dropped");
        assert_eq!(batch.card_seq, None);
    }

    #[test]
    fn a_poisoned_side_list_is_discarded_and_its_uploads_never_land() {
        use crate::host::linux::present::fault_latch_tests::{LatchBackend, Poison};
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let fold = || {
            Uploads::new(
                Vec::new(),
                Vec::new(),
                Some((
                    vec![crate::heapfeed::Queued {
                        buffer: OwnedBuffer::new(BufferId::from_parts(0x7611, 1)),
                        offset: 0,
                        arena: None,
                        at: 0,
                        len: 64,
                        place: 0,
                    }],
                    BufferId::from_parts(0x7610, 1),
                )),
            )
        };
        let record = |submission: u64, up: &Uploads| {
            let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
            let batch = host.record_side_sends(submission, Vec::new(), Vec::new(), Some(up), &mut txn, 0);
            txn.finish();
            batch
        };

        let clean = fold();
        let mut sent = record(0x7600_0001, &clean).expect("control: a clean side list is recorded");
        let cmd = sent.cmd.take().expect("control: a clean side list is handed to submit");
        assert!(b.discarded().is_empty());
        if let Some(ops) = sent.shadow_ops.take() {
            ops.abandon("test", false);
        }
        host.release_helper_list(QueueKind::Graphics, cmd);

        b.poison(Poison::Every);
        let poisoned = fold();
        let batches = POISONED_BATCH.get();
        let side_failed = SIDE_LIST_FAILED.load(Ordering::Relaxed);
        let refused = record(0x7600_0002, &poisoned).err();
        assert_eq!(refused, Some(SideListRefused { why: "poisoned" }), "a poisoned side list is never handed to queue_submit");
        assert_eq!(b.discarded().len(), 1, "the poisoned side list is discarded");
        assert!(b.submitted().is_empty());
        assert!(!poisoned.sent.load(Ordering::Acquire), "the uploads are not committed as landed");
        assert!(POISONED_BATCH.get() > batches);
        assert!(SIDE_LIST_FAILED.load(Ordering::Relaxed) > side_failed);
        host.quiesce_for_shutdown();
    }

    struct FakeSend {
        copy: BufferId,
        pooled: bool,
        uploaded: bool,
        upload: BufferId,
        offset: u64,
        dst_offset: u64,
        len: u64,
    }

    impl super::copy_plan::TestOwnedSendSealed for FakeSend {}

    impl OwnedSendView for FakeSend {
        fn copy_buffer(&self) -> BufferId {
            self.copy
        }
        fn is_pooled(&self) -> bool {
            self.pooled
        }
        fn uploaded(&self) -> bool {
            self.uploaded
        }
        fn upload_id(&self) -> BufferId {
            self.upload
        }
        fn offset(&self) -> u64 {
            self.offset
        }
        fn dst_offset(&self) -> u64 {
            self.dst_offset
        }
        fn len(&self) -> u64 {
            self.len
        }
    }

    #[test]
    fn readback_copies_spec_uses_upload_src_and_pooled_copy_dst() {
        let b = |idx| BufferId::from_parts(idx, 1);
        let send = |copy, pooled, upload| FakeSend { copy, pooled, uploaded: false, upload, offset: 0x40, dst_offset: 0x200, len: 96 };
        let specs = readback_copy_specs(&[send(b(0x7a10), true, b(0x7a11)), send(b(0x7a12), false, b(0x7a13))]);
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].src(), b(0x7a11), "the copy reads the send's upload");
        assert_eq!(specs[0].dst(), CopyDst::Pooled(b(0x7a10)), "it writes the send's copy, through the alias pool when the copy is pooled");
        assert_eq!(specs[1].src(), b(0x7a13));
        assert_eq!(specs[1].dst(), CopyDst::Exact(b(0x7a12)));
        for spec in &specs {
            assert_eq!((spec.offset(), spec.at(), spec.len()), (0x40, 0x200, 96));
            assert!(spec.is_small_send());
        }
    }

    #[test]
    fn a_refused_copy_plan_refuses_the_side_list_and_its_uploads_never_land() {
        use crate::host::linux::present::fault_latch_tests::LatchBackend;
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let misfiled = CopyUp {
            class: CopyClass::Heap,
            to: BufferId::from_parts(0x7620, 1),
            from: OwnedBuffer::new(BufferId::from_parts(0x7621, 1)),
            offset: 0,
            at: 0,
            len: 64,
        };
        let fold = Uploads::new(vec![misfiled], Vec::new(), None);
        let side_failed = SIDE_LIST_FAILED.load(Ordering::Relaxed);
        let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        let refused = host.record_side_sends(0x7620_0001, Vec::new(), Vec::new(), Some(&fold), &mut txn, 0).err();
        txn.finish();
        assert_eq!(refused, Some(SideListRefused { why: "copy_plan" }), "the title lists behind a refused plan are withheld");
        assert_eq!(b.discarded().len(), 1, "the side list is discarded");
        assert!(b.submitted().is_empty());
        assert!(!fold.sent.load(Ordering::Acquire), "the uploads are not committed as landed");
        assert!(SIDE_LIST_FAILED.load(Ordering::Relaxed) > side_failed);
        host.quiesce_for_shutdown();
    }

    pub(in super::super) static OBJECT_QUEUE: Mutex<()> = Mutex::new(());

    fn test_host_texture(base: u64, image: u32) -> (Arc<crate::resource::Placed>, Arc<crate::resource::HostTexture>) {
        let mut tex_words = [0u32; 14];
        tex_words[0] = 3;
        tex_words[4] = 64;
        tex_words[6] = 64;
        tex_words[7] = (1 << 16) | 1;
        tex_words[8] = 28;
        let placed = crate::resource::test_hosted_texture(base, &tex_words, ImageId::from_parts(image, 1));
        let host = crate::resource::host_copy_made(placed.this()).expect("host texture");
        (placed, host)
    }

    fn test_upload(
        host: &Arc<crate::resource::HostTexture>,
        placed: &Arc<crate::resource::Placed>,
        buf_idx: u32,
        sub: u32,
        offset: u64,
    ) -> crate::texevents::ObjectUpload {
        crate::texevents::ObjectUpload {
            host: host.clone(),
            placed: Some(crate::resource::PlacedRef::new(placed.clone())),
            buffer: OwnedBuffer::new(BufferId::from_parts(buf_idx, 1)),
            copies: vec![(sub, PlacedSubresourceFootprint { offset, footprint: Default::default() })],
            retile: None,
        }
    }

    fn take_queued_from(buffer: BufferId) -> Vec<crate::texevents::ObjectUpload> {
        let (mine, others): (Vec<_>, Vec<_>) =
            crate::texevents::take_objects().into_iter().partition(|u| u.buffer.id() == buffer);
        crate::texevents::requeue_objects(others);
        mine
    }

    #[test]
    fn refused_side_submission_requeues_the_recorded_upload() {
        use crate::host::linux::present::fault_latch_tests::LatchBackend;

        let _queue = OBJECT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let backend = LatchBackend::new();
        backend.fail_on_signal(1);
        let host = Host::create_with_backend(backend).expect("mock host");
        let (placed, tex) = test_host_texture(0x7641_0000_0000, 0x7651);
        let upload = test_upload(&tex, &placed, 0x7652, 0, 0);
        let buffer = upload.buffer.id();
        let phases = SubmissionPhases::new();
        let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        let mut side = host.record_side_sends(1, vec![upload], Vec::new(), None, &mut txn, phases.side_phase()).unwrap();
        let mut flight = InFlightSubmit { side_cmd: side.cmd.take(), ..InFlightSubmit::default() };
        let (error, settled) = host.run_per_list(&mut flight, &mut side, &[], 0, None, &mut txn, &phases).unwrap_err();
        assert!(error.starts_with("side_cmd submit failed"));
        txn.finish();
        assert!(host.fail_flight(flight, &mut side, None, settled, &error).is_none());

        let requeued = take_queued_from(buffer);
        assert_eq!(requeued.len(), 1);
        assert!(Arc::ptr_eq(&requeued[0].host, &tex));
        host.quiesce_for_shutdown();
    }

    #[test]
    fn accepted_side_upload_stays_with_its_flight_after_a_later_list_submit_fails() {
        use crate::host::linux::present::fault_latch_tests::LatchBackend;

        let _queue = OBJECT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let backend = LatchBackend::new();
        backend.fail_on_signal(2);
        let host = Host::create_with_backend(backend).expect("mock host");
        let (placed, tex) = test_host_texture(0x7642_0000_0000, 0x7661);
        let upload = test_upload(&tex, &placed, 0x7662, 0, 0);
        let buffer = upload.buffer.id();
        let title = HostList::new(CmdListHandle::from_parts(0x7663, 1));
        let mut phases = SubmissionPhases::new();
        let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        let mut side = host.record_side_sends(1, vec![upload], Vec::new(), None, &mut txn, phases.side_phase()).unwrap();
        let mut flight = InFlightSubmit { side_cmd: side.cmd.take(), ..InFlightSubmit::default() };
        let ordered = [(title.unnamed(), Some(&title))];
        stage_ordered_runs(&ordered, &mut phases, &mut txn);

        let (error, settled) = host.run_per_list(&mut flight, &mut side, &ordered, 0, None, &mut txn, &phases).unwrap_err();
        assert!(error.starts_with("per-list 0 submit failed"));
        assert!(settled);
        txn.finish();
        assert_eq!(Arc::strong_count(&placed), 2);
        assert!(host.fail_flight(flight, &mut side, None, settled, &error).is_none());
        assert!(take_queued_from(buffer).is_empty());
        assert_eq!(Arc::strong_count(&placed), 1, "the side fence has settled");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn accepted_side_upload_outlives_failed_layout_publication_until_its_fence() {
        let _queue = OBJECT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        let host = Host::create_with_backend(mock).expect("mock host");
        let gate = host.journal_gate.clone();
        let hint = host.terminal_failed_hint.clone();
        mock.set_after_accept_hook(move || {
            gate.lock().unwrap().mark_terminal_failed(&hint);
        });
        let (placed, tex) = test_host_texture(0x7643_0000_0000, 0x7671);
        let upload = test_upload(&tex, &placed, 0x7672, 0, 0);
        let buffer = upload.buffer.id();
        let cmd = mock.create_cmd_list(QueueKind::Graphics, true).unwrap();
        mock.close_cmd_list(cmd).unwrap();
        let mut flight = InFlightSubmit { side_cmd: Some(cmd), ..InFlightSubmit::default() };
        let mut side = SideSendBatch { sent_objects: vec![upload], ..SideSendBatch::default() };
        let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        let phases = SubmissionPhases::new();

        let (error, settled) = host.run_per_list(&mut flight, &mut side, &[], 0, None, &mut txn, &phases).unwrap_err();
        assert_eq!(error, "side_cmd terminal host failure");
        assert!(!settled);
        txn.finish();
        let failed = host.fail_flight(flight, &mut side, None, settled, &error).expect("accepted side flight");
        assert!(host.publish_in_flight(failed));
        assert!(take_queued_from(buffer).is_empty());
        host.reap_in_flight();
        assert_eq!(Arc::strong_count(&placed), 2, "the side fence is still pending");
        mock.set_fence(host.fence, 1);
        host.reap_in_flight();
        assert_eq!(Arc::strong_count(&placed), 1);
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_poisoned_side_list_requeues_its_texture_upload_and_refuses_the_title_lists_behind_it() {
        use crate::host::linux::present::fault_latch_tests::{LatchBackend, Poison};
        let _queue = OBJECT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let (placed, tex) = test_host_texture(0x7640_0000_0000, 0x7641);
        let upload_buf = BufferId::from_parts(0x7642, 1);
        crate::texevents::requeue_objects(vec![test_upload(&tex, &placed, 0x7642, 0, 0)]);

        let title = HostList::new(CmdListHandle::from_parts(1643, 1));
        let _ = title.recording().cmd();
        let staged_upload = CmdListHandle::from_parts(1645, 1);
        STAGED_GFX.push(staged_upload);
        assert!(!STAGED_GFX.is_empty());
        b.poison(Poison::Helpers);
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        let side_failed = SIDE_LIST_FAILED.load(Ordering::Relaxed);
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&title]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        host.flush_submit_worker();
        let discarded = b.discarded();
        assert!(discarded.iter().any(|&c| b.is_helper(c)), "the poisoned side list is discarded");
        assert!(discarded.contains(&title.unnamed()), "the dependent title list is discarded");
        assert_eq!(b.submitted(), vec![staged_upload], "only the independent staged upload is submitted, on its own");
        assert!(!discarded.contains(&staged_upload), "the staged upload is submitted, not discarded");
        assert!(STAGED_GFX.is_empty(), "the refusal leaves no staged work behind");
        assert!(title.released(), "the refused title list is released, not left half-sent");
        assert!(SIDE_LIST_FAILED.load(Ordering::Relaxed) > side_failed);
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed, "the refused execution is a failed submit");

        let requeued = take_queued_from(upload_buf);
        assert_eq!(requeued.len(), 1, "the texture upload is back on the queue for retry");
        assert!(Arc::ptr_eq(&requeued[0].host, &tex));
        assert_eq!(requeued[0].copies[0].0, 0);
        crate::texevents::requeue_objects(requeued);

        b.poison(Poison::None);
        let retry = HostList::new(CmdListHandle::from_parts(1644, 1));
        let _ = retry.recording().cmd();
        assert!(host.execute_inner(ExecBatch::Borrowed(&[&retry]), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        host.flush_submit_worker();
        assert!(STAGED_GFX.is_empty(), "the retry leaves no staged work behind");
        let retried = b.submitted().split_off(1);
        assert_eq!(retried.len(), 2, "the retry sends its side list and the title list behind it");
        assert_ne!(retried[0], retry.unnamed(), "the side list carrying the upload goes first, even if it recycles the staged handle");
        assert_eq!(retried[1], retry.unnamed(), "the title list behind a clean side list is submitted");
        assert!(take_queued_from(upload_buf).is_empty(), "the retry drained the requeued upload");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn after_fold_elides_disjoint_copies_and_keeps_waw_raw_war_and_pooled() {
        let b = |idx| (BufferId::from_parts(idx, 1), BufferBytes::WHOLE);
        let mut fp = CopyBufferFootprint::default();
        fp.record(b(1), b(10), false);
        fp.record(b(2), b(11), false);
        assert!(!fp.conflicts_with(b(3), b(12), false), "disjoint buffers elide after_fold");
        assert!(fp.conflicts_with(b(1), b(12), false), "same dst (WAW) requires barrier");
        assert!(fp.conflicts_with(b(3), b(2), false), "reading fold dst as src (RAW) requires barrier");
        assert!(fp.conflicts_with(b(10), b(12), false), "writing fold src as dst (WAR) requires barrier");
        assert!(!fp.conflicts_with(b(3), b(12), true), "unpooled fold cannot alias pooled side copy");

        let mut pooled_fp = CopyBufferFootprint::default();
        pooled_fp.record(b(1), b(10), true);
        assert!(!pooled_fp.conflicts_with(b(3), b(12), false), "pooled fold with unpooled disjoint side copy is safe");
        assert!(pooled_fp.conflicts_with(b(3), b(12), true), "two pooled buffers fail-closed for alias-pool overlap");
    }

    #[test]
    fn after_fold_needed_checks_shadow_ops_against_fold_heap_and_pieces() {
        let b = |idx| BufferId::from_parts(idx, 1);
        let heap_dst = b(50);
        let heap_src = b(60);
        let fold = Uploads::new(
            Vec::new(),
            Vec::new(),
            Some((
                vec![crate::heapfeed::Queued {
                    buffer: OwnedBuffer::new(heap_src),
                    offset: 0,
                    arena: None,
                    at: 0,
                    len: 64,
                    place: 0,
                }],
                heap_dst,
            )),
        );
        let mut fold_fp = fold.buffer_footprint();
        let disjoint_ops = crate::shadow::test_ops(b(70), &[16]);
        assert!(!after_fold_needed(&mut fold_fp, &[], Some(&disjoint_ops)), "disjoint shadow_ops elide after_fold");
        let waw_ops = crate::shadow::test_ops(heap_dst, &[16]);
        assert!(after_fold_needed(&mut fold_fp, &[], Some(&waw_ops)), "shadow_ops writing fold dst keeps after_fold");
        let _ = disjoint_ops.abandon("test", false);
        let _ = waw_ops.abandon("test", false);
    }

    #[test]
    fn committed_shadow_ops_stay_alive_in_flight_until_side_fence_reaped() {
        let _slabs = crate::titleslab::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut buf = vec![0u8; 64];
        let slab = crate::titleslab::test_slab(0x7202, buf.as_mut_ptr(), 64);
        let mut side = SideSendBatch {
            shadow_ops: Some(crate::shadow::test_slab_ops(BufferId::from_parts(0x7203, 1), slab.clone())),
            ..SideSendBatch::default()
        };
        let mut flight = InFlightSubmit { fence_val: 10, submission: 1, ..InFlightSubmit::default() };
        commit_shadow_ops_into_flight(&mut side, &mut flight);
        assert!(side.shadow_ops.is_none());
        assert!(side.retain.is_empty());
        assert!(!flight.retained.is_empty());
        assert_eq!(Arc::strong_count(&slab), 2);
        crate::frame::reap();
        assert_eq!(Arc::strong_count(&slab), 2, "owners must not retire before the side list fence");

        let in_flight = Mutex::new(InFlightQueue::default());
        in_flight.lock().unwrap().entries.push_back(flight);
        let (early, _) = drain_ready(&mut in_flight.lock().unwrap(), 9);
        assert!(early.is_empty());
        assert_eq!(Arc::strong_count(&slab), 2);

        let (ready, _) = drain_ready(&mut in_flight.lock().unwrap(), 10);
        assert_eq!(ready.len(), 1);
        assert_eq!(Arc::strong_count(&slab), 2);
        retire_ready(&in_flight, ready, |_| {}, |_, _| {}, |_, _| {});
        assert_eq!(Arc::strong_count(&slab), 1, "owners drop once the side fence is reaped");
    }

    #[test]
    fn failed_object_host_uploads_are_all_requeued_and_excluded_from_surviving_hosts() {
        let _queue = OBJECT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let (placed_a, host_a) = test_host_texture(0x7400_0000_0000, 0x7401);
        let (placed_b, host_b) = test_host_texture(0x7400_0010_0000, 0x7402);
        let mk_upload = test_upload;

        let uploads = vec![
            mk_upload(&host_a, &placed_a, 10, 0, 0),
            mk_upload(&host_b, &placed_b, 20, 0, 64),
            mk_upload(&host_a, &placed_a, 11, 1, 128),
        ];
        let (surviving, requeued) =
            partition_object_uploads(uploads, &[false, false, true], |u| Arc::as_ptr(&u.host) as usize);

        assert_eq!(surviving.len(), 1);
        assert!(Arc::ptr_eq(&surviving[0].host, &host_b));
        assert!(Arc::ptr_eq(surviving[0].placed.as_ref().expect("surviving placed").as_arc(), &placed_b));
        assert_eq!(surviving[0].buffer.id(), BufferId::from_parts(20, 1));

        let mut object_hosts = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for u in &surviving {
            if seen.insert(Arc::as_ptr(&u.host) as usize) {
                object_hosts.push(u.host.clone());
            }
        }
        assert_eq!(object_hosts.len(), 1);
        assert!(Arc::ptr_eq(&object_hosts[0], &host_b));
        assert!(!object_hosts.iter().any(|h| Arc::ptr_eq(h, &host_a)));

        let mut side = SideSendBatch::default();
        side.retain.retain_owned(surviving);
        let mut flight = InFlightSubmit { fence_val: 1, submission: 1, ..InFlightSubmit::default() };
        commit_shadow_ops_into_flight(&mut side, &mut flight);
        assert_eq!(Arc::strong_count(&placed_b), 2, "flight retains surviving ObjectUpload PlacedRef");
        drop(flight);
        assert_eq!(Arc::strong_count(&placed_b), 1, "PlacedRef drops when side flight drops");

        assert_eq!(requeued.len(), 2);
        assert!(requeued.iter().all(|u| Arc::ptr_eq(&u.host, &host_a)));
        assert_eq!(requeued[0].copies[0].0, 0);
        assert_eq!(requeued[1].copies[0].0, 1);

        let _drain_existing = crate::texevents::take_objects();
        crate::texevents::requeue_objects(vec![mk_upload(&host_a, &placed_a, 30, 0, 512)]);
        crate::texevents::requeue_objects(requeued);
        let retried = crate::texevents::take_objects();
        assert_eq!(retried.len(), 2, "requeued sub0 superseded by newer sub0 while sub1 survives in order");
        assert!(retried.iter().all(|u| Arc::ptr_eq(u.placed.as_ref().expect("requeued placed").as_arc(), &placed_a)));
        assert_eq!(retried[0].copies[0].0, 1);
        assert_eq!(retried[0].buffer.id(), BufferId::from_parts(11, 1));
        assert_eq!(retried[1].copies[0].0, 0);
        assert_eq!(retried[1].buffer.id(), BufferId::from_parts(30, 1));
    }
}
