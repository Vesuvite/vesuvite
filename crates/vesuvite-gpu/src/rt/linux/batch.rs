#[allow(unused_imports)]
use super::*;

pub(super) fn find_block_offset(dest: u64) -> Option<(OwnedBuffer, u64, u64)> {
    let in_arena = crate::bvh::in_arena(dest);
    let handed = if in_arena { crate::bvh::handed_out(dest) } else { 0 };
    let b = blocks();
    let (&base, block) = b.by_gpu.range(..=dest).next_back()?;
    let offset = dest.checked_sub(base)?;
    if offset >= block.len {
        return None;
    }
    let avail = if in_arena {
        handed.min(block.len - offset)
    } else if dest == base {
        block.len
    } else {
        0
    };
    (avail > 0).then(|| (block.buf.clone(), offset, avail))
}

pub(crate) fn built(list: usize, count: u32, descs: *const u8) {
    record_batched(list, count, descs, false);
}

pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8, _cpu: *const u64) {
    record_batched(list, count, descs, true);
}

/// The structures a batch ended or replaced, kept by its list.
#[derive(Default)]
pub(super) struct Ended {
    pub(super) displaced: Vec<Arc<Structure>>,
}

impl Ended {
    pub(super) fn refuse(&mut self, dest: u64, why: Reason) {
        if let Some(s) = refuse(dest, why) {
            self.displaced.push(s);
        }
    }
}

pub(super) struct PendingBuild {
    pub(super) dest: u64,
    pub(super) top: bool,
    pub(super) count: u32,
    pub(super) flags: u32,
    pub(super) handle: AccelStructHandle,
    pub(super) src_handle: Option<AccelStructHandle>,
    pub(super) inputs: AccelStructInputs,
    pub(super) scratch_va: u64,
    pub(super) post: Option<(Arc<PostBuild>, u32)>,
    pub(super) posts: Vec<u64>,
    pub(super) structure: Arc<Structure>,
}

pub(super) struct RunEffects {
    pub(super) accepted_indices: Vec<usize>,
    pub(super) holds: Vec<Box<dyn std::any::Any + Send + Sync>>,
}

pub(super) fn resolve_tlas_instance_array(
    pool_gpu: Option<u64>,
    array_len: u64,
    standing_range: Option<&Arc<Range>>,
    allocate_pool: impl FnOnce(u64) -> Option<Arc<Range>>,
    allocate_scratch: impl FnOnce() -> Option<u64>,
) -> Option<(u64, Option<Arc<Range>>)> {
    if let Some(pool_gpu) = pool_gpu {
        let range = standing_range
            .filter(|r| r.len >= array_len)
            .cloned()
            .or_else(|| allocate_pool(array_len))?;
        let array_va = pool_gpu + range.at;
        Some((array_va, Some(range)))
    } else {
        // rt_build_instances.comp unconditionally writes arrayb.d[i], so give it transient card scratch when the pool is retired.
        let scratch_va = allocate_scratch()?;
        Some((scratch_va, None))
    }
}

pub(super) fn prepare_blas_geometries(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    cmd: CmdListHandle,
    descs: &[Described],
    mut resolve_host: impl FnMut(u64, u64) -> Option<u64>,
    mut packed_indices_len: impl FnMut(u64) -> Option<u64>,
    mut alloc_card: impl FnMut(u64, u64) -> Option<u64>,
    mut on_decode: impl FnMut(),
) -> (Option<Vec<RtTriangleGeometry>>, bool) {
    let mut decoded = false;
    let geometries = (|| -> Option<Vec<RtTriangleGeometry>> {
        if !descs.iter().all(described_has_required_buffers) {
            return None;
        }
        let mut geometries = Vec::with_capacity(descs.len());
        for d in descs {
            let mut geo = d.geo.clone();
            if geo.vertex_count > 0 && d.vb != 0 {
                let vlen = u64::from(geo.vertex_count - 1) * d.stride + vertex_bytes(d.vertex_format);
                if d.vertex_format == 16 {
                    let hdr_va = resolve_host(d.vb.saturating_sub(32), 32)?;
                    let src_va = resolve_host(d.vb, vlen)?;
                    let dst_va = alloc_card(u64::from(geo.vertex_count) * 12, 256)?;
                    on_decode();
                    backend.cmd_rt_decode_positions(cmd, geo.vertex_count, d.stride as u32, hdr_va, src_va, dst_va);
                    decoded = true;
                    geo.vertex_buffer_va = dst_va;
                } else {
                    geo.vertex_buffer_va = resolve_host(d.vb, vlen)?;
                }
            } else {
                geo.vertex_buffer_va = 0;
            }
            if d.ib != 0 && geo.index_count > 0 {
                if d.index_format == 53 {
                    let tris = geo.index_count / 3;
                    let packed_len = packed_indices_len(d.ib)?.max(16);
                    let src_va = resolve_host(d.ib, packed_len)?;
                    let dst_va = alloc_card(u64::from(tris).next_multiple_of(2) * 6, 256)?;
                    let bias = (src_va & 3) as u32;
                    on_decode();
                    backend.cmd_rt_decode_indices(cmd, tris, d.swap, bias, src_va - u64::from(bias), dst_va);
                    decoded = true;
                    geo.index_buffer_va = dst_va;
                } else {
                    let ilen = u64::from(geo.index_count) * if d.index_format == 42 { 4 } else { 2 };
                    geo.index_buffer_va = resolve_host(d.ib, ilen)?;
                }
            } else {
                geo.index_buffer_va = 0;
            }
            geo.transform_va = 0;
            if d.transform != 0 {
                geo.transform_va = resolve_host(d.transform, 48)?;
            }
            if !geo.has_required_buffers() {
                return None;
            }
            if !geometry_aligned(&geo) {
                note_misaligned(&geo);
                return None;
            }
            geometries.push(geo);
        }
        Some(geometries)
    })();
    (geometries, decoded)
}

pub(super) fn emit_copy_triangles_for_run(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    cmd: CmdListHandle,
    pool_gpu: Option<u64>,
    run_jobs: &[PendingBuild],
    accepted_indices: &[usize],
) -> bool {
    let Some(pool_gpu) = pool_gpu else {
        return false;
    };
    let mut ran_compute = false;
    for &idx in accepted_indices {
        let job = &run_jobs[idx];
        if let (AccelStructInputs::BottomLevel { geometries }, Some(range)) = (&job.inputs, &job.structure.range) {
            let mut first = 0u32;
            for (gi, g) in geometries.iter().enumerate() {
                let params = triangles_pass(g, gi as u32, geometries.len() as u32, first, pool_gpu + range.at);
                backend.cmd_rt_copy_triangles(cmd, &params);
                ran_compute = true;
                first += params.triangles;
            }
        }
    }
    ran_compute
}

pub(super) fn described_has_required_buffers(d: &Described) -> bool {
    if d.geo.primitive_count() == 0 {
        return true;
    }
    if d.geo.vertex_count == 0 || d.vb == 0 {
        return false;
    }
    if d.geo.index_format != DxgiFormat::UNKNOWN && d.ib == 0 {
        return false;
    }
    true
}

pub(super) enum BatchEntry {
    Build {
        dest: u64,
        h: Header,
        source: u64,
        posts: Vec<u64>,
    },
    Refuse {
        dest: u64,
        reason: Reason,
        top: bool,
    },
    /// The layer's own: a lost bottom level ([`unrun::again`]).
    Again { dest: u64, recipe: Arc<unrun::Recipe> },
}

impl BatchEntry {
    pub(super) fn dest(&self) -> u64 {
        match self {
            Self::Build { dest, .. } | Self::Refuse { dest, .. } | Self::Again { dest, .. } => *dest,
        }
    }

    /// Whether the card writes its compacted size: only for a build that may be compacted.
    fn posts_size(&self) -> bool {
        matches!(self, Self::Build { h, posts, .. } if !posts.is_empty() && (h.flags & ALLOW_COMPACTION) != 0)
    }

    /// The first address the title reads its compacted size at.
    pub(super) fn size_asked(&self) -> Option<u64> {
        match self {
            Self::Build { posts, .. } if self.posts_size() => posts.first().copied(),
            _ => None,
        }
    }

    pub(super) fn run_key(&self) -> (u64, u64, bool) {
        match self {
            Self::Build { dest, h, source, .. } => {
                let effective_src = if !h.top && (h.flags & PERFORM_UPDATE) != 0 {
                    if *source != 0 { *source } else { *dest }
                } else {
                    0
                };
                (*dest, effective_src, h.top)
            }
            Self::Refuse { dest, top, .. } => (*dest, 0, *top),
            Self::Again { dest, .. } => (*dest, 0, false),
        }
    }
}

pub(super) fn scan_batch_entries(base: u64, count: u32, stride: u64, rehydrate: bool) -> Vec<BatchEntry> {
    let mut raw_blas = Vec::new();
    let mut raw_tlas = Vec::new();
    let mut tlas_dests = BTreeSet::new();
    for i in 0..u64::from(count) {
        let d = base + i * stride;
        let Some(dest) = read::<u64>(d) else {
            Reason::DestUnreadable.note(d);
            continue;
        };
        let Some(mut h) = header(d + 8) else {
            if tlas_dests.contains(&dest) {
                raw_tlas.push(BatchEntry::Refuse { dest, reason: Reason::HeaderRefused, top: true });
            } else {
                raw_blas.push(BatchEntry::Refuse { dest, reason: Reason::HeaderRefused, top: false });
            }
            continue;
        };
        if rehydrate || h.top {
            h.flags &= !PERFORM_UPDATE;
        }
        let source = if rehydrate { 0 } else { read::<u64>(d + 32).unwrap_or(0) };
        let posts = if rehydrate {
            Vec::new()
        } else {
            match post_asks(d) {
                Ok(posts) => posts,
                Err(reason) => {
                    if h.top || tlas_dests.contains(&dest) {
                        tlas_dests.insert(dest);
                        raw_tlas.push(BatchEntry::Refuse { dest, reason, top: true });
                    } else {
                        raw_blas.push(BatchEntry::Refuse { dest, reason, top: false });
                    }
                    continue;
                }
            }
        };
        if h.top {
            tlas_dests.insert(dest);
            raw_tlas.push(BatchEntry::Build { dest, h, source, posts });
        } else {
            raw_blas.push(BatchEntry::Build { dest, h, source, posts });
        }
    }
    raw_blas.extend(raw_tlas);
    raw_blas
}

fn same_post(a: &Option<(Arc<PostBuild>, u32)>, b: &Option<(Arc<PostBuild>, u32)>) -> bool {
    match (a, b) {
        (Some((pa, sa)), Some((pb, sb))) => Arc::ptr_eq(pa, pb) && sa == sb,
        (None, None) => true,
        _ => false,
    }
}

fn published_structure(job: &PendingBuild, outcome: Option<AccelBuildOutcome>) -> Arc<Structure> {
    let Some(outcome) = outcome else {
        return job.structure.clone();
    };
    let s = &job.structure;
    let size = if outcome.size != 0 { outcome.size } else { s.size };
    let downgraded = !outcome.is_update;
    let flags = if downgraded { s.flags & !PERFORM_UPDATE } else { s.flags };
    let post = if downgraded { job.post.clone() } else { s.post.clone() };
    let prev_compacted = s.compacted.load(Ordering::Acquire);
    let compacted = if downgraded { 0 } else { prev_compacted };
    if size == s.size
        && flags == s.flags
        && compacted == prev_compacted
        && same_post(&post, &s.post)
    {
        return s.clone();
    }
    Arc::new(Structure {
        owned: s.owned.clone(),
        gpu: s.gpu,
        top: s.top,
        flags,
        size,
        cap: s.cap,
        range: s.range.clone(),
        post,
        compacted: AtomicU64::new(compacted),
        holds: s.holds.clone(),
        blas_sigs: s.blas_sigs.clone(),
        made_from: s.made_from.clone(),
        recipe: s.recipe.clone(),
        life: s.life.same(),
    })
}

pub(super) fn apply_run_outcomes(
    jobs: &[PendingBuild],
    accepted: &vesuvite_gpu_abi::Accepted,
    outcomes: &[Option<AccelBuildOutcome>],
    ended: &mut Ended,
    remake_titles: &mut Vec<u64>,
    mut writes: impl FnMut(unrun::Use),
) -> RunEffects {
    let mut accepted_indices = Vec::new();
    let mut holds: Vec<Box<dyn std::any::Any + Send + Sync>> = Vec::new();
    for (idx, job) in jobs.iter().enumerate() {
        if accepted.get(idx) {
            let new_s = published_structure(job, outcomes.get(idx).copied().flatten());
            let old_s = BlasStoreRef::global().insert(job.dest, new_s.clone());
            writes(unrun::Use::writes(job.dest, &new_s, job.post.as_ref()).over(old_s.as_ref()));
            // A bottom level over a top level ends that one.
            if job.top || old_s.as_ref().is_some_and(|old| old.top) {
                remake_titles.push(job.dest);
            }
            ended.displaced.extend(old_s);
            holds.push(Box::new(Retiring(new_s)));
            if let Some(post) = &job.post {
                let asked: Vec<usize> = job.posts.iter().map(|&at| at as usize).collect();
                POST_MAP.insert(&asked, post);
            }
            if job.top {
                TLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
            } else {
                BLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
            }
            BUILDS.fetch_add(1, Ordering::Relaxed);
            accepted_indices.push(idx);
        } else {
            ended.refuse(job.dest, Reason::BackendBuild);
            holds.push(Box::new(job.structure.clone()));
        }
    }
    RunEffects { accepted_indices, holds }
}

/// Builds the title's batch: each structure at its destination ([`place`]; a rehydrate's at its [`Home`] in the layer's slabs, a new home when larger than it), in the one standing there when it holds the build, so a top level's instances and a slot that shows it keep one address whatever order the lists are recorded in and run; a build that has no room in the title's block there is refused and counted.
pub(super) fn record_batched(list: usize, count: u32, descs: *const u8, rehydrate: bool) {
    let Some(ready) = ready() else { return };
    let Some(backend) = crate::backend::backend() else { return };
    if count == 0 || descs.is_null() {
        return;
    }
    let base = descs as u64;
    let stride = if rehydrate { 0x30u64 } else { 0x50u64 };
    let mut ended = Ended::default();
    let mut raw = scan_batch_entries(base, count, stride, rehydrate);
    if raw.is_empty() {
        return;
    }
    // Bottom levels, so ahead of all top levels.
    let (again, asked) = unrun::again(&raw);
    raw.splice(0..0, again);
    let raw_keys: Vec<(u64, u64, bool)> = raw.iter().map(BatchEntry::run_key).collect();
    let runs = plan_build_runs(&raw_keys);
    let top_need = |h: &Header| {
        let (inputs, _) = described(h, ready.empty_gpu).ok()?;
        build_need(None, backend.rt_prebuild_info(&inputs, h.flags & !PERFORM_UPDATE).ok()?.result_data_max_size)
    };
    let _puts = crate::packets::check::put::puts(crate::packets::check::put::How::Build, list as crate::object::This);
    let planned = moves::Plan::builds(&raw, rehydrate, ready.pool_resident(), top_need).go_ahead();
    let dests: Vec<u64> = raw.iter().map(BatchEntry::dest).collect();
    recorded(list, &dests, |l, state| {
        let rec = l.recording();
        order::built(l, &raw);
        let mut card_arena = BatchArena::new(false);
        let mut remake_titles: Vec<u64> = Vec::new();
        let mut prep_compute_barrier = false;
        let mut prep_build_barrier = false;
        let mut pending_run_barrier = RunBarrier::None;
        let mut emitted_gpu_work = false;
        let mut ran_compute = false;
        // lobomfz/PengVIn #1322 (dawgs0n): one pooled readback buffer, one slot per compaction-posting build.
        let post_slots = raw.iter().filter(|entry| entry.posts_size()).count() as u64;
        let shared_post = if post_slots > 0 { PostBuild::zeroed(backend, post_slots) } else { None };
        let mut next_slot = 0u32;
        let mut raw_iter = raw.into_iter();
        for (run, barrier) in runs {
            if emitted_gpu_work && barrier != RunBarrier::None && pending_run_barrier == RunBarrier::None {
                pending_run_barrier = barrier;
            }
            let mut run_jobs: Vec<PendingBuild> = Vec::with_capacity(run.len());
            let mut run_emitted_prep = false;
            let mut flush_prep_barriers = |cmd: CmdListHandle| {
                if !prep_compute_barrier {
                    prep_compute_barrier = true;
                    let (src_sync, src_access, dst_sync, dst_access) = prep_compute_barrier_masks();
                    emit_barrier(backend, cmd, src_sync, src_access, dst_sync, dst_access);
                }
                if let Some((src_sync, src_access, dst_sync, dst_access)) = run_barrier_masks(pending_run_barrier) {
                    pending_run_barrier = RunBarrier::None;
                    emit_barrier(backend, cmd, src_sync, src_access, dst_sync, dst_access);
                }
            };
            for entry in (&mut raw_iter).take(run.len()) {
                let wants_post = entry.posts_size();
                let (dest, h, source, posts, recipe) = match entry {
                    BatchEntry::Refuse { dest, reason, .. } => {
                        ended.refuse(dest, reason);
                        continue;
                    }
                    BatchEntry::Build { dest, h, source, posts } => (dest, h, source, posts, None),
                    BatchEntry::Again { dest, recipe } => (dest, Header { top: false, flags: recipe.flags, count: recipe.count, descs: 0 }, 0, Vec::new(), Some(recipe)),
                };
                let (sizing, descs) = match recipe.as_ref().map_or_else(|| described(&h, ready.empty_gpu), |r| Ok((r.sizing.clone(), r.descs.clone()))) {
                    Ok(described) => described,
                    Err(why) => {
                        ended.refuse(dest, why);
                        continue;
                    }
                };
                let sigs: Option<Arc<[BlasGeomSig]>> = blas_geom_sigs(&sizing).map(Arc::from);
                let dst_level = if h.top { AccelStructLevel::TopLevel } else { AccelStructLevel::BottomLevel };
                let (standing, from) = {
                    let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
                    let src_key = if source != 0 { source } else { dest };
                    let from = ((h.flags & PERFORM_UPDATE) != 0)
                        .then(|| {
                            let dst_sigs = sigs.as_deref()?;
                            m.get(&src_key)
                                .filter(|s| {
                                    let src_level = if s.top { AccelStructLevel::TopLevel } else { AccelStructLevel::BottomLevel };
                                    rt_update_compatible(
                                        src_level,
                                        AccelStructBuildFlags::canonical_build_flags(s.flags),
                                        s.blas_sigs.as_deref(),
                                        dst_level,
                                        dst_sigs,
                                    )
                                })
                                .cloned()
                        })
                        .flatten();
                    (m.get(&dest).cloned(), from)
                };
                // Into the layer's own memory where the title's room may be a compacted size: what the layer builds again, and an update of a structure that is lost.
                let prebuilt = rehydrate || recipe.is_some() || from.is_none() && (h.flags & PERFORM_UPDATE) != 0;
                let mut flags = h.flags;
                if from.is_some() {
                    flags |= ALLOW_UPDATE;
                } else if (flags & PERFORM_UPDATE) != 0 {
                    UPDATES_WITHOUT.fetch_add(1, Ordering::Relaxed);
                    flags &= !PERFORM_UPDATE;
                }
                let Ok(info) = backend.rt_prebuild_info(&sizing, flags & !PERFORM_UPDATE) else {
                    ended.refuse(dest, Reason::Prebuild);
                    continue;
                };
                let Some(need) = build_need(from.as_ref().map(|s| s.size), info.result_data_max_size) else {
                    ended.refuse(dest, Reason::Prebuild);
                    continue;
                };
                let need_tri = positions_need(&sizing, ready.pool_resident());
                let what = if from.is_some() { "an update" } else { "a build" };
                let Some(Placement { owned, gpu, cap, positions }) = place(backend, dest, h.top, need, need_tri, standing.as_ref(), prebuilt, what) else {
                    ended.refuse(dest, Reason::Placement);
                    continue;
                };
                let raw_scratch = if from.is_some() {
                    info.scratch_data_size.max(info.update_scratch_data_size)
                } else {
                    info.scratch_data_size
                };
                let Some((scratch_va, _)) = card_arena.alloc(backend, raw_scratch.max(256).next_multiple_of(256), 256) else {
                    ended.refuse(dest, Reason::Scratch);
                    continue;
                };
                let standing_range = standing.as_ref().filter(|s| s.top == h.top).and_then(|s| s.range.clone());

                let mut geometries = Vec::new();
                let mut instance_va = 0u64;
                let mut tlas_range: Option<Arc<Range>> = None;
                let mut tlas_holds: Vec<Arc<Structure>> = Vec::new();
                if h.top {
                    if h.count > 0 {
                        let array_len = u64::from(h.count) * 4;
                        let Some(src_va) = crate::memory::host_address(l, h.descs, u64::from(h.count) * 64, Ask::sized(Who::RtRange, u64::from(h.count) * 64)) else {
                            if let Some(_lease) = crate::backend::parity_try_lease() {
                                crate::backend::parity_sink().record_incomplete(
                                    vesuvite_gpu_abi::parity::Validator::Tlas,
                                    vesuvite_gpu_abi::parity::IncompleteReason::UnreadableInput,
                                    &format!("tlas_dest={dest:#x} descs={:#x} count={} rejected by host_address", h.descs, h.count),
                                );
                            }
                            ended.refuse(dest, Reason::InstanceSource);
                            continue;
                        };
                        census_instances(&h);
                        let Some((array_va, range)) = resolve_tlas_instance_array(
                            ready.pool_gpu(),
                            array_len,
                            standing_range.as_ref(),
                            allocate_range,
                            || card_arena.alloc(backend, array_len, 16).map(|(va, _)| va),
                        ) else {
                            if ready.pool_resident() {
                                note_pool_failure("instance array", array_len);
                            }
                            ended.refuse(dest, Reason::InstanceRange);
                            continue;
                        };
                        let Some(table) = blas_table(backend) else {
                            ended.refuse(dest, Reason::BlasTable);
                            continue;
                        };
                        let Some((out_va, _)) = card_arena.alloc(backend, u64::from(h.count) * 64, 256) else {
                            ended.refuse(dest, Reason::InstanceOut);
                            continue;
                        };
                        if let Some(_lease) = crate::backend::parity_try_lease() {
                            validate_tlas_build_instances(l, &h, &table, crate::backend::parity_sink());
                        }
                        if let Some(range) = range {
                            l.hold(Box::new(range.clone()));
                            tlas_range = Some(range);
                        }
                        let bias = (src_va & 3) as u32;
                        flush_prep_barriers(l.unnamed());
                        let params = RtInstancesPassDesc {
                            count: h.count,
                            entries: table.entries,
                            bias,
                            src_va: src_va - u64::from(bias),
                            table_va: table.tbl_va,
                            copies_va: table.cpy_va,
                            out_va,
                            misses_va: ready.counts_gpu + u64::from(vesuvite_shader::emit::sites::RT_COUNTS) * 4,
                            array_va,
                        };
                        if crate::host::breadcrumbs_on() {
                            backend.cmd_set_marker(l.unnamed(), &format!("rt:instances count={}", h.count));
                        }
                        backend.cmd_rt_build_instances(rec.cmd(), &params);
                        run_emitted_prep = true;
                        ran_compute = true;
                        emitted_gpu_work = true;
                        tlas_holds = table.holds.clone();
                        l.uses_structure(unrun::Use::names(&table));
                        l.hold(Box::new(table));
                        instance_va = out_va;
                    }
                } else {
                    let (prepared_geos, decoded) = prepare_blas_geometries(
                        backend,
                        rec.cmd(),
                        &descs,
                        |addr, len| crate::memory::host_address(l, addr, len, Ask::sized(Who::RtRange, len)),
                        crate::bvh::packed_indices,
                        |size, align| card_arena.alloc(backend, size, align).map(|(va, _)| va),
                        || flush_prep_barriers(l.unnamed()),
                    );
                    if decoded {
                        run_emitted_prep = true;
                        ran_compute = true;
                        emitted_gpu_work = true;
                    }
                    let Some(prepared_geos) = prepared_geos else {
                        ended.refuse(dest, Reason::GeometryInput);
                        continue;
                    };
                    geometries = prepared_geos;
                }

                let accel_inputs = if h.top {
                    AccelStructInputs::TopLevel { num_instances: h.count, instance_descs_va: instance_va }
                } else {
                    AccelStructInputs::BottomLevel { geometries }
                };
                let tri_range = match positions {
                    Positions::Homed(range) => range,
                    Positions::Unhomed if need_tri > 0 => standing_range.clone().filter(|r| r.len >= need_tri).or_else(|| {
                        let range = allocate_range(need_tri);
                        if range.is_none() {
                            note_pool_failure("triangle positions", need_tri);
                        }
                        range
                    }),
                    Positions::Unhomed => None,
                };

                let handle = owned.handle;
                let src_handle = from.as_ref().map(|s| s.owned.handle);
                if let Some(ref src_s) = from {
                    l.uses_structure(unrun::Use::reads(src_s));
                    l.hold(Box::new(src_s.clone()));
                }

                let own_post = match &shared_post {
                    Some(shared) if wants_post => {
                        next_slot += 1;
                        Some((shared.clone(), next_slot - 1))
                    }
                    _ => None,
                };

                let (post, compacted) = Structure::carried(own_post.clone(), from.as_deref());
                let layers = recipe.is_some();
                if layers {
                    unrun::not_sent_yet(&owned);
                }
                let recipe = recipe.or_else(|| (!h.top && from.is_none()).then(|| unrun::Recipe::of(flags, h.count, &sizing, &descs)).flatten());
                let new_s = Arc::new(Structure {
                    owned,
                    gpu,
                    top: h.top,
                    flags,
                    size: need,
                    cap,
                    range: if h.top { tlas_range } else { tri_range },
                    post,
                    compacted: AtomicU64::new(compacted),
                    holds: tlas_holds,
                    blas_sigs: sigs,
                    made_from: from.as_ref().map(unrun::Source::of),
                    recipe,
                    life: unrun::Life::of_layer(layers),
                });

                run_jobs.push(PendingBuild {
                    dest,
                    top: h.top,
                    count: h.count,
                    flags,
                    handle,
                    src_handle,
                    inputs: accel_inputs,
                    scratch_va,
                    post: own_post,
                    posts,
                    structure: new_s,
                });
            }
            drop(flush_prep_barriers);
            if run_jobs.is_empty() {
                continue;
            }
            if let Some((src_sync, src_access, dst_sync, dst_access)) = run_barrier_masks(pending_run_barrier) {
                pending_run_barrier = RunBarrier::None;
                emit_barrier(backend, l.unnamed(), src_sync, src_access, dst_sync, dst_access);
            }
            if !prep_build_barrier {
                prep_build_barrier = true;
                prep_compute_barrier = true;
                let (src_sync, src_access, dst_sync, dst_access) = prep_build_barrier_masks();
                emit_barrier(backend, l.unnamed(), src_sync, src_access, dst_sync, dst_access);
            } else if run_emitted_prep {
                emit_barrier(
                    backend,
                    l.unnamed(),
                    BarrierSync::COMPUTE_SHADING.0,
                    BarrierAccess::UNORDERED_ACCESS.0,
                    BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
                    BarrierAccess::RTAS_READ.0
                        | BarrierAccess::RTAS_WRITE.0
                        | BarrierAccess::SHADER_RESOURCE.0
                        | BarrierAccess::UNORDERED_ACCESS.0,
                );
            }
            if trace_ops() {
                for job in &run_jobs {
                    l.note_pipeline(&format!(
                        "[bvh build top={} count={} flags={:#x} scratch_va={:#x} posts={}]",
                        job.top, job.count, job.flags, job.scratch_va, job.posts.len()
                    ));
                }
            }
            if crate::host::breadcrumbs_on() {
                let kind = if run_jobs[0].top { "tlas" } else { "blas" };
                backend.cmd_set_marker(l.unnamed(), &format!("rt:build:{kind} batch={} flags={:#x}", run_jobs.len(), run_jobs[0].flags));
            }
            let builds: Vec<AccelStructBuild<'_>> = run_jobs
                .iter()
                .map(|job| AccelStructBuild {
                    dst: job.handle,
                    src: job.src_handle,
                    inputs: &job.inputs,
                    flags: job.flags,
                    scratch_va: job.scratch_va,
                })
                .collect();
            let (accepted, outcomes) = backend.cmd_build_accel_structs_outcomes(rec.cmd(), &builds);
            let effects = apply_run_outcomes(&run_jobs, &accepted, &outcomes, &mut ended, &mut remake_titles, |used| l.uses_structure(used));
            for hold in effects.holds {
                l.hold(hold);
            }
            if !effects.accepted_indices.is_empty() {
                emitted_gpu_work = true;
                if emit_copy_triangles_for_run(backend, rec.cmd(), ready.pool_gpu(), &run_jobs, &effects.accepted_indices) {
                    ran_compute = true;
                }
                // The size query runs per run so a dest rebuilt by a later run still reports this build's size.
                let posted: Vec<(AccelStructHandle, BufferId, u32)> = effects
                    .accepted_indices
                    .iter()
                    .filter_map(|&idx| {
                        let j = &run_jobs[idx];
                        j.post.as_ref().map(|(pb, slot)| (j.handle, pb.buf, *slot))
                    })
                    .collect();
                let slots: Vec<u32> = posted.iter().map(|p| p.2).collect();
                for seg in slot_segments(&slots) {
                    let handles: Vec<AccelStructHandle> = posted[seg.clone()].iter().map(|p| p.0).collect();
                    let (_, buf, first_slot) = posted[seg.start];
                    backend.cmd_write_accel_struct_compacted_sizes(rec.cmd(), &handles, buf, 8 * u64::from(first_slot));
                }
            }
        }
        if emitted_gpu_work {
            let (src_sync, src_access, dst_sync, dst_access) = batch_post_barrier_masks(ran_compute);
            emit_barrier(backend, l.unnamed(), src_sync, src_access, dst_sync, dst_access);
        }
        for title in remake_titles {
            remake_shown(title);
        }
        if !ended.displaced.is_empty() {
            l.hold(Box::new(std::mem::take(&mut ended.displaced)));
        }
        if ran_compute {
            state.host_compute_lost();
        }
        let mut held_bufs = Vec::new();
        card_arena.drain_into(&mut held_bufs);
        if !held_bufs.is_empty() {
            l.hold(Box::new(PooledTempBufs(held_bufs)));
        }
    });
    unrun::built_again(&asked);
    planned.recorded();
}
