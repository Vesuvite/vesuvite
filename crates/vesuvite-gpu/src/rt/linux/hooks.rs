#[allow(unused_imports)]
use super::*;

pub(super) fn plan_pool_copy(
    pool_gpu: Option<u64>,
    dst_range: Option<&(u64, u64, Arc<Range>)>,
) -> Option<(u32, u32, u32, u64)> {
    let pool_gpu = pool_gpu?;
    let (src_at, src_len, new_r) = dst_range?;
    if new_r.at == *src_at {
        return None;
    }
    Some((new_r.at as u32, *src_at as u32, (*src_len / 4) as u32, pool_gpu))
}

pub(super) fn emit_copy_accel_and_pool(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    cmd: CmdListHandle,
    dst_handle: AccelStructHandle,
    src_handle: AccelStructHandle,
    copy_mode: AccelStructCopyMode,
    pool_copy: Option<(u32, u32, u32, u64)>,
) -> bool {
    backend.cmd_copy_accel_struct(cmd, dst_handle, src_handle, copy_mode);
    if let Some((dst_off, src_off, dwords, pool_gpu)) = pool_copy {
        backend.cmd_rt_copy_pool(cmd, dst_off, src_off, dwords, pool_gpu);
        true
    } else {
        false
    }
}

/// The title's copy of the structure at `source` to `dest` (mode 1: compact), at `dest` as a build is ([`place`]; a bottom level's positions into its home's, which moves whole when they or the copy are larger than it): refused and counted where it has no room, a compaction whose size is not known a full-size clone, counted.
pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    let Some(ready) = ready() else { return };
    let Some(backend) = crate::backend::backend() else { return };
    if dest == source {
        return;
    }
    let look_up = || {
        let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        (m.get(&source).cloned(), m.get(&dest).cloned())
    };
    let (src, standing) = look_up();
    let need = src.as_ref().map_or(0, |s| compacted(s, mode).unwrap_or(s.size));
    let _puts = crate::packets::check::put::puts(crate::packets::check::put::How::Copy, list as crate::object::This);
    let planned = moves::Plan::copy(dest, src.as_deref(), standing.as_ref(), need, ready.pool_resident()).go_ahead();
    // Lists may have run in between, and the title's other threads with them.
    let (src, standing) = look_up();
    let Some(src) = src else {
        drop(refuse(dest, Reason::CopySource));
        unrun::copy_wanted(dest, source);
        return;
    };
    let (compact, need) = copy_size(&src, mode);
    let copy_mode = if compact.is_some() { AccelStructCopyMode::Compact } else { AccelStructCopyMode::Clone };
    let what = if compact.is_some() { "a compaction copy" } else { "a copy" };
    let positions = if src.top || !ready.pool_resident() { 0 } else { src.range.as_ref().map_or(0, |r| r.len) };
    let Some(Placement { owned, gpu, cap, positions }) = place(backend, dest, src.top, need, positions, standing.as_ref(), false, what) else {
        drop(refuse(dest, Reason::Placement));
        return;
    };
    let standing_range = standing.as_ref().filter(|s| s.top == src.top).and_then(|s| s.range.clone());
    let dst_range = ready.pool_gpu().and_then(|_| {
        src.range.as_ref().and_then(|r| {
            let new_r = match positions {
                Positions::Homed(range) => range,
                Positions::Unhomed => standing_range.filter(|d| d.len >= r.len).or_else(|| {
                    let range = allocate_range(r.len);
                    if range.is_none() {
                        note_pool_failure("copied positions", r.len);
                    }
                    range
                }),
            }?;
            Some((r.at, r.len, new_r))
        })
    });
    let dst_handle = owned.handle;
    let dst = Arc::new(Structure {
        owned,
        gpu,
        top: src.top,
        flags: if compact.is_some() { src.flags & !ALLOW_COMPACTION } else { src.flags },
        size: need,
        cap,
        range: dst_range.as_ref().map(|(_, _, r)| r.clone()),
        post: if compact.is_some() { None } else { src.post.clone() },
        compacted: AtomicU64::new(if compact.is_some() { 0 } else { src.compacted.load(Ordering::Acquire) }),
        holds: src.holds.clone(),
        blas_sigs: src.blas_sigs.clone(),
        made_from: Some(unrun::Source::of(&src)),
        recipe: src.recipe.clone(),
        life: unrun::Life::default(),
    });
    let done = recorded(list, &[dest], |l, state| {
        let rec = l.recording();
        order::copied(l, dest, source);
        l.hold(Box::new(src.clone()));
        l.hold(Box::new(dst.clone()));
        l.uses_structure(unrun::Use::reads(&src));
        if trace_ops() {
            l.note_pipeline(&format!("[bvh copy top={} mode={}]", src.top, mode));
        }
        let pool_copy = plan_pool_copy(ready.pool_gpu(), dst_range.as_ref());
        let copies_pool = pool_copy.is_some();
        let (pre_src_sync, pre_src_access, pre_dst_sync, pre_dst_access) = copy_pre_barrier_masks(copies_pool);
        emit_barrier(
            backend,
            l.unnamed(),
            pre_src_sync,
            pre_src_access,
            pre_dst_sync,
            pre_dst_access,
        );
        if crate::host::breadcrumbs_on() {
            let kind = if src.top { "tlas" } else { "blas" };
            backend.cmd_set_marker(l.unnamed(), &format!("rt:copy:{kind} mode={mode}"));
        }
        if emit_copy_accel_and_pool(backend, rec.cmd(), dst_handle, src.owned.handle, copy_mode, pool_copy) {
            state.host_compute_lost();
        }
        let (post_src_sync, post_src_access, post_dst_sync, post_dst_access) = copy_post_barrier_masks(copies_pool);
        emit_barrier(
            backend,
            l.unnamed(),
            post_src_sync,
            post_src_access,
            post_dst_sync,
            post_dst_access,
        );
        let top = dst.top;
        let displaced = BlasStoreRef::global().insert(dest, dst.clone());
        l.uses_structure(unrun::Use::writes(dest, &dst, None).over(displaced.as_ref()));
        if top || displaced.as_ref().is_some_and(|old| old.top) {
            remake_shown(dest);
        }
        if let Some(old_s) = displaced {
            l.hold(Box::new(old_s));
        }
    });
    planned.recorded();
    if done.is_none() {
        return;
    }
    COPIES.fetch_add(1, Ordering::Relaxed);
}

/// The title's copy of `len` bytes recorded at `number` ([`crate::list::asof`]): whether `from` is where it reads a compacted size, then `to` gets that size once `l` has run.
pub(crate) fn size_copied(l: &HostList, to: usize, from: usize, len: u64, number: u64) -> bool {
    if len != 8 {
        return false;
    }
    let Some((pb, slot)) = POST_MAP.at(from, number) else {
        return false;
    };
    let ptr = unsafe { pb.data.add(slot as usize) } as usize;
    l.defer_write(to as *mut u8, crate::queue::Written::Mapped(ptr), 8);
    l.uses_structure(unrun::Use::size(to, &pb, slot));
    l.hold(Box::new(pb));
    true
}

/// Title memory `[at, at + len)` is released (streamed memory): the structures in it end ([`forget`]). Called under the pager's lock.
pub(crate) fn released(at: usize, len: usize) {
    moves::before_release(at as u64, len as u64);
    forget(at as u64, len as u64);
}

/// Streamed memory's range `[base, base + len)` was reserved: a structure buffer made before it whose card range meets it is said (none is expected: the title makes its structure memory after its pager's).
pub(crate) fn window_opened(base: u64, len: u64) {
    let meets = |gpu: u64, width: u64| gpu < base.saturating_add(len) && base < gpu.saturating_add(width);
    let blocks = blocks().by_gpu.values().filter(|b| meets(b.gpu, b.len)).count();
    let n = blocks + slabs::meeting(meets);
    if n > 0 {
        tracing::warn!(n, "host ray tracing: structure buffers made before streamed memory's range was reserved meet it");
    }
}

static EMPTY_BIND_SAID: Mutex<BTreeMap<String, BTreeSet<(u32, EmptyBind)>>> = Mutex::new(BTreeMap::new());

pub(super) fn first_empty_bind(
    said: &Mutex<BTreeMap<String, BTreeSet<(u32, EmptyBind)>>>,
    hash: &str,
    view: u32,
    why: EmptyBind,
) -> bool {
    let mut g = said.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slots) = g.get_mut(hash) {
        return slots.insert((view, why));
    }
    let mut slots = BTreeSet::new();
    slots.insert((view, why));
    g.insert(hash.to_owned(), slots);
    true
}

pub(super) fn record_tlas_bind_parity(
    title: Option<u64>,
    hash: &str,
    view: u32,
    empty: Option<EmptyBind>,
    said: &Mutex<BTreeMap<String, BTreeSet<(u32, EmptyBind)>>>,
    sink: &dyn ParitySink,
) {
    sink.record_witness(Validator::Tlas);
    if let Some(why) = empty {
        let title_hex = title.map_or_else(|| "none".to_owned(), |a| format!("{a:#x}"));
        let detail = format!("shader={hash} view={view} title={title_hex} reason={}", why.as_str());
        if first_empty_bind(said, hash, view, why) {
            tracing::warn!(
                shader = hash,
                view,
                title = %title_hex,
                reason = why.as_str(),
                "host ray tracing: empty TLAS bind (first for shader/view/reason)"
            );
        }
        sink.record_fault(Validator::Tlas, "tlas_empty_bind", &detail);
    }
}

fn note_tlas_bind_parity(title: Option<u64>, hash: &str, view: u32, empty: Option<EmptyBind>) {
    let Some(_lease) = crate::backend::parity_try_lease() else {
        return;
    };
    record_tlas_bind_parity(title, hash, view, empty, &EMPTY_BIND_SAID, crate::backend::parity_sink());
}

pub(super) fn resolve_instance_bda(pool: Option<PositionsPool>, range: Option<&Range>) -> (u64, u32) {
    let Some(pool) = pool else {
        return (0, 0);
    };
    let (pool_gpu, full) = pool.bda();
    match range {
        Some(r) => (pool_gpu + r.at, r.len.min(u64::from(u32::MAX)) as u32),
        None => (pool_gpu, full),
    }
}

/// Shaders of `list` trace `s`: it stays for as long, and the list does not run if its build never does ([`unrun`]).
fn traces(list: &HostList, s: Arc<Structure>) {
    list.uses_structure(unrun::Use::reads(&s));
    list.hold(Box::new(s));
}

pub(crate) fn structure(list: &HostList, title: Option<u64>, hash: &str, view: u32) -> Option<(u64, u64)> {
    let ready = made()?;
    match live_top(title) {
        Ok(s) => {
            note_tlas_bind_parity(title, hash, view, None);
            let (array, _) = resolve_instance_bda(ready.positions_pool, s.range.as_deref());
            let gpu = s.gpu;
            traces(list, s);
            note_live_tlas_bind();
            Some((gpu, array))
        }
        Err(why) => {
            why.note();
            note_tlas_bind_parity(title, hash, view, Some(why));
            let (array, _) = resolve_instance_bda(ready.positions_pool, None);
            Some((ready.empty_gpu, array))
        }
    }
}

pub(crate) fn structure_bda(
    list: &HostList,
    title: Option<u64>,
    hash: &str,
    view: u32,
) -> Option<(u64, u64, u32)> {
    let ready = made()?;
    match live_top(title) {
        Ok(s) => {
            note_tlas_bind_parity(title, hash, view, None);
            let (array, size) = resolve_instance_bda(ready.positions_pool, s.range.as_deref());
            let gpu = s.gpu;
            traces(list, s);
            note_live_tlas_bind();
            Some((gpu, array, size))
        }
        Err(why) => {
            why.note();
            note_tlas_bind_parity(title, hash, view, Some(why));
            let (array, size) = resolve_instance_bda(ready.positions_pool, None);
            Some((ready.empty_gpu, array, size))
        }
    }
}

/// The top level that shaders of `list` trace for the view of the structure at `title`, whose slot a table names: what [`structure_bda`] gives a bind of the slot lists, noted and held the same. `None` while the host traces no rays. `reader`, `view`: who asks, for what is said.
pub(crate) fn traced(list: &HostList, title: u64, reader: &str, view: u32) -> Option<Top> {
    let ready = made()?;
    let built = live_top(Some(title));
    let top = Top::of(ready, built.as_ref().map(Memory::of).map_err(|&why| why));
    top.note();
    note_tlas_bind_parity(Some(title), reader, view, built.as_ref().err().copied());
    if let Ok(built) = built {
        traces(list, built);
    }
    Some(top)
}

pub(super) fn note_live_tlas_bind() {
    if LIVE_TLAS_BINDS.fetch_add(1, Ordering::Relaxed) == 0 {
        log_stats("first_live_tlas");
    }
}

pub(crate) fn log_stats(reason: &str) {
    let Some(ready) = made() else {
        return;
    };
    tracing::info!(
        reason,
        pool_resident = ready.pool_resident(),
        pool_mb = ready.positions_pool.map_or(0, |p| p.size >> 20),
        blas_builds = BLAS_BUILDS.load(Ordering::Relaxed),
        tlas_builds = TLAS_BUILDS.load(Ordering::Relaxed),
        live_tlas_binds = LIVE_TLAS_BINDS.load(Ordering::Relaxed),
        as_reused = AS_REUSED.load(Ordering::Relaxed),
        as_placed = AS_PLACED.load(Ordering::Relaxed),
        as_unplaced = AS_UNPLACED.load(Ordering::Relaxed),
        as_misplaced = AS_MISPLACED.load(Ordering::Relaxed),
        as_larger = AS_LARGER.load(Ordering::Relaxed),
        as_rehomed = AS_REHOMED.load(Ordering::Relaxed),
        prebuilt_placed = PREBUILT_PLACED.load(Ordering::Relaxed),
        prebuilt_in_place = PREBUILT_IN_PLACE.load(Ordering::Relaxed),
        prebuilt_failed = PREBUILT_FAILED.load(Ordering::Relaxed),
        slabs_made = slabs::SLABS_MADE.load(Ordering::Relaxed),
        slabs_released = slabs::SLABS_RELEASED.load(Ordering::Relaxed),
        buffers_aside = slabs::BUFFERS_ASIDE.load(Ordering::Relaxed),
        tlas_refused = TLAS_REFUSED.load(Ordering::Relaxed),
        as_build_skips = AS_BUILD_SKIPS.load(Ordering::Relaxed),
        updates_without = UPDATES_WITHOUT.load(Ordering::Relaxed),
        copies_without = Reason::CopySource.total(),
        compact_downgrades = COMPACT_DOWNGRADES.load(Ordering::Relaxed),
        compact_unflagged = COMPACT_UNFLAGGED.load(Ordering::Relaxed),
        descriptions_refused = Reason::Description.total(),
        refused_dest_unreadable = Reason::DestUnreadable.total(),
        refused_header = Reason::HeaderRefused.total(),
        refused_geometries = Reason::Geometries.total(),
        refused_post_asks = Reason::PostAsks.total(),
        refused_prebuild = Reason::Prebuild.total(),
        refused_placement = Reason::Placement.total(),
        refused_scratch = Reason::Scratch.total(),
        refused_instance_source = Reason::InstanceSource.total(),
        refused_instance_range = Reason::InstanceRange.total(),
        refused_blas_table = Reason::BlasTable.total(),
        refused_instance_out = Reason::InstanceOut.total(),
        refused_geometry_input = Reason::GeometryInput.total(),
        refused_batch_lost = Reason::BatchLost.total(),
        refused_backend_build = Reason::BackendBuild.total(),
        empty_binds_no_title = EmptyBind::NoTitle.total(),
        empty_binds_unbuilt = EmptyBind::Unbuilt.total(),
        empty_binds_not_top = EmptyBind::NotTop.total(),
        instance_misses = instance_misses(),
        forget_released_blas = ForgetCause::Released.total(false),
        forget_arena_blas = ForgetCause::ArenaFreed.total(false),
        forget_block_blas = ForgetCause::BlockFreed.total(false),
        forget_unowned_blas = ForgetCause::Unowned.total(false),
        forget_released_tlas = ForgetCause::Released.total(true),
        forget_arena_tlas = ForgetCause::ArenaFreed.total(true),
        forget_block_tlas = ForgetCause::BlockFreed.total(true),
        forget_unowned_tlas = ForgetCause::Unowned.total(true),
        pool_failures = POOL_FAILURES.load(Ordering::Relaxed),
        misaligned_geometries = MISALIGNED_GEOMETRIES.load(Ordering::Relaxed),
        walks_bound = WALKS_BOUND.load(Ordering::Relaxed),
        walks_unbuilt = WALKS_UNBUILT.load(Ordering::Relaxed),
        drawn = crate::draw::drawn(),
        dispatched = crate::draw::dispatched(),
        dropped = crate::draw::dropped_now(),
        "host ray tracing: live status"
    );
}

/// The memory of a top level, and its card address: all a slot needs of it.
struct Memory {
    owned: Arc<AccelOwned>,
    gpu: u64,
}

impl Memory {
    fn of(s: &Arc<Structure>) -> Self {
        Self { owned: Arc::clone(&s.owned), gpu: s.gpu }
    }
}

/// The top level a structure view shows: the one built at its title address, or the empty one with why.
///
/// It keeps that one's memory and nothing the build names. A top level is built again in the same memory, so a slot goes on showing it; one that held a build would hold its bottom levels for as long as the title builds there. The lists that trace it hold those ([`traces`]).
#[derive(Clone)]
pub(crate) struct Top {
    memory: Result<Arc<AccelOwned>, EmptyBind>,
    handle: AccelStructHandle,
    gpu: u64,
    buffer: BufferId,
}

impl Top {
    fn of(ready: &Ready, memory: Result<Memory, EmptyBind>) -> Self {
        let (handle, gpu, buffer) = match &memory {
            Ok(Memory { owned, gpu }) => (owned.handle, *gpu, owned.backing.id()),
            Err(_) => (ready.empty, ready.empty_gpu, ready.empty_buf),
        };
        Self { memory: memory.map(|memory| memory.owned), handle, gpu, buffer }
    }

    /// A slot is made of it for a bind.
    fn note(&self) {
        match self.memory {
            Ok(_) => note_live_tlas_bind(),
            Err(why) => {
                why.note();
            }
        }
    }

    pub(crate) fn handle(&self) -> AccelStructHandle {
        self.handle
    }

    /// The memory of the one built, none of the empty one.
    pub(super) fn memory(&self) -> Option<&Arc<AccelOwned>> {
        self.memory.as_ref().ok()
    }

    /// Writes slot `slot` of `heap` to it: the buffer it lies in if the backend took it.
    pub(crate) fn write(&self, backend: &dyn vesuvite_gpu_abi::HostBackend, heap: DescHeapHandle, slot: u32) -> Option<BufferId> {
        shown(backend.write_srv_accel_struct(heap, slot, self.gpu), self.buffer)
    }
}

/// What a view of the structure at `title` shows now; `None` while the host traces no rays. Takes the structures' map lock, makes and counts nothing. Under lock C, so it holds no build, not for a moment: the last holder of one lets go of its bottom levels, which takes the submit lock.
pub(crate) fn top_at(title: u64) -> Option<Top> {
    made().map(|ready| Top::of(ready, of_live_top(Some(title), Memory::of)))
}

pub(crate) fn show(title: u64, heap: DescHeapHandle, slot: u32) -> Option<BufferId> {
    let ready = made()?;
    let backend = crate::backend::backend()?;
    let top = Top::of(ready, of_live_top(Some(title), Memory::of));
    top.note();
    top.write(backend, heap, slot)
}

fn shown(written: bool, buf: BufferId) -> Option<BufferId> {
    written.then_some(buf)
}

pub(crate) fn show_on(list: &HostList, title: u64, heap: DescHeapHandle, slot: u32) -> Option<BufferId> {
    let ready = made()?;
    let backend = crate::backend::backend()?;
    let built = live_top(Some(title));
    let top = Top::of(ready, built.as_ref().map(Memory::of).map_err(|&why| why));
    top.note();
    if let Ok(built) = built {
        traces(list, built);
    }
    top.write(backend, heap, slot)
}

pub(crate) fn pool() -> Option<u64> {
    made()?.pool_gpu()
}

pub(crate) fn pool_bda() -> Option<(u64, u32)> {
    made()?.pool_bda()
}

pub(crate) fn counters() -> Option<u64> {
    Some(made()?.counts_gpu)
}

pub(crate) fn counts_bda() -> Option<(u64, u32)> {
    let r = made()?;
    Some((r.counts_gpu, COUNTS_DWORDS * 4))
}

/// The card address of the counters, whose buffer is made now if it is not there; `None` where nothing of ray tracing is made.
pub(crate) fn counts_made() -> Option<u64> {
    Some(ready()?.counts_gpu)
}

/// A listed program bound with its walks (its translation without queries).
pub(crate) fn walks_bound(hash: &str) {
    WALKS_BOUND.fetch_add(1, Ordering::Relaxed);
    if first_of(&WALKS_BOUND_SAID, hash) {
        tracing::warn!(hash, "host ray tracing: a program with query sites runs with its walks (its translation says why)");
    }
}

/// A program that reads title memory by address and traces no host structure is bound: its walks read structures nothing builds.
pub(crate) fn walks_unbuilt(hash: &str) {
    WALKS_UNBUILT.fetch_add(1, Ordering::Relaxed);
    if first_of(&WALKS_UNBUILT_SAID, hash) {
        tracing::warn!(hash, "host ray tracing: a program runs with its walks of the console's structures, which nothing builds");
    }
}

static WALKS_BOUND_SAID: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
static WALKS_UNBUILT_SAID: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// True the first time `hash` is put in `said`.
pub(super) fn first_of(said: &Mutex<BTreeSet<String>>, hash: &str) -> bool {
    let mut said = said.lock().unwrap_or_else(|e| e.into_inner());
    !said.contains(hash) && said.insert(hash.to_owned())
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let b = BUILDS.swap(0, Ordering::Relaxed) as f64 / frames;
    let c = COPIES.swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!("  host ray tracing (HostBackend): {:.1} builds, {:.1} copies per frame", b, c);
}

pub(super) fn copy_pre_barrier_masks(copies_pool: bool) -> (u32, u32, u32, u32) {
    let src_sync = BarrierSync::BUILD_RTAS.0
        | BarrierSync::COPY.0
        | BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0
        | BarrierSync::ALL_SHADING.0;
    let src_access = BarrierAccess::RTAS_WRITE.0
        | BarrierAccess::COPY_DEST.0
        | BarrierAccess::UNORDERED_ACCESS.0;
    let mut dst_sync = BarrierSync::BUILD_RTAS.0;
    let mut dst_access = BarrierAccess::RTAS_READ.0 | BarrierAccess::RTAS_WRITE.0;
    if copies_pool {
        dst_sync |= BarrierSync::COMPUTE_SHADING.0;
        dst_access |= BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0;
    }
    (src_sync, src_access, dst_sync, dst_access)
}

pub(super) fn copy_post_barrier_masks(copies_pool: bool) -> (u32, u32, u32, u32) {
    let mut src_sync = BarrierSync::BUILD_RTAS.0;
    let mut src_access = BarrierAccess::RTAS_WRITE.0;
    let dst_sync = BarrierSync::BUILD_RTAS.0 | BarrierSync::ALL_SHADING.0;
    let mut dst_access = BarrierAccess::RTAS_READ.0 | BarrierAccess::RTAS_WRITE.0;
    if copies_pool {
        src_sync |= BarrierSync::COMPUTE_SHADING.0;
        src_access |= BarrierAccess::UNORDERED_ACCESS.0;
        dst_access |= BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0;
    }
    (src_sync, src_access, dst_sync, dst_access)
}

#[cfg(test)]
mod shown_tests {
    use super::*;

    #[test]
    fn a_failed_accel_write_leaves_no_structure_shift_mark() {
        let buf = BufferId::from_parts(3, 1);
        let kept = crate::descriptor::host::structure_kept(shown(true, buf));
        assert_eq!(kept.map(|k| k.1), Some(vesuvite_shader::emit::SHIFT_STRUCTURE));
        let kept = crate::descriptor::host::structure_kept(shown(false, buf));
        assert!(kept.is_none(), "a typed-null write must not keep 0x80, the host then sets shift 0");
    }

    #[test]
    fn copy_barrier_masks_avoid_all_and_preserve_build_and_graphics_scopes() {
        for copies_pool in [false, true] {
            let (pre_ss, pre_sa, pre_ds, pre_da) = copy_pre_barrier_masks(copies_pool);
            assert_eq!(pre_ss & BarrierSync::ALL.0, 0);
            assert_eq!(pre_ss & BarrierSync::COPY_RTAS.0, 0);
            assert_ne!(pre_ss & BarrierSync::BUILD_RTAS.0, 0);
            assert_ne!(pre_ss & BarrierSync::ALL_SHADING.0, 0);
            assert_ne!(pre_ss & BarrierSync::COPY.0, 0);
            assert_ne!(pre_sa, BarrierAccess::COMMON.0);
            assert_eq!(pre_ds & BarrierSync::COPY_RTAS.0, 0);
            assert_ne!(pre_ds & BarrierSync::BUILD_RTAS.0, 0);
            assert_eq!((pre_ds & BarrierSync::COMPUTE_SHADING.0) != 0, copies_pool);
            assert_eq!((pre_da & BarrierAccess::UNORDERED_ACCESS.0) != 0, copies_pool);

            let (post_ss, post_sa, post_ds, post_da) = copy_post_barrier_masks(copies_pool);
            assert_eq!(post_ss & BarrierSync::ALL.0, 0);
            assert_eq!(post_ss & BarrierSync::COPY_RTAS.0, 0);
            assert_ne!(post_ss & BarrierSync::BUILD_RTAS.0, 0);
            assert_eq!((post_ss & BarrierSync::COMPUTE_SHADING.0) != 0, copies_pool);
            assert_eq!((post_sa & BarrierAccess::UNORDERED_ACCESS.0) != 0, copies_pool);
            assert_eq!(post_ds & BarrierSync::ALL.0, 0);
            assert_eq!(post_ds & BarrierSync::COPY_RTAS.0, 0);
            assert_ne!(post_ds & BarrierSync::BUILD_RTAS.0, 0);
            assert_ne!(post_ds & BarrierSync::ALL_SHADING.0, 0);
            assert_eq!((post_da & BarrierAccess::SHADER_RESOURCE.0) != 0, copies_pool);
        }
    }
}
