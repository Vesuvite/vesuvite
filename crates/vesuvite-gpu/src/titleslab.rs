//! Title buffers backed by imported host memory windows (W27-Z3).

/// The first gate that sent a lookup of title memory to a shadow copy instead of a slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Zero-copy is off or the driver cannot import.
    Off,
    /// No view of a section covers the address.
    NoView,
    /// The view's section has no slab: none to import, failed, being unimported or no backend.
    NoSlab,
    /// The address lies beyond the end of the section's slab.
    Beyond,
    /// The page does not fit its 1 GiB chunk.
    Chunk,
}

impl Gate {
    pub const ALL: [Gate; 5] = [Gate::Off, Gate::NoView, Gate::NoSlab, Gate::Beyond, Gate::Chunk];

    pub const fn name(self) -> &'static str {
        match self {
            Gate::Off => "off",
            Gate::NoView => "no_view",
            Gate::NoSlab => "no_slab",
            Gate::Beyond => "beyond",
            Gate::Chunk => "chunk",
        }
    }
}

/// What title memory copies did since the start: zero-copy pieces and shadow-copy fallbacks (operations, bytes), lookups stopped by each [`Gate`] (in [`Gate::ALL`] order), and the imports of sections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroCopyReport {
    pub zero_ops: u64,
    pub zero_bytes: u64,
    pub fallback_ops: u64,
    pub fallback_bytes: u64,
    pub stopped: [u64; Gate::ALL.len()],
    pub imports: u64,
    pub import_failures: u64,
    pub unimports: u64,
    pub reimports: u64,
}

#[cfg(target_os = "linux")]
pub use slabs::*;
#[cfg(not(target_os = "linux"))]
pub use stub::*;

#[cfg(not(target_os = "linux"))]
mod stub {
    use std::any::Any;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use vesuvite_gpu_abi::BufferId;

    use super::{Gate, ZeroCopyReport};

    #[allow(dead_code)]
    pub(crate) const SLAB_CHUNK: u64 = 1 << 30;

    static FALLBACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static STOPPED_OFF: AtomicU64 = AtomicU64::new(0);

    #[allow(dead_code)]
    pub(crate) struct ImportedSlab {
        pub(crate) section_id: u64,
        pub(crate) buffer: BufferId,
        pub(crate) len: u64,
        pub(crate) host_ptr: *mut u8,
    }

    // SAFETY: stub slab holds raw pointer metadata only; Windows never imports host memory yet.
    unsafe impl Send for ImportedSlab {}
    // SAFETY: as above.
    unsafe impl Sync for ImportedSlab {}

    #[allow(dead_code)]
    pub(crate) struct ResolvedPage {
        pub(crate) slab: Arc<ImportedSlab>,
        pub(crate) chunk_offset: u64,
        pub(crate) chunk_len: u64,
        pub(crate) page_offset: u32,
        pub(crate) view_va_start: u64,
        pub(crate) view_len: u64,
        pub(crate) view_slab_offset: u64,
    }

    #[allow(dead_code)]
    pub(crate) enum CopyPiece {
        Slab {
            src: BufferId,
            src_offset: u64,
            dst_offset: usize,
            len: usize,
            slab: Arc<ImportedSlab>,
        },
        Fallback {
            title_addr: usize,
            dst_offset: usize,
            len: usize,
        },
    }

    /// What the start says of it.
    pub const START_LINE: &str = "title pages    copied, not shared: textures and buffers in memory the title shows twice go to the card as copies";

    pub fn enabled() -> bool {
        false
    }

    pub fn report() -> ZeroCopyReport {
        let mut stopped = [0u64; Gate::ALL.len()];
        stopped[Gate::Off as usize] = STOPPED_OFF.load(Ordering::Relaxed);
        ZeroCopyReport {
            fallback_ops: FALLBACK[0].load(Ordering::Relaxed),
            fallback_bytes: FALLBACK[1].load(Ordering::Relaxed),
            stopped,
            ..ZeroCopyReport::default()
        }
    }

    pub(crate) fn record_fallback(bytes: u64) {
        FALLBACK[0].fetch_add(1, Ordering::Relaxed);
        FALLBACK[1].fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn retire_slab(_slab: Arc<ImportedSlab>) {}

    pub(crate) fn flush_retired() {}

    pub(crate) fn resolve_page(_page_start: u64, _page_len: u64) -> Option<ResolvedPage> {
        STOPPED_OFF.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub(crate) fn slab_view_pages(
        _rp: &ResolvedPage,
        _page_size: u64,
        _max_page: u64,
        _allow_page: impl Fn(u64) -> bool,
    ) -> Vec<(u64, u32)> {
        Vec::new()
    }

    pub(crate) fn split_copy_range(
        title_from: usize,
        dst_base_off: usize,
        len: usize,
    ) -> Vec<CopyPiece> {
        STOPPED_OFF.fetch_add(1, Ordering::Relaxed);
        if len == 0 {
            return Vec::new();
        }
        record_fallback(len as u64);
        vec![CopyPiece::Fallback { title_addr: title_from, dst_offset: dst_base_off, len }]
    }

    pub fn register_section(
        _section_id: u64,
        _ptr: *mut u8,
        _len: usize,
        _backing: Arc<dyn Any + Send + Sync>,
    ) {
    }

    pub fn unregister_section(_section_id: u64) {}

    pub fn view_mapped(_va: usize, _len: usize, _section_id: u64, _offset: u64) {}

    pub fn view_unmapped(va: usize, len: usize) {
        crate::resource::evict_placed(va as u64, (va as u64).saturating_add(len as u64));
    }

    pub fn backing_of(_va: u64) -> Option<(u64, u64, u64)> {
        None
    }

    pub fn unimport(_section_id: u64, then: Box<dyn FnOnce() + Send>) {
        then();
    }

    #[cfg(test)]
    pub(crate) static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(test)]
    pub(crate) fn test_slab(section_id: u64, host_ptr: *mut u8, len: u64) -> Arc<ImportedSlab> {
        Arc::new(ImportedSlab {
            section_id,
            buffer: BufferId::from_parts(section_id as u32, 1),
            len,
            host_ptr,
        })
    }
}

#[cfg(target_os = "linux")]
mod slabs {
    use std::any::Any;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    use vesuvite_core::{FaultCounter, FaultKind};
    use vesuvite_gpu_abi::{BackendError, BufferId};

    use super::{Gate, ZeroCopyReport};
    use crate::reclaim::{HOST, ReclaimEpoch, Reclaimed, release};

    pub(crate) const SLAB_CHUNK: u64 = 1 << 30;

    type Backing = Arc<dyn Any + Send + Sync>;
    /// What waits for a section's import to be released ([`unimport`]).
    type Then = Box<dyn FnOnce() + Send>;

    static IMPORT_UNSUPPORTED: AtomicBool = AtomicBool::new(false);
    static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    /// Lookups stopped by each [`Gate`], in [`Gate::ALL`] order.
    static STOPPED: [AtomicU64; Gate::ALL.len()] = [const { AtomicU64::new(0) }; Gate::ALL.len()];
    /// Sections imported and imports the driver refused, since the start.
    static IMPORTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    /// Sections unimported ([`unimport`]) and imported again after, since the start.
    static CHURN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    /// Sections whose unimported slab was released, for [`flush_retired`] to run what waited.
    static RELEASED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static SLABS: Mutex<Slabs> = Mutex::new(Slabs {
        sections: BTreeMap::new(),
        views: BTreeMap::new(),
        unimports: BTreeMap::new(),
    });

    struct Slabs {
        sections: BTreeMap<u64, Section>,
        views: BTreeMap<u64, View>,
        /// Sections whose import is being released, with what waits for it: none is imported again until it ran.
        unimports: BTreeMap<u64, Vec<Then>>,
    }

    struct Section {
        ptr: usize,
        len: usize,
        backing: Backing,
        slab: Option<Arc<ImportedSlab>>,
        failed: bool,
        /// Moved by each [`unimport`]: an import begun before it is not kept.
        generation: u64,
        /// An import of it was released by [`unimport`]: the next one is counted again.
        unimported: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct View {
        len: u64,
        section_id: u64,
        offset: u64,
    }

    /// Where the queues' submitted serials are read when a ticket is taken ([`crate::frame::submitted`] outside tests).
    type Submitted = fn() -> [u64; 3];

    /// Counts last references to a retired slab dropped after its retire ticket, released behind a fresh ticket.
    static RELEASE_DEFERRED: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.titleslab", "release_deferred")
        .what("slab imports outliving their retire, released behind a fresh ticket");

    /// A slab's import and the mapping under it: dropping it releases the import, then unmaps.
    struct SlabImport {
        section_id: u64,
        buffer: BufferId,
        real_import: bool,
        /// Taken from its section by [`unimport`]: its release lets what waited run.
        unimporting: bool,
        backing: Option<Backing>,
    }

    impl Drop for SlabImport {
        fn drop(&mut self) {
            if self.real_import {
                #[cfg(test)]
                tests::note("release");
                if let Some(b) = crate::backend::backend() {
                    b.release_import(self.buffer);
                }
            }
            drop(self.backing.take());
            if self.unimporting {
                RELEASED.lock().unwrap_or_else(|e| e.into_inner()).push(self.section_id);
            }
        }
    }

    pub(crate) struct ImportedSlab {
        pub(crate) section_id: u64,
        pub(crate) buffer: BufferId,
        pub(crate) len: u64,
        pub(crate) host_ptr: *mut u8,
        /// Taken only by the last reference: by [`RetiredSlab`] once its ticket is reached, else by [`Drop`].
        import: Mutex<Option<SlabImport>>,
        /// Set by each retire; none means never published, since [`install`] is the only publish and every unpublish retires first.
        retired: Mutex<Option<(&'static ReclaimEpoch<Reclaimed>, Submitted)>>,
    }

    // SAFETY: `host_ptr` maps the import's backing, which is unmapped only after the last reference to the slab; the bytes are title memory.
    unsafe impl Send for ImportedSlab {}
    // SAFETY: as above.
    unsafe impl Sync for ImportedSlab {}

    impl ImportedSlab {
        fn new(section_id: u64, buffer: BufferId, len: u64, host_ptr: *mut u8, real_import: bool, backing: Option<Backing>) -> Self {
            let import = SlabImport { section_id, buffer, real_import, unimporting: false, backing };
            Self { section_id, buffer, len, host_ptr, import: Mutex::new(Some(import)), retired: Mutex::new(None) }
        }

        fn take_import(&mut self) -> Option<SlabImport> {
            self.import.get_mut().unwrap_or_else(|e| e.into_inner()).take()
        }
    }

    impl Drop for ImportedSlab {
        fn drop(&mut self) {
            let Some(import) = self.take_import() else { return };
            let Some((epoch, submitted)) = *self.retired.get_mut().unwrap_or_else(|e| e.into_inner()) else {
                drop(import);
                return;
            };
            RELEASE_DEFERRED.hit();
            release(epoch.retire_now(submitted(), [Reclaimed::boxed(import)]).ready);
        }
    }

    /// One retire's reference to a slab: when its ticket is reached, the release if it is the last one.
    struct RetiredSlab(Option<Arc<ImportedSlab>>);

    impl Drop for RetiredSlab {
        fn drop(&mut self) {
            if let Some(mut slab) = self.0.take().and_then(Arc::into_inner) {
                drop(slab.take_import());
            }
        }
    }

    pub(crate) struct ResolvedPage {
        pub(crate) slab: Arc<ImportedSlab>,
        pub(crate) chunk_offset: u64,
        pub(crate) chunk_len: u64,
        pub(crate) page_offset: u32,
        pub(crate) view_va_start: u64,
        pub(crate) view_len: u64,
        pub(crate) view_slab_offset: u64,
    }

    pub(crate) enum CopyPiece {
        Slab {
            src: BufferId,
            src_offset: u64,
            dst_offset: usize,
            len: usize,
            slab: Arc<ImportedSlab>,
        },
        Fallback {
            title_addr: usize,
            dst_offset: usize,
            len: usize,
        },
    }

    enum Hit {
        Slab(Arc<ImportedSlab>, u64, u64),
        Gap(u64),
    }

    fn slabs() -> MutexGuard<'static, Slabs> {
        SLABS.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        crate::perf_flags::env_bool(&ON, "VSV_ZERO_COPY", "zero-copy title slabs")
            && !IMPORT_UNSUPPORTED.load(Ordering::Acquire)
    }

    pub fn report() -> ZeroCopyReport {
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        ZeroCopyReport {
            zero_ops: load(&STATS[0]),
            zero_bytes: load(&STATS[1]),
            fallback_ops: load(&STATS[2]),
            fallback_bytes: load(&STATS[3]),
            stopped: STOPPED.each_ref().map(load),
            imports: load(&IMPORTS[0]),
            import_failures: load(&IMPORTS[1]),
            unimports: load(&CHURN[0]),
            reimports: load(&CHURN[1]),
        }
    }

    fn stopped(gate: Gate) {
        STOPPED[gate as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_fallback(bytes: u64) {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[3].fetch_add(bytes, Ordering::Relaxed);
    }

    fn record_zero_copy(bytes: u64) {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(bytes, Ordering::Relaxed);
    }

    /// Lets `slab`, which nothing finds from now on, go once the lists live and the batches submitted now are done with it ([`flush_retired`]).
    pub(crate) fn retire_slab(slab: Arc<ImportedSlab>) {
        retire_in(&HOST, crate::frame::submitted, slab);
    }

    fn retire_in(epoch: &'static ReclaimEpoch<Reclaimed>, submitted: Submitted, slab: Arc<ImportedSlab>) {
        *slab.retired.lock().unwrap_or_else(|e| e.into_inner()) = Some((epoch, submitted));
        let ticket = epoch.ticket(submitted());
        release(epoch.retire(ticket, Reclaimed::boxed(RetiredSlab(Some(slab)))).ready);
    }

    /// Lets go the slabs whose tickets are reached, then runs what waited for the imports released ([`unimport`]).
    pub(crate) fn flush_retired() {
        crate::frame::reap();
        run_released();
    }

    /// Runs what waited for each section whose unimported slab was released, then lets the section be imported again.
    fn run_released() {
        let released = std::mem::take(&mut *RELEASED.lock().unwrap_or_else(|e| e.into_inner()));
        for section_id in released {
            loop {
                let waited = {
                    let mut s = slabs();
                    match s.unimports.get_mut(&section_id) {
                        Some(waited) if !waited.is_empty() => std::mem::take(waited),
                        Some(_) => {
                            s.unimports.remove(&section_id);
                            break;
                        }
                        None => break,
                    }
                };
                waited.into_iter().for_each(|then| then());
            }
        }
    }

    /// Runs `then` once no import of the section `section_id` is live: at once if none is, else once its slab is taken from it, every list and batch that may read it is done ([`retire_slab`]) and the import is released ([`flush_retired`]). It is not imported again until then.
    pub fn unimport(section_id: u64, then: Then) {
        unimport_in(retire_slab, section_id, then);
    }

    fn unimport_in(retire: impl FnOnce(Arc<ImportedSlab>), section_id: u64, then: Then) {
        let slab = {
            let mut s = slabs();
            let Slabs { sections, unimports, .. } = &mut *s;
            if let Some(waiting) = unimports.get_mut(&section_id) {
                waiting.push(then);
                return;
            }
            let slab = sections.get_mut(&section_id).and_then(|sec| {
                sec.generation += 1;
                let slab = sec.slab.take();
                sec.unimported |= slab.is_some();
                slab
            });
            match slab {
                Some(slab) => {
                    if let Some(import) = slab.import.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                        import.unimporting = true;
                    }
                    unimports.insert(section_id, vec![then]);
                    slab
                }
                None => {
                    drop(s);
                    then();
                    return;
                }
            }
        };
        let unimports = CHURN[0].fetch_add(1, Ordering::Relaxed) + 1;
        if unimports.is_power_of_two() {
            tracing::info!(
                unimports,
                imported_again = CHURN[1].load(Ordering::Relaxed),
                "title slabs: sections unimported to give freed pages back, and imported again after"
            );
        }
        retire(slab);
    }

    pub fn register_section(section_id: u64, ptr: *mut u8, len: usize, backing: Backing) {
        let section = Section { ptr: ptr as usize, len, backing, slab: None, failed: false, generation: 0, unimported: false };
        let old = slabs().sections.insert(section_id, section);
        if let Some(old) = old {
            if let Some(slab) = old.slab {
                retire_slab(slab);
            }
        }
    }

    pub fn unregister_section(section_id: u64) {
        let old = {
            let mut s = slabs();
            s.views.retain(|_, v| v.section_id != section_id);
            s.sections.remove(&section_id)
        };
        if let Some(slab) = old.and_then(|o| o.slab) {
            retire_slab(slab);
        }
    }

    pub fn view_mapped(va: usize, len: usize, section_id: u64, offset: u64) {
        if len == 0 {
            return;
        }
        let (va, len) = (va as u64, len as u64);
        let mut s = slabs();
        carve(&mut s.views, va, va + len);
        s.views.insert(va, View { len, section_id, offset });
    }

    pub fn view_unmapped(va: usize, len: usize) {
        if len == 0 {
            return;
        }
        let (va, len) = (va as u64, len as u64);
        crate::resource::evict_placed(va, va.saturating_add(len));
        carve(&mut slabs().views, va, va + len);
    }

    pub fn backing_of(va: u64) -> Option<(u64, u64, u64)> {
        let (start, v) = view_at(&slabs(), va).ok()?;
        Some((v.section_id, v.offset + (va - start), v.len - (va - start)))
    }

    /// Cuts `[va, end)` out of `views`.
    fn carve(views: &mut BTreeMap<u64, View>, va: u64, end: u64) {
        if va >= end {
            return;
        }
        let from = views.range(..=va).next_back().map_or(va, |(&s, _)| s);
        let hit: Vec<(u64, View)> = views
            .range(from..end)
            .filter(|(s, v)| **s + v.len > va)
            .map(|(&s, &v)| (s, v))
            .collect();
        for (s, v) in hit {
            views.remove(&s);
            if s < va {
                views.insert(s, View { len: va - s, ..v });
            }
            if s + v.len > end {
                let cut = end - s;
                views.insert(end, View { len: v.len - cut, offset: v.offset + cut, ..v });
            }
        }
    }

    fn view_at(s: &Slabs, va: u64) -> Result<(u64, View), u64> {
        if let Some((&start, &v)) = s.views.range(..=va).next_back()
            && va < start + v.len
        {
            return Ok((start, v));
        }
        Err(s.views.range(va..).next().map_or(u64::MAX, |(&next, _)| next - va))
    }

    fn find_view(va: u64, len: u64) -> Option<(u64, View)> {
        view_at(&slabs(), va).ok().filter(|(start, v)| va + len <= start + v.len)
    }

    fn import(section_id: u64) -> Option<Arc<ImportedSlab>> {
        let (ptr, len, backing, generation) = {
            let s = slabs();
            let sec = s.sections.get(&section_id)?;
            if let Some(slab) = &sec.slab {
                return Some(slab.clone());
            }
            if sec.failed || s.unimports.contains_key(&section_id) {
                return None;
            }
            (sec.ptr, sec.len, sec.backing.clone(), sec.generation)
        };
        let backend = crate::backend::backend()?;
        let range = match backend.import_host_memory(ptr as *mut u8, len as u64) {
            Ok(range) => range,
            Err(BackendError::Unsupported(why)) => {
                if !IMPORT_UNSUPPORTED.swap(true, Ordering::AcqRel) {
                    tracing::info!(why, "zero-copy title slabs unavailable; using shadow copies");
                }
                return None;
            }
            Err(e) => {
                tracing::warn!(section_id, "importing a title section failed ({e}); it uses shadow copies");
                IMPORTS[1].fetch_add(1, Ordering::Relaxed);
                if let Some(sec) = slabs().sections.get_mut(&section_id) {
                    sec.failed = true;
                }
                return None;
            }
        };
        IMPORTS[0].fetch_add(1, Ordering::Relaxed);
        let slab = Arc::new(ImportedSlab::new(section_id, range.buffer, range.len, ptr as *mut u8, true, Some(backing.clone())));
        let winner = install(&mut slabs(), section_id, &backing, generation, &slab);
        drop(slab);
        winner
    }

    /// The section's slab: the one there, else `slab` if the section is still `backing` and no [`unimport`] came since `generation` was read (its pages may have been given back under the import).
    fn install(s: &mut Slabs, section_id: u64, backing: &Backing, generation: u64, slab: &Arc<ImportedSlab>) -> Option<Arc<ImportedSlab>> {
        let gated = s.unimports.contains_key(&section_id);
        let sec = s.sections.get_mut(&section_id).filter(|sec| Arc::ptr_eq(&sec.backing, backing))?;
        if let Some(there) = &sec.slab {
            return Some(there.clone());
        }
        if gated || sec.generation != generation {
            return None;
        }
        if std::mem::take(&mut sec.unimported) {
            CHURN[1].fetch_add(1, Ordering::Relaxed);
        }
        Some(sec.slab.insert(slab.clone()).clone())
    }

    pub(crate) fn resolve_page(page_start: u64, page_len: u64) -> Option<ResolvedPage> {
        let stop = |gate| {
            stopped(gate);
            None
        };
        if !enabled() {
            return stop(Gate::Off);
        }
        let Some((view_va_start, v)) = find_view(page_start, page_len) else { return stop(Gate::NoView) };
        let Some(slab) = import(v.section_id) else { return stop(Gate::NoSlab) };
        let at = v.offset + (page_start - view_va_start);
        if at + page_len > slab.len {
            return stop(Gate::Beyond);
        }
        let chunk_offset = at & !(SLAB_CHUNK - 1);
        let chunk_len = SLAB_CHUNK.min(slab.len - chunk_offset);
        let in_chunk = at - chunk_offset;
        if in_chunk + page_len > chunk_len {
            return stop(Gate::Chunk);
        }
        Some(ResolvedPage {
            slab,
            chunk_offset,
            chunk_len,
            page_offset: in_chunk as u32,
            view_va_start,
            view_len: v.len,
            view_slab_offset: v.offset,
        })
    }

    /// The whole pages of `rp`'s view in its chunk (page, offset in the chunk) that `allow_page` lets the slab have.
    pub(crate) fn slab_view_pages(
        rp: &ResolvedPage,
        page_size: u64,
        max_page: u64,
        allow_page: impl Fn(u64) -> bool,
    ) -> Vec<(u64, u32)> {
        let (view_slab_end, chunk_end) =
            (rp.view_slab_offset + rp.view_len, rp.chunk_offset + rp.chunk_len);
        let s0 = rp.view_slab_offset.max(rp.chunk_offset);
        let s1 = view_slab_end.min(chunk_end);
        if s0 >= s1 {
            return Vec::new();
        }
        let va_of = |s: u64| rp.view_va_start + (s - rp.view_slab_offset);
        let (end, mut at) = (va_of(s1), va_of(s0).next_multiple_of(page_size));
        let mut out = Vec::new();
        while at + page_size <= end && at / page_size < max_page {
            let slab_at = rp.view_slab_offset + (at - rp.view_va_start);
            if allow_page(at / page_size) {
                out.push((at / page_size, (slab_at - rp.chunk_offset) as u32));
            }
            at += page_size;
        }
        out
    }

    fn lookup(va: u64) -> Hit {
        let (start, v) = match view_at(&slabs(), va) {
            Ok(found) => found,
            Err(gap) => {
                stopped(Gate::NoView);
                return Hit::Gap(gap);
            }
        };
        let left = v.len - (va - start);
        let at = v.offset + (va - start);
        match import(v.section_id) {
            Some(slab) if at < slab.len => {
                let avail = left.min(slab.len - at);
                Hit::Slab(slab, at, avail)
            }
            Some(_) => {
                stopped(Gate::Beyond);
                Hit::Gap(left)
            }
            None => {
                stopped(Gate::NoSlab);
                Hit::Gap(left)
            }
        }
    }

    fn split_range_with(
        title_from: usize,
        dst_base_off: usize,
        len: usize,
        mut hit: impl FnMut(u64) -> Hit,
    ) -> Vec<CopyPiece> {
        let mut out: Vec<CopyPiece> = Vec::new();
        let mut done = 0usize;
        while done < len {
            let va = title_from + done;
            let (n, piece) = match hit(va as u64) {
                Hit::Slab(slab, at, avail) => {
                    let n = (avail as usize).min(len - done).max(1);
                    let piece = CopyPiece::Slab {
                        src: slab.buffer,
                        src_offset: at,
                        dst_offset: dst_base_off + done,
                        len: n,
                        slab,
                    };
                    (n, piece)
                }
                Hit::Gap(gap) => {
                    let n = (gap.min((len - done) as u64) as usize).max(1);
                    let piece =
                        CopyPiece::Fallback { title_addr: va, dst_offset: dst_base_off + done, len: n };
                    (n, piece)
                }
            };
            done += n;
            match (out.last_mut(), piece) {
                (
                    Some(CopyPiece::Fallback { len: prev, .. }),
                    CopyPiece::Fallback { len: more, .. },
                ) => *prev += more,
                (_, piece) => out.push(piece),
            }
        }
        out
    }

    pub(crate) fn split_copy_range(
        title_from: usize,
        dst_base_off: usize,
        len: usize,
    ) -> Vec<CopyPiece> {
        let pieces = if enabled() {
            split_range_with(title_from, dst_base_off, len, lookup)
        } else {
            stopped(Gate::Off);
            split_range_with(title_from, dst_base_off, len, |_| Hit::Gap(u64::MAX))
        };
        for piece in &pieces {
            match piece {
                CopyPiece::Slab { len, .. } => record_zero_copy(*len as u64),
                CopyPiece::Fallback { len, .. } => record_fallback(*len as u64),
            }
        }
        pieces
    }

    #[cfg(test)]
    pub(crate) static TEST_SERIAL: Mutex<()> = Mutex::new(());

    #[cfg(test)]
    pub(crate) fn test_slab(section_id: u64, host_ptr: *mut u8, len: u64) -> Arc<ImportedSlab> {
        let buffer = BufferId::from_parts(section_id as u32, 1);
        Arc::new(ImportedSlab::new(section_id, buffer, len, host_ptr, false, None))
    }

    #[cfg(test)]
    mod tests {
        use std::cell::RefCell;

        use super::*;

        thread_local! {
            static LOG: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
        }

        pub(super) fn note(what: &'static str) {
            LOG.with(|l| l.borrow_mut().push(what));
        }

        struct Mapping;

        impl Drop for Mapping {
            fn drop(&mut self) {
                note("backing");
            }
        }

        fn serial() -> MutexGuard<'static, ()> {
            let guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut s = slabs();
            s.sections.clear();
            s.views.clear();
            s.unimports.clear();
            guard
        }

        fn fake(section_id: u64, len: u64, real_import: bool, backing: Option<Backing>) -> Arc<ImportedSlab> {
            Arc::new(ImportedSlab::new(section_id, BufferId::from_parts(section_id as u32, 1), len, std::ptr::null_mut(), real_import, backing))
        }

        fn view(len: u64, section_id: u64, offset: u64) -> View {
            View { len, section_id, offset }
        }

        fn lens(pieces: &[CopyPiece]) -> usize {
            pieces
                .iter()
                .map(|p| match p {
                    CopyPiece::Slab { len, .. } | CopyPiece::Fallback { len, .. } => *len,
                })
                .sum()
        }

        fn shape(pieces: &[CopyPiece]) -> Vec<(char, usize, usize)> {
            pieces
                .iter()
                .map(|p| match p {
                    CopyPiece::Slab { dst_offset, len, .. } => ('s', *dst_offset, *len),
                    CopyPiece::Fallback { dst_offset, len, .. } => ('f', *dst_offset, *len),
                })
                .collect()
        }

        fn table(views: &[(u64, View)]) -> BTreeMap<u64, View> {
            views.iter().copied().collect()
        }

        #[test]
        fn carve_splits_a_view_in_the_middle() {
            let mut views = table(&[(0x1000, view(0x4000, 1, 0x100))]);
            carve(&mut views, 0x2000, 0x3000);
            assert_eq!(
                views,
                table(&[(0x1000, view(0x1000, 1, 0x100)), (0x3000, view(0x2000, 1, 0x2100))])
            );
        }

        #[test]
        fn carve_trims_the_left_and_right_edges() {
            let mut views = table(&[(0x1000, view(0x4000, 1, 0))]);
            carve(&mut views, 0x800, 0x1800);
            assert_eq!(views, table(&[(0x1800, view(0x3800, 1, 0x800))]));
            carve(&mut views, 0x4000, 0x6000);
            assert_eq!(views, table(&[(0x1800, view(0x2800, 1, 0x800))]));
        }

        #[test]
        fn carve_removes_whole_views_and_keeps_the_remainders_of_the_ends() {
            let mut views = table(&[
                (0x1000, view(0x1000, 1, 0)),
                (0x2000, view(0x1000, 2, 0)),
                (0x3000, view(0x1000, 3, 0)),
            ]);
            carve(&mut views, 0x1800, 0x3800);
            assert_eq!(
                views,
                table(&[(0x1000, view(0x800, 1, 0)), (0x3800, view(0x800, 3, 0x800))])
            );
            carve(&mut views, 0, 0x10_0000);
            assert!(views.is_empty());
        }

        #[test]
        fn carve_ignores_views_that_only_touch() {
            let mut views = table(&[(0x1000, view(0x1000, 1, 0)), (0x3000, view(0x1000, 2, 0))]);
            let before = views.clone();
            carve(&mut views, 0x2000, 0x3000);
            assert_eq!(views, before);
        }

        #[test]
        fn views_map_overwrite_and_unmap() {
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            assert_eq!(backing_of(0x10_1000), Some((7, 0x1000, 0x3000)));
            assert_eq!(backing_of(0x10_4000), None);
            assert_eq!(backing_of(0xf_ffff), None);
            view_mapped(0x10_1000, 0x1000, 8, 0x50_000);
            assert_eq!(backing_of(0x10_0800), Some((7, 0x800, 0x800)));
            assert_eq!(backing_of(0x10_1800), Some((8, 0x50_800, 0x800)));
            assert_eq!(backing_of(0x10_2000), Some((7, 0x2000, 0x2000)));
            view_unmapped(0x10_0000, 0x1800);
            assert_eq!(backing_of(0x10_0000), None);
            assert_eq!(backing_of(0x10_1800), Some((8, 0x50_800, 0x800)));
            view_unmapped(0x10_1800, 0x10_0000);
            assert_eq!(slabs().views.len(), 0);
        }

        #[test]
        fn aliased_views_point_into_one_section() {
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_mapped(0x80_0000, 0x4000, 7, 0x2000);
            assert_eq!(backing_of(0x10_1000), Some((7, 0x1000, 0x3000)));
            assert_eq!(backing_of(0x80_1000), Some((7, 0x3000, 0x3000)));
            view_unmapped(0x10_0000, 0x4000);
            assert_eq!(backing_of(0x80_1000), Some((7, 0x3000, 0x3000)));
            view_mapped(0x20_0000, 0, 9, 0);
            assert_eq!(backing_of(0x20_0000), None);
        }

        #[test]
        fn unregistering_a_section_drops_its_views_only() {
            let _g = serial();
            register_section(7, 0x1000 as *mut u8, 0x4000, Arc::new(()));
            register_section(8, 0x9000 as *mut u8, 0x4000, Arc::new(()));
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_mapped(0x20_0000, 0x4000, 8, 0);
            unregister_section(7);
            assert_eq!(backing_of(0x10_0000), None);
            assert_eq!(backing_of(0x20_0000), Some((8, 0, 0x4000)));
            let s = slabs();
            assert!(s.sections.contains_key(&8) && !s.sections.contains_key(&7));
        }

        fn script(views: &[(u64, u64, u64)], slab: &Arc<ImportedSlab>) -> impl FnMut(u64) -> Hit {
            let views = views.to_vec();
            let slab = slab.clone();
            move |va| {
                for &(start, len, offset) in &views {
                    if (start..start + len).contains(&va) {
                        return Hit::Slab(slab.clone(), offset + (va - start), len - (va - start));
                    }
                }
                let next = views.iter().map(|v| v.0).filter(|&s| s > va).min();
                Hit::Gap(next.map_or(u64::MAX, |s| s - va))
            }
        }

        #[test]
        fn split_straddles_two_views() {
            let slab = fake(1, 1 << 20, false, None);
            let pieces = split_range_with(
                0x1000,
                0,
                0x3000,
                script(&[(0x1000, 0x1800, 0x400), (0x2800, 0x2000, 0x9000)], &slab),
            );
            assert_eq!(shape(&pieces), [('s', 0, 0x1800), ('s', 0x1800, 0x1800)]);
            match (&pieces[0], &pieces[1]) {
                (
                    CopyPiece::Slab { src_offset: a, .. },
                    CopyPiece::Slab { src_offset: b, .. },
                ) => assert_eq!((*a, *b), (0x400, 0x9000)),
                _ => panic!("two slab pieces"),
            }
        }

        #[test]
        fn split_keeps_leading_middle_and_trailing_gaps_as_fallbacks() {
            let slab = fake(1, 1 << 20, false, None);
            let views = [(0x2000, 0x1000, 0), (0x5000, 0x1000, 0x2000)];
            let pieces = split_range_with(0x1000, 0x40, 0x6000, script(&views, &slab));
            assert_eq!(
                shape(&pieces),
                [('f', 0x40, 0x1000), ('s', 0x1040, 0x1000), ('f', 0x2040, 0x2000), ('s', 0x4040, 0x1000), ('f', 0x5040, 0x1000)]
            );
            assert_eq!(lens(&pieces), 0x6000);
            let CopyPiece::Fallback { title_addr, .. } = &pieces[2] else { panic!("fallback") };
            assert_eq!(*title_addr, 0x3000);
        }

        #[test]
        fn split_without_any_view_is_one_fallback_and_never_drops_bytes() {
            let slab = fake(1, 1 << 20, false, None);
            for len in [0usize, 1, 7, 0x1_0000] {
                let pieces = split_range_with(0x1234, 5, len, script(&[], &slab));
                assert_eq!(lens(&pieces), len);
                assert!(pieces.len() <= 1);
            }
            let pieces = split_range_with(0x1234, 5, 100, |_| Hit::Gap(0));
            assert_eq!(lens(&pieces), 100);
        }

        #[test]
        fn split_range_stops_a_slab_piece_at_the_range_end() {
            let slab = fake(1, 1 << 20, false, None);
            let pieces = split_range_with(0x1800, 0, 0x100, script(&[(0x1000, 0x4000, 0)], &slab));
            assert_eq!(shape(&pieces), [('s', 0, 0x100)]);
        }

        fn page(slab: Arc<ImportedSlab>, chunk: (u64, u64), view: (u64, u64, u64)) -> ResolvedPage {
            ResolvedPage {
                slab,
                chunk_offset: chunk.0,
                chunk_len: chunk.1,
                page_offset: 0,
                view_va_start: view.0,
                view_len: view.1,
                view_slab_offset: view.2,
            }
        }

        #[test]
        fn view_pages_cover_whole_pages_of_the_view() {
            let slab = fake(1, 1 << 20, false, None);
            let rp = page(slab, (0, 1 << 20), (0x2_0000 + 0x8000, 0x3_0000, 0x1_0000));
            let pages = slab_view_pages(&rp, 0x1_0000, 1 << 30, |_| true);
            let want: Vec<(u64, u32)> = vec![(3, 0x1_8000), (4, 0x2_8000)];
            assert_eq!(pages, want);
        }

        #[test]
        fn view_pages_stay_inside_the_chunk_and_the_directory() {
            let slab = fake(1, SLAB_CHUNK + 0x20_0000, false, None);
            let view = (0x100_0000, SLAB_CHUNK + 0x20_0000, 0);
            let first = page(slab.clone(), (0, SLAB_CHUNK), view);
            let in_first = slab_view_pages(&first, 0x1_0000, 1 << 30, |_| true);
            assert_eq!(in_first.len(), (SLAB_CHUNK / 0x1_0000) as usize);
            assert_eq!(in_first[0], (0x100, 0));
            assert_eq!(in_first.last().unwrap().1, (SLAB_CHUNK - 0x1_0000) as u32);
            let second = page(slab, (SLAB_CHUNK, 0x20_0000), view);
            let in_second = slab_view_pages(&second, 0x1_0000, 1 << 30, |_| true);
            assert_eq!(in_second.len(), 32);
            assert_eq!(in_second[0], (0x100 + SLAB_CHUNK / 0x1_0000, 0));
            assert_eq!(slab_view_pages(&second, 0x1_0000, 0x100 + SLAB_CHUNK / 0x1_0000 + 4, |_| true).len(), 4);
            let odd = slab_view_pages(&second, 0x1_0000, 1 << 30, |p| p % 2 == 1);
            assert_eq!(odd.len(), 16);
        }

        #[test]
        fn imported_slab_releases_before_its_backing_unmaps() {
            LOG.with(|l| l.borrow_mut().clear());
            let slab = fake(1, 4096, true, Some(Arc::new(Mapping)));
            drop(slab);
            assert_eq!(LOG.with(|l| l.borrow().clone()), ["release", "backing"]);
            LOG.with(|l| l.borrow_mut().clear());
            drop(fake(2, 4096, false, Some(Arc::new(Mapping))));
            assert_eq!(LOG.with(|l| l.borrow().clone()), ["backing"]);
        }

        #[test]
        fn disabled_or_backendless_copies_all_fall_back() {
            let _g = serial();
            register_section(7, 0x1000 as *mut u8, 0x4000, Arc::new(()));
            view_mapped(0x10_0000, 0x4000, 7, 0);
            let before = report();
            let pieces = split_copy_range(0x10_0000, 0x10, 0x4000);
            assert_eq!(shape(&pieces), [('f', 0x10, 0x4000)]);
            assert!(resolve_page(0x10_0000, 0x1_0000).is_none());
            IMPORT_UNSUPPORTED.store(true, Ordering::Release);
            assert!(!enabled());
            let pieces = split_copy_range(0x10_0000, 0, 0x2000);
            IMPORT_UNSUPPORTED.store(false, Ordering::Release);
            assert_eq!(shape(&pieces), [('f', 0, 0x2000)]);
            let after = report();
            assert_eq!((after.fallback_ops - before.fallback_ops, after.fallback_bytes - before.fallback_bytes), (2, 0x6000));
            unregister_section(7);
        }

        #[test]
        fn zero_copy_and_fallback_stats_count() {
            let _g = serial();
            let before = report();
            record_fallback(10);
            record_zero_copy(20);
            let after = report();
            let moved = (
                after.zero_ops - before.zero_ops,
                after.zero_bytes - before.zero_bytes,
                after.fallback_ops - before.fallback_ops,
                after.fallback_bytes - before.fallback_bytes,
            );
            assert_eq!(moved, (1, 20, 1, 10));
        }

        fn stopped_since(before: &ZeroCopyReport) -> [u64; Gate::ALL.len()] {
            let now = report().stopped;
            std::array::from_fn(|i| now[i] - before.stopped[i])
        }

        #[test]
        fn lookups_count_the_gate_that_stopped_them() {
            let _g = serial();
            let by = |gate: Gate| Gate::ALL.iter().position(|g| *g == gate).expect("listed");
            let mut want = [0u64; Gate::ALL.len()];
            let before = report();
            assert!(resolve_page(0x30_0000, 0x1000).is_none());
            want[by(Gate::NoView)] += 1;
            assert_eq!(stopped_since(&before), want);
            register_section(21, 0x1000 as *mut u8, 0x4000, Arc::new(()));
            slabs().sections.get_mut(&21).expect("registered").slab = Some(fake(21, 0x4000, false, None));
            view_mapped(0x30_0000, 0x8000, 21, 0);
            assert!(resolve_page(0x30_0000, 0x1000).is_some(), "inside the slab");
            assert_eq!(stopped_since(&before), want);
            assert!(resolve_page(0x30_4000, 0x1000).is_none(), "the view runs past the slab");
            want[by(Gate::Beyond)] += 1;
            let pieces = split_copy_range(0x30_3000, 0, 0x2000);
            assert_eq!(pieces.len(), 2, "a slab piece then the gap past its end");
            want[by(Gate::Beyond)] += 1;
            assert_eq!(stopped_since(&before), want);
            slabs().sections.get_mut(&21).expect("registered").slab = None;
            slabs().sections.get_mut(&21).expect("registered").failed = true;
            assert!(resolve_page(0x30_0000, 0x1000).is_none());
            want[by(Gate::NoSlab)] += 1;
            IMPORT_UNSUPPORTED.store(true, Ordering::Release);
            assert!(resolve_page(0x30_0000, 0x1000).is_none());
            split_copy_range(0x30_0000, 0, 0x1000);
            IMPORT_UNSUPPORTED.store(false, Ordering::Release);
            want[by(Gate::Off)] += 2;
            assert_eq!(stopped_since(&before), want);
            unregister_section(21);
        }

        #[test]
        fn gate_names_follow_the_counter_order() {
            assert_eq!(Gate::ALL.map(|g| g as usize), [0, 1, 2, 3, 4]);
            assert_eq!(Gate::ALL.map(Gate::name), ["off", "no_view", "no_slab", "beyond", "chunk"]);
        }

        #[test]
        fn a_view_written_over_another_keeps_what_lies_beside_it() {
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_mapped(0x10_1000, 0x1000, 7, 0x1000);
            assert_eq!(backing_of(0x10_0000), Some((7, 0, 0x1000)));
            assert_eq!(backing_of(0x10_1000), Some((7, 0x1000, 0x1000)));
        }

        #[test]
        fn an_empty_unmap_is_a_no_op_even_unaligned() {
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_unmapped(0x10_0123, 0);
            view_unmapped(usize::MAX, 0);
            assert_eq!(backing_of(0x10_0123), Some((7, 0x123, 0x3edd)));
            assert_eq!(slabs().views.len(), 1);
        }

        fn log() -> Vec<&'static str> {
            LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
        }

        thread_local! {
            static SUBMITTED: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
        }

        /// The test thread's submitted serials, set by [`at`].
        fn submitted() -> [u64; 3] {
            SUBMITTED.with(std::cell::Cell::get)
        }

        fn at(now: [u64; 3]) {
            SUBMITTED.with(|s| s.set(now));
        }

        #[test]
        fn a_retired_slab_is_released_once_its_ticket_is_reached() {
            static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
            log();
            let live = EPOCH.begin();
            at([3, 0, 1]);
            retire_in(&EPOCH, submitted, fake(5, 4096, true, Some(Arc::new(Mapping))));
            release(EPOCH.reap([3, 0, 0]).ready);
            assert!(log().is_empty(), "a list live at the retire");
            release(EPOCH.end(live).ready);
            assert!(log().is_empty(), "the copy queue's batch is in flight");
            release(EPOCH.reap([3, 0, 1]).ready);
            assert_eq!(log(), ["release", "backing"]);
        }

        #[test]
        fn unimport_runs_what_waited_only_after_the_release_and_keeps_the_section_unimported_till_then() {
            static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
            let _g = serial();
            log();
            RELEASED.lock().unwrap_or_else(|e| e.into_inner()).clear();
            register_section(11, std::ptr::null_mut(), 0x4000, Arc::new(()));
            slabs().sections.get_mut(&11).expect("registered").slab = Some(fake(11, 0x4000, true, None));
            at([5, 0, 0]);
            let retire = |slab| retire_in(&EPOCH, submitted, slab);
            let generation = slabs().sections[&11].generation;
            unimport_in(retire, 11, Box::new(|| note("punch")));
            unimport_in(retire, 11, Box::new(|| note("punch again")));
            let late = fake(11, 0x4000, false, None);
            let backing = slabs().sections[&11].backing.clone();
            assert!(install(&mut slabs(), 11, &backing, generation, &late).is_none(), "an import begun before the unimport");
            release(EPOCH.reap([4, 0, 0]).ready);
            run_released();
            assert!(log().is_empty(), "the batches of the unimport are in flight");
            release(EPOCH.reap([5, 0, 0]).ready);
            assert_eq!(log(), ["release"]);
            let generation = slabs().sections[&11].generation;
            assert!(install(&mut slabs(), 11, &backing, generation, &late).is_none(), "what waited has not run");
            run_released();
            assert_eq!(log(), ["punch", "punch again"]);
            assert!(slabs().unimports.is_empty());
            unimport_in(retire, 11, Box::new(|| note("at once")));
            assert_eq!(log(), ["at once"], "no import is live");
            let generation = slabs().sections[&11].generation;
            assert!(install(&mut slabs(), 11, &backing, generation, &late).is_some_and(|s| Arc::ptr_eq(&s, &late)));
            unregister_section(11);
        }

        #[test]
        fn a_slab_outliving_its_retire_is_released_behind_a_fresh_ticket() {
            static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
            log();
            let deferred = RELEASE_DEFERRED.get();
            let slab = fake(6, 4096, true, Some(Arc::new(Mapping)));
            let holder = slab.clone();
            at([3, 0, 1]);
            retire_in(&EPOCH, submitted, slab);
            release(EPOCH.reap([3, 0, 1]).ready);
            assert!(log().is_empty(), "a holder records past the retire");
            at([5, 0, 1]);
            drop(holder);
            assert!(RELEASE_DEFERRED.get() > deferred);
            release(EPOCH.reap([4, 0, 1]).ready);
            assert!(log().is_empty(), "the holder's batches are in flight");
            release(EPOCH.reap([5, 0, 1]).ready);
            assert_eq!(log(), ["release", "backing"]);
        }

        #[test]
        fn unimport_waiters_run_only_after_a_deferred_release() {
            static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
            let _g = serial();
            log();
            RELEASED.lock().unwrap_or_else(|e| e.into_inner()).clear();
            register_section(12, std::ptr::null_mut(), 0x4000, Arc::new(()));
            let slab = fake(12, 0x4000, true, None);
            let holder = slab.clone();
            slabs().sections.get_mut(&12).expect("registered").slab = Some(slab);
            at([5, 0, 0]);
            unimport_in(|slab| retire_in(&EPOCH, submitted, slab), 12, Box::new(|| note("punch")));
            release(EPOCH.reap([5, 0, 0]).ready);
            run_released();
            assert!(log().is_empty(), "a holder still holds the slab");
            at([7, 0, 0]);
            drop(holder);
            release(EPOCH.reap([6, 0, 0]).ready);
            run_released();
            assert!(log().is_empty(), "the holder's batches are in flight");
            assert!(slabs().unimports.contains_key(&12));
            release(EPOCH.reap([7, 0, 0]).ready);
            assert_eq!(log(), ["release"]);
            run_released();
            assert_eq!(log(), ["punch"]);
            assert!(slabs().unimports.is_empty());
            unregister_section(12);
        }

        #[test]
        fn a_never_published_slab_releases_at_once() {
            log();
            let slab = fake(13, 4096, true, Some(Arc::new(Mapping)));
            let holder = slab.clone();
            drop(slab);
            assert!(log().is_empty(), "a holder remains");
            drop(holder);
            assert_eq!(log(), ["release", "backing"]);
        }
    }
}
