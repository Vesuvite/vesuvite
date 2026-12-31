use vesuvite_core::faults::{FaultCounter, FaultKind};

use super::*;

pub(super) const MIB: usize = 1 << 20;

/// Standard memory the title has handed to the system.
pub(super) static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// The title's own memory, for `XMemGetWorkingSetStatistics`: what it got
// from this module, counted apart from the rest of the process (the
// layer's own memory and the card's copies of title memory).
// shortcut: memory the title gets from the host directly (its imports of
// `VirtualAlloc` and the heap functions) is not in it.

/// A reservation of the title's: its size, and a number of its own
/// ([`NEXT_RESERVATION`]), so the one at a base can be told from one made
/// there later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reservation {
    pub(super) size: usize,
    id: u64,
}

/// Reservations made by `XMemVirtualAlloc` (not placeholders), by base.
/// Their committed private pages are the title's. Recorded only while the
/// title is told its own memory ([`tracking`]).
pub(super) static RESERVATIONS: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());
pub(super) static NEXT_RESERVATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn reservations() -> MutexGuard<'static, BTreeMap<usize, Reservation>> {
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records a reservation of the title's at `base`.
pub(super) fn record_reservation(base: usize, size: usize) {
    let id = NEXT_RESERVATION.fetch_add(1, Ordering::Relaxed);
    reservations().insert(base, Reservation { size, id });
}

/// Whether reservations are recorded and their releases watched: only when
/// the title is told its own memory (`VSV_TITLE_MEMORY=title`), so the
/// default path takes no lock and no hook.
pub(super) fn tracking() -> bool {
    report_title_memory()
}

/// Whether an `XMemVirtualAlloc` of `kind` (as made on the host) makes a
/// reservation to record: a new one, not a placeholder (a commit inside a
/// reservation is in it).
pub(super) fn records(kind: u32) -> bool {
    kind & MEM_RESERVE != 0 && kind & MEM_RESERVE_PLACEHOLDER == 0
}
/// Bytes of `XMemAllocDefault` blocks not freed yet (outside 32-bit
/// memory, which is a reservation above).
pub(super) use vesuvite_gpu::ramheld::TITLE_XMEM as HEAP_BYTES;
/// Bytes of physical pages allocated and not freed yet.
pub(super) static PHYSICAL_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Serializes the tests that allocate or free physical pages, which share [`PHYSICAL_BYTES`] and the alias pool setting.
#[cfg(test)]
pub(super) static PHYSICAL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// The committed private bytes of `reservations`; a reservation found
/// released is forgotten and counts nothing.
///
/// A live reservation is one allocation: every region in its span is
/// reserved or committed and has its base as `AllocationBase`. So a region
/// anywhere in the span that is free or belongs to another allocation means
/// it was released (and the span perhaps reused, in part, by memory that
/// is not the title's), checked on every region, not only the first.
///
/// `None` when a query failed partway (the host answered nothing, or a region
/// of no size): a partial total would under-count, so none is given; the
/// reservation is kept, to be walked again.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RegionInfo {
    pub(super) base_address: usize,
    pub(super) allocation_base: usize,
    pub(super) region_size: usize,
    pub(super) state: u32,
    pub(super) mem_type: u32,
}

pub(super) fn query_region(at: usize) -> Option<RegionInfo> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualQuery;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries our own address space into `info`.
        let known = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        } != 0;
        known.then_some(RegionInfo {
            base_address: info.BaseAddress as usize,
            allocation_base: info.AllocationBase as usize,
            region_size: info.RegionSize,
            state: info.State,
            mem_type: info.Type,
        })
    }
    #[cfg(target_os = "linux")]
    {
        let mbi = vesuvite_win32_linux::kernel_mem::virtual_query(at);
        (mbi.region_size != 0).then_some(RegionInfo {
            base_address: mbi.base_address,
            allocation_base: mbi.allocation_base,
            region_size: mbi.region_size,
            state: mbi.state,
            mem_type: mbi.mem_type,
        })
    }
}

pub(super) fn committed_private(reservations: &mut BTreeMap<usize, usize>) -> Option<usize> {
    committed_private_with(reservations, query_region)
}

/// [`committed_private`] with the region at an address told by `query`.
pub(super) fn committed_private_with(
    reservations: &mut BTreeMap<usize, usize>,
    mut query: impl FnMut(usize) -> Option<RegionInfo>,
) -> Option<usize> {
    let mut total = 0;
    let mut complete = true;
    reservations.retain(|&base, &mut size| {
        let end = base.saturating_add(size);
        let mut at = base;
        let mut committed = 0;
        while at < end {
            let Some(info) = query(at).filter(|info| info.region_size != 0) else {
                complete = false;
                break;
            };
            if info.state == MEM_FREE || info.allocation_base != base {
                return false;
            }
            let next = info.base_address.saturating_add(info.region_size).min(end);
            if info.state == MEM_COMMIT && info.mem_type == MEM_PRIVATE {
                committed += next - at;
            }
            at = next;
        }
        total += committed;
        true
    });
    complete.then_some(total)
}

/// Releases the reservation at `base` with `free`, and if it succeeded
/// forgets it: from then on its addresses are not the title's, even if a
/// later allocation of the same base and size takes them, which the walk
/// could not tell apart. Only the entry read before the release is
/// forgotten: another thread can be given the same base between the
/// release and the forgetting, and its new reservation stays.
pub(super) fn release_reservation(base: usize, free: impl FnOnce() -> bool) -> bool {
    let before = reservations().get(&base).copied();
    let freed = free();
    if freed && let Some(entry) = before {
        let mut map = reservations();
        if map.get(&base) == Some(&entry) {
            map.remove(&base);
        }
    }
    freed
}

pub(super) const FREE_DECOMMIT: u32 = 0x4000;
pub(super) const FREE_PLACEHOLDER: u32 = 0x1 | 0x2;
pub(super) const HOST_PAGE: usize = 0x1000;
#[cfg(any(windows, test))]
pub(super) const ERROR_INVALID_PARAMETER: u32 = 87;
#[cfg(any(windows, test))]
pub(super) const ERROR_INVALID_ADDRESS: u32 = 487;

#[cfg(test)]
pub(super) fn freed_extent(
    address: usize,
    size: usize,
    kind: u32,
    mut query: impl FnMut(usize) -> Option<RegionInfo>,
) -> Option<(usize, usize)> {
    if kind & FREE_PLACEHOLDER != 0 {
        return None;
    }
    if kind & FREE_DECOMMIT != 0 && size != 0 {
        let start = address & !(HOST_PAGE - 1);
        let end = address.checked_add(size)?.checked_add(HOST_PAGE - 1)? & !(HOST_PAGE - 1);
        return Some((start, end - start));
    }
    if kind & (MEM_RELEASE | FREE_DECOMMIT) == 0 {
        return None;
    }
    let mut at = address;
    while let Some(info) = query(at).filter(|i| i.region_size != 0 && i.state != MEM_FREE && i.allocation_base == address) {
        let next = info.base_address.saturating_add(info.region_size);
        if next <= at {
            break;
        }
        at = next;
    }
    (at > address).then(|| (address, at - address))
}

static TITLE_RELEASES: FaultCounter =
    FaultCounter::new(FaultKind::Count, "hle.xmem", "title_releases").what("title memory releases told to the layer");
static TITLE_RELEASED_BYTES: FaultCounter =
    FaultCounter::new(FaultKind::Count, "hle.xmem", "title_released_bytes").what("bytes of title memory releases told to the layer");
static TITLE_RELEASE_EVICTED: FaultCounter = FaultCounter::new(FaultKind::Count, "hle.xmem", "title_release_evicted")
    .what("placed textures evicted by title memory releases");

#[cfg(feature = "diagnostics")]
static TITLE_VIRTUAL_FREE_CALLS: FaultCounter =
    FaultCounter::new(FaultKind::Count, "hle.xmem", "title_virtual_free_calls").what("title VirtualFree calls");
#[cfg(feature = "diagnostics")]
static TITLE_VIRTUAL_FREE_NS: FaultCounter =
    FaultCounter::new(FaultKind::Count, "hle.xmem", "title_virtual_free_ns").what("nanoseconds spent in title VirtualFree calls");

#[cfg(feature = "diagnostics")]
#[allow(dead_code)]
pub(crate) fn title_virtual_free_stats() -> (u64, u64) {
    (TITLE_VIRTUAL_FREE_CALLS.get(), TITLE_VIRTUAL_FREE_NS.get())
}

pub(super) fn note_retire(len: usize, evicted: usize) {
    let bytes = TITLE_RELEASED_BYTES.add(len as u64);
    let total_evicted = TITLE_RELEASE_EVICTED.add(evicted as u64);
    let releases = TITLE_RELEASES.hit();
    if releases.is_power_of_two() {
        tracing::info!(
            releases,
            bytes,
            placed_textures_evicted = total_evicted,
            "title memory: releases told to the layer so far (said at each power of two)"
        );
    }
}

#[cfg(test)]
thread_local! {
    static RETIRE_SPY: std::cell::RefCell<Option<Vec<(usize, usize)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn record_retires<R>(f: impl FnOnce() -> R) -> (R, Vec<(usize, usize)>) {
    struct Guard(Option<Vec<(usize, usize)>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            RETIRE_SPY.with(|s| *s.borrow_mut() = self.0.take());
        }
    }
    let prev = RETIRE_SPY.with(|s| s.borrow_mut().replace(Vec::new()));
    let mut guard = Guard(prev);
    let out = f();
    let recorded = RETIRE_SPY.with(|s| std::mem::replace(&mut *s.borrow_mut(), guard.0.take()));
    std::mem::forget(guard);
    (out, recorded.unwrap_or_default())
}

pub(super) fn retire_title_memory(at: usize, len: usize) -> vesuvite_gpu::RetireToken {
    #[cfg(test)]
    RETIRE_SPY.with(|s| {
        if let Some(log) = s.borrow_mut().as_mut() {
            log.push((at, len));
        }
    });
    let token = vesuvite_gpu::title_memory_retire(at as u64, len as u64);
    note_retire(len, token.evicted());
    token
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WinPendingKind {
    Decommit,
    Release,
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WinPhase {
    Retiring,
    Retired,
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WinPending {
    pub(super) end: usize,
    pub(super) generation: u64,
    pub(super) kind: WinPendingKind,
    pub(super) phase: WinPhase,
}

#[cfg(any(windows, test))]
pub(super) struct WinFreeBook {
    pub(super) pending: BTreeMap<usize, WinPending>,
    next_gen: u64,
}

#[cfg(any(windows, test))]
impl WinFreeBook {
    pub(super) const fn new() -> Self {
        Self {
            pending: BTreeMap::new(),
            next_gen: 0,
        }
    }

    pub(super) fn has_overlapping_retiring(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        self.pending
            .range(..end)
            .rev()
            .take_while(|(_, p)| p.end > start)
            .any(|(_, p)| p.phase == WinPhase::Retiring)
    }

    pub(super) fn has_overlapping_release(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        self.pending
            .range(..end)
            .rev()
            .take_while(|(_, p)| p.end > start)
            .any(|(_, p)| p.kind == WinPendingKind::Release)
    }

    pub(super) fn carve_decommits(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let met: Vec<usize> = self
            .pending
            .range(..end)
            .rev()
            .take_while(|(_, p)| p.end > start)
            .filter(|(_, p)| p.kind == WinPendingKind::Decommit)
            .map(|(&s, _)| s)
            .collect();
        for s in met {
            let Some(p) = self.pending.remove(&s) else {
                continue;
            };
            if s < start {
                self.pending.insert(s, WinPending { end: start, ..p });
            }
            if p.end > end {
                self.pending.insert(end, WinPending { end: p.end, ..p });
            }
        }
    }

    pub(super) fn insert_retiring(&mut self, start: usize, end: usize, kind: WinPendingKind) -> u64 {
        self.carve_decommits(start, end);
        self.next_gen += 1;
        let generation = self.next_gen;
        self.pending.insert(
            start,
            WinPending {
                end,
                generation,
                kind,
                phase: WinPhase::Retiring,
            },
        );
        generation
    }

    pub(super) fn mark_retired(&mut self, start: usize, end: usize, generation: u64) {
        for (_, p) in self.pending.range_mut(start..end) {
            if p.generation == generation {
                p.phase = WinPhase::Retired;
            }
        }
    }

    pub(super) fn take_generation(&mut self, start: usize, end: usize, generation: u64) -> Vec<(usize, usize, WinPendingKind)> {
        let keys: Vec<usize> = self
            .pending
            .range(start..end)
            .filter(|(_, p)| p.generation == generation)
            .map(|(&s, _)| s)
            .collect();
        let mut out = Vec::with_capacity(keys.len());
        for s in keys {
            if let Some(p) = self.pending.remove(&s) {
                out.push((s, p.end, p.kind));
            }
        }
        out
    }
}

#[cfg(any(windows, test))]
fn whole_private_allocation(
    address: usize,
    mut query: impl FnMut(usize) -> Option<RegionInfo>,
) -> Result<usize, u32> {
    let Some(first) = query(address).filter(|i| i.region_size != 0 && i.state != MEM_FREE) else {
        return Err(ERROR_INVALID_ADDRESS);
    };
    if first.mem_type != MEM_PRIVATE {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if first.allocation_base != address {
        return Err(ERROR_INVALID_ADDRESS);
    }
    let mut at = first.base_address.saturating_add(first.region_size);
    if at <= address {
        return Err(ERROR_INVALID_ADDRESS);
    }
    while let Some(info) =
        query(at).filter(|i| i.region_size != 0 && i.state != MEM_FREE && i.allocation_base == address)
    {
        if info.mem_type != MEM_PRIVATE {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let next = info.base_address.saturating_add(info.region_size);
        if next <= at {
            break;
        }
        at = next;
    }
    Ok(at)
}

#[cfg(any(windows, test))]
pub(super) fn validate_win_free(
    address: usize,
    size: usize,
    kind: u32,
    mut query: impl FnMut(usize) -> Option<RegionInfo>,
) -> Result<(usize, usize, WinPendingKind), u32> {
    if address == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if kind == MEM_RELEASE {
        if size != 0 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let end = whole_private_allocation(address, query)?;
        return Ok((address, end, WinPendingKind::Release));
    }
    if kind == FREE_DECOMMIT {
        if size == 0 {
            let end = whole_private_allocation(address, query)?;
            return Ok((address, end, WinPendingKind::Decommit));
        }
        let start = address & !(HOST_PAGE - 1);
        let end = address
            .checked_add(size)
            .and_then(|e| e.checked_add(HOST_PAGE - 1))
            .map(|e| e & !(HOST_PAGE - 1))
            .ok_or(ERROR_INVALID_ADDRESS)?;
        if end <= start {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let mut at = start;
        let mut alloc_base: Option<usize> = None;
        while at < end {
            let Some(info) = query(at).filter(|i| i.region_size != 0 && i.state != MEM_FREE) else {
                return Err(ERROR_INVALID_ADDRESS);
            };
            match alloc_base {
                None => alloc_base = Some(info.allocation_base),
                Some(base) if info.allocation_base != base => return Err(ERROR_INVALID_ADDRESS),
                Some(_) => {}
            }
            if info.mem_type != MEM_PRIVATE {
                return Err(ERROR_INVALID_PARAMETER);
            }
            let next = info.base_address.saturating_add(info.region_size);
            if next <= at {
                return Err(ERROR_INVALID_ADDRESS);
            }
            at = next;
        }
        return Ok((start, end, WinPendingKind::Decommit));
    }
    Err(ERROR_INVALID_PARAMETER)
}

#[cfg(windows)]
pub(super) static WIN_FREE: (Mutex<WinFreeBook>, std::sync::Condvar) =
    (Mutex::new(WinFreeBook::new()), std::sync::Condvar::new());
#[cfg(windows)]
static WIN_FREE_AFTER_RETIRE_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.xmem", "win_free_after_retire_failed")
    .what("native frees that failed after the layer retired the range");
#[cfg(windows)]
static WIN_DEFERRED_FREE_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.xmem", "win_deferred_free_failed")
    .what("native frees deferred past a GPU hold that failed");

#[cfg(windows)]
pub(super) static WIN_FREES_HELD: FaultCounter =
    FaultCounter::new(FaultKind::Count, "hle.xmem", "win_frees_held").what("title frees that waited until the card was done with the pages");

/// How far the native part of a free is, between it and the title's call.
#[cfg(windows)]
enum WinFree {
    Waits,
    /// The title's call returned before it ran.
    Deferred,
    /// It ran, with this error if it failed.
    Ran(Option<u32>),
}

#[cfg(windows)]
#[allow(dead_code)]
pub(super) fn win_free_after_retire_failed() -> u64 {
    WIN_FREE_AFTER_RETIRE_FAILED.get()
}

#[cfg(windows)]
#[allow(dead_code)]
pub(super) fn win_deferred_free_failed() -> u64 {
    WIN_DEFERRED_FREE_FAILED.get()
}

#[cfg(all(windows, test))]
#[derive(Clone, Copy)]
pub(super) enum WinTestSite {
    DeferredLocked,
    CommitBeforeLock,
}

#[cfg(all(windows, test))]
struct WinTestGates {
    deferred_locked: Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>,
    commit_before_lock: Option<Arc<std::sync::Barrier>>,
}

#[cfg(all(windows, test))]
thread_local! {
    static WIN_TEST_GATES: std::cell::RefCell<WinTestGates> = const {
        std::cell::RefCell::new(WinTestGates {
            deferred_locked: None,
            commit_before_lock: None,
        })
    };
    static WIN_COMMIT_SHIM: std::cell::RefCell<Option<fn(usize, usize) -> *mut c_void>> =
        const { std::cell::RefCell::new(None) };
    static WIN_FREE_SHIM: std::cell::RefCell<Option<fn(*mut c_void, usize, u32) -> bool>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(windows, test))]
pub(super) struct WinTestGateGuard(WinTestSite);

#[cfg(all(windows, test))]
impl Drop for WinTestGateGuard {
    fn drop(&mut self) {
        WIN_TEST_GATES.with(|g| {
            let mut g = g.borrow_mut();
            match self.0 {
                WinTestSite::DeferredLocked => g.deferred_locked = None,
                WinTestSite::CommitBeforeLock => g.commit_before_lock = None,
            }
        });
    }
}

#[cfg(all(windows, test))]
pub(super) fn install_deferred_locked_gate(
    entered: Arc<std::sync::Barrier>,
    release: Arc<std::sync::Barrier>,
) -> WinTestGateGuard {
    WIN_TEST_GATES.with(|g| g.borrow_mut().deferred_locked = Some((entered, release)));
    WinTestGateGuard(WinTestSite::DeferredLocked)
}

#[cfg(all(windows, test))]
pub(super) fn install_commit_before_lock_gate(barrier: Arc<std::sync::Barrier>) -> WinTestGateGuard {
    WIN_TEST_GATES.with(|g| g.borrow_mut().commit_before_lock = Some(barrier));
    WinTestGateGuard(WinTestSite::CommitBeforeLock)
}

#[cfg(all(windows, test))]
fn win_test_gate_hit(site: WinTestSite) {
    match site {
        WinTestSite::DeferredLocked => {
            let pair = WIN_TEST_GATES.with(|g| g.borrow().deferred_locked.clone());
            if let Some((entered, release)) = pair {
                entered.wait();
                release.wait();
            }
        }
        WinTestSite::CommitBeforeLock => {
            let barrier = WIN_TEST_GATES.with(|g| g.borrow().commit_before_lock.clone());
            if let Some(b) = barrier {
                b.wait();
            }
        }
    }
}

#[cfg(all(windows, test))]
pub(super) struct WinCommitShimGuard;

#[cfg(all(windows, test))]
impl Drop for WinCommitShimGuard {
    fn drop(&mut self) {
        WIN_COMMIT_SHIM.with(|s| *s.borrow_mut() = None);
    }
}

#[cfg(all(windows, test))]
pub(super) fn install_win_commit_shim(f: fn(usize, usize) -> *mut c_void) -> WinCommitShimGuard {
    WIN_COMMIT_SHIM.with(|s| *s.borrow_mut() = Some(f));
    WinCommitShimGuard
}

#[cfg(all(windows, test))]
pub(super) struct WinFreeShimGuard;

#[cfg(all(windows, test))]
impl Drop for WinFreeShimGuard {
    fn drop(&mut self) {
        WIN_FREE_SHIM.with(|s| *s.borrow_mut() = None);
    }
}

#[cfg(all(windows, test))]
pub(super) fn install_win_free_shim(f: fn(*mut c_void, usize, u32) -> bool) -> WinFreeShimGuard {
    WIN_FREE_SHIM.with(|s| *s.borrow_mut() = Some(f));
    WinFreeShimGuard
}

#[cfg(windows)]
fn native_win_virtual_free(addr: *mut c_void, size: usize, kind: u32) -> bool {
    #[cfg(test)]
    if let Some(shim) = WIN_FREE_SHIM.with(|s| *s.borrow()) {
        return shim(addr, size, kind);
    }
    // SAFETY: validated guest address and flags forwarded to native Win32 VirtualFree.
    unsafe { crate::os::mem::virtual_free(addr, size, kind) }
}

#[cfg(windows)]
fn apply_win_free_segments(segs: &[(usize, usize, WinPendingKind)]) -> bool {
    let mut ok = true;
    for &(s, e, kind) in segs {
        let seg_ok = match kind {
            WinPendingKind::Release => native_win_virtual_free(s as *mut c_void, 0, MEM_RELEASE),
            WinPendingKind::Decommit => native_win_virtual_free(s as *mut c_void, e - s, FREE_DECOMMIT),
        };
        ok &= seg_ok;
    }
    ok
}

#[cfg(windows)]
struct WinRetireGuard {
    start: usize,
    end: usize,
    generation: u64,
    armed: bool,
}

#[cfg(windows)]
impl Drop for WinRetireGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut book = WIN_FREE.0.lock().unwrap_or_else(|e| e.into_inner());
            let _ = book.take_generation(self.start, self.end, self.generation);
            WIN_FREE.1.notify_all();
        }
    }
}

#[cfg(windows)]
pub(super) fn win_commit_under_book(
    base: usize,
    size: usize,
    native_commit: impl FnOnce() -> *mut c_void,
) -> *mut c_void {
    let start = base & !(HOST_PAGE - 1);
    let Some(end) = base
        .checked_add(size)
        .and_then(|e| e.checked_add(HOST_PAGE - 1))
        .map(|e| e & !(HOST_PAGE - 1))
    else {
        return native_commit();
    };
    if size == 0 || end <= start {
        return native_commit();
    }
    #[cfg(test)]
    win_test_gate_hit(WinTestSite::CommitBeforeLock);
    let mut book = WIN_FREE.0.lock().unwrap_or_else(|e| e.into_inner());
    while book.has_overlapping_retiring(start, end) {
        book = WIN_FREE.1.wait(book).unwrap_or_else(|e| e.into_inner());
    }
    if book.has_overlapping_release(start, end) {
        drop(book);
        crate::os::sys::set_last_error(ERROR_INVALID_ADDRESS);
        return std::ptr::null_mut();
    }
    #[cfg(test)]
    let ptr = if let Some(shim) = WIN_COMMIT_SHIM.with(|s| *s.borrow()) {
        shim(base, size)
    } else {
        native_commit()
    };
    #[cfg(not(test))]
    let ptr = native_commit();
    if ptr.is_null() {
        let err = crate::os::sys::get_last_error();
        drop(book);
        crate::os::sys::set_last_error(err);
        return std::ptr::null_mut();
    }
    book.carve_decommits(start, end);
    drop(book);
    ptr
}

#[cfg(windows)]
pub(super) extern "win64" fn title_virtual_alloc(
    address: *const c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    let call = || unsafe { VirtualAlloc(address, size, alloc_type, protect) };
    if alloc_type & MEM_COMMIT != 0 && !address.is_null() {
        win_commit_under_book(address as usize, size, call)
    } else {
        call()
    }
}

#[cfg(windows)]
fn is_current_process(process: HANDLE, allow_null: bool) -> bool {
    use windows_sys::Win32::Foundation::CompareObjectHandles;
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetProcessId};
    let current = unsafe { GetCurrentProcess() };
    if (allow_null && process.is_null()) || process == current {
        return true;
    }
    if process.is_null() {
        return false;
    }
    let saved_err = crate::os::sys::get_last_error();
    let pid = unsafe { GetProcessId(process) };
    let is_self = if pid != 0 {
        pid == unsafe { GetCurrentProcessId() }
    } else {
        unsafe { CompareObjectHandles(process, current) != 0 }
    };
    crate::os::sys::set_last_error(saved_err);
    is_self
}

#[cfg(windows)]
pub(super) extern "win64" fn title_virtual_alloc_ex(
    process: HANDLE,
    address: *const c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    use windows_sys::Win32::System::Memory::VirtualAllocEx;
    let call = || unsafe { VirtualAllocEx(process, address, size, alloc_type, protect) };
    if is_current_process(process, false) && alloc_type & MEM_COMMIT != 0 && !address.is_null() {
        win_commit_under_book(address as usize, size, call)
    } else {
        call()
    }
}

#[cfg(windows)]
pub(super) extern "win64" fn title_virtual_alloc2(
    process: HANDLE,
    base: *const c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
    params: *mut MEM_EXTENDED_PARAMETER,
    param_count: u32,
) -> *mut c_void {
    let call = || unsafe { VirtualAlloc2(process, base, size, alloc_type, protect, params, param_count) };
    if is_current_process(process, true) && alloc_type & MEM_COMMIT != 0 && !base.is_null() {
        win_commit_under_book(base as usize, size, call)
    } else {
        call()
    }
}

#[cfg(windows)]
pub(super) extern "win64" fn title_virtual_alloc_from_app(
    base: *const c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    use windows_sys::Win32::System::Memory::VirtualAllocFromApp;
    let call = || unsafe { VirtualAllocFromApp(base, size, alloc_type, protect) };
    if alloc_type & MEM_COMMIT != 0 && !base.is_null() {
        win_commit_under_book(base as usize, size, call)
    } else {
        call()
    }
}

#[cfg(windows)]
pub(super) fn guest_free_with(
    address: usize,
    size: usize,
    kind: u32,
    retire: impl FnOnce(usize, usize) -> vesuvite_gpu::RetireToken,
) -> bool {
    if kind & FREE_PLACEHOLDER != 0 {
        let ok = native_win_virtual_free(address as *mut c_void, size, kind);
        if !ok {
            let err = crate::os::sys::get_last_error();
            crate::os::sys::set_last_error(err);
        }
        return ok;
    }
    let (start, end, generation) = {
        let mut book = WIN_FREE.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let (start, end, pending_kind) = match validate_win_free(address, size, kind, query_region) {
                Ok(v) => v,
                Err(code) => {
                    drop(book);
                    crate::os::sys::set_last_error(code);
                    return false;
                }
            };
            if book.has_overlapping_retiring(start, end) {
                book = WIN_FREE.1.wait(book).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            if book.has_overlapping_release(start, end) {
                drop(book);
                crate::os::sys::set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let generation = book.insert_retiring(start, end, pending_kind);
            break (start, end, generation);
        }
    };
    let mut guard = WinRetireGuard {
        start,
        end,
        generation,
        armed: true,
    };
    let token = retire(start, end - start);
    let mut book = WIN_FREE.0.lock().unwrap_or_else(|e| e.into_inner());
    guard.armed = false;
    book.mark_retired(start, end, generation);
    WIN_FREE.1.notify_all();
    // Unlocked first: what runs at once takes the lock itself.
    drop(book);
    // Held or not, by the token, as on Linux: it marks the release as in progress while the pages go, so no read that begins then takes them for a hole.
    let done = Arc::new(Mutex::new(WinFree::Waits));
    let tell = done.clone();
    token.when_unheld(Box::new(move || {
        let mut book = WIN_FREE.0.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        win_test_gate_hit(WinTestSite::DeferredLocked);
        let segs = book.take_generation(start, end, generation);
        let error = (!apply_win_free_segments(&segs)).then(crate::os::sys::get_last_error);
        drop(book);
        let mut tell = tell.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*tell, WinFree::Deferred) && error.is_some() && WIN_DEFERRED_FREE_FAILED.hit() == 1 {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                end = format_args!("{end:#x}"),
                error,
                "VirtualFree: deferred native free failed after GPU hold ended (said once; counted)"
            );
        }
        *tell = WinFree::Ran(error);
    }));
    let ran = std::mem::replace(&mut *done.lock().unwrap_or_else(|e| e.into_inner()), WinFree::Deferred);
    match ran {
        WinFree::Ran(None) => true,
        WinFree::Ran(Some(error)) => {
            WIN_FREE_AFTER_RETIRE_FAILED.hit();
            crate::os::sys::set_last_error(error);
            false
        }
        WinFree::Waits | WinFree::Deferred => {
            let held = WIN_FREES_HELD.hit();
            if held.is_power_of_two() {
                tracing::info!(held, start = format_args!("{start:#x}"), len = end - start, "title memory: a free waits until the card is done with the pages (counted; said at each power of two)");
            }
            true
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn guest_free_with(
    address: usize,
    size: usize,
    kind: u32,
    retire: impl FnOnce(usize, usize) -> vesuvite_gpu::RetireToken,
) -> bool {
    match vesuvite_win32_linux::virtual_free_with(address, size, kind, |ext, r| {
        let token = retire(ext.start, ext.len);
        let take = r.take_fn();
        token.when_unheld(take);
        r.retired();
    }) {
        Ok(_) => true,
        Err(code) => {
            crate::os::sys::set_last_error(code);
            false
        }
    }
}

pub(super) fn guest_free(address: usize, size: usize, kind: u32) -> bool {
    guest_free_with(address, size, kind, retire_title_memory)
}

pub(super) extern "win64" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let free = || guest_free(address as usize, size, kind);
    let freed = if kind & MEM_RELEASE != 0 && kind & FREE_PLACEHOLDER == 0 {
        let freed = release_reservation(address as usize, free);
        if freed {
            pool_freed(address as usize);
        }
        freed
    } else {
        free()
    };
    #[cfg(feature = "diagnostics")]
    {
        let ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let total_ns = TITLE_VIRTUAL_FREE_NS.add(ns);
        let calls = TITLE_VIRTUAL_FREE_CALLS.hit();
        if calls.is_power_of_two() {
            let saved_err = (!freed).then(crate::os::sys::get_last_error);
            let avg_us = total_ns as f64 / (calls as f64 * 1000.0);
            tracing::info!(
                calls,
                total_ns,
                avg_us,
                "title memory: title_virtual_free timing (said at each power of two)"
            );
            if let Some(err) = saved_err {
                crate::os::sys::set_last_error(err);
            }
        }
    }
    BOOL::from(freed)
}

/// Forgets the reservations of `recorded` (a copy) that the walk dropped
/// from `walked`, each only if it is still the one copied: one recorded
/// since at the same base has another number and stays.
pub(super) fn forget_walked_out(recorded: &[(usize, Reservation)], walked: &BTreeMap<usize, usize>) {
    let mut live = reservations();
    for (base, entry) in recorded {
        if !walked.contains_key(base) && live.get(base) == Some(entry) {
            live.remove(base);
        }
    }
}

/// The title's own memory in use: what it committed of its `XMemVirtualAlloc`
/// reservations, its `XMemAllocDefault` blocks and its physical pages. Walked
/// again at most every 250 ms (the title asks often). When a walk is not
/// complete ([`committed_private`]) the last complete figure stands, and is
/// walked for again at the next asking; `None` before there is one.
pub(super) fn title_used() -> Option<usize> {
    use std::time::{Duration, Instant};
    static LAST: Mutex<Option<(Instant, usize)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, used)) = *last
        && at.elapsed() < Duration::from_millis(250)
    {
        return Some(used);
    }
    // A copy is walked, so recording a reservation (`XMemVirtualAlloc`)
    // never waits for the walk; the lock is taken again only to forget the
    // reservations found released.
    let recorded: Vec<(usize, Reservation)> = reservations().iter().map(|(&base, &entry)| (base, entry)).collect();
    let mut walked: BTreeMap<usize, usize> = recorded.iter().map(|&(base, entry)| (base, entry.size)).collect();
    let private = committed_private(&mut walked);
    // Those found released are released, complete walk or not.
    if walked.len() < recorded.len() {
        forget_walked_out(&recorded, &walked);
    }
    let Some(private) = private else {
        return last.map(|(_, used)| used);
    };
    // `PHYSICAL_BYTES` counts every physical page the title holds, those of
    // its alias pool too, which commit no memory of the process: so this
    // can exceed the process' own committed figure.
    let used = private + HEAP_BYTES.load(Ordering::Relaxed) + PHYSICAL_BYTES.load(Ordering::Relaxed);
    *last = Some((Instant::now(), used));
    Some(used)
}

/// `VSV_TITLE_MEMORY=title`: tell the title its own memory as what it uses
/// ([`title_used`]). Otherwise (`process`, the default) all the process has
/// committed, as before.
pub(crate) fn report_title_memory() -> bool {
    static TITLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TITLE.get_or_init(|| {
        let value = std::env::var("VSV_TITLE_MEMORY").ok();
        let title = title_mode(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = ?value, "VSV_TITLE_MEMORY is neither `title` nor `process`: taken as `process`");
            false
        });
        tracing::info!(title, "title memory: what the title is told it uses (VSV_TITLE_MEMORY=title|process)");
        title
    })
}

/// What a value of `VSV_TITLE_MEMORY` asks: `Some(true)` for `title`,
/// `Some(false)` for `process` or none, `None` for anything else.
pub(super) fn title_mode(value: Option<&str>) -> Option<bool> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "process") => Some(false),
        Some("title") => Some(true),
        Some(_) => None,
    }
}

/// What the title is told it uses: its own memory (`own`) when it is told
/// that and there is a figure, otherwise what the process has committed.
pub(super) fn told(own: Option<usize>, process: usize, title: bool) -> usize {
    own.filter(|_| title).unwrap_or(process)
}
