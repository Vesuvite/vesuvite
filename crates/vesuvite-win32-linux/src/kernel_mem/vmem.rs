use super::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn mem_reset_undo_refused() -> u64 {
    MEM_RESET_UNDO_REFUSED.get()
}

pub fn release_pending_collision() -> u64 {
    RELEASE_PENDING_COLLISION.get()
}

/// Takes the pages `[at, at + len)` that a decommit or release is about to take from the process, and `run` that takes them: it must run `run` exactly once, at once if nothing backs those pages on the GPU side, else when that backing is released; it never blocks.
pub type DecommitHook = fn(at: usize, len: usize, run: Box<dyn FnOnce() + Send>);

static DECOMMIT_HOOK: OnceLock<DecommitHook> = OnceLock::new();

/// Installs the process's [`DecommitHook`] (the layer above this crate, which this crate does not depend on); false if one is installed already.
pub fn set_decommit_defer_hook(hook: DecommitHook) -> bool {
    DECOMMIT_HOOK.set(hook).is_ok()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FreeExtent {
    pub start: usize,
    pub len: usize,
    pub kind: PendingKind,
    pub generation: u64,
}

pub struct Retirement {
    generation: u64,
    range: (usize, usize),
    completed: bool,
    take_ran: Arc<AtomicBool>,
    take_live: Arc<()>,
    rollback_vmas: Vec<(usize, VmaEntry)>,
    rollback_pending: Vec<(usize, Pending)>,
    rollback_guards: Vec<(usize, u32)>,
    rollback_split: SplitTail,
    split_gates: SplitGates,
}

/// The `Retiring` gates a placeholder split holds over the rest of the allocation it cut (head `[old, start)`, tail `[end, to)`) until the split commits or rolls back, and the pending entries carved out from under them.
struct SplitGates {
    gates: Vec<(usize, usize)>,
    carved: Vec<(usize, Pending)>,
}

impl SplitGates {
    const NONE: SplitGates = SplitGates {
        gates: Vec::new(),
        carved: Vec::new(),
    };

    fn hold(book: &mut VmaBook, split: &SplitTail, (start, end): (usize, usize), generation: u64) -> SplitGates {
        let (old, to) = split.cut_span();
        let mut held = SplitGates::NONE;
        for (s, e) in [(old, start), (end, to)] {
            if s >= e {
                continue;
            }
            let (carved, _) = carve_pending_entries(&mut book.pending, s, e);
            held.carved.extend(carved);
            book.pending.insert(
                s,
                Pending {
                    end: e,
                    generation,
                    kind: PendingKind::Decommit,
                    phase: Phase::Retiring,
                    take_ran: Arc::new(AtomicBool::new(false)),
                },
            );
            held.gates.push((s, e));
        }
        held
    }

    /// Drops the gates and puts the carved entries back, taking at once the pages of any whose take ran meanwhile.
    fn release(&mut self, book: &mut VmaBook, generation: u64) {
        for (s, e) in self.gates.drain(..) {
            if book.pending.get(&s).is_some_and(|p| p.generation == generation && p.end == e) {
                book.pending.remove(&s);
            }
        }
        for (s, p) in self.carved.drain(..) {
            if !p.take_ran.load(Ordering::Acquire) || !take_pages(s, p.end, p.kind) {
                book.pending.insert(s, p);
            }
        }
    }
}

impl Retirement {
    pub fn take_fn(&self) -> Box<dyn FnOnce() + Send> {
        let generation = self.generation;
        let (start, end) = self.range;
        let take_ran = Arc::clone(&self.take_ran);
        let take_live = Arc::clone(&self.take_live);
        Box::new(move || {
            let _keep_live = take_live;
            #[cfg(test)]
            test_gate_hit(TestSite::BeforeTake);
            let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
            take_ran.store(true, Ordering::Release);
            let mine: Vec<(usize, usize, PendingKind)> = book
                .pending
                .range(start..end)
                .filter(|(_, p)| p.generation == generation)
                .map(|(&s, p)| (s, p.end, p.kind))
                .collect();
            for (s, e, kind) in mine {
                if take_pages(s, e, kind) {
                    book.pending.remove(&s);
                }
            }
        })
    }

    pub fn retired(mut self) {
        let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        self.finish_retire_locked(&mut book);
    }

    fn finish_retire_locked(&mut self, book: &mut VmaBook) {
        if self.completed {
            return;
        }
        self.completed = true;
        for (_, pending) in book.pending.range_mut(self.range.0..self.range.1) {
            if pending.generation == self.generation {
                pending.phase = Phase::Retired;
            }
        }
        self.split_gates.release(book, self.generation);
        bump_retire_epoch();
    }

    fn rollback_locked(&mut self, book: &mut VmaBook) {
        self.completed = true;
        let (start, end) = self.range;
        let my_pending: Vec<usize> = book
            .pending
            .range(start..end)
            .filter(|(_, p)| p.generation == self.generation)
            .map(|(&s, _)| s)
            .collect();
        for s in my_pending {
            book.pending.remove(&s);
        }
        let mut stale = Vec::new();
        for (s, p) in self.rollback_pending.drain(..) {
            if p.take_ran.load(Ordering::Acquire) {
                stale.push((s, p));
            } else {
                book.pending.insert(s, p);
            }
        }
        let post_vmas: Vec<usize> = book.table.range(start..end).map(|(&k, _)| k).collect();
        for k in post_vmas {
            book.table.remove(&k);
        }
        for (k, v) in self.rollback_vmas.drain(..) {
            book.table.insert(k, v);
        }
        std::mem::replace(&mut self.rollback_split, SplitTail::NONE).undo(&mut book.table);
        self.split_gates.release(book, self.generation);
        let saved_guards = std::mem::take(&mut self.rollback_guards);
        restore_guards(start, end, &saved_guards);
        for (s, p) in stale {
            if !take_pages(s, p.end, p.kind) {
                book.pending.insert(s, p);
            }
        }
        bump_retire_epoch();
    }
}

impl Drop for Retirement {
    fn drop(&mut self) {
        if !self.completed {
            let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
            if self.take_ran.load(Ordering::Acquire) || Arc::strong_count(&self.take_live) > 1 {
                self.finish_retire_locked(&mut book);
            } else {
                self.rollback_locked(&mut book);
            }
            drop(book);
            if std::thread::panicking() {
                RETIRE_UNWOUND.hit();
            } else {
                vesuvite_core::invariant_failed!(
                    "vmem",
                    "retirement_dropped",
                    "range {:#x}..{:#x} gen {} dropped without retired()",
                    self.range.0,
                    self.range.1,
                    self.generation
                );
            }
        }
    }
}

fn bump_retire_epoch() {
    let mut epoch = RETIRE_EPOCH.0.lock().unwrap_or_else(|e| e.into_inner());
    *epoch = epoch.wrapping_add(1);
    RETIRE_EPOCH.1.notify_all();
}

pub(super) fn wait_for_retire_epoch(
    book: std::sync::RwLockWriteGuard<'static, VmaBook>,
    #[cfg(test)] site: Option<TestSite>,
) {
    // Lock order: read RETIRE_EPOCH while holding VMA_TABLE write guard, then drop both before waiting.
    let seen = *RETIRE_EPOCH.0.lock().unwrap_or_else(|e| e.into_inner());
    drop(book);
    #[cfg(test)]
    if let Some(site) = site {
        test_gate_hit(site);
    }
    let mut epoch = RETIRE_EPOCH.0.lock().unwrap_or_else(|e| e.into_inner());
    while *epoch == seen {
        epoch = RETIRE_EPOCH.1.wait(epoch).unwrap_or_else(|e| e.into_inner());
    }
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TestSite {
    Published,
    BeforeRetire,
    RecommitWaiting,
    FreeWaiting,
    BeforeTake,
    GuardArmed,
}

#[cfg(test)]
const TEST_SITES: usize = TestSite::GuardArmed as usize + 1;

#[cfg(test)]
thread_local! {
    static TEST_GATE: std::cell::RefCell<[Option<Arc<std::sync::Barrier>>; TEST_SITES]> =
        const { std::cell::RefCell::new([const { None }; TEST_SITES]) };
}

#[cfg(test)]
struct TestGateGuard {
    site: TestSite,
}

#[cfg(test)]
impl Drop for TestGateGuard {
    fn drop(&mut self) {
        TEST_GATE.with(|g| g.borrow_mut()[self.site as usize] = None);
    }
}

#[cfg(test)]
fn install_test_gate(site: TestSite, barrier: Arc<std::sync::Barrier>) -> TestGateGuard {
    TEST_GATE.with(|g| g.borrow_mut()[site as usize] = Some(barrier));
    TestGateGuard { site }
}

/// One-shot: retire-epoch bumps from parallel tests re-run wait loops, and a second hit would wait on the barrier forever.
#[cfg(test)]
fn take_test_gate(site: TestSite) -> Option<Arc<std::sync::Barrier>> {
    TEST_GATE.with(|g| g.borrow_mut()[site as usize].take())
}

#[cfg(test)]
fn test_gate_hit(site: TestSite) {
    if let Some(b) = take_test_gate(site) {
        b.wait();
    }
}

/// Parks this thread at `site` until the test has seen it arrive (first wait) and lets it go (second wait).
#[cfg(test)]
pub(super) fn test_gate_pause(site: TestSite) {
    if let Some(b) = take_test_gate(site) {
        b.wait();
        b.wait();
    }
}

fn checked_align_up(val: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    Some(val.checked_add(align - 1)? & !(align - 1))
}

fn vma_covers(table: &BTreeMap<usize, VmaEntry>, start: usize, end: usize) -> bool {
    vma_covers_with(table, start, end, |_| true)
}

/// Whether booked entries cover `[start, end)` with no gap and every one of them passes `ok`.
fn vma_covers_with(
    table: &BTreeMap<usize, VmaEntry>,
    start: usize,
    end: usize,
    ok: impl Fn(&VmaEntry) -> bool,
) -> bool {
    let mut cur = start;
    while cur < end {
        let Some(entry) = find_vma_entry(table, cur) else {
            return false;
        };
        let next = entry.base.saturating_add(entry.len);
        if next <= cur || !ok(entry) {
            return false;
        }
        cur = next;
    }
    true
}

/// Whether a booked entry meeting `[start, end)` is not private memory: an image or a mapped view, which `VirtualFree` never takes.
fn has_foreign_vma(table: &BTreeMap<usize, VmaEntry>, start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    table
        .range(..end)
        .rev()
        .take_while(|(_, v)| v.base.saturating_add(v.len) > start)
        .any(|(_, v)| v.mem_type != MEM_PRIVATE)
}

/// The span `[lo, hi)` of the allocation at `alloc_base`, if its private entries cover it with no gap and nothing else in between; `None` if it has no entry.
fn allocation_span(
    table: &BTreeMap<usize, VmaEntry>,
    alloc_base: usize,
) -> Option<Result<(usize, usize), u32>> {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for v in table.values().filter(|v| v.alloc_base == alloc_base) {
        lo = lo.min(v.base);
        hi = hi.max(v.base.saturating_add(v.len));
    }
    if hi <= lo {
        return None;
    }
    let whole = vma_covers_with(table, lo, hi, |v| {
        v.mem_type == MEM_PRIVATE && v.alloc_base == alloc_base
    });
    Some(if whole { Ok((lo, hi)) } else { Err(ERROR_INVALID_PARAMETER) })
}

/// `MEM_COALESCE_PLACEHOLDERS`: `[start, end)` must be whole adjacent reserved private allocations, the first starting at `start`; they become one allocation at `start`.
fn coalesce_placeholders(start: usize, end: usize) -> Result<Option<FreeExtent>, u32> {
    let mut book = loop {
        let book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        if has_overlapping_retiring(&book.pending, start, end) {
            wait_for_retire_epoch(
                book,
                #[cfg(test)]
                Some(TestSite::FreeWaiting),
            );
            continue;
        }
        break book;
    };
    let Some(first) = find_vma_entry(&book, start) else {
        return Err(ERROR_INVALID_ADDRESS);
    };
    if first.alloc_base != start
        || !vma_covers_with(&book, start, end, |v| v.mem_type == MEM_PRIVATE && v.state == MEM_RESERVE)
    {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let alloc_protect = first.alloc_protect;
    let last_alloc = find_vma_entry(&book, end - 1).map(|v| v.alloc_base);
    if find_vma_entry(&book, end).is_some_and(|v| Some(v.alloc_base) == last_alloc) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    for (_, v) in book.table.range_mut(start..end) {
        v.alloc_base = start;
        v.alloc_protect = alloc_protect;
    }
    Ok(None)
}

fn has_committed_vma(table: &BTreeMap<usize, VmaEntry>, start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    table
        .range(..end)
        .rev()
        .take_while(|(_, v)| v.base.saturating_add(v.len) > start)
        .any(|(_, v)| v.state == MEM_COMMIT)
}

pub(super) fn has_overlapping_release(pending: &BTreeMap<usize, Pending>, start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    pending
        .range(..end)
        .rev()
        .take_while(|(_, p)| p.end > start)
        .any(|(_, p)| p.kind == PendingKind::Release)
}

pub(super) fn has_overlapping_retiring(pending: &BTreeMap<usize, Pending>, start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    pending
        .range(..end)
        .rev()
        .take_while(|(_, p)| p.end > start)
        .any(|(_, p)| p.phase == Phase::Retiring)
}

fn overlapping_decommit_ranges(
    pending: &BTreeMap<usize, Pending>,
    start: usize,
    end: usize,
) -> Vec<(usize, usize)> {
    if start >= end {
        return Vec::new();
    }
    pending
        .range(..end)
        .rev()
        .take_while(|(_, p)| p.end > start)
        .filter(|(_, p)| p.kind == PendingKind::Decommit)
        .map(|(&s, p)| (s.max(start), p.end.min(end)))
        .collect()
}

fn snapshot_vmas_in_range(
    table: &BTreeMap<usize, VmaEntry>,
    start: usize,
    end: usize,
) -> Vec<(usize, VmaEntry)> {
    table
        .range(..end)
        .filter(|(_, v)| v.base.saturating_add(v.len) > start)
        .map(|(_, v)| {
            let ov_start = start.max(v.base);
            let ov_end = end.min(v.base.saturating_add(v.len));
            (
                ov_start,
                VmaEntry {
                    base: ov_start,
                    len: ov_end - ov_start,
                    ..v.clone()
                },
            )
        })
        .collect()
}

fn carve_pending_entries(
    pending: &mut BTreeMap<usize, Pending>,
    start: usize,
    end: usize,
) -> (Vec<(usize, Pending)>, bool) {
    if start >= end {
        return (Vec::new(), false);
    }
    let met: Vec<usize> = pending
        .range(..end)
        .rev()
        .take_while(|(_, p)| p.end > start)
        .map(|(&s, _)| s)
        .collect();
    let mut carved = Vec::with_capacity(met.len());
    let mut hit_release = false;
    for s in met {
        let Some(p) = pending.remove(&s) else {
            continue;
        };
        if p.kind == PendingKind::Release {
            hit_release = true;
        }
        if s < start {
            pending.insert(s, Pending { end: start, ..p.clone() });
        }
        if p.end > end {
            pending.insert(end, Pending { end: p.end, ..p.clone() });
        }
        let ov_start = s.max(start);
        let ov_end = p.end.min(end);
        carved.push((ov_start, Pending { end: ov_end, ..p }));
    }
    (carved, hit_release)
}

/// Takes `[start, end)` out of `pending` and gives back the parts it met, clamped to it, plus whether a pending Release was hit.
pub(super) fn carve_pending(
    pending: &mut BTreeMap<usize, Pending>,
    start: usize,
    end: usize,
) -> (Vec<(usize, usize)>, bool) {
    let (entries, hit_release) = carve_pending_entries(pending, start, end);
    (
        entries.into_iter().map(|(s, p)| (s, p.end)).collect(),
        hit_release,
    )
}

fn insert_pending(
    book: &mut VmaBook,
    start: usize,
    end: usize,
    kind: PendingKind,
) -> (u64, Arc<AtomicBool>, Vec<(usize, Pending)>) {
    let (carved, hit_release) = carve_pending_entries(&mut book.pending, start, end);
    if hit_release && count_fault(&RELEASE_PENDING_COLLISION) {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            end = format_args!("{end:#x}"),
            ?kind,
            "VmaBook: pending insert collided with an existing pending Release (counted; said at each count that doubles)"
        );
    }
    let generation = book.alloc_gen();
    let take_ran = Arc::new(AtomicBool::new(false));
    book.pending.insert(
        start,
        Pending {
            end,
            generation,
            kind,
            phase: Phase::Retiring,
            take_ran: Arc::clone(&take_ran),
        },
    );
    (generation, take_ran, carved)
}

/// Takes the pages of `[start, end)`: `madvise` them away and drop their access, or unmap them; false, counted, if the system refused, and the caller keeps them pending so a recommit still zeroes them and the address space stays booked.
fn take_pages(start: usize, end: usize, kind: PendingKind) -> bool {
    let len = end - start;
    let ok = match kind {
        PendingKind::Decommit => {
            let discarded = discard_pages(start, len);
            let sealed = unsafe { libc::mprotect(start as *mut c_void, len, libc::PROT_NONE) == 0 };
            discarded && sealed
        }
        PendingKind::Release => unsafe { libc::munmap(start as *mut c_void, len) == 0 },
    };
    if !ok && count_fault(&TAKE_PAGES_FAILED) {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            end = format_args!("{end:#x}"),
            ?kind,
            err = %std::io::Error::last_os_error(),
            "VirtualFree: the system refused to take decommitted or released pages; they stay pending (counted)"
        );
    }
    ok
}

/// `madvise(MADV_DONTNEED)` over `[start, start + len)`; false, counted, if the system refused.
fn discard_pages(start: usize, len: usize) -> bool {
    if unsafe { libc::madvise(start as *mut c_void, len, libc::MADV_DONTNEED) } == 0 {
        return true;
    }
    if count_fault(&MADVISE_FAILED) {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            len,
            err = %std::io::Error::last_os_error(),
            "VmaBook: madvise(MADV_DONTNEED) refused (counted; said at each count that doubles)"
        );
    }
    false
}

/// Unmaps scratch address space (an alignment trim or an undone mapping); counts and says a failure.
fn unmap_scratch(at: usize, len: usize) {
    if unsafe { libc::munmap(at as *mut c_void, len) } == 0 {
        return;
    }
    if count_fault(&TRIM_UNMAP_FAILED) {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            err = %std::io::Error::last_os_error(),
            "VmaBook: munmap of scratch address space refused; it stays mapped and unbooked (counted)"
        );
    }
}

fn refuse_guard_slots_full(start: usize, end: usize) {
    if count_fault(&GUARD_SLOTS_FULL) {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            end = format_args!("{end:#x}"),
            max = MAX_GUARD_PAGES,
            "VmaBook: PAGE_GUARD refused: every guard-page slot is in use (counted)"
        );
    }
    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
}

fn hook_or_now(hook: Option<DecommitHook>, ext: FreeExtent, take: Box<dyn FnOnce() + Send>) {
    match hook {
        Some(h) => h(ext.start, ext.len, take),
        None => take(),
    }
}

/// Pages a deferred decommit had not yet taken, committed again meanwhile: that decommit gave them up, so they are made writable and zeroed here, as any decommit leaves them; false if the system refused.
fn zero_recommitted(ranges: &[(usize, usize)]) -> bool {
    for &(s, e) in ranges {
        if unsafe { libc::mprotect(s as *mut c_void, e - s, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
            return false;
        }
        unsafe { ptr::write_bytes(s as *mut u8, 0, e - s) };
    }
    true
}

pub(super) fn mmap_constrained(
    len: usize,
    prot: libc::c_int,
    lowest: usize,
    highest: usize,
    alignment: usize,
) -> Option<usize> {
    let align = if alignment.is_power_of_two() && alignment >= ALLOC_GRANULARITY {
        alignment
    } else {
        ALLOC_GRANULARITY
    };
    let has_bounds = lowest != 0 || highest != 0;
    if !has_bounds && align <= PAGE_SIZE {
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        return (p != libc::MAP_FAILED).then_some(p as usize);
    }

    if !has_bounds {
        let extra = len.checked_add(align)?;
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                extra,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        let raw_addr = raw as usize;
        let aligned = align_up(raw_addr, align);
        let head = aligned - raw_addr;
        let tail_start = aligned + len;
        let tail = (raw_addr + extra).saturating_sub(tail_start);
        if head > 0 {
            unmap_scratch(raw_addr, head);
        }
        if tail > 0 {
            unmap_scratch(tail_start, tail);
        }
        return Some(aligned);
    }

    let lo = align_up(lowest.max(ALLOC_GRANULARITY), align);
    // `highest` is the last address allowed, `hi` the first that is not.
    let hi = if highest == 0 {
        USER_VA_LIMIT
    } else {
        highest.saturating_add(1).min(USER_VA_LIMIT)
    };
    if lo.saturating_add(len) > hi {
        return None;
    }

    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let mut cand = lo;
    let step = align.max(ALLOC_GRANULARITY);
    while cand.saturating_add(len) <= hi {
        if let Some((_, existing)) = table.range(..cand.saturating_add(len)).next_back() {
            let ex_end = existing.base.saturating_add(existing.len);
            if ex_end > cand {
                cand = align_up(ex_end, step);
                continue;
            }
        }
        let p = unsafe {
            libc::mmap(
                cand as *mut c_void,
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p != libc::MAP_FAILED {
            return Some(p as usize);
        }
        cand = cand.saturating_add(step);
    }
    None
}

pub fn virtual_alloc2(
    addr: usize,
    size: usize,
    alloc_type: u32,
    lowest: usize,
    highest: usize,
    alignment: usize,
    protect: u32,
) -> usize {
    if size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let is_reserve = (alloc_type & (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER)) != 0;
    let is_commit = (alloc_type & MEM_COMMIT) != 0;
    let is_reset = (alloc_type & MEM_RESET) != 0;

    if (alloc_type & MEM_RESET_UNDO) != 0 {
        if count_fault(&MEM_RESET_UNDO_REFUSED) {
            tracing::warn!(
                addr = format_args!("{addr:#x}"),
                size,
                "VirtualAlloc: MEM_RESET_UNDO refused: MEM_RESET discards pages at once (counted; said at each count that doubles)"
            );
        }
        set_last_error(ERROR_INVALID_ADDRESS);
        return 0;
    }

    if is_reset && !is_reserve && !is_commit {
        if addr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let start = page_down(addr);
        let end = align_up(addr.saturating_add(size), PAGE_SIZE);
        let book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        if !vma_covers_with(&book, start, end, |v| v.state == MEM_COMMIT && v.mem_type == MEM_PRIVATE) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        if end > start && !discard_pages(start, end - start) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        return start;
    }

    if (protect & PAGE_GUARD) != 0 {
        ensure_guard_hook();
    }

    if is_commit && !is_reserve && addr != 0 {
        let start = page_down(addr);
        let end = align_up(addr.saturating_add(size), PAGE_SIZE);
        if end <= start {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let len = end - start;
        let posix_prot = win_prot_to_posix(protect);
        let mut book = loop {
            let book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
            if has_overlapping_retiring(&book.pending, start, end) {
                wait_for_retire_epoch(
                    book,
                    #[cfg(test)]
                    Some(TestSite::RecommitWaiting),
                );
                continue;
            }
            if has_overlapping_release(&book.pending, start, end) {
                set_last_error(ERROR_INVALID_ADDRESS);
                return 0;
            }
            break book;
        };
        if !vma_covers_with(&book, start, end, |v| v.mem_type == MEM_PRIVATE) {
            if count_fault(&COMMIT_UNBOOKED) {
                tracing::warn!(
                    start = format_args!("{start:#x}"),
                    end = format_args!("{end:#x}"),
                    "VirtualAlloc: MEM_COMMIT refused: the range is not wholly booked private memory (counted)"
                );
            }
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        let Some(guards) = claim_guard_slots(start, end, protect) else {
            refuse_guard_slots_full(start, end);
            return 0;
        };
        let recommitted = overlapping_decommit_ranges(&book.pending, start, end);
        let rc = if zero_recommitted(&recommitted) {
            unsafe { libc::mprotect(start as *mut c_void, len, posix_prot) }
        } else {
            -1
        };
        if rc != 0 {
            guards.abort();
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        guards.commit();
        let _ = carve_pending(&mut book.pending, start, end);
        let _ = update_vma_range(&mut book, start, end, Some(MEM_COMMIT), protect);
        return start;
    }

    let len = align_up(size, PAGE_SIZE);
    let state = if is_commit { MEM_COMMIT } else { MEM_RESERVE };
    let eff_protect = if is_commit { protect } else { PAGE_NOACCESS };
    let posix_prot = if is_commit {
        win_prot_to_posix(protect)
    } else {
        libc::PROT_NONE
    };

    if addr != 0 {
        let target = page_down(addr);
        let Some(end) = target.checked_add(len) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let mut book = loop {
            let book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
            if has_overlapping_retiring(&book.pending, target, end) {
                wait_for_retire_epoch(
                    book,
                    #[cfg(test)]
                    Some(TestSite::RecommitWaiting),
                );
                continue;
            }
            if has_overlapping_release(&book.pending, target, end) {
                set_last_error(ERROR_INVALID_ADDRESS);
                return 0;
            }
            break book;
        };
        let p = unsafe {
            libc::mmap(
                target as *mut c_void,
                len,
                posix_prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        let base = p as usize;
        if !update_guard_pages(base, base.saturating_add(len), eff_protect) {
            unmap_scratch(base, len);
            refuse_guard_slots_full(base, base.saturating_add(len));
            return 0;
        }
        book.insert(
            base,
            VmaEntry {
                base,
                len,
                state,
                mem_type: MEM_PRIVATE,
                protect: eff_protect,
                alloc_base: base,
                alloc_protect: protect,
            },
        );
        return base;
    }

    let Some(base) = mmap_constrained(len, posix_prot, lowest, highest, alignment) else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    };

    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    if !update_guard_pages(base, base.saturating_add(len), eff_protect) {
        unmap_scratch(base, len);
        refuse_guard_slots_full(base, base.saturating_add(len));
        return 0;
    }
    table.insert(
        base,
        VmaEntry {
            base,
            len,
            state,
            mem_type: MEM_PRIVATE,
            protect: eff_protect,
            alloc_base: base,
            alloc_protect: protect,
        },
    );
    base
}

pub fn virtual_free_with(
    addr: usize,
    size: usize,
    free_type: u32,
    retire: impl FnOnce(FreeExtent, Retirement),
) -> Result<Option<FreeExtent>, u32> {
    if addr == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }

    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
    const VALID_FLAGS: u32 =
        MEM_DECOMMIT | MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS | MEM_PRESERVE_PLACEHOLDER;
    if (free_type & !VALID_FLAGS) != 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }

    let is_coalesce = (free_type & MEM_COALESCE_PLACEHOLDERS) != 0;
    let is_preserve = (free_type & MEM_PRESERVE_PLACEHOLDER) != 0;
    if is_coalesce && (is_preserve || (free_type & MEM_DECOMMIT) != 0) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if is_coalesce {
        if size == 0 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let raw_end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
        let end = checked_align_up(raw_end, PAGE_SIZE).ok_or(ERROR_INVALID_PARAMETER)?;
        return coalesce_placeholders(page_down(addr), end);
    }

    let published = if is_preserve {
        if size == 0 {
            return Ok(None);
        }
        let raw_end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
        let end = checked_align_up(raw_end, PAGE_SIZE).ok_or(ERROR_INVALID_PARAMETER)?;
        let start = page_down(addr);
        if end <= start {
            return Ok(None);
        }
        loop {
            let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
            let (run_start, run_end) = split_run(&book, start, end).unwrap_or((start, end));
            if has_overlapping_retiring(&book.pending, run_start, run_end) {
                wait_for_retire_epoch(
                    book,
                    #[cfg(test)]
                    Some(TestSite::FreeWaiting),
                );
                continue;
            }
            if has_foreign_vma(&book.table, start, end) {
                return Err(ERROR_INVALID_PARAMETER);
            }
            if has_overlapping_release(&book.pending, start, end)
                || !vma_covers(&book.table, start, end)
            {
                return Err(ERROR_INVALID_ADDRESS);
            }
            let rollback_vmas = snapshot_vmas_in_range(&book.table, start, end);
            let Some(rollback_split) = split_allocation(&mut book, start, end) else {
                return Err(ERROR_INVALID_PARAMETER);
            };
            if (free_type & MEM_DECOMMIT) == 0 && !has_committed_vma(&book.table, start, end) {
                return Ok(None);
            }
            let rollback_guards = take_guards_in_range(start, end);
            let _ = update_vma_range(&mut book, start, end, Some(MEM_RESERVE), 0);
            let (generation, take_ran, rollback_pending) =
                insert_pending(&mut book, start, end, PendingKind::Decommit);
            let split_gates = SplitGates::hold(&mut book, &rollback_split, (start, end), generation);
            break (
                start,
                end,
                PendingKind::Decommit,
                generation,
                take_ran,
                rollback_vmas,
                rollback_pending,
                rollback_guards,
                rollback_split,
                split_gates,
            );
        }
    } else {
        let is_release = (free_type & MEM_RELEASE) != 0;
        let is_decommit = (free_type & MEM_DECOMMIT) != 0;
        if is_release == is_decommit {
            return Err(ERROR_INVALID_PARAMETER);
        }
        if is_release {
            if size != 0 {
                return Err(ERROR_INVALID_PARAMETER);
            }
            loop {
                let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
                let alloc_base = match find_vma_entry(&book, addr) {
                    Some(e) if e.mem_type != MEM_PRIVATE => return Err(ERROR_INVALID_PARAMETER),
                    Some(e) if e.alloc_base == addr => e.alloc_base,
                    Some(_) => return Err(ERROR_INVALID_ADDRESS),
                    None => {
                        let page = page_down(addr);
                        if has_overlapping_retiring(
                            &book.pending,
                            page,
                            page.saturating_add(PAGE_SIZE),
                        ) {
                            wait_for_retire_epoch(
                                book,
                                #[cfg(test)]
                                Some(TestSite::FreeWaiting),
                            );
                            continue;
                        }
                        return Err(ERROR_INVALID_ADDRESS);
                    }
                };
                let (min_base, max_end) = match allocation_span(&book, alloc_base) {
                    None => return Ok(None),
                    Some(span) => span?,
                };
                let keys: Vec<usize> = book.range(min_base..max_end).map(|(&k, _)| k).collect();
                if has_overlapping_retiring(&book.pending, min_base, max_end) {
                    wait_for_retire_epoch(
                        book,
                        #[cfg(test)]
                        Some(TestSite::FreeWaiting),
                    );
                    continue;
                }
                if has_overlapping_release(&book.pending, min_base, max_end) {
                    return Err(ERROR_INVALID_ADDRESS);
                }
                let mut rollback_vmas = Vec::with_capacity(keys.len());
                for k in keys {
                    if let Some(v) = book.remove(&k) {
                        rollback_vmas.push((k, v));
                    }
                }
                let rollback_guards = take_guards_in_range(min_base, max_end);
                let (generation, take_ran, rollback_pending) =
                    insert_pending(&mut book, min_base, max_end, PendingKind::Release);
                break (
                    min_base,
                    max_end,
                    PendingKind::Release,
                    generation,
                    take_ran,
                    rollback_vmas,
                    rollback_pending,
                    rollback_guards,
                    SplitTail::NONE,
                    SplitGates::NONE,
                );
            }
        } else {
            let explicit_range = if size == 0 {
                None
            } else {
                let raw_end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
                let end = checked_align_up(raw_end, PAGE_SIZE).ok_or(ERROR_INVALID_PARAMETER)?;
                let start = page_down(addr);
                if end <= start {
                    return Ok(None);
                }
                Some((start, end))
            };
            loop {
                let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
                let (start, end) = match explicit_range {
                    Some(range) => range,
                    None => {
                        let Some(e) = find_vma_entry(&book, addr) else {
                            let page = page_down(addr);
                            if has_overlapping_retiring(
                                &book.pending,
                                page,
                                page.saturating_add(PAGE_SIZE),
                            ) {
                                wait_for_retire_epoch(
                                    book,
                                    #[cfg(test)]
                                    Some(TestSite::FreeWaiting),
                                );
                                continue;
                            }
                            return Err(ERROR_INVALID_ADDRESS);
                        };
                        if e.mem_type != MEM_PRIVATE {
                            return Err(ERROR_INVALID_PARAMETER);
                        }
                        if e.alloc_base != addr {
                            return Err(ERROR_INVALID_ADDRESS);
                        }
                        match allocation_span(&book, addr) {
                            None => return Ok(None),
                            Some(span) => span?,
                        }
                    }
                };
                if has_overlapping_retiring(&book.pending, start, end) {
                    wait_for_retire_epoch(
                        book,
                        #[cfg(test)]
                        Some(TestSite::FreeWaiting),
                    );
                    continue;
                }
                if has_foreign_vma(&book.table, start, end) {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                if has_overlapping_release(&book.pending, start, end)
                    || !vma_covers(&book.table, start, end)
                {
                    return Err(ERROR_INVALID_ADDRESS);
                }
                let rollback_vmas = snapshot_vmas_in_range(&book.table, start, end);
                let rollback_guards = take_guards_in_range(start, end);
                let _ = update_vma_range(&mut book, start, end, Some(MEM_RESERVE), 0);
                let (generation, take_ran, rollback_pending) =
                    insert_pending(&mut book, start, end, PendingKind::Decommit);
                break (
                    start,
                    end,
                    PendingKind::Decommit,
                    generation,
                    take_ran,
                    rollback_vmas,
                    rollback_pending,
                    rollback_guards,
                    SplitTail::NONE,
                    SplitGates::NONE,
                );
            }
        }
    };

    let (
        start,
        end,
        kind,
        generation,
        take_ran,
        rollback_vmas,
        rollback_pending,
        rollback_guards,
        rollback_split,
        split_gates,
    ) = published;
    let ext = FreeExtent {
        start,
        len: end - start,
        kind,
        generation,
    };
    let retirement = Retirement {
        generation,
        range: (start, end),
        completed: false,
        take_ran,
        take_live: Arc::new(()),
        rollback_vmas,
        rollback_pending,
        rollback_guards,
        rollback_split,
        split_gates,
    };
    #[cfg(test)]
    test_gate_hit(TestSite::Published);
    #[cfg(test)]
    test_gate_hit(TestSite::BeforeRetire);
    retire(ext, retirement);
    Ok(Some(ext))
}

/// `VirtualFree`: a decommit or release gives its pages up through the [`DecommitHook`] when there is one, so pages that something on the GPU side still backs stay until it is released; the address space is the title's again at once either way.
pub fn virtual_free(addr: usize, size: usize, free_type: u32) -> bool {
    virtual_free_via(DECOMMIT_HOOK.get().copied(), addr, size, free_type)
}

fn virtual_free_via(hook: Option<DecommitHook>, addr: usize, size: usize, free_type: u32) -> bool {
    match virtual_free_with(addr, size, free_type, |ext, r| {
        let take = r.take_fn();
        hook_or_now(hook, ext, take);
        r.retired();
    }) {
        Ok(_) => true,
        Err(code) => {
            set_last_error(code);
            false
        }
    }
}

pub fn virtual_protect(addr: usize, size: usize, new_protect: u32) -> Option<u32> {
    if addr == 0 || size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return None;
    }
    if (new_protect & PAGE_GUARD) != 0 {
        ensure_guard_hook();
    }
    let start = page_down(addr);
    let end = align_up(addr.saturating_add(size), PAGE_SIZE);
    let len = end - start;
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    if !vma_covers_with(&table, start, end, |v| v.state == MEM_COMMIT) {
        if count_fault(&PROTECT_UNBOOKED) {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                end = format_args!("{end:#x}"),
                new_protect = format_args!("{new_protect:#x}"),
                "VirtualProtect refused: the range is not wholly booked committed memory (counted)"
            );
        }
        set_last_error(ERROR_INVALID_ADDRESS);
        return None;
    }
    let Some(guards) = claim_guard_slots(start, end, new_protect) else {
        refuse_guard_slots_full(start, end);
        return None;
    };
    let rc = unsafe { libc::mprotect(start as *mut c_void, len, win_prot_to_posix(new_protect)) };
    if rc != 0 {
        guards.abort();
        set_last_error(ERROR_INVALID_ADDRESS);
        return None;
    }
    guards.commit();
    let old = update_vma_range(&mut table, start, end, None, new_protect)
        .expect("virtual_protect: the range was checked covered under this write guard");
    Some(old)
}

pub fn virtual_query(addr: usize) -> MemoryBasicInformation {
    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = find_vma_entry(&table, addr) {
        let base = page_down(addr);
        let end = entry.base.saturating_add(entry.len);
        let mut protect = entry.protect;
        if (protect & PAGE_GUARD) != 0 && !is_guard_page_active(base) {
            protect &= !PAGE_GUARD;
        }
        return MemoryBasicInformation {
            base_address: base,
            allocation_base: entry.alloc_base,
            allocation_protect: entry.alloc_protect,
            partition_id: 0,
            _pad0: 0,
            region_size: end.saturating_sub(base),
            state: entry.state,
            protect,
            mem_type: entry.mem_type,
            _pad1: 0,
        };
    }

    let base = page_down(addr);
    let next_base = table
        .range(base..)
        .next()
        .map(|(&k, _)| k)
        .unwrap_or(USER_VA_LIMIT);
    MemoryBasicInformation {
        base_address: base,
        allocation_base: 0,
        allocation_protect: 0,
        partition_id: 0,
        _pad0: 0,
        region_size: next_base.saturating_sub(base),
        state: MEM_FREE,
        protect: PAGE_NOACCESS,
        mem_type: 0,
        _pad1: 0,
    }
}

pub(super) fn heap_alloc_raw(size: usize, zero: bool) -> *mut c_void {
    let total = match size.checked_add(HEAP_HEADER_SIZE) {
        Some(n) => n,
        None => {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        }
    };
    let raw = if zero {
        unsafe { libc::calloc(1, total) }
    } else {
        unsafe { libc::malloc(total) }
    };
    if raw.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    unsafe {
        *(raw as *mut usize) = size;
        raw.cast::<u8>().add(HEAP_HEADER_SIZE).cast::<c_void>()
    }
}

pub(super) fn heap_realloc_raw(ptr_in: *mut c_void, new_size: usize, zero: bool) -> *mut c_void {
    if ptr_in.is_null() {
        return heap_alloc_raw(new_size, zero);
    }
    let old_raw = unsafe { ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<c_void>() };
    let old_size = unsafe { *(old_raw as *const usize) };
    let total = match new_size.checked_add(HEAP_HEADER_SIZE) {
        Some(n) => n,
        None => {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        }
    };
    let new_raw = unsafe { libc::realloc(old_raw, total) };
    if new_raw.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    unsafe {
        *(new_raw as *mut usize) = new_size;
        let user_ptr = new_raw.cast::<u8>().add(HEAP_HEADER_SIZE);
        if zero && new_size > old_size {
            ptr::write_bytes(user_ptr.add(old_size), 0, new_size - old_size);
        }
        user_ptr.cast::<c_void>()
    }
}

pub(super) fn heap_free_raw(ptr_in: *mut c_void) {
    if ptr_in.is_null() {
        return;
    }
    unsafe {
        let raw = ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<c_void>();
        libc::free(raw);
    }
}

pub(super) fn heap_size_raw(ptr_in: *const c_void) -> usize {
    if ptr_in.is_null() {
        return usize::MAX;
    }
    unsafe {
        let raw = ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<usize>();
        *raw
    }
}

pub(super) fn slist_lock(head: *const SListHeader) -> std::sync::MutexGuard<'static, ()> {
    let idx = ((head as usize) >> 4) & 63;
    SLIST_LOCKS[idx].lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_loader::linux::signal::GuardFaultOutcome;
    use std::cell::RefCell;

    const SIZE: usize = 4 * PAGE_SIZE;

    thread_local! {
        static DEFERRED: RefCell<Vec<Box<dyn FnOnce() + Send>>> = const { RefCell::new(Vec::new()) };
    }

    fn defer(_at: usize, _len: usize, run: Box<dyn FnOnce() + Send>) {
        DEFERRED.with(|d| d.borrow_mut().push(run));
    }

    fn at_once(_at: usize, _len: usize, run: Box<dyn FnOnce() + Send>) {
        run();
    }

    fn fire_deferred() -> usize {
        let runs: Vec<_> = DEFERRED.with(|d| d.borrow_mut().drain(..).collect());
        let n = runs.len();
        for run in runs {
            run();
        }
        n
    }

    fn committed() -> usize {
        let base = virtual_alloc2(0, SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE);
        assert_ne!(base, 0);
        base
    }

    fn recommit(base: usize) {
        assert_eq!(virtual_alloc2(base, SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base);
    }

    fn state(base: usize) -> u32 {
        let table = VMA_TABLE.read().unwrap();
        find_vma_entry(&table, base).map(|e| e.state).expect("a mapped page")
    }

    fn mapped(base: usize) -> bool {
        let mut vec = [0u8; SIZE / PAGE_SIZE];
        unsafe { libc::mincore(base as *mut c_void, SIZE, vec.as_mut_ptr()) == 0 }
    }

    fn peek(at: usize) -> u8 {
        unsafe { (at as *const u8).read_volatile() }
    }

    fn poke(at: usize, v: u8) {
        unsafe { (at as *mut u8).write_volatile(v) };
    }

    fn readable(addr: usize) -> bool {
        let mut byte = 0u8;
        let local = libc::iovec {
            iov_base: (&mut byte as *mut u8).cast::<c_void>(),
            iov_len: 1,
        };
        let remote = libc::iovec {
            iov_base: addr as *mut c_void,
            iov_len: 1,
        };
        unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) == 1 }
    }

    const MARK: u8 = 0xC7;

    fn mark(base: usize) {
        poke(base + 11, MARK);
    }

    /// Whether the page [`mark`] wrote is gone: another thread may already have a mapping of its own at the address.
    fn unmapped(base: usize) -> bool {
        let mut byte = 0u8;
        let local = libc::iovec { iov_base: (&mut byte as *mut u8).cast::<c_void>(), iov_len: 1 };
        let remote = libc::iovec { iov_base: (base + 11) as *mut c_void, iov_len: 1 };
        unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) != 1 || byte != MARK }
    }

    #[test]
    fn decommit_with_no_hook_takes_the_pages_at_once() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 100, 9);
        assert!(virtual_free_via(None, base, SIZE, MEM_DECOMMIT));
        assert_eq!(state(base), MEM_RESERVE);
        recommit(base);
        assert_eq!(peek(base + 100), 0, "a decommit leaves zero pages");
        mark(base);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        assert!(unmapped(base), "a release with no hook unmaps at once");
    }

    #[test]
    fn decommit_with_a_hook_that_runs_at_once_is_the_same() {
        let _serial = guard_tests();
        let base = committed();
        poke(base, 5);
        assert!(virtual_free_via(Some(at_once), base, SIZE, MEM_DECOMMIT));
        assert_eq!(state(base), MEM_RESERVE);
        assert!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .range(base..base + SIZE)
                .next()
                .is_none(),
            "nothing stays pending"
        );
        recommit(base);
        assert_eq!(peek(base), 0);
        mark(base);
        assert!(virtual_free_via(Some(at_once), base, 0, MEM_RELEASE));
        assert!(unmapped(base));
    }

    #[test]
    fn deferred_decommit_keeps_the_pages_until_the_hook_runs_it() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x5A);
        assert!(virtual_free_via(Some(defer), base, SIZE, MEM_DECOMMIT));
        assert_eq!(state(base), MEM_RESERVE, "the title sees it decommitted");
        assert_eq!(peek(base + 7), 0x5A, "the pages are still there for the GPU side");
        assert_eq!(fire_deferred(), 1);
        recommit(base);
        assert_eq!(peek(base + 7), 0, "once run, the pages are given up");
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn recommit_before_a_deferred_decommit_runs_zeroes_and_survives_it() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x5A);
        assert!(virtual_free_via(Some(defer), base, SIZE, MEM_DECOMMIT));
        recommit(base);
        assert_eq!(peek(base + 7), 0, "a recommit reads zero as after any decommit");
        poke(base + 7, 0x33);
        assert_eq!(fire_deferred(), 1);
        assert_eq!(peek(base + 7), 0x33, "the late decommit does not take what was committed since");
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn partly_recommitted_decommit_takes_only_the_rest() {
        let _serial = guard_tests();
        let base = committed();
        poke(base, 1);
        poke(base + PAGE_SIZE, 2);
        assert!(virtual_free_via(Some(defer), base, SIZE, MEM_DECOMMIT));
        assert_eq!(virtual_alloc2(base, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base);
        poke(base, 3);
        assert_eq!(fire_deferred(), 1);
        assert_eq!(peek(base), 3, "the recommitted page stays");
        assert_eq!(virtual_alloc2(base + PAGE_SIZE, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base + PAGE_SIZE);
        assert_eq!(peek(base + PAGE_SIZE), 0, "the rest was given up");
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn deferred_release_unmaps_only_when_the_hook_runs_it() {
        let _serial = guard_tests();
        let base = committed();
        mark(base);
        assert!(virtual_free_via(Some(defer), base, 0, MEM_RELEASE));
        assert!(mapped(base), "the pages stay mapped while the hook waits");
        assert!(VMA_TABLE.read().unwrap().get(&base).is_none(), "the title's reservation is gone at once");
        assert_eq!(fire_deferred(), 1);
        assert!(unmapped(base));
    }

    #[test]
    fn release_drops_a_deferred_decommit_over_it() {
        let _serial = guard_tests();
        let base = committed();
        assert!(virtual_free_via(Some(defer), base, SIZE, MEM_DECOMMIT));
        assert!(virtual_free_via(Some(defer), base, 0, MEM_RELEASE));
        {
            let book = VMA_TABLE.read().unwrap();
            let entries: Vec<Pending> = book
                .pending
                .range(base..base + SIZE)
                .map(|(_, p)| p.clone())
                .collect();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].kind, PendingKind::Release);
            assert_eq!(entries[0].end, base + SIZE);
        }
        assert_eq!(fire_deferred(), 2);
        assert!(VMA_TABLE.read().unwrap().pending.range(base..base + SIZE).next().is_none());
        assert!(!mapped(base));
    }

    #[test]
    fn carve_pending_splits_what_it_meets() {
        let _serial = guard_tests();
        const A: usize = 0x7e10_0000_0000;
        let entry = Pending {
            end: A + 0x4000,
            generation: 1_000_001,
            kind: PendingKind::Decommit,
            phase: Phase::Retired,
            take_ran: Arc::new(AtomicBool::new(false)),
        };
        let mut map = BTreeMap::new();
        map.insert(A, entry.clone());
        assert_eq!(carve_pending(&mut map, A + 0x1000, A + 0x2000), (vec![(A + 0x1000, A + 0x2000)], false));
        assert_eq!(
            map.get(&A).map(|p| (p.end, p.generation, p.kind, p.phase)),
            Some((A + 0x1000, entry.generation, entry.kind, entry.phase))
        );
        assert_eq!(
            map.get(&(A + 0x2000)).map(|p| (p.end, p.generation, p.kind, p.phase)),
            Some((A + 0x4000, entry.generation, entry.kind, entry.phase))
        );
        assert_eq!(carve_pending(&mut map, A + 0x1000, A + 0x2000), (Vec::new(), false));
        assert_eq!(
            carve_pending(&mut map, A, A + 0x4000),
            (vec![(A + 0x2000, A + 0x4000), (A, A + 0x1000)], false)
        );
        assert!(map.range(A..A + 0x4000).next().is_none());
    }

    #[test]
    fn concurrent_recommit_cannot_be_wiped_by_deferred_decommit() {
        let _serial = guard_tests();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        for round in 0..200u8 {
            let base = committed();
            let sentinel = round.wrapping_add(1).max(1);
            poke(base + 7, 0x5A);
            assert!(virtual_free_via(Some(defer), base, SIZE, MEM_DECOMMIT));
            let runs: Vec<_> = DEFERRED.with(|d| d.borrow_mut().drain(..).collect());
            assert_eq!(runs.len(), 1);
            let run = runs.into_iter().next().unwrap();
            let b = barrier.clone();
            let handle = std::thread::spawn(move || {
                b.wait();
                run();
            });
            barrier.wait();
            recommit(base);
            assert_eq!(peek(base + 7), 0, "recommitted page must read zero");
            poke(base + 7, sentinel);
            handle.join().unwrap();
            assert_eq!(peek(base + 7), sentinel, "late deferred decommit must not wipe recommitted pages");
            assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        }
    }

    #[test]
    fn recommit_before_retire_callback_waits_then_survives() {
        let _serial = guard_tests();
        use std::sync::atomic::AtomicBool;

        let base = committed();
        poke(base + 7, 0x5A);
        let b_pub = Arc::new(std::sync::Barrier::new(2));
        let b_before_retire = Arc::new(std::sync::Barrier::new(2));
        let b_recommit_waiting = Arc::new(std::sync::Barrier::new(2));
        let recommit_done = Arc::new(AtomicBool::new(false));
        let retire_ran = Arc::new(AtomicBool::new(false));
        let take_slot: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));

        let free_thread = {
            let b_pub = b_pub.clone();
            let b_before_retire = b_before_retire.clone();
            let recommit_done = recommit_done.clone();
            let retire_ran = retire_ran.clone();
            let take_slot = take_slot.clone();
            std::thread::spawn(move || {
                let _g1 = install_test_gate(TestSite::Published, b_pub);
                let _g2 = install_test_gate(TestSite::BeforeRetire, b_before_retire);
                let res = virtual_free_with(base, SIZE, MEM_DECOMMIT, |ext, r| {
                    assert_eq!(ext.start, base);
                    assert_eq!(ext.len, SIZE);
                    assert_eq!(ext.kind, PendingKind::Decommit);
                    std::thread::yield_now();
                    assert!(
                        !recommit_done.load(Ordering::Acquire),
                        "recommit must remain blocked until retire completes"
                    );
                    retire_ran.store(true, Ordering::Release);
                    *take_slot.lock().unwrap() = Some(r.take_fn());
                    r.retired();
                });
                assert!(matches!(res, Ok(Some(_))));
            })
        };

        b_pub.wait();
        assert_eq!(state(base), MEM_RESERVE);
        assert_eq!(
            VMA_TABLE.read().unwrap().pending.get(&base).map(|p| p.phase),
            Some(Phase::Retiring)
        );

        let recommit_thread = {
            let b_recommit_waiting = b_recommit_waiting.clone();
            let recommit_done = recommit_done.clone();
            let retire_ran = retire_ran.clone();
            std::thread::spawn(move || {
                let _g = install_test_gate(TestSite::RecommitWaiting, b_recommit_waiting);
                assert_eq!(
                    virtual_alloc2(base, SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE),
                    base
                );
                assert!(retire_ran.load(Ordering::Acquire), "retire must precede recommit completion");
                recommit_done.store(true, Ordering::Release);
            })
        };

        b_recommit_waiting.wait();
        assert!(!recommit_done.load(Ordering::Acquire));
        assert!(!retire_ran.load(Ordering::Acquire));

        b_before_retire.wait();
        free_thread.join().unwrap();
        recommit_thread.join().unwrap();

        assert!(retire_ran.load(Ordering::Acquire));
        assert!(recommit_done.load(Ordering::Acquire));
        assert!(readable(base));
        assert_eq!(peek(base + 7), 0);
        poke(base + 7, 0x3C);

        let take = take_slot.lock().unwrap().take().expect("take closure saved");
        take();
        assert!(readable(base));
        assert_eq!(peek(base + 7), 0x3C);
        assert_eq!(state(base), MEM_COMMIT);
        mark(base);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        assert!(unmapped(base));
    }

    #[test]
    fn recommit_before_take_survives() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x5A);
        let mut take = None;
        let res = virtual_free_with(base, SIZE, MEM_DECOMMIT, |ext, r| {
            assert_eq!(ext.kind, PendingKind::Decommit);
            take = Some(r.take_fn());
            r.retired();
        });
        assert!(matches!(res, Ok(Some(_))));
        assert_eq!(state(base), MEM_RESERVE);
        assert!(readable(base));

        let b_take = Arc::new(std::sync::Barrier::new(2));
        let take_fn = take.expect("take closure");
        let take_thread = {
            let b_take = b_take.clone();
            std::thread::spawn(move || {
                let _g = install_test_gate(TestSite::BeforeTake, b_take);
                take_fn();
            })
        };

        recommit(base);
        assert!(readable(base));
        assert_eq!(peek(base + 7), 0);
        poke(base + 7, 0x6B);

        b_take.wait();
        take_thread.join().unwrap();

        assert!(readable(base));
        assert_eq!(peek(base + 7), 0x6B);
        assert_eq!(state(base), MEM_COMMIT);
        mark(base);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        assert!(unmapped(base));
    }

    #[test]
    fn release_pending_is_explicit() {
        let _serial = guard_tests();
        let a = committed();
        let b = committed();
        poke(a, 0x11);
        mark(a);
        poke(b, 0x22);
        let mut take = None;
        let ext = virtual_free_with(a, 0, MEM_RELEASE, |_ext, r| {
            take = Some(r.take_fn());
            r.retired();
        })
        .unwrap()
        .expect("release extent");

        assert_eq!(ext.start, a);
        assert_eq!(ext.len, SIZE);
        assert_eq!(ext.kind, PendingKind::Release);
        assert!(ext.generation > 0);
        assert!(VMA_TABLE.read().unwrap().get(&a).is_none());
        assert_eq!(virtual_query(a).state, MEM_FREE);
        assert_eq!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .get(&a)
                .map(|p| (p.end, p.generation, p.kind, p.phase)),
            Some((a + SIZE, ext.generation, PendingKind::Release, Phase::Retired))
        );
        assert!(readable(a));
        assert!(readable(b));
        assert_eq!(virtual_alloc2(a, SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), 0);
        assert!(VMA_TABLE.read().unwrap().pending.get(&a).is_some());

        take.expect("release take")();
        assert!(VMA_TABLE.read().unwrap().pending.get(&a).is_none());
        assert!(unmapped(a));
        assert!(readable(b));
        assert_eq!(peek(b), 0x22);
        assert_eq!(release_pending_collision(), 0);
        mark(b);
        assert!(virtual_free_via(None, b, 0, MEM_RELEASE));
        assert!(unmapped(b));
    }

    #[test]
    fn placeholder_ops_do_not_retire() {
        let _serial = guard_tests();
        const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
        let base = virtual_alloc2(
            0,
            2 * ALLOC_GRANULARITY,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            0,
            0,
            0,
            PAGE_NOACCESS,
        );
        assert_ne!(base, 0);

        let mut called = false;
        let res = virtual_free_with(
            base,
            2 * ALLOC_GRANULARITY,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            |_, _| called = true,
        );
        assert_eq!(res, Ok(None));
        assert!(!called);

        let res = virtual_free_with(base, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER, |_, _| {
            called = true;
        });
        assert_eq!(res, Ok(None));
        assert!(!called);

        let res = virtual_free_with(
            base,
            ALLOC_GRANULARITY,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            |_, _| called = true,
        );
        assert_eq!(res, Ok(None));
        assert!(!called);
        assert!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .range(base..base + 2 * ALLOC_GRANULARITY)
                .next()
                .is_none()
        );

        assert_eq!(virtual_alloc2(base, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base);
        poke(base, 0x7E);
        assert!(readable(base));

        let mut take = None;
        let ext = virtual_free_with(
            base,
            PAGE_SIZE,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            |ext, r| {
                called = true;
                take = Some(r.take_fn());
                r.retired();
                assert_eq!(ext.kind, PendingKind::Decommit);
            },
        )
        .unwrap()
        .expect("committed placeholder decommit extent");
        assert!(called);
        assert_eq!(ext.start, base);
        assert_eq!(ext.len, PAGE_SIZE);
        take.expect("decommit take")();
        assert!(!readable(base));
        assert_eq!(state(base), MEM_RESERVE);
        assert_eq!(virtual_query(base + PAGE_SIZE).allocation_base, base + PAGE_SIZE, "a split placeholder is an allocation of its own");
        assert_eq!(virtual_query(base + ALLOC_GRANULARITY).allocation_base, base + ALLOC_GRANULARITY);
        assert_eq!(
            virtual_free_with(base + PAGE_SIZE, ALLOC_GRANULARITY, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS, |_, _| called = true),
            Err(ERROR_INVALID_PARAMETER),
            "a coalesce must end where a placeholder ends"
        );
        assert_eq!(
            virtual_free_with(base, 2 * ALLOC_GRANULARITY, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS, |_, _| called = true),
            Ok(None)
        );
        assert_eq!(virtual_query(base + ALLOC_GRANULARITY).allocation_base, base);
        let ext = virtual_free_with(base, 0, MEM_RELEASE, |_, r| {
            r.take_fn()();
            r.retired();
        })
        .unwrap()
        .expect("release extent");
        assert_eq!((ext.start, ext.len), (base, 2 * ALLOC_GRANULARITY), "the coalesced placeholder released as one");
    }

    #[test]
    fn retire_closure_may_query_vma() {
        let _serial = guard_tests();
        let base = committed();
        let res = virtual_free_with(base, SIZE, MEM_DECOMMIT, |ext, r| {
            assert_eq!(ext.kind, PendingKind::Decommit);
            assert_eq!(virtual_query(base).state, MEM_RESERVE);
            assert_eq!(query_vma(base).map(|(_, _, st, _)| st), Some(MEM_RESERVE));
            r.take_fn()();
            r.retired();
        });
        assert!(matches!(res, Ok(Some(_))));
        assert!(!readable(base));

        let res = virtual_free_with(base, 0, MEM_RELEASE, |ext, r| {
            assert_eq!(ext.kind, PendingKind::Release);
            assert_eq!(virtual_query(base).state, MEM_FREE);
            assert!(query_vma(base).is_none());
            r.take_fn()();
            r.retired();
        });
        assert!(matches!(res, Ok(Some(_))));
        assert!(!readable(base));
    }

    #[test]
    fn overlapping_free_waits_for_retiring_before_replacing() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x5A);
        let b_pub = Arc::new(std::sync::Barrier::new(2));
        let b_before_retire = Arc::new(std::sync::Barrier::new(2));
        let b_free_waiting = Arc::new(std::sync::Barrier::new(2));
        let retire_a_ran = Arc::new(AtomicBool::new(false));
        let b_entered_retire = Arc::new(AtomicBool::new(false));
        let b_done = Arc::new(AtomicBool::new(false));
        let take_a_slot: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));
        let take_b_slot: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));

        let thread_a = {
            let b_pub = b_pub.clone();
            let b_before_retire = b_before_retire.clone();
            let retire_a_ran = retire_a_ran.clone();
            let b_entered_retire = b_entered_retire.clone();
            let b_done = b_done.clone();
            let take_a_slot = take_a_slot.clone();
            std::thread::spawn(move || {
                let _g1 = install_test_gate(TestSite::Published, b_pub);
                let _g2 = install_test_gate(TestSite::BeforeRetire, b_before_retire);
                let res = virtual_free_with(base, SIZE, MEM_DECOMMIT, |ext, r| {
                    std::thread::yield_now();
                    assert!(
                        !b_entered_retire.load(Ordering::Acquire),
                        "overlapping free must wait until A retires"
                    );
                    assert!(!b_done.load(Ordering::Acquire));
                    assert_eq!(
                        VMA_TABLE
                            .read()
                            .unwrap()
                            .pending
                            .get(&base)
                            .map(|p| (p.generation, p.phase)),
                        Some((ext.generation, Phase::Retiring))
                    );
                    retire_a_ran.store(true, Ordering::Release);
                    *take_a_slot.lock().unwrap() = Some(r.take_fn());
                    r.retired();
                });
                assert!(matches!(res, Ok(Some(_))));
            })
        };

        b_pub.wait();
        assert_eq!(
            VMA_TABLE.read().unwrap().pending.get(&base).map(|p| p.phase),
            Some(Phase::Retiring)
        );

        let thread_b = {
            let b_free_waiting = b_free_waiting.clone();
            let retire_a_ran = retire_a_ran.clone();
            let b_entered_retire = b_entered_retire.clone();
            let b_done = b_done.clone();
            let take_b_slot = take_b_slot.clone();
            std::thread::spawn(move || {
                let _g = install_test_gate(TestSite::FreeWaiting, b_free_waiting);
                let res = virtual_free_with(base, SIZE, MEM_DECOMMIT, |_ext, r| {
                    b_entered_retire.store(true, Ordering::Release);
                    assert!(
                        retire_a_ran.load(Ordering::Acquire),
                        "A must finish retiring before B proceeds"
                    );
                    *take_b_slot.lock().unwrap() = Some(r.take_fn());
                    r.retired();
                });
                assert!(matches!(res, Ok(Some(_))));
                b_done.store(true, Ordering::Release);
            })
        };

        b_free_waiting.wait();
        assert!(!b_entered_retire.load(Ordering::Acquire));
        assert!(!b_done.load(Ordering::Acquire));
        assert!(!retire_a_ran.load(Ordering::Acquire));

        b_before_retire.wait();
        thread_a.join().unwrap();
        thread_b.join().unwrap();

        assert!(retire_a_ran.load(Ordering::Acquire));
        assert!(b_entered_retire.load(Ordering::Acquire));
        assert!(b_done.load(Ordering::Acquire));

        recommit(base);
        assert!(readable(base));
        assert_eq!(peek(base + 7), 0);
        poke(base + 7, 0x4D);

        take_a_slot.lock().unwrap().take().expect("take A")();
        take_b_slot.lock().unwrap().take().expect("take B")();

        assert!(readable(base));
        assert_eq!(peek(base + 7), 0x4D);
        assert_eq!(state(base), MEM_COMMIT);
        mark(base);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        assert!(unmapped(base));
    }

    #[test]
    fn explicit_reserve_respects_pending_release() {
        let _serial = guard_tests();
        let base = committed();
        mark(base);
        let b_pub = Arc::new(std::sync::Barrier::new(2));
        let b_before_retire = Arc::new(std::sync::Barrier::new(2));
        let b_reserve_waiting = Arc::new(std::sync::Barrier::new(2));
        let retire_ran = Arc::new(AtomicBool::new(false));
        let take_slot: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));

        let free_thread = {
            let b_pub = b_pub.clone();
            let b_before_retire = b_before_retire.clone();
            let retire_ran = retire_ran.clone();
            let take_slot = take_slot.clone();
            std::thread::spawn(move || {
                let _g1 = install_test_gate(TestSite::Published, b_pub);
                let _g2 = install_test_gate(TestSite::BeforeRetire, b_before_retire);
                let res = virtual_free_with(base, 0, MEM_RELEASE, |_ext, r| {
                    retire_ran.store(true, Ordering::Release);
                    *take_slot.lock().unwrap() = Some(r.take_fn());
                    r.retired();
                });
                assert!(matches!(res, Ok(Some(_))));
            })
        };

        b_pub.wait();

        let reserve_thread = {
            let b_reserve_waiting = b_reserve_waiting.clone();
            let retire_ran = retire_ran.clone();
            std::thread::spawn(move || {
                let _g = install_test_gate(TestSite::RecommitWaiting, b_reserve_waiting);
                let addr = virtual_alloc2(base, SIZE, MEM_RESERVE, 0, 0, 0, PAGE_NOACCESS);
                assert!(retire_ran.load(Ordering::Acquire));
                addr
            })
        };

        b_reserve_waiting.wait();
        assert!(!retire_ran.load(Ordering::Acquire));

        b_before_retire.wait();
        free_thread.join().unwrap();
        assert_eq!(reserve_thread.join().unwrap(), 0);
        assert_eq!(
            virtual_alloc2(base, SIZE, MEM_RESERVE, 0, 0, 0, PAGE_NOACCESS),
            0
        );

        take_slot.lock().unwrap().take().expect("release take")();
        assert!(unmapped(base));
        assert!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .range(base..base + SIZE)
                .next()
                .is_none()
        );
    }

    #[test]
    fn retire_callback_panic_before_handoff_rolls_back_release() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0xA5);
        mark(base);

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = virtual_free_with(base, 0, MEM_RELEASE, |_ext, _r| {
                panic!("retire panic before handoff");
            });
        }));
        assert!(res.is_err());

        let mbi = virtual_query(base);
        assert_eq!(mbi.state, MEM_COMMIT);
        assert_eq!(mbi.allocation_base, base);
        assert_eq!(mbi.region_size, SIZE);
        assert_eq!(mbi.protect, PAGE_READWRITE);
        assert!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .range(base..base + SIZE)
                .next()
                .is_none()
        );
        assert!(readable(base));
        assert_eq!(peek(base + 7), 0xA5);

        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        assert!(unmapped(base));
        assert_eq!(virtual_query(base).state, MEM_FREE);
    }

    #[test]
    fn retire_callback_panic_after_take_handoff_completes_retirement() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x5B);
        mark(base);
        let take_slot: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));

        let slot_for_cb = take_slot.clone();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = virtual_free_with(base, 0, MEM_RELEASE, |_ext, r| {
                *slot_for_cb.lock().unwrap() = Some(r.take_fn());
                panic!("retire panic after take handoff");
            });
        }));
        assert!(res.is_err());

        assert_eq!(virtual_query(base).state, MEM_FREE);
        let pending = VMA_TABLE
            .read()
            .unwrap()
            .pending
            .get(&base)
            .cloned()
            .expect("pending release kept until take runs");
        assert_eq!(pending.kind, PendingKind::Release);
        assert_eq!(pending.phase, Phase::Retired);
        assert!(readable(base));
        assert_eq!(
            virtual_alloc2(base, SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE),
            0
        );
        assert_eq!(
            virtual_alloc2(base, SIZE, MEM_RESERVE, 0, 0, 0, PAGE_NOACCESS),
            0
        );

        let take = take_slot.lock().unwrap().take().expect("handed-off take");
        take();
        assert!(unmapped(base));
        assert!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .range(base..base + SIZE)
                .next()
                .is_none()
        );
    }

    #[test]
    fn retire_callback_panic_rolls_back_overlapping_decommit_pending() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x3E);
        let mut first_take = None;
        let first_ext = virtual_free_with(base, SIZE, MEM_DECOMMIT, |ext, r| {
            first_take = Some(r.take_fn());
            r.retired();
            assert_eq!(ext.kind, PendingKind::Decommit);
        })
        .unwrap()
        .expect("first decommit");

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = virtual_free_with(base + PAGE_SIZE, PAGE_SIZE, MEM_DECOMMIT, |_ext, r| {
                let _local_take = r.take_fn();
                panic!("panic before handing off local take");
            });
        }));
        assert!(res.is_err());

        assert_eq!(state(base + PAGE_SIZE), MEM_RESERVE);
        assert_eq!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .get(&(base + PAGE_SIZE))
                .map(|p| (p.generation, p.kind, p.phase)),
            Some((first_ext.generation, PendingKind::Decommit, Phase::Retired))
        );

        first_take.expect("first take")();
        assert!(!readable(base));
        assert!(!readable(base + PAGE_SIZE));
        assert!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .range(base..base + SIZE)
                .next()
                .is_none()
        );
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn retire_callback_panic_reclaims_displaced_pending_whose_take_already_ran() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x4D);
        poke(base + PAGE_SIZE + 7, 0x5E);
        let mut first_take = None;
        let _ = virtual_free_with(base, SIZE, MEM_DECOMMIT, |_ext, r| {
            first_take = Some(r.take_fn());
            r.retired();
        })
        .unwrap()
        .expect("first decommit");
        let first_take = first_take.expect("first take");

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = virtual_free_with(base + PAGE_SIZE, PAGE_SIZE, MEM_DECOMMIT, |_ext, r| {
                first_take();
                let _local_take = r.take_fn();
                panic!("panic after displaced take already ran");
            });
        }));
        assert!(res.is_err());

        assert_eq!(state(base + PAGE_SIZE), MEM_RESERVE);
        assert!(
            VMA_TABLE
                .read()
                .unwrap()
                .pending
                .range(base..base + SIZE)
                .next()
                .is_none()
        );
        assert!(!readable(base));
        assert!(!readable(base + PAGE_SIZE));
        assert_eq!(
            virtual_alloc2(base + PAGE_SIZE, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE),
            base + PAGE_SIZE
        );
        assert!(readable(base + PAGE_SIZE));
        assert_eq!(state(base + PAGE_SIZE), MEM_COMMIT);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    fn last_error() -> u32 {
        vesuvite_loader::linux::teb::get_last_error()
    }

    fn foreign_pages(pages: usize) -> usize {
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                pages * PAGE_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        p as usize
    }

    fn unmap_foreign(at: usize, pages: usize) {
        assert_eq!(unsafe { libc::munmap(at as *mut c_void, pages * PAGE_SIZE) }, 0);
    }

    fn fault_count(name: &str) -> u64 {
        vesuvite_core::faults::snapshot()
            .into_iter()
            .filter(|r| r.subsystem == "vmem" && r.name == name)
            .map(|r| r.count)
            .sum()
    }

    static GUARD_TESTS: Mutex<()> = Mutex::new(());

    /// These tests run one at a time: the exhaustion test takes every free guard slot, and an address one test let go is mapped again by the next.
    fn guard_tests() -> std::sync::MutexGuard<'static, ()> {
        GUARD_TESTS.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn free_guard_slots() -> usize {
        GUARD_PAGES
            .iter()
            .filter(|s| s.state.load(Ordering::Acquire) == GUARD_EMPTY)
            .count()
    }

    fn writable(addr: usize) -> bool {
        let mut byte = peek(addr);
        let local = libc::iovec {
            iov_base: (&mut byte as *mut u8).cast::<c_void>(),
            iov_len: 1,
        };
        let remote = libc::iovec {
            iov_base: addr as *mut c_void,
            iov_len: 1,
        };
        unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) == 1 }
    }

    fn armed_slot(page: usize) -> &'static GuardSlot {
        GUARD_PAGES
            .iter()
            .find(|s| s.page.load(Ordering::Acquire) == page && s.state.load(Ordering::Acquire) == GUARD_ARMED)
            .expect("an armed guard slot")
    }

    fn guarded() -> usize {
        let base = committed();
        assert_eq!(virtual_protect(base, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD), Some(PAGE_READWRITE));
        assert!(is_guard_page_active(base));
        assert!(!readable(base));
        base
    }

    fn set_alloc_base(at: usize, alloc_base: usize) {
        VMA_TABLE.write().unwrap().get_mut(&at).expect("a booked entry").alloc_base = alloc_base;
    }

    fn reserved() -> usize {
        let base = virtual_alloc2(0, SIZE, MEM_RESERVE, 0, 0, 0, PAGE_NOACCESS);
        assert_ne!(base, 0);
        base
    }

    #[test]
    fn commit_of_unreserved_range_is_refused() {
        let _serial = guard_tests();
        let before = COMMIT_UNBOOKED.get();
        let foreign = foreign_pages(1);
        assert_eq!(virtual_alloc2(foreign, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READONLY), 0);
        assert_eq!(last_error(), ERROR_INVALID_ADDRESS);
        assert!(COMMIT_UNBOOKED.get() > before, "counted");
        poke(foreign, 0x11);
        assert_eq!(peek(foreign), 0x11, "the refused commit left the foreign page alone");
        unmap_foreign(foreign, 1);

        let base = reserved();
        assert_eq!(
            virtual_alloc2(base, SIZE + PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE),
            0,
            "a commit that runs past its reservation"
        );
        assert_eq!(last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(state(base), MEM_RESERVE);
        assert!(!readable(base));
        assert_eq!(virtual_alloc2(base, SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base);
        assert!(readable(base));
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn protect_of_reserved_only_range_is_refused() {
        let _serial = guard_tests();
        let base = reserved();
        assert_eq!(virtual_protect(base, PAGE_SIZE, PAGE_READWRITE), None);
        assert_eq!(last_error(), ERROR_INVALID_ADDRESS);
        assert!(!readable(base), "the refused protect did not open the reserved page");
        assert_eq!(virtual_query(base).protect, PAGE_NOACCESS);

        assert_eq!(virtual_alloc2(base, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base);
        assert_eq!(
            virtual_protect(base, 2 * PAGE_SIZE, PAGE_READONLY),
            None,
            "a protect over committed and reserved pages"
        );
        assert_eq!(virtual_query(base).protect, PAGE_READWRITE);
        assert_eq!(virtual_protect(base, PAGE_SIZE, PAGE_READONLY), Some(PAGE_READWRITE));
        assert_eq!(virtual_query(base).protect, PAGE_READONLY);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn protect_of_foreign_memory_is_refused_and_counted() {
        let _serial = guard_tests();
        let before = PROTECT_UNBOOKED.get();
        let foreign = foreign_pages(1);
        assert_eq!(virtual_protect(foreign, PAGE_SIZE, PAGE_READONLY), None);
        assert_eq!(last_error(), ERROR_INVALID_ADDRESS);
        assert!(PROTECT_UNBOOKED.get() > before, "counted");
        assert!(fault_count("protect_unbooked") > before, "listed in the X1 registry");
        poke(foreign, 0x22);
        assert_eq!(peek(foreign), 0x22, "still writable: no mprotect ran");
        unmap_foreign(foreign, 1);
    }

    #[test]
    fn mem_reset_on_reserved_range_is_refused() {
        let _serial = guard_tests();
        let base = reserved();
        assert_eq!(virtual_alloc2(base, SIZE, MEM_RESET, 0, 0, 0, PAGE_READWRITE), 0);
        assert_eq!(last_error(), ERROR_INVALID_ADDRESS);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));

        let foreign = foreign_pages(1);
        poke(foreign, 0x33);
        assert_eq!(virtual_alloc2(foreign, PAGE_SIZE, MEM_RESET, 0, 0, 0, PAGE_READWRITE), 0);
        assert_eq!(peek(foreign), 0x33, "a refused reset discards nothing");
        unmap_foreign(foreign, 1);

        let base = committed();
        poke(base + 9, 0x44);
        assert_eq!(virtual_alloc2(base, SIZE, MEM_RESET, 0, 0, 0, PAGE_READWRITE), base);
        assert_eq!(peek(base + 9), 0, "a reset discards committed private pages");
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn image_observer_books_runs_and_virtualquery_sees_mem_image() {
        let _serial = guard_tests();
        use vesuvite_loader::linux::mmap::ImageRun;

        let len = 4 * PAGE_SIZE;
        let base = foreign_pages(4);
        let runs = [
            ImageRun { offset: 0, len: PAGE_SIZE, prot: libc::PROT_READ },
            ImageRun { offset: PAGE_SIZE, len: 0, prot: libc::PROT_READ },
            ImageRun { offset: PAGE_SIZE, len: 2 * PAGE_SIZE, prot: libc::PROT_READ | libc::PROT_EXEC },
            ImageRun { offset: 3 * PAGE_SIZE, len: PAGE_SIZE, prot: 0 },
        ];
        image_mapped(base, len, &runs);

        let head = virtual_query(base);
        assert_eq!(head.mem_type, MEM_IMAGE);
        assert_eq!(head.state, MEM_COMMIT);
        assert_eq!(head.protect, PAGE_READONLY);
        assert_eq!(head.allocation_base, base);
        assert_eq!(head.allocation_protect, PAGE_EXECUTE_WRITECOPY);
        assert_eq!(head.region_size, PAGE_SIZE);
        let text = virtual_query(base + PAGE_SIZE + 5);
        assert_eq!((text.mem_type, text.protect, text.region_size), (MEM_IMAGE, PAGE_EXECUTE_READ, 2 * PAGE_SIZE));
        let gap = virtual_query(base + 3 * PAGE_SIZE);
        assert_eq!((gap.mem_type, gap.state, gap.protect), (MEM_IMAGE, MEM_COMMIT, PAGE_NOACCESS));
        assert_eq!(query_vma(base + PAGE_SIZE), Some((base + PAGE_SIZE, 2 * PAGE_SIZE, MEM_COMMIT, PAGE_EXECUTE_READ)));
        assert_eq!(virtual_protect(base, PAGE_SIZE, PAGE_READWRITE), Some(PAGE_READONLY), "image pages are committed");

        let bare = foreign_pages(1);
        image_mapped(bare, PAGE_SIZE, &[]);
        assert_eq!(virtual_query(bare).state, MEM_FREE, "an image with no runs books nothing");

        image_unmapped(base, len);
        assert_eq!(virtual_query(base).state, MEM_FREE);
        assert_eq!(virtual_query(base + 3 * PAGE_SIZE).state, MEM_FREE);
        unmap_foreign(base, 4);
        unmap_foreign(bare, 1);
    }

    #[test]
    fn virtual_free_refuses_image() {
        let _serial = guard_tests();
        use vesuvite_loader::linux::mmap::ImageRun;

        let len = 2 * PAGE_SIZE;
        let base = foreign_pages(2);
        image_mapped(base, len, &[ImageRun { offset: 0, len, prot: libc::PROT_READ | libc::PROT_WRITE }]);
        let never = |_: FreeExtent, _: Retirement| unreachable!("an image is never retired");
        assert_eq!(virtual_free_with(base, 0, MEM_RELEASE, never), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(virtual_free_with(base, PAGE_SIZE, MEM_DECOMMIT, never), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(virtual_free_with(base, 0, MEM_DECOMMIT, never), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(
            virtual_free_with(base, PAGE_SIZE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER, never),
            Err(ERROR_INVALID_PARAMETER)
        );
        assert!(!virtual_free_via(None, base, 0, MEM_RELEASE));
        assert_eq!(last_error(), ERROR_INVALID_PARAMETER);
        let mbi = virtual_query(base);
        assert_eq!((mbi.mem_type, mbi.state, mbi.region_size), (MEM_IMAGE, MEM_COMMIT, len));
        poke(base, 0x55);
        assert_eq!(peek(base), 0x55);
        image_unmapped(base, len);
        unmap_foreign(base, 2);
    }

    #[test]
    fn dropped_retirement_without_panic_counts_invariant_and_rolls_back() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x77);
        let before = fault_count("retirement_dropped");
        let ext = virtual_free_with(base, 0, MEM_RELEASE, |_ext, r| drop(r))
            .unwrap()
            .expect("release extent");
        assert_eq!(ext.kind, PendingKind::Release);
        assert!(fault_count("retirement_dropped") > before, "counted as an X1 invariant");
        let mbi = virtual_query(base);
        assert_eq!((mbi.state, mbi.allocation_base, mbi.region_size, mbi.protect), (MEM_COMMIT, base, SIZE, PAGE_READWRITE));
        assert!(VMA_TABLE.read().unwrap().pending.range(base..base + SIZE).next().is_none());
        assert!(readable(base));
        assert_eq!(peek(base + 7), 0x77, "rolled back: nothing was taken");

        let before = fault_count("retirement_dropped");
        let mut take = None;
        let _ = virtual_free_with(base, SIZE, MEM_DECOMMIT, |_ext, r| {
            take = Some(r.take_fn());
            drop(r);
        })
        .unwrap()
        .expect("decommit extent");
        assert!(fault_count("retirement_dropped") > before);
        assert_eq!(state(base), MEM_RESERVE, "a handed-off take finishes the retirement instead");
        assert_eq!(
            VMA_TABLE.read().unwrap().pending.get(&base).map(|p| (p.kind, p.phase)),
            Some((PendingKind::Decommit, Phase::Retired))
        );
        take.expect("handed-off take")();
        assert!(!readable(base));
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn map_view_over_retiring_placeholder_waits() {
        let _serial = guard_tests();
        let base = virtual_alloc2(
            0,
            2 * ALLOC_GRANULARITY,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            0,
            0,
            0,
            PAGE_NOACCESS,
        );
        assert_ne!(base, 0);
        assert_eq!(virtual_alloc2(base, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base);
        poke(base, 0x5A);
        let section = create_memfd_mapping(0, ALLOC_GRANULARITY as u32);
        assert_ne!(section, 0);

        let b_pub = Arc::new(std::sync::Barrier::new(2));
        let b_before_retire = Arc::new(std::sync::Barrier::new(2));
        let b_map_waiting = Arc::new(std::sync::Barrier::new(2));
        let retire_ran = Arc::new(AtomicBool::new(false));
        let take_slot: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));

        let free_thread = {
            let (b_pub, b_before_retire) = (b_pub.clone(), b_before_retire.clone());
            let (retire_ran, take_slot) = (retire_ran.clone(), take_slot.clone());
            std::thread::spawn(move || {
                let _g1 = install_test_gate(TestSite::Published, b_pub);
                let _g2 = install_test_gate(TestSite::BeforeRetire, b_before_retire);
                let res = virtual_free_with(base, PAGE_SIZE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER, |ext, r| {
                    assert_eq!(ext.kind, PendingKind::Decommit);
                    retire_ran.store(true, Ordering::Release);
                    *take_slot.lock().unwrap() = Some(r.take_fn());
                    r.retired();
                });
                assert!(matches!(res, Ok(Some(_))));
            })
        };

        b_pub.wait();
        assert_eq!(VMA_TABLE.read().unwrap().pending.get(&base).map(|p| p.phase), Some(Phase::Retiring));

        let map_thread = {
            let (b_map_waiting, retire_ran) = (b_map_waiting.clone(), retire_ran.clone());
            std::thread::spawn(move || {
                let _g = install_test_gate(TestSite::RecommitWaiting, b_map_waiting);
                let view = map_view_internal(
                    section,
                    base,
                    0,
                    PAGE_SIZE,
                    MEM_REPLACE_PLACEHOLDER,
                    libc::PROT_READ | libc::PROT_WRITE,
                    PAGE_READWRITE,
                    false,
                ) as usize;
                assert!(retire_ran.load(Ordering::Acquire), "the map waited for the retirement");
                view
            })
        };

        b_map_waiting.wait();
        assert!(!retire_ran.load(Ordering::Acquire));
        b_before_retire.wait();
        free_thread.join().unwrap();
        assert_eq!(map_thread.join().unwrap(), base);

        let mbi = virtual_query(base);
        assert_eq!((mbi.mem_type, mbi.state, mbi.region_size), (MEM_MAPPED, MEM_COMMIT, PAGE_SIZE));
        poke(base, 0x6C);
        take_slot.lock().unwrap().take().expect("decommit take")();
        assert!(readable(base), "the late decommit does not take the view's pages");
        assert_eq!(peek(base), 0x6C);
        assert!(VMA_TABLE.read().unwrap().pending.range(base..base + PAGE_SIZE).next().is_none());

        assert_eq!(unmap_view_internal(base, MEM_PRESERVE_PLACEHOLDER), 1);
        assert_eq!(state(base), MEM_RESERVE);
        assert!(!readable(base));
        assert_eq!(unmap_view_internal(base, 0), 0, "no view is booked there any more");
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        assert!(virtual_free_via(None, base + PAGE_SIZE, 0, MEM_RELEASE), "the split-off rest is released on its own");
        assert!(handles::close(section));
    }

    #[test]
    fn guard_slot_exhaustion_fails_the_call() {
        let _serial = guard_tests();
        let free = free_guard_slots();
        assert!(free > 0);
        let before = GUARD_SLOTS_FULL.get();
        let filler = virtual_alloc2(0, free * PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE | PAGE_GUARD);
        assert_ne!(filler, 0);
        assert_eq!(free_guard_slots(), 0);

        assert_eq!(
            virtual_alloc2(0, PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE | PAGE_GUARD),
            0
        );
        assert_eq!(last_error(), ERROR_NOT_ENOUGH_MEMORY);

        let res = reserved();
        assert_eq!(virtual_alloc2(res, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE | PAGE_GUARD), 0);
        assert_eq!(last_error(), ERROR_NOT_ENOUGH_MEMORY);
        assert_eq!(state(res), MEM_RESERVE, "the refused commit booked nothing");

        let c = committed();
        assert_eq!(virtual_protect(c, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD), None);
        assert_eq!(last_error(), ERROR_NOT_ENOUGH_MEMORY);
        assert!(readable(c), "no mprotect ran");
        assert_eq!(virtual_query(c).protect, PAGE_READWRITE);
        assert!(GUARD_SLOTS_FULL.get() >= before + 3);

        assert!(virtual_free_via(None, filler, 0, MEM_RELEASE));
        assert_eq!(free_guard_slots(), free, "the release gave every slot back");
        assert_eq!(virtual_protect(c, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD), Some(PAGE_READWRITE));
        assert!(is_guard_page_active(c));
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
        assert!(!is_guard_page_active(c));
        assert!(virtual_free_via(None, res, 0, MEM_RELEASE));
    }

    #[test]
    fn private_release_never_unmaps_a_mapped_view() {
        let _serial = guard_tests();
        let never = |_: FreeExtent, _: Retirement| unreachable!("refused before anything is retired");
        let base = virtual_alloc2(0, 3 * PAGE_SIZE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 0, 0, 0, PAGE_NOACCESS);
        assert_ne!(base, 0);
        let (mid, tail) = (base + PAGE_SIZE, base + 2 * PAGE_SIZE);
        let section = create_memfd_mapping(0, PAGE_SIZE as u32);
        assert_ne!(section, 0);
        let view = map_view_internal(
            section,
            mid,
            0,
            PAGE_SIZE,
            MEM_REPLACE_PLACEHOLDER,
            libc::PROT_READ | libc::PROT_WRITE,
            PAGE_READWRITE,
            false,
        ) as usize;
        assert_eq!(view, mid);
        poke(mid + 3, 0xC3);
        assert_eq!(virtual_query(base).allocation_base, base);
        assert_eq!(virtual_query(tail).allocation_base, tail, "the placeholder left after the view is an allocation of its own");

        set_alloc_base(tail, base);
        assert_eq!(virtual_free_with(base, 0, MEM_RELEASE, never), Err(ERROR_INVALID_PARAMETER), "an allocation booked across a view is refused whole");
        assert_eq!(virtual_free_with(base, 0, MEM_DECOMMIT, never), Err(ERROR_INVALID_PARAMETER));
        set_alloc_base(tail, tail);
        assert_eq!(virtual_free_with(mid, 0, MEM_RELEASE, never), Err(ERROR_INVALID_PARAMETER), "a view is not private memory");
        assert_eq!(virtual_free_with(mid, PAGE_SIZE, MEM_DECOMMIT, never), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(peek(mid + 3), 0xC3);

        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        assert_eq!(virtual_query(base).state, MEM_FREE);
        assert!(readable(mid), "releasing the fragment before the view left the view mapped");
        assert_eq!(peek(mid + 3), 0xC3);
        let mbi = virtual_query(mid);
        assert_eq!((mbi.mem_type, mbi.state, mbi.allocation_base, mbi.region_size), (MEM_MAPPED, MEM_COMMIT, mid, PAGE_SIZE));

        assert!(virtual_free_via(None, tail, 0, MEM_RELEASE));
        assert_eq!(peek(mid + 3), 0xC3, "releasing the fragment after the view left it too");
        assert_eq!(virtual_query(mid).mem_type, MEM_MAPPED);
        assert_eq!(unmap_view_internal(mid, 0), 1);
        assert!(handles::close(section));
    }

    #[test]
    fn mem_reset_on_a_mapped_view_is_refused() {
        let _serial = guard_tests();
        let section = create_memfd_mapping(0, PAGE_SIZE as u32);
        assert_ne!(section, 0);
        let view = map_view_internal(section, 0, 0, PAGE_SIZE, 0, libc::PROT_READ | libc::PROT_WRITE, PAGE_READWRITE, false) as usize;
        assert_ne!(view, 0);
        poke(view + 5, 0x77);
        assert_eq!(virtual_alloc2(view, PAGE_SIZE, MEM_RESET, 0, 0, 0, PAGE_READWRITE), 0);
        assert_eq!(last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(peek(view + 5), 0x77, "the refused reset left the view's bytes alone");
        assert_eq!(unmap_view_internal(view, 0), 1);
        assert!(handles::close(section));
    }

    #[test]
    fn failed_take_keeps_the_decommit_pending_so_a_recommit_still_zeroes() {
        let _serial = guard_tests();
        let base = committed();
        poke(base + 7, 0x5A);
        assert_eq!(unsafe { libc::mlock(base as *const c_void, SIZE) }, 0, "locked pages refuse MADV_DONTNEED");
        let before = TAKE_PAGES_FAILED.get();
        assert!(virtual_free_via(Some(defer), base, SIZE, MEM_DECOMMIT));
        assert_eq!(fire_deferred(), 1);
        assert!(TAKE_PAGES_FAILED.get() > before, "counted");
        assert_eq!(
            VMA_TABLE.read().unwrap().pending.get(&base).map(|p| (p.end, p.kind)),
            Some((base + SIZE, PendingKind::Decommit)),
            "the refused take stays pending"
        );
        recommit(base);
        assert_eq!(peek(base + 7), 0, "the recommit zeroed what the refused take left");
        assert!(VMA_TABLE.read().unwrap().pending.range(base..base + SIZE).next().is_none());
        assert_eq!(unsafe { libc::munlock(base as *const c_void, SIZE) }, 0);
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
    }

    #[test]
    fn guard_writer_waits_out_a_firing_fault_and_its_restore_never_lands_late() {
        let _serial = guard_tests();
        let c = guarded();
        let slot = armed_slot(c);
        assert!(slot.state.compare_exchange(GUARD_ARMED, GUARD_FIRING, Ordering::AcqRel, Ordering::Acquire).is_ok());
        let done = Arc::new(AtomicBool::new(false));
        let writer = {
            let done = done.clone();
            std::thread::spawn(move || {
                let old = virtual_protect(c, PAGE_SIZE, PAGE_READONLY);
                done.store(true, Ordering::Release);
                old
            })
        };
        for _ in 0..1000 {
            std::thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire), "the writer waits while the fault handler fires");
        assert_eq!(unsafe { libc::mprotect(c as *mut c_void, PAGE_SIZE, libc::PROT_READ | libc::PROT_WRITE) }, 0);
        slot.page.store(0, Ordering::Release);
        slot.state.store(GUARD_EMPTY, Ordering::Release);
        assert_eq!(writer.join().unwrap(), Some(PAGE_READWRITE | PAGE_GUARD));
        assert!(!is_guard_page_active(c));
        assert!(readable(c));
        assert!(!writable(c), "the fault's restore ran before the writer's protection, not over it");
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
    }

    #[test]
    fn guard_fault_waits_out_a_rearm_and_fires_the_new_guard() {
        let _serial = guard_tests();
        let c = guarded();
        let slot = armed_slot(c);
        assert!(slot.state.compare_exchange(GUARD_ARMED, GUARD_UPDATING, Ordering::AcqRel, Ordering::Acquire).is_ok());
        let done = Arc::new(AtomicBool::new(false));
        let fault = {
            let done = done.clone();
            std::thread::spawn(move || {
                let fired = try_handle_guard_page_fault(c + 9);
                done.store(true, Ordering::Release);
                fired
            })
        };
        for _ in 0..1000 {
            std::thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire), "the fault waits while a writer holds the slot");
        assert!(!readable(c), "nothing restored the page meanwhile");
        slot.restore_prot.store(PAGE_READONLY, Ordering::Release);
        slot.state.store(GUARD_ARMED, Ordering::Release);
        assert_eq!(fault.join().unwrap(), GuardFaultOutcome::GuardFired, "the re-armed guard fired");
        assert!(!is_guard_page_active(c), "a fired guard frees its slot");
        assert!(readable(c));
        assert!(!writable(c), "it restored the re-armed protection, not the stale one");
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
    }

    #[test]
    fn guard_fault_racing_a_rearm_never_loses_or_strands_the_guard() {
        let _serial = guard_tests();
        let c = guarded();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        for _ in 0..500 {
            if !is_guard_page_active(c) {
                assert!(virtual_protect(c, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD).is_some());
            }
            let fault = {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    try_handle_guard_page_fault(c)
                })
            };
            barrier.wait();
            assert!(virtual_protect(c, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD).is_some());
            let _ = fault.join().unwrap();
            assert_eq!(
                is_guard_page_active(c),
                !readable(c),
                "an armed slot means a no-access page and a free slot an accessible one"
            );
        }
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
        assert!(!is_guard_page_active(c));
    }

    #[test]
    fn concurrent_guard_faults_on_one_page_fire_once_and_retry_second() {
        let _serial = guard_tests();
        let c = guarded();
        let slot = armed_slot(c);
        assert!(slot.state.compare_exchange(GUARD_ARMED, GUARD_FIRING, Ordering::AcqRel, Ordering::Acquire).is_ok());
        let done = Arc::new(AtomicBool::new(false));
        let second = {
            let done = done.clone();
            std::thread::spawn(move || {
                let outcome = try_handle_guard_page_fault(c + 17);
                done.store(true, Ordering::Release);
                outcome
            })
        };
        for _ in 0..1000 {
            std::thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire), "the second fault waits while the first restores the page");
        assert_eq!(unsafe { libc::mprotect(c as *mut c_void, PAGE_SIZE, libc::PROT_READ | libc::PROT_WRITE) }, 0);
        slot.page.store(0, Ordering::Release);
        slot.state.store(GUARD_EMPTY, Ordering::Release);
        assert_eq!(second.join().unwrap(), GuardFaultOutcome::Retry, "the second fault retries, never an access violation");
        assert!(readable(c));

        assert!(virtual_protect(c, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD).is_some());
        assert_eq!(try_handle_guard_page_fault(c), GuardFaultOutcome::GuardFired, "the first fault fires the guard");
        assert!(!is_guard_page_active(c));
        assert!(readable(c));
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
    }

    #[test]
    fn guard_fault_racing_guard_removal_retries_instead_of_access_violation() {
        let _serial = guard_tests();
        let unrelated = fire_unrelated_guards(40);
        let c = guarded();
        let slot = armed_slot(c);
        let removal = claim_guard_slots(c, c + PAGE_SIZE, PAGE_READWRITE).expect("a removal claim");
        assert_eq!(slot.state.load(Ordering::Acquire), GUARD_UPDATING, "the writer holds the slot");
        let done = Arc::new(AtomicBool::new(false));
        let fault = {
            let done = done.clone();
            std::thread::spawn(move || {
                let outcome = try_handle_guard_page_fault(c + 3);
                done.store(true, Ordering::Release);
                outcome
            })
        };
        for _ in 0..1000 {
            std::thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire), "the fault waits while a writer holds the slot");
        assert_eq!(unsafe { libc::mprotect(c as *mut c_void, PAGE_SIZE, libc::PROT_READ | libc::PROT_WRITE) }, 0);
        removal.commit();
        assert_eq!(fault.join().unwrap(), GuardFaultOutcome::Retry, "the removed guard asks for a retry, not an access violation");
        assert!(!is_guard_page_active(c));
        assert!(readable(c));
        assert_eq!(
            try_handle_guard_page_fault(c),
            GuardFaultOutcome::NotGuard,
            "with no guard in flight a fault is a real one, even after many unrelated fires"
        );
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
        assert!(virtual_free_via(None, unrelated, 0, MEM_RELEASE));
    }

    fn placeholder_with_committed_middle() -> usize {
        let base = virtual_alloc2(0, 2 * ALLOC_GRANULARITY, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 0, 0, 0, PAGE_NOACCESS);
        assert_ne!(base, 0);
        assert_eq!(virtual_alloc2(base + PAGE_SIZE, 2 * PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), base + PAGE_SIZE);
        poke(base + PAGE_SIZE + 5, 0x6B);
        base
    }

    fn assert_split_rolled_back_then_release_whole(base: usize) {
        let mid = base + PAGE_SIZE;
        let tail = base + 3 * PAGE_SIZE;
        let last = base + 2 * ALLOC_GRANULARITY - PAGE_SIZE;
        assert_eq!(virtual_query(base).allocation_base, base);
        let m = virtual_query(mid);
        assert_eq!((m.allocation_base, m.state), (base, MEM_COMMIT), "the middle is back in the allocation");
        assert_eq!(peek(mid + 5), 0x6B, "rolled back: nothing was taken");
        assert_eq!(virtual_query(tail).allocation_base, base, "the split tail is back in the allocation");
        assert_eq!(virtual_query(last).allocation_base, base);
        assert!(VMA_TABLE.read().unwrap().pending.range(base..base + 2 * ALLOC_GRANULARITY).next().is_none());
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        for at in [base, mid, tail, last] {
            assert_eq!(virtual_query(at).state, MEM_FREE, "the release at the original base took {at:#x} too");
        }
    }

    #[test]
    fn dropped_placeholder_split_retirement_restores_the_split_tail() {
        let _serial = guard_tests();
        let base = placeholder_with_committed_middle();
        let before = fault_count("retirement_dropped");
        let ext = virtual_free_with(base + PAGE_SIZE, 2 * PAGE_SIZE, MEM_DECOMMIT | MEM_PRESERVE_PLACEHOLDER, |_ext, r| drop(r))
            .unwrap()
            .expect("committed placeholder decommit extent");
        assert_eq!((ext.start, ext.len, ext.kind), (base + PAGE_SIZE, 2 * PAGE_SIZE, PendingKind::Decommit));
        assert!(fault_count("retirement_dropped") > before);
        assert_split_rolled_back_then_release_whole(base);
    }

    #[test]
    fn unwound_placeholder_split_retirement_restores_the_split_tail() {
        let _serial = guard_tests();
        let base = placeholder_with_committed_middle();
        let unwound = std::panic::catch_unwind(|| {
            let _ = virtual_free_with(base + PAGE_SIZE, 2 * PAGE_SIZE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER, |_ext, _r| {
                panic!("retire callback unwinds before handoff")
            });
        });
        assert!(unwound.is_err());
        assert_split_rolled_back_then_release_whole(base);
    }

    #[test]
    fn placeholder_rollback_blocks_concurrent_tail_reuse() {
        let _serial = guard_tests();
        let base = virtual_alloc2(0, 3 * PAGE_SIZE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 0, 0, 0, PAGE_NOACCESS);
        assert_ne!(base, 0);
        let (mid, tail) = (base + PAGE_SIZE, base + 2 * PAGE_SIZE);
        assert_eq!(virtual_alloc2(mid, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE), mid);
        poke(mid + 5, 0x6B);

        let go = Arc::new(std::sync::Barrier::new(2));
        let reuser_waiting = Arc::new(std::sync::Barrier::new(2));
        let rolled_back = Arc::new(AtomicBool::new(false));
        let reuser = {
            let (go, reuser_waiting, rolled_back) = (go.clone(), reuser_waiting.clone(), rolled_back.clone());
            std::thread::spawn(move || {
                go.wait();
                let _g = install_test_gate(TestSite::FreeWaiting, reuser_waiting);
                let freed = virtual_free_with(tail, 0, MEM_RELEASE, |_ext, r| r.retired());
                let waited = rolled_back.load(Ordering::Acquire);
                let replacement = virtual_alloc2(tail, PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE);
                (freed, waited, replacement)
            })
        };

        let ext = virtual_free_with(mid, PAGE_SIZE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER, |_ext, r| {
            assert_eq!(virtual_query(tail).allocation_base, tail, "the split made the tail an allocation of its own");
            {
                let book = VMA_TABLE.read().unwrap();
                assert!(has_overlapping_retiring(&book.pending, tail, tail + PAGE_SIZE), "the split tail is gated");
                assert!(has_overlapping_retiring(&book.pending, base, mid), "the split head is gated");
            }
            go.wait();
            reuser_waiting.wait();
            rolled_back.store(true, Ordering::Release);
            drop(r);
        })
        .unwrap()
        .expect("committed placeholder decommit extent");
        assert_eq!((ext.start, ext.len), (mid, PAGE_SIZE));

        let (freed, waited, replacement) = reuser.join().unwrap();
        assert!(waited, "the tail release waited until the rollback finished");
        assert_eq!(freed, Err(ERROR_INVALID_ADDRESS), "after the rollback the tail is no allocation base to release");
        assert_eq!(replacement, 0, "nothing could be allocated over the restored tail");

        assert_eq!(virtual_query(tail).allocation_base, base, "the tail is back in the original allocation");
        let m = virtual_query(mid);
        assert_eq!((m.allocation_base, m.state), (base, MEM_COMMIT));
        assert_eq!(peek(mid + 5), 0x6B, "rolled back: nothing was taken");
        assert!(VMA_TABLE.read().unwrap().pending.range(base..base + 3 * PAGE_SIZE).next().is_none(), "no gate is left");
        assert!(virtual_free_via(None, base, 0, MEM_RELEASE));
        for at in [base, mid, tail] {
            assert_eq!(virtual_query(at).state, MEM_FREE, "the release at the original base took {at:#x} too");
        }
    }

    #[test]
    fn second_fault_after_guard_slot_cleared_retries_once_then_falls_through() {
        let _serial = guard_tests();
        let c = guarded();
        assert_eq!(try_handle_guard_page_fault(c + 1), GuardFaultOutcome::GuardFired, "thread A fires the guard");
        assert!(!is_guard_page_active(c), "the fired guard's slot is free");
        assert!(readable(c));
        let late = move || {
            std::thread::spawn(move || (try_handle_guard_page_fault(c + 9), try_handle_guard_page_fault(c + 9)))
                .join()
                .unwrap()
        };
        assert_eq!(
            late(),
            (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard),
            "a fault that raced the cleared slot retries once, then is a real one"
        );
        assert_eq!(late(), (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard), "each thread gets its own one retry");
        assert_eq!(virtual_protect(c, PAGE_SIZE, PAGE_NOACCESS), Some(PAGE_READWRITE | PAGE_GUARD));
        assert_eq!(late().0, GuardFaultOutcome::NotGuard, "sealing the page dropped its recent fire");
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
    }

    #[test]
    fn guard_fault_returns_not_guard_and_counts_when_mprotect_fails() {
        let _serial = guard_tests();
        let unrelated = fire_unrelated_guards(40);
        let c = guarded();
        let before = fault_count("guard_mprotect_failed");
        FORCE_GUARD_MPROTECT_FAIL.store(true, Ordering::Release);
        let outcome = try_handle_guard_page_fault(c);
        FORCE_GUARD_MPROTECT_FAIL.store(false, Ordering::Release);
        assert_eq!(outcome, GuardFaultOutcome::NotGuard, "a guard whose restore failed did not fire");
        assert!(fault_count("guard_mprotect_failed") > before, "counted");
        assert!(!is_guard_page_active(c), "the slot is freed");
        assert!(!readable(c), "the page stayed without access");
        let late = std::thread::spawn(move || try_handle_guard_page_fault(c)).join().unwrap();
        assert_eq!(late, GuardFaultOutcome::NotGuard, "a failed restore books no fire to retry on, even after many unrelated fires");
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
        assert!(virtual_free_via(None, unrelated, 0, MEM_RELEASE));
    }

    /// Arms and fires `n` guard pages unrelated to any other test page; the region to release.
    fn fire_unrelated_guards(n: usize) -> usize {
        let region = virtual_alloc2(0, n * PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE | PAGE_GUARD);
        assert_ne!(region, 0);
        for i in 0..n {
            assert_eq!(try_handle_guard_page_fault(region + i * PAGE_SIZE), GuardFaultOutcome::GuardFired);
        }
        region
    }

    #[test]
    fn rearm_invalidates_old_fire_before_publishing_guard_armed() {
        let _serial = guard_tests();
        let c = guarded();
        assert_eq!(try_handle_guard_page_fault(c), GuardFaultOutcome::GuardFired, "the old fire");
        let gate = Arc::new(std::sync::Barrier::new(2));
        let rearm = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                let _g = install_test_gate(TestSite::GuardArmed, gate);
                virtual_protect(c, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD)
            })
        };
        gate.wait();
        assert!(is_guard_page_active(c), "the rearm published GUARD_ARMED and is parked inside commit");
        let fired = std::thread::spawn(move || try_handle_guard_page_fault(c)).join().unwrap();
        assert_eq!(fired, GuardFaultOutcome::GuardFired, "a second thread fires the newly armed guard");
        gate.wait();
        assert!(rearm.join().unwrap().is_some());
        let late = std::thread::spawn(move || try_handle_guard_page_fault(c + 5)).join().unwrap();
        assert_eq!(late, GuardFaultOutcome::Retry, "the rearm's commit did not erase the new fire");
        assert!(readable(c));
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
    }

    /// A late-fault thread that takes one fault on `at` per `step` pair: wait, fault, wait.
    fn late_fault_thread(
        at: usize,
        step: Arc<std::sync::Barrier>,
    ) -> std::thread::JoinHandle<(GuardFaultOutcome, GuardFaultOutcome)> {
        std::thread::spawn(move || {
            let fault = || {
                step.wait();
                let outcome = try_handle_guard_page_fault(at);
                step.wait();
                outcome
            };
            (fault(), fault())
        })
    }

    #[test]
    fn concurrent_late_faults_keep_independent_retry_state() {
        let _serial = guard_tests();
        let c = guarded();
        assert_eq!(try_handle_guard_page_fault(c), GuardFaultOutcome::GuardFired);

        let (step1, step2) = (Arc::new(std::sync::Barrier::new(2)), Arc::new(std::sync::Barrier::new(2)));
        let first = late_fault_thread(c + 1, step1.clone());
        let second = late_fault_thread(c + 2, step2.clone());

        step1.wait();
        step1.wait();
        step2.wait();
        step2.wait();
        step1.wait();
        step1.wait();
        step2.wait();
        step2.wait();

        let (first, second) = (first.join().unwrap(), second.join().unwrap());
        assert_eq!(first, (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard));
        assert_eq!(second, (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard));
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
    }

    #[test]
    fn delayed_late_fault_still_retries_after_ring_wraps_with_unrelated_fires() {
        let _serial = guard_tests();
        let c = guarded();
        assert_eq!(try_handle_guard_page_fault(c), GuardFaultOutcome::GuardFired);
        let unrelated = fire_unrelated_guards(40);
        let delayed = std::thread::spawn(move || (try_handle_guard_page_fault(c + 3), try_handle_guard_page_fault(c + 3)))
            .join()
            .unwrap();
        assert_eq!(
            delayed,
            (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard),
            "a fire evicted by 40 unrelated fires still earns one retry, then the fault is a real one"
        );
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
        assert!(virtual_free_via(None, unrelated, 0, MEM_RELEASE));
    }

    #[test]
    fn never_guarded_page_returns_not_guard_even_after_many_unrelated_fires() {
        let _serial = guard_tests();
        let unrelated = fire_unrelated_guards(40);
        let c = committed();
        let first = std::thread::spawn(move || try_handle_guard_page_fault(c + 7)).join().unwrap();
        assert_eq!(first, GuardFaultOutcome::NotGuard, "a page that never had a guard is a real fault on the first attempt");
        assert!(virtual_free_via(None, c, 0, MEM_RELEASE));
        assert!(virtual_free_via(None, unrelated, 0, MEM_RELEASE));
    }

    #[test]
    fn unrelated_guard_fire_between_attempts_does_not_grant_extra_retry() {
        let _serial = guard_tests();
        let c = guarded();
        let q = guarded();
        assert_eq!(try_handle_guard_page_fault(c), GuardFaultOutcome::GuardFired);
        let unrelated = fire_unrelated_guards(40);
        let step = Arc::new(std::sync::Barrier::new(2));
        let late = late_fault_thread(c + 3, step.clone());
        step.wait();
        step.wait();
        assert_eq!(try_handle_guard_page_fault(q), GuardFaultOutcome::GuardFired, "an unrelated guard fires between the attempts");
        step.wait();
        step.wait();
        assert_eq!(
            late.join().unwrap(),
            (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard),
            "the retry is tied to the fire of c, so an unrelated fire grants no second one"
        );
        for at in [c, q, unrelated] {
            assert!(virtual_free_via(None, at, 0, MEM_RELEASE));
        }
    }

    #[test]
    fn removing_outer_guards_to_readwrite_preserves_middle_pages_fire_record() {
        let _serial = guard_tests();
        let p0 = virtual_alloc2(0, 3 * PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE | PAGE_GUARD);
        assert_ne!(p0, 0);
        let (p1, p2) = (p0 + PAGE_SIZE, p0 + 2 * PAGE_SIZE);
        assert_eq!(try_handle_guard_page_fault(p1), GuardFaultOutcome::GuardFired, "the middle guard fires");
        assert!(is_guard_page_active(p0) && !is_guard_page_active(p1) && is_guard_page_active(p2));
        assert!(virtual_protect(p0, 3 * PAGE_SIZE, PAGE_READWRITE).is_some());
        assert!(!is_guard_page_active(p0) && !is_guard_page_active(p2));
        assert!(readable(p0) && readable(p1) && readable(p2));
        let delayed = std::thread::spawn(move || try_handle_guard_page_fault(p1 + 5)).join().unwrap();
        assert_eq!(delayed, GuardFaultOutcome::Retry, "removing the outer guards kept the middle page's fire");
        assert!(virtual_free_via(None, p0, 0, MEM_RELEASE));
    }

    #[test]
    fn independent_retry_state_across_thread_lifetimes() {
        let _serial = guard_tests();
        let a = guarded();
        assert_eq!(try_handle_guard_page_fault(a), GuardFaultOutcome::GuardFired);
        let fire_a = lookup_history(a).expect("an armed page has history").load(Ordering::Acquire);

        for _ in 0..80 {
            let outcome = std::thread::spawn(move || (try_handle_guard_page_fault(a + 3), try_handle_guard_page_fault(a + 3)))
                .join()
                .unwrap();
            assert_eq!(outcome, (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard));
        }
        assert_eq!(lookup_history(a).unwrap().load(Ordering::Acquire), fire_a, "A's fire is still current");

        let b = guarded();
        assert_eq!(try_handle_guard_page_fault(b), GuardFaultOutcome::GuardFired);
        let on_b = std::thread::spawn(move || (try_handle_guard_page_fault(b + 5), try_handle_guard_page_fault(b + 5)))
            .join()
            .unwrap();
        let on_a = std::thread::spawn(move || (try_handle_guard_page_fault(a + 5), try_handle_guard_page_fault(a + 5)))
            .join()
            .unwrap();
        assert_eq!(on_b, (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard));
        assert_eq!(on_a, (GuardFaultOutcome::Retry, GuardFaultOutcome::NotGuard));

        assert!(virtual_free_via(None, a, 0, MEM_RELEASE));
        assert!(virtual_free_via(None, b, 0, MEM_RELEASE));
    }

    #[test]
    fn guard_history_storage_grows_linearly_and_ignores_refused_requests() {
        let _serial = guard_tests();
        const PAGES: usize = 4096;
        let region = virtual_alloc2(0, PAGES * PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE);
        assert_ne!(region, 0);
        let before = guard_history_retained_bytes();
        for i in 0..PAGES {
            let p = region + i * PAGE_SIZE;
            assert_eq!(virtual_protect(p, PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD), Some(PAGE_READWRITE));
            assert_eq!(virtual_protect(p, PAGE_SIZE, PAGE_READWRITE), Some(PAGE_READWRITE | PAGE_GUARD));
            assert!(lookup_history(p).is_some(), "an armed page has history");
        }
        let grown = guard_history_retained_bytes() - before;
        assert!(grown < 512 * 1024, "{PAGES} pages one at a time retained {grown} bytes");

        let res = virtual_alloc2(0, PAGES * PAGE_SIZE, MEM_RESERVE, 0, 0, 0, PAGE_NOACCESS);
        assert_ne!(res, 0);
        assert!(virtual_free_via(None, region, 0, MEM_RELEASE));
        let refused = (0..PAGES)
            .map(|i| res + i * PAGE_SIZE)
            .find(|&p| lookup_history(p).is_none())
            .expect("a page never armed before");
        let free = free_guard_slots();
        assert!(free > 0);
        let filler = virtual_alloc2(0, free * PAGE_SIZE, MEM_RESERVE | MEM_COMMIT, 0, 0, 0, PAGE_READWRITE | PAGE_GUARD);
        assert_ne!(filler, 0);
        assert_eq!(free_guard_slots(), 0);
        let bytes_at_full = guard_history_retained_bytes();
        assert_eq!(virtual_alloc2(refused, PAGE_SIZE, MEM_COMMIT, 0, 0, 0, PAGE_READWRITE | PAGE_GUARD), 0);
        assert_eq!(last_error(), ERROR_NOT_ENOUGH_MEMORY);
        assert!(virtual_free_via(None, filler, 0, MEM_RELEASE));
        assert_eq!(free_guard_slots(), free, "the release gave every slot back");
        assert_eq!(guard_history_retained_bytes(), bytes_at_full, "the refused arm grew no history");
        assert!(lookup_history(refused).is_none(), "the refused page was never registered");
        assert!(virtual_free_via(None, res, 0, MEM_RELEASE));
    }
}
