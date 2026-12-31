use super::*;
use vesuvite_loader::linux::mmap::ImageRun;
use vesuvite_loader::linux::signal::GuardFaultOutcome;
use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicU64};

static GUARD_MPROTECT_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "guard_mprotect_failed")
    .what("guard-page restore mprotect failures");

#[cfg(test)]
pub(super) static FORCE_GUARD_MPROTECT_FAIL: AtomicBool = AtomicBool::new(false);

const HISTORY_BUCKETS: usize = 64;
const HISTORY_CHUNK_CAP: usize = 32;
const FORGET_BY_PAGE_MAX: usize = 1024;

/// An append-only run of history entries `(page, seq of its last fire)`, 0 meaning none since it was armed, sealed or its restore failed; entries below `len` never move or change page, and chunks are never freed.
struct HistoryChunk {
    len: AtomicUsize,
    entries: [(AtomicUsize, AtomicU64); HISTORY_CHUNK_CAP],
    next: AtomicPtr<HistoryChunk>,
}

/// The writer's side of the history: each bucket's last chunk, and how many chunks were ever allocated.
struct HistoryWriterState {
    tails: [Option<&'static HistoryChunk>; HISTORY_BUCKETS],
    chunks: usize,
}

/// Every page ever armed as a guard, hashed by page into chains of `HistoryChunk`s, so storage grows by one entry per page.
static GUARD_HISTORY_BUCKETS: [AtomicPtr<HistoryChunk>; HISTORY_BUCKETS] =
    [const { AtomicPtr::new(ptr::null_mut()) }; HISTORY_BUCKETS];
static GUARD_HISTORY_LOCK: Mutex<HistoryWriterState> = Mutex::new(HistoryWriterState {
    tails: [None; HISTORY_BUCKETS],
    chunks: 0,
});
static GUARD_FIRE_SEQ: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static LAST_GUARD_RETRY: Cell<(usize, u64)> = const { Cell::new((0, 0)) };
}

struct HeldSlot {
    idx: usize,
    page: usize,
    prev_restore: Option<u32>,
}

/// Guard slots a writer holds in `GUARD_UPDATING` across its `mprotect`, so the fault handler can neither fire them early nor restore stale protection over the writer's; `commit` or `abort` lets them go, and a drop aborts.
pub(super) struct GuardClaim {
    held: Vec<HeldSlot>,
    restore: Option<u32>,
    sealed: Option<(usize, usize)>,
}

impl GuardClaim {
    /// Arms every held page with the claimed protection, or clears them when the claim was not for `PAGE_GUARD`; first forgets the fires of a range left without access, else of only the held pages, so neither a newly armed guard's fire nor an unheld page's fire is ever forgotten.
    pub(super) fn commit(mut self) {
        match self.sealed {
            Some((start, end)) => forget_range(start, end),
            None => self.held.iter().for_each(|h| forget_page(h.page)),
        }
        for h in self.held.drain(..) {
            let slot = &GUARD_PAGES[h.idx];
            match self.restore {
                Some(restore) => {
                    slot.restore_prot.store(restore, Ordering::Release);
                    slot.state.store(GUARD_ARMED, Ordering::Release);
                }
                None => {
                    slot.page.store(0, Ordering::Release);
                    slot.state.store(GUARD_EMPTY, Ordering::Release);
                }
            }
        }
        #[cfg(test)]
        test_gate_pause(TestSite::GuardArmed);
    }

    /// Puts every held slot back as it was before the claim.
    pub(super) fn abort(mut self) {
        self.release_held();
    }

    /// The pages whose armed guard this claim took over, with the protection each would have restored.
    pub(super) fn taken_guards(&self) -> Vec<(usize, u32)> {
        self.held
            .iter()
            .filter_map(|h| h.prev_restore.map(|r| (h.page, r)))
            .collect()
    }

    fn release_held(&mut self) {
        for h in self.held.drain(..) {
            let slot = &GUARD_PAGES[h.idx];
            match h.prev_restore {
                Some(restore) => {
                    slot.restore_prot.store(restore, Ordering::Release);
                    slot.state.store(GUARD_ARMED, Ordering::Release);
                }
                None => {
                    slot.page.store(0, Ordering::Release);
                    slot.state.store(GUARD_EMPTY, Ordering::Release);
                }
            }
        }
    }
}

impl Drop for GuardClaim {
    fn drop(&mut self) {
        self.release_held();
    }
}

/// Moves an armed slot for `page` into `GUARD_UPDATING`, first waiting out a fault handler that is firing it (a fired guard is gone); its restore protection, or `None` if no armed guard is left.
fn hold_armed_slot(slot: &GuardSlot, page: usize) -> Option<u32> {
    loop {
        match slot
            .state
            .compare_exchange(GUARD_ARMED, GUARD_UPDATING, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                if slot.page.load(Ordering::Acquire) == page {
                    return Some(slot.restore_prot.load(Ordering::Acquire));
                }
                slot.state.store(GUARD_ARMED, Ordering::Release);
                return None;
            }
            Err(GUARD_FIRING) => {
                while slot.state.load(Ordering::Acquire) == GUARD_FIRING {
                    std::hint::spin_loop();
                    std::thread::yield_now();
                }
                if slot.page.load(Ordering::Acquire) != page {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
}

/// Holds the guard slots of `[start, end)` for a protection change to `protect`, all or nothing: every armed slot there, plus a fresh slot for each page when `protect` has PAGE_GUARD; `None` when arming needs more slots than are free. Callers hold the `VMA_TABLE` write guard, so the fault handler is the only other party touching slots.
pub(super) fn claim_guard_slots(start: usize, end: usize, protect: u32) -> Option<GuardClaim> {
    let is_guard = (protect & PAGE_GUARD) != 0;
    let start_page = page_down(start);
    let mut claim = GuardClaim {
        held: Vec::new(),
        restore: is_guard.then_some(protect & !PAGE_GUARD),
        sealed: (win_prot_to_posix(protect) == libc::PROT_NONE).then_some((start_page, end)),
    };
    if is_guard && end.saturating_sub(start_page).div_ceil(PAGE_SIZE) > MAX_GUARD_PAGES {
        return None;
    }
    for (idx, slot) in GUARD_PAGES.iter().enumerate() {
        let p = slot.page.load(Ordering::Acquire);
        if p == 0 || p < start_page || p >= end {
            continue;
        }
        if let Some(restore) = hold_armed_slot(slot, p) {
            claim.held.push(HeldSlot {
                idx,
                page: p,
                prev_restore: Some(restore),
            });
        }
    }
    if !is_guard {
        return Some(claim);
    }
    let mut page = start_page;
    while page < end {
        if !claim.held.iter().any(|h| h.page == page) {
            let fresh = GUARD_PAGES.iter().enumerate().find(|(_, slot)| {
                slot.state
                    .compare_exchange(GUARD_EMPTY, GUARD_UPDATING, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            });
            let (idx, slot) = fresh?;
            slot.page.store(page, Ordering::Release);
            claim.held.push(HeldSlot {
                idx,
                page,
                prev_restore: None,
            });
        }
        page = page.saturating_add(PAGE_SIZE);
    }
    ensure_history_pages(claim.held.iter().map(|h| h.page));
    Some(claim)
}

/// Arms (PAGE_GUARD in `protect`) or clears the guard slots of `[start, end)` whose pages already carry that protection, all or nothing; false when arming needs more slots than are free.
pub(super) fn update_guard_pages(start: usize, end: usize, protect: u32) -> bool {
    match claim_guard_slots(start, end, protect) {
        Some(claim) => {
            claim.commit();
            true
        }
        None => false,
    }
}

/// Clears the guard slots of `[start, end)` and gives back the guards it took, for `restore_guards`.
pub(super) fn take_guards_in_range(start: usize, end: usize) -> Vec<(usize, u32)> {
    let claim = claim_guard_slots(start, end, 0)
        .expect("a claim that arms nothing needs no free slot");
    let taken = claim.taken_guards();
    claim.commit();
    taken
}

/// Puts the guard slots of `[start, end)` back to `saved` (from `take_guards_in_range`); false, counted, if a slot was lost meanwhile.
pub(super) fn restore_guards(start: usize, end: usize, saved: &[(usize, u32)]) -> bool {
    update_guard_pages(start, end, 0);
    let mut ok = true;
    for &(page, restore_prot) in saved {
        ok &= update_guard_pages(page, page.saturating_add(PAGE_SIZE), restore_prot | PAGE_GUARD);
    }
    if !ok && count_fault(&GUARD_SLOTS_FULL) {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            end = format_args!("{end:#x}"),
            "VmaBook: a guard page could not be put back: every guard slot is in use (counted)"
        );
    }
    ok
}

pub(super) fn is_guard_page_active(page: usize) -> bool {
    GUARD_PAGES.iter().any(|slot| {
        slot.page.load(Ordering::Acquire) == page && slot.state.load(Ordering::Acquire) == GUARD_ARMED
    })
}

pub(super) fn page_down(addr: usize) -> usize {
    addr & !(PAGE_SIZE - 1)
}

pub(super) fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val.saturating_add(align - 1)) & !(align - 1)
}

pub fn win_prot_to_posix(prot: u32) -> libc::c_int {
    if (prot & PAGE_GUARD) != 0 {
        return libc::PROT_NONE;
    }
    match prot & 0xFF {
        PAGE_NOACCESS | 0 => libc::PROT_NONE,
        PAGE_READONLY => libc::PROT_READ,
        PAGE_READWRITE | PAGE_WRITECOPY => libc::PROT_READ | libc::PROT_WRITE,
        PAGE_EXECUTE => libc::PROT_EXEC,
        PAGE_EXECUTE_READ => libc::PROT_READ | libc::PROT_EXEC,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => {
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
        }
        _ => libc::PROT_READ | libc::PROT_WRITE,
    }
}

pub(super) fn file_map_access_to_prot(access: u32) -> (libc::c_int, u32) {
    let write = (access & FILE_MAP_WRITE) != 0;
    let exec = (access & FILE_MAP_EXECUTE) != 0;
    let read = (access & FILE_MAP_READ) != 0 || write;
    match (read, write, exec) {
        (_, true, true) => (
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            PAGE_EXECUTE_READWRITE,
        ),
        (_, true, false) => (libc::PROT_READ | libc::PROT_WRITE, PAGE_READWRITE),
        (_, false, true) => (libc::PROT_READ | libc::PROT_EXEC, PAGE_EXECUTE_READ),
        (true, false, false) => (libc::PROT_READ, PAGE_READONLY),
        (false, false, false) => (libc::PROT_READ | libc::PROT_WRITE, PAGE_READWRITE),
    }
}

pub(super) fn find_vma_entry<'a>(table: &'a BTreeMap<usize, VmaEntry>, addr: usize) -> Option<&'a VmaEntry> {
    let (_, entry) = table.range(..=addr).next_back()?;
    if addr < entry.base.saturating_add(entry.len) {
        Some(entry)
    } else {
        None
    }
}

pub(super) fn update_vma_range(
    table: &mut BTreeMap<usize, VmaEntry>,
    start: usize,
    end: usize,
    new_state: Option<u32>,
    new_protect: u32,
) -> Option<u32> {
    let keys: Vec<usize> = table
        .range(..end)
        .filter(|(_, v)| v.base.saturating_add(v.len) > start)
        .map(|(&k, _)| k)
        .collect();
    if keys.is_empty() {
        return None;
    }

    let mut first_old_protect = None;
    for key in keys {
        let Some(v) = table.remove(&key) else {
            continue;
        };
        let v_end = v.base.saturating_add(v.len);
        let ov_start = start.max(v.base);
        let ov_end = end.min(v_end);
        if first_old_protect.is_none() {
            first_old_protect = Some(v.protect);
        }
        if v.base < ov_start {
            table.insert(
                v.base,
                VmaEntry {
                    base: v.base,
                    len: ov_start - v.base,
                    ..v
                },
            );
        }
        table.insert(
            ov_start,
            VmaEntry {
                base: ov_start,
                len: ov_end - ov_start,
                state: new_state.unwrap_or(v.state),
                protect: new_protect,
                ..v
            },
        );
        if ov_end < v_end {
            table.insert(
                ov_end,
                VmaEntry {
                    base: ov_end,
                    len: v_end - ov_end,
                    ..v
                },
            );
        }
    }
    first_old_protect
}

fn split_entry_at(table: &mut BTreeMap<usize, VmaEntry>, at: usize) {
    let Some((&key, v)) = table.range(..at).next_back() else {
        return;
    };
    let v_end = v.base.saturating_add(v.len);
    if at >= v_end {
        return;
    }
    let tail = VmaEntry {
        base: at,
        len: v_end - at,
        ..v.clone()
    };
    if let Some(head) = table.get_mut(&key) {
        head.len = at - head.base;
    }
    table.insert(at, tail);
}

/// The trailing fragment `[at, to)` that a placeholder split moved from allocation `old` to one of its own at `at`.
pub(super) struct SplitTail {
    old: usize,
    at: usize,
    to: usize,
}

impl SplitTail {
    pub(super) const NONE: SplitTail = SplitTail { old: 0, at: 0, to: 0 };

    /// The allocation the split cut, `[old, to)`; empty for `NONE`.
    pub(super) fn cut_span(&self) -> (usize, usize) {
        (self.old, self.to)
    }

    /// Puts the fragment back in the allocation it was split from, leaving alone any part rebased again since.
    pub(super) fn undo(&self, table: &mut BTreeMap<usize, VmaEntry>) {
        for (_, v) in table.range_mut(self.at..self.to) {
            if v.alloc_base == self.at {
                v.alloc_base = self.old;
            }
        }
    }
}

/// Splits a placeholder as Windows does: `[start, end)` becomes an allocation of its own at `start`, and what followed it in the same allocation one of its own at `end`; the moved tail, for undoing the split, or `None`, with nothing changed, if `[start, end)` meets more than one allocation.
pub(super) fn split_allocation(table: &mut BTreeMap<usize, VmaEntry>, start: usize, end: usize) -> Option<SplitTail> {
    if start >= end {
        return Some(SplitTail::NONE);
    }
    let mut met = table
        .range(..end)
        .rev()
        .take_while(|(_, v)| v.base.saturating_add(v.len) > start)
        .map(|(_, v)| v.alloc_base);
    let Some(old) = met.next() else {
        return Some(SplitTail::NONE);
    };
    if met.any(|ab| ab != old) {
        return None;
    }
    split_entry_at(table, start);
    split_entry_at(table, end);
    for (_, v) in table.range_mut(start..end) {
        v.alloc_base = start;
    }
    let mut cur = end;
    while let Some(v) = table.get_mut(&cur)
        && v.alloc_base == old
    {
        v.alloc_base = end;
        cur = v.base.saturating_add(v.len);
    }
    Some(SplitTail { old, at: end, to: cur })
}

/// The allocation `[alloc_base, to)` a split of `[start, end)` would cut: the base of the entry at `start`, through the end of that allocation's run from `end`; `None` if nothing is booked at `start`.
pub(super) fn split_run(table: &BTreeMap<usize, VmaEntry>, start: usize, end: usize) -> Option<(usize, usize)> {
    let old = find_vma_entry(table, start)?.alloc_base;
    let mut cur = end;
    while let Some(v) = find_vma_entry(table, cur)
        && v.alloc_base == old
    {
        cur = v.base.saturating_add(v.len);
    }
    Some((old.min(start), cur))
}

pub(super) fn posix_to_win_prot(prot: libc::c_int) -> u32 {
    let r = prot & libc::PROT_READ != 0;
    let w = prot & libc::PROT_WRITE != 0;
    let x = prot & libc::PROT_EXEC != 0;
    match (x, w, r) {
        (true, true, _) => PAGE_EXECUTE_READWRITE,
        (true, false, true) => PAGE_EXECUTE_READ,
        (true, false, false) => PAGE_EXECUTE,
        (false, true, _) => PAGE_READWRITE,
        (false, false, true) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

/// The loader's image observer: books each protection run of a PE image mapped at `base` as committed `MEM_IMAGE`.
pub(super) fn image_mapped(base: usize, len: usize, runs: &[ImageRun]) {
    let Some(end) = base.checked_add(len) else {
        vesuvite_core::invariant_failed!("vmem", "image_range_overflows", "image {base:#x} len {len:#x}");
        return;
    };
    let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    if let Some((_, v)) = book.range(..end).next_back()
        && v.base.saturating_add(v.len) > base
    {
        vesuvite_core::invariant_failed!(
            "vmem",
            "image_overlaps_book",
            "image {base:#x}..{end:#x} meets booked {:#x}+{:#x}; left unbooked",
            v.base,
            v.len
        );
        return;
    }
    for run in runs {
        if run.len == 0 {
            continue;
        }
        if run.offset >= len || run.len > len - run.offset {
            vesuvite_core::invariant_failed!(
                "vmem",
                "image_run_out_of_range",
                "image {base:#x} len {len:#x} run {:#x}+{:#x}",
                run.offset,
                run.len
            );
            continue;
        }
        let at = base + run.offset;
        book.insert(
            at,
            VmaEntry {
                base: at,
                len: run.len,
                state: MEM_COMMIT,
                mem_type: MEM_IMAGE,
                protect: posix_to_win_prot(run.prot),
                alloc_base: base,
                alloc_protect: PAGE_EXECUTE_WRITECOPY,
            },
        );
    }
}

/// The loader's image observer: drops every booked `MEM_IMAGE` run of the image at `base`, and its guard slots.
pub(super) fn image_unmapped(base: usize, len: usize) {
    let end = base.saturating_add(len);
    let mut book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<usize> = book
        .range(base..end)
        .filter(|(_, v)| v.alloc_base == base && v.mem_type == MEM_IMAGE)
        .map(|(&k, _)| k)
        .collect();
    for k in keys {
        book.remove(&k);
    }
    update_guard_pages(base, end, 0);
}

pub fn query_vma(addr: usize) -> Option<(usize, usize, u32, u32)> {
    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let entry = find_vma_entry(&table, addr)?;
    Some((entry.base, entry.len, entry.state, entry.protect))
}

fn restore_guarded_page(page: usize, restore: u32) -> libc::c_int {
    #[cfg(test)]
    if FORCE_GUARD_MPROTECT_FAIL.load(Ordering::Acquire) {
        return -1;
    }
    let errno = unsafe { libc::__errno_location() };
    let saved = unsafe { *errno };
    let rc = unsafe { libc::mprotect(page as *mut c_void, PAGE_SIZE, win_prot_to_posix(restore)) };
    unsafe { *errno = saved };
    rc
}

fn history_bucket(page: usize) -> usize {
    (page >> 12) & (HISTORY_BUCKETS - 1)
}

/// The published chunks of `bucket`, oldest first. Async-signal-safe.
fn history_chunks(bucket: usize) -> impl Iterator<Item = &'static HistoryChunk> {
    let first = GUARD_HISTORY_BUCKETS[bucket].load(Ordering::Acquire);
    std::iter::successors(unsafe { first.as_ref() }, |chunk| unsafe {
        chunk.next.load(Ordering::Acquire).as_ref()
    })
}

/// The published entries of `chunk`. Async-signal-safe.
fn chunk_entries(chunk: &'static HistoryChunk) -> &'static [(AtomicUsize, AtomicU64)] {
    &chunk.entries[..chunk.len.load(Ordering::Acquire)]
}

/// Gives every page in `pages` a history entry, appending only the missing ones; called once the guard slots are held, so a refused arm never grows the history. Normal thread context only.
fn ensure_history_pages(pages: impl IntoIterator<Item = usize>) {
    let mut writer = GUARD_HISTORY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for page in pages {
        if lookup_history(page).is_some() {
            continue;
        }
        let bucket = history_bucket(page);
        let tail = writer.tails[bucket];
        if let Some(tail) = tail.filter(|t| t.len.load(Ordering::Relaxed) < HISTORY_CHUNK_CAP) {
            let idx = tail.len.load(Ordering::Relaxed);
            tail.entries[idx].0.store(page, Ordering::Relaxed);
            tail.entries[idx].1.store(0, Ordering::Relaxed);
            tail.len.store(idx + 1, Ordering::Release);
            continue;
        }
        let chunk: &'static HistoryChunk = Box::leak(Box::new(HistoryChunk {
            len: AtomicUsize::new(1),
            entries: [const { (AtomicUsize::new(0), AtomicU64::new(0)) }; HISTORY_CHUNK_CAP],
            next: AtomicPtr::new(ptr::null_mut()),
        }));
        chunk.entries[0].0.store(page, Ordering::Relaxed);
        let link = match tail {
            Some(tail) => &tail.next,
            None => &GUARD_HISTORY_BUCKETS[bucket],
        };
        link.store(ptr::from_ref(chunk).cast_mut(), Ordering::Release);
        writer.tails[bucket] = Some(chunk);
        writer.chunks += 1;
    }
}

/// Bytes the history holds, which grows with the pages ever armed.
#[cfg(test)]
pub(super) fn guard_history_retained_bytes() -> usize {
    GUARD_HISTORY_LOCK.lock().unwrap_or_else(|e| e.into_inner()).chunks * size_of::<HistoryChunk>()
}

/// The last-fire seq of `page`, `None` if it was never armed. Async-signal-safe.
pub(super) fn lookup_history(page: usize) -> Option<&'static AtomicU64> {
    history_chunks(history_bucket(page))
        .flat_map(chunk_entries)
        .find(|e| e.0.load(Ordering::Relaxed) == page)
        .map(|e| &e.1)
}

/// Books a fire of `page` before its slot is freed. Async-signal-safe.
fn note_fired(page: usize) {
    let seq = GUARD_FIRE_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    if let Some(slot) = lookup_history(page) {
        slot.store(seq, Ordering::Release);
    }
}

/// Drops the fire of `page`: a fault there is judged against its protection, not a fire. Async-signal-safe.
fn forget_page(page: usize) {
    if let Some(slot) = lookup_history(page) {
        slot.store(0, Ordering::Release);
    }
}

/// Drops the fires of every page in `[start, end)`: page by page for a small range, else by one sweep of the whole history. Async-signal-safe.
fn forget_range(start: usize, end: usize) {
    if end.saturating_sub(start) / PAGE_SIZE <= FORGET_BY_PAGE_MAX {
        let mut page = page_down(start);
        while page < end {
            forget_page(page);
            page = page.saturating_add(PAGE_SIZE);
        }
        return;
    }
    for bucket in 0..HISTORY_BUCKETS {
        for e in history_chunks(bucket).flat_map(chunk_entries) {
            if (start..end).contains(&e.0.load(Ordering::Relaxed)) {
                e.1.store(0, Ordering::Release);
            }
        }
    }
}

/// A fault on `page` that found no guard in flight: retried once per thread per fire via signal-safe native TLS when `page` has a live fire; else a real one. Async-signal-safe.
fn retry_after_fire(page: usize) -> GuardFaultOutcome {
    let Some(slot) = lookup_history(page) else {
        return GuardFaultOutcome::NotGuard;
    };
    let seq = slot.load(Ordering::Acquire);
    if seq == 0 {
        return GuardFaultOutcome::NotGuard;
    }
    let fresh = LAST_GUARD_RETRY
        .try_with(|cell| {
            let prev = cell.get();
            if prev == (page, seq) {
                false
            } else {
                cell.set((page, seq));
                true
            }
        })
        .unwrap_or(false);
    if fresh {
        GuardFaultOutcome::Retry
    } else {
        GuardFaultOutcome::NotGuard
    }
}

/// The SIGSEGV guard hook: fires the armed guard of the faulting page (restores its protection, books the fire, then frees the slot), or asks for a retry when another thread fired it or a writer changed it meanwhile. Async-signal-safe: atomics, a walk of the append-only history chunks, const native TLS and `mprotect` only.
pub fn try_handle_guard_page_fault(fault_addr: usize) -> GuardFaultOutcome {
    let page = page_down(fault_addr);
    if page == 0 {
        return GuardFaultOutcome::NotGuard;
    }
    let mut waited_on_writer = false;
    'scan: loop {
        for slot in &GUARD_PAGES {
            if slot.page.load(Ordering::Acquire) != page {
                continue;
            }
            match slot
                .state
                .compare_exchange(GUARD_ARMED, GUARD_FIRING, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    if slot.page.load(Ordering::Acquire) != page {
                        slot.state.store(GUARD_ARMED, Ordering::Release);
                        continue;
                    }
                    let restore = slot.restore_prot.load(Ordering::Acquire);
                    let restored = restore_guarded_page(page, restore) == 0;
                    if restored {
                        note_fired(page);
                    } else {
                        GUARD_MPROTECT_FAILED.hit();
                        forget_page(page);
                    }
                    slot.page.store(0, Ordering::Release);
                    slot.state.store(GUARD_EMPTY, Ordering::Release);
                    return if restored {
                        GuardFaultOutcome::GuardFired
                    } else {
                        GuardFaultOutcome::NotGuard
                    };
                }
                Err(GUARD_FIRING) => {
                    while slot.state.load(Ordering::Acquire) == GUARD_FIRING {
                        core::hint::spin_loop();
                    }
                    return GuardFaultOutcome::Retry;
                }
                Err(GUARD_UPDATING) => {
                    while slot.state.load(Ordering::Acquire) == GUARD_UPDATING {
                        core::hint::spin_loop();
                    }
                    waited_on_writer = true;
                    continue 'scan;
                }
                Err(_) => {}
            }
        }
        return if waited_on_writer {
            GuardFaultOutcome::Retry
        } else {
            retry_after_fire(page)
        };
    }
}

pub(super) fn ensure_guard_hook() {
    GUARD_HOOK_ONCE.call_once(|| {
        vesuvite_loader::linux::signal::set_guard_fault_hook(try_handle_guard_page_fault);
    });
}

pub fn init_vma_hook() {
    vesuvite_loader::linux::mmap::set_external_vma_query(query_vma);
    vesuvite_loader::linux::mmap::set_image_observer(image_mapped, image_unmapped);
    ensure_guard_hook();
}
