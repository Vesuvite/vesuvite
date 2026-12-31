//! Diagnostics, `VSV_DIAG_CENSUS=1` ([`census`]): pages of a candidate drop class are kept with their bytes and set `PROT_NONE` ([`arm`]) instead of given back; the fault handler ([`touched`], atomics and one protection call only) counts each touch by class, as a read, a write, a write while the submission that took the bytes up is in flight, or an in-place read of the layer's, and makes the page readable and writable again so the access goes on; [`report`] says the counts and the first touches.

use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};

/// The host's page.
pub(crate) const PAGE: usize = 4096;

/// A candidate drop class: memory whose title pages would be given back once its bytes are on the card, if nothing touches them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Class {
    /// Buffer objects of `crate::bufobj`'s class between an upload and the next write lock or upload.
    BufferObject = 0,
}

const CLASSES: usize = 1;
const CLASS_WORDS: [&str; CLASSES] = ["buffer objects between an upload and the next write lock"];

/// What a touch was, as [`Table`] counts it.
pub(crate) const READ: usize = 0;
pub(crate) const WRITE: usize = 1;
/// A write while the submission that took the bytes up was started and had not landed.
pub(crate) const WRITE_IN_FLIGHT: usize = 2;
/// A read of the layer's own in place (`crate::safecopy`), not the title's.
pub(crate) const LAYER: usize = 3;
pub(crate) const TOUCHES: usize = 4;

/// Whether the census is on: `VSV_DIAG_CENSUS=1`.
pub(crate) fn census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VSV_DIAG_CENSUS").is_some_and(|v| v == "1"))
}

/// Whether a write by a submission `carried` took up was made while that submission was started (`started`) and had not landed (`finished`).
pub(crate) fn in_flight(carried: u64, started: u64, finished: u64) -> bool {
    carried != 0 && carried <= started && finished < carried
}

/// The pages wholly inside `[start, start + len)`, `[from, to)`; `None` if there is no whole page (a page shared with a neighbour is never armed: its touches would be the neighbour's too).
pub(crate) fn inner_pages(start: usize, len: usize) -> Option<(usize, usize)> {
    let from = start.next_multiple_of(PAGE);
    let to = start.saturating_add(len) & !(PAGE - 1);
    (from < to).then_some((from, to))
}

/// A slot's states.
const FREE: u8 = 0;
const ARMED: u8 = 1;
/// Disarmed, its range kept for a fault taken before the disarm made it readable again.
const KEPT: u8 = 2;

/// One armed range; read by the handler with no lock (a sequence count, odd while the slot is being written).
struct Slot {
    seq: AtomicU64,
    state: AtomicU8,
    class: AtomicU8,
    from: AtomicUsize,
    to: AtomicUsize,
    carried: AtomicU64,
    counts: [AtomicU64; TOUCHES],
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            seq: AtomicU64::new(0),
            state: AtomicU8::new(FREE),
            class: AtomicU8::new(0),
            from: AtomicUsize::new(0),
            to: AtomicUsize::new(0),
            carried: AtomicU64::new(0),
            counts: [const { AtomicU64::new(0) }; TOUCHES],
        }
    }

    /// The slot's state, class, range and carrying submission, if no write of it was under way.
    fn read(&self) -> Option<(u8, u8, usize, usize, u64)> {
        let seq = self.seq.load(Acquire);
        if seq & 1 != 0 {
            return None;
        }
        let v = (
            self.state.load(Acquire),
            self.class.load(Relaxed),
            self.from.load(Relaxed),
            self.to.load(Relaxed),
            self.carried.load(Relaxed),
        );
        std::sync::atomic::fence(Acquire);
        (self.seq.load(Relaxed) == seq).then_some(v)
    }
}

/// An armed range: its slot and the slot's sequence count when it was armed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Armed {
    index: usize,
    seq: u64,
}

/// The first touches said by [`report`], at most.
const FIRST_SAID: usize = 16;

/// The armed ranges and the counts by class: the handler reads and counts with atomics alone; arming, disarming and forgetting are made under `cursor`.
pub(crate) struct Table<const N: usize> {
    slots: [Slot; N],
    /// One past the highest slot ever armed: the handler looks no further (0: nothing was armed, a fault costs one load).
    high: AtomicUsize,
    /// Where the next arm looks for a free slot (round robin: a slot let go is the last one used again).
    cursor: Mutex<usize>,
    by_class: [[AtomicU64; TOUCHES]; CLASSES],
    /// Faults in a kept range (taken before its disarm), arms refused for a full table, protection calls that failed.
    late: AtomicU64,
    full: AtomicU64,
    refused: AtomicU64,
    first: [[AtomicUsize; 4]; FIRST_SAID],
    first_ready: [AtomicBool; FIRST_SAID],
    first_taken: AtomicUsize,
    first_said: AtomicUsize,
}

impl<const N: usize> Table<N> {
    pub(crate) const fn new() -> Table<N> {
        Table {
            slots: [const { Slot::new() }; N],
            high: AtomicUsize::new(0),
            cursor: Mutex::new(0),
            by_class: [const { [const { AtomicU64::new(0) }; TOUCHES] }; CLASSES],
            late: AtomicU64::new(0),
            full: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            first: [const { [const { AtomicUsize::new(0) }; 4] }; FIRST_SAID],
            first_ready: [const { AtomicBool::new(false) }; FIRST_SAID],
            first_taken: AtomicUsize::new(0),
            first_said: AtomicUsize::new(0),
        }
    }

    fn cursor(&self) -> std::sync::MutexGuard<'_, usize> {
        self.cursor.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Arms the page-aligned `[from, to)` for `class`, its bytes taken up by submission `carried`: the slot is published, then `protect(from, len, false)` takes all access away. `None`: the table is full or the protection call failed (counted).
    pub(crate) fn arm(
        &self,
        class: Class,
        from: usize,
        to: usize,
        carried: u64,
        protect: impl Fn(usize, usize, bool) -> bool,
    ) -> Option<Armed> {
        debug_assert!(from % PAGE == 0 && to % PAGE == 0 && from < to);
        let mut cursor = self.cursor();
        let Some(index) = (0..N)
            .map(|k| (*cursor + k) % N)
            .find(|&i| self.slots[i].state.load(Relaxed) != ARMED)
        else {
            self.full.fetch_add(1, Relaxed);
            return None;
        };
        *cursor = (index + 1) % N;
        let slot = &self.slots[index];
        slot.seq.fetch_add(1, Release);
        slot.state.store(FREE, Relaxed);
        slot.class.store(class as u8, Relaxed);
        slot.from.store(from, Relaxed);
        slot.to.store(to, Relaxed);
        slot.carried.store(carried, Relaxed);
        for c in &slot.counts {
            c.store(0, Relaxed);
        }
        slot.state.store(ARMED, Relaxed);
        let seq = slot.seq.fetch_add(1, Release) + 1;
        self.high.fetch_max(index + 1, Release);
        if !protect(from, to - from, false) {
            self.write_state(slot, FREE);
            self.refused.fetch_add(1, Relaxed);
            return None;
        }
        Some(Armed { index, seq })
    }

    fn write_state(&self, slot: &Slot, state: u8) {
        slot.seq.fetch_add(1, Release);
        slot.state.store(state, Relaxed);
        slot.seq.fetch_add(1, Release);
    }

    /// The touches of `armed` since they were last taken, if it is armed still; taken (zeroed).
    pub(crate) fn take(&self, armed: Armed) -> Option<[u64; TOUCHES]> {
        let _cursor = self.cursor();
        let slot = &self.slots[armed.index];
        (slot.seq.load(Acquire) == armed.seq && slot.state.load(Relaxed) == ARMED)
            .then(|| std::array::from_fn(|i| slot.counts[i].swap(0, Relaxed)))
    }

    /// Disarms `armed`: `protect(from, len, true)` gives the pages back their access first, then the slot is kept for a late fault; its touches not taken yet come back. `None`: the slot was forgotten or used again meanwhile, nothing is done.
    pub(crate) fn disarm(
        &self,
        armed: Armed,
        protect: impl Fn(usize, usize, bool) -> bool,
    ) -> Option<[u64; TOUCHES]> {
        let _cursor = self.cursor();
        let slot = &self.slots[armed.index];
        if slot.seq.load(Acquire) != armed.seq || slot.state.load(Relaxed) != ARMED {
            return None;
        }
        let (from, to) = (slot.from.load(Relaxed), slot.to.load(Relaxed));
        if !protect(from, to - from, true) {
            self.refused.fetch_add(1, Relaxed);
        }
        let counts = std::array::from_fn(|i| slot.counts[i].swap(0, Relaxed));
        self.write_state(slot, KEPT);
        Some(counts)
    }

    /// Something other than the trap sets the protection of `[from, to)` now (a commit or decommit of the write-combined heap): the slots meeting it are let go, with no protection call.
    pub(crate) fn forget(&self, from: usize, to: usize) {
        let high = self.high.load(Acquire);
        if high == 0 {
            return;
        }
        let _cursor = self.cursor();
        for slot in &self.slots[..high] {
            let state = slot.state.load(Relaxed);
            if state != FREE && slot.from.load(Relaxed) < to && from < slot.to.load(Relaxed) {
                self.write_state(slot, FREE);
            }
        }
    }

    /// The fault handler's part, async-signal-safe: a read (`write` false) or write at `at`, by the instruction at `code`, `in_place` the layer's in-place read instruction. A touch of an armed range is counted, its page given back its access with `restore(page)`, and true returned (the access goes on); a fault in a kept range is given its access back too, counted as late. False: not ours.
    pub(crate) fn touch(
        &self,
        at: usize,
        write: bool,
        code: usize,
        in_place: usize,
        submissions: (u64, u64),
        restore: impl Fn(usize) -> bool,
    ) -> bool {
        let high = self.high.load(Acquire);
        if high == 0 {
            return false;
        }
        let page = at & !(PAGE - 1);
        let mut kept = false;
        for slot in &self.slots[..high.min(N)] {
            let Some((state, class, from, to, carried)) = slot.read() else {
                continue;
            };
            if at < from || at >= to {
                continue;
            }
            if state == KEPT {
                kept = true;
                continue;
            }
            if state != ARMED || !restore(page) {
                continue;
            }
            let what = if in_place != 0 && code == in_place {
                LAYER
            } else if write {
                WRITE
            } else {
                READ
            };
            slot.counts[what].fetch_add(1, Relaxed);
            let class = usize::from(class).min(CLASSES - 1);
            self.by_class[class][what].fetch_add(1, Relaxed);
            if what == WRITE && in_flight(carried, submissions.0, submissions.1) {
                slot.counts[WRITE_IN_FLIGHT].fetch_add(1, Relaxed);
                self.by_class[class][WRITE_IN_FLIGHT].fetch_add(1, Relaxed);
            }
            self.record(class, at, code, what);
            return true;
        }
        if kept && restore(page) {
            self.late.fetch_add(1, Relaxed);
            return true;
        }
        false
    }

    /// Keeps the first touches by atomic stores alone.
    fn record(&self, class: usize, at: usize, code: usize, what: usize) {
        let i = self.first_taken.fetch_add(1, Relaxed);
        if i >= FIRST_SAID {
            return;
        }
        for (v, slot) in [class, at, code, what].into_iter().zip(&self.first[i]) {
            slot.store(v, Relaxed);
        }
        self.first_ready[i].store(true, Release);
    }

    /// Hands `say` each first touch recorded and not said yet, in order: class, address, instruction, what.
    fn drain_first(&self, mut say: impl FnMut([usize; 4])) {
        loop {
            let i = self.first_said.load(Acquire);
            if i >= FIRST_SAID || !self.first_ready[i].load(Acquire) {
                return;
            }
            if self
                .first_said
                .compare_exchange(i, i + 1, Acquire, Relaxed)
                .is_err()
            {
                continue;
            }
            say(std::array::from_fn(|k| self.first[i][k].load(Relaxed)));
        }
    }

    /// The touches by class since the start.
    fn by_class(&self) -> [[u64; TOUCHES]; CLASSES] {
        std::array::from_fn(|c| std::array::from_fn(|w| self.by_class[c][w].load(Relaxed)))
    }

    /// Slots armed now.
    fn armed(&self) -> usize {
        let high = self.high.load(Acquire).min(N);
        self.slots[..high]
            .iter()
            .filter(|s| s.state.load(Relaxed) == ARMED)
            .count()
    }
}

/// Slots in the process's table.
const SLOTS: usize = 8192;

static TABLE: Table<SLOTS> = Table::new();

/// `[at, at + len)` gets its access back (`open`) or has it taken away: the host's protection call.
fn protect(at: usize, len: usize, open: bool) -> bool {
    #[cfg(target_os = "linux")]
    {
        let prot = if open {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_NONE
        };
        // SAFETY: a page-aligned range of title memory the caller arms or disarms.
        unsafe { crate::os::protect(at as *mut std::ffi::c_void, len, prot) }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE, VirtualProtect};
        let mut old = 0;
        let new = if open { PAGE_READWRITE } else { PAGE_NOACCESS };
        // SAFETY: as above.
        unsafe { VirtualProtect(at as *const _, len, new, &mut old) != 0 }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    static vesuvite_read_in_place_at: u8;
}

/// The layer's in-place read instruction (`crate::safecopy`), 0 where there is none.
fn in_place() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        std::ptr::addr_of!(vesuvite_read_in_place_at) as usize
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Arms `[from, to)` (page-aligned) for `class`, its bytes taken up by submission `carried`; the handler goes in first at the first arm.
pub(crate) fn arm(class: Class, from: usize, to: usize, carried: u64) -> Option<Armed> {
    install();
    let armed = TABLE.arm(class, from, to, carried, protect);
    if armed.is_none() && TABLE.refused.load(Relaxed) == 1 {
        tracing::warn!(
            from = format_args!("{from:#x}"),
            to = format_args!("{to:#x}"),
            "drop trap: a range could not be armed, its protection call failed (said once; counted)"
        );
    }
    armed
}

/// Disarms `armed` (its pages readable and writable again); its touches not taken yet.
pub(crate) fn disarm(armed: Armed) -> Option<[u64; TOUCHES]> {
    TABLE.disarm(armed, protect)
}

/// The touches of `armed` not taken yet, if it is armed still.
pub(crate) fn take(armed: Armed) -> Option<[u64; TOUCHES]> {
    TABLE.take(armed)
}

/// Something other than the trap sets the protection of `[from, to)` now: the slots meeting it are let go.
pub(crate) fn forget(from: usize, to: usize) {
    TABLE.forget(from, to);
}

/// The fault handler's classification (also asked by `crate::wcdemand`'s): whether the access at `at` was a touch of an armed or kept range, now given its access back. Atomics and one protection call only.
pub(crate) fn touched(at: usize, write: bool, code: usize) -> bool {
    TABLE.touch(
        at,
        write,
        code,
        in_place(),
        (crate::host::started(), crate::host::finished()),
        |page| protect(page, PAGE, true),
    )
}

/// Installs the handler once, in front of the in-place reader's (`crate::safecopy`, installed first by one read of ours) so an in-place read of an armed page gets the page back instead of a failed read.
fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let (src, mut dst) = (0u8, 0u8);
        crate::safecopy::copy_known(&src, &mut dst, 1);
        handler();
    });
}

#[cfg(windows)]
fn handler() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !touched(at, what == 1, r.ExceptionAddress as usize) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: a handler that lives for the process.
    unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    }
}

#[cfg(target_os = "linux")]
fn handler() {
    use vesuvite_loader::linux::seh::ExceptionPointers;
    use vesuvite_loader::linux::signal::{EXCEPTION_ACCESS_VIOLATION, add_vectored_exception_handler};
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    unsafe extern "win64" fn on_fault(info: *mut ExceptionPointers) -> i32 {
        // SAFETY: the dispatcher passes the exception being dispatched.
        let r = unsafe { &*(*info).exception_record };
        if r.exception_code != EXCEPTION_ACCESS_VIOLATION || r.number_parameters < 2 {
            return CONTINUE_SEARCH;
        }
        let (what, at) = (r.exception_information[0], r.exception_information[1]);
        if what > 1 || !touched(at, what == 1, r.exception_address as usize) {
            return CONTINUE_SEARCH;
        }
        CONTINUE_EXECUTION
    }
    add_vectored_exception_handler(1, on_fault);
}

/// The census's drop-trap line, the first touches not said yet (the title's or not, by the instruction), and the write-combined heap's faults outside a live allocation by read and write.
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<[[u64; TOUCHES]; CLASSES]> = Mutex::new([[0; TOUCHES]; CLASSES]);
    let now = TABLE.by_class();
    let d: [[u64; TOUCHES]; CLASSES] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|c| std::array::from_fn(|w| now[c][w] - last[c][w]));
        *last = now;
        d
    };
    let classes: Vec<String> = (0..CLASSES)
        .map(|c| {
            format!(
                "{}: per frame reads {:.2}, writes {:.2} ({:.2} while the submission that took the bytes up was in flight), in-place reads of ours {:.2}; since the start {} reads, {} writes ({} in flight)",
                CLASS_WORDS[c],
                d[c][READ] as f64 / frames,
                d[c][WRITE] as f64 / frames,
                d[c][WRITE_IN_FLIGHT] as f64 / frames,
                d[c][LAYER] as f64 / frames,
                now[c][READ],
                now[c][WRITE],
                now[c][WRITE_IN_FLIGHT],
            )
        })
        .collect();
    let [outside_reads, outside_writes] = crate::wcdemand::outside_faults();
    tracing::info!(
        "  census (VSV_DIAG_CENSUS=1), the drop trap (pages kept and set PROT_NONE, each page's first touch after an arm counted): {}; {} ranges armed now; since the start {} faults in a range just disarmed, {} arms refused for a full table, {} protection calls failed; write-combined heap faults outside a live allocation since the start: {outside_reads} reads, {outside_writes} writes",
        classes.join("; "),
        TABLE.armed(),
        TABLE.late.load(Relaxed),
        TABLE.full.load(Relaxed),
        TABLE.refused.load(Relaxed),
    );
    TABLE.drain_first(|[class, at, code, what]| {
        let by = match crate::bufobj::rings::in_title(code as u64) {
            Some(true) => "the title",
            Some(false) => "not the title",
            None => "not known",
        };
        tracing::info!(
            class = CLASS_WORDS[class.min(CLASSES - 1)],
            at = format_args!("{at:#x}"),
            code = format_args!("{code:#x}"),
            by,
            what = ["read", "write", "write in flight", "in-place read of ours"]
                [what.min(TOUCHES - 1)],
            "census: a touch of a kept page (one of the first {FIRST_SAID})"
        );
    });
    crate::heapfeed::lag_line(frames);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn table() -> Box<Table<4>> {
        Box::new(Table::new())
    }

    #[test]
    fn an_armed_range_counts_reads_writes_and_in_place_reads_and_gives_the_page_back() {
        let t = table();
        let protected = RefCell::new(Vec::new());
        let armed = t.arm(Class::BufferObject, 0x10000, 0x13000, 7, |a, n, open| {
            protected.borrow_mut().push((a, n, open));
            true
        });
        assert!(armed.is_some());
        assert_eq!(*protected.borrow(), [(0x10000, 0x3000, false)]);
        let restored = RefCell::new(Vec::new());
        let restore = |p| {
            restored.borrow_mut().push(p);
            true
        };
        assert!(t.touch(0x10010, false, 0x500, 0x900, (6, 5), restore));
        assert!(t.touch(0x11008, true, 0x500, 0x900, (6, 5), restore));
        assert!(t.touch(0x12000, false, 0x900, 0x900, (6, 5), restore));
        assert!(
            !t.touch(0x13000, false, 0x500, 0x900, (6, 5), restore),
            "the end is outside"
        );
        assert_eq!(*restored.borrow(), [0x10000, 0x11000, 0x12000]);
        assert_eq!(t.take(armed.unwrap()), Some([1, 1, 0, 1]));
        assert_eq!(t.by_class()[0], [1, 1, 0, 1]);
    }

    #[test]
    fn a_write_while_the_carrying_submission_is_in_flight_is_counted_as_such() {
        let t = table();
        let armed = t
            .arm(Class::BufferObject, 0x20000, 0x21000, 9, |_, _, _| true)
            .unwrap();
        assert!(
            t.touch(0x20000, true, 1, 0, (8, 7), |_| true),
            "not started yet: a plain write"
        );
        assert!(t.touch(0x20000, true, 1, 0, (9, 8), |_| true));
        assert!(
            t.touch(0x20000, true, 1, 0, (10, 9), |_| true),
            "landed: a plain write"
        );
        assert_eq!(t.disarm(armed, |_, _, _| true), Some([0, 3, 1, 0]));
        assert!(
            in_flight(9, 9, 8)
                && !in_flight(9, 8, 7)
                && !in_flight(9, 10, 9)
                && !in_flight(0, 3, 1)
        );
    }

    #[test]
    fn a_disarmed_range_gives_access_back_then_answers_a_late_fault_uncounted() {
        let t = table();
        let armed = t
            .arm(Class::BufferObject, 0x30000, 0x32000, 1, |_, _, _| true)
            .unwrap();
        let opened = RefCell::new(None);
        assert!(
            t.disarm(armed, |a, n, open| {
                *opened.borrow_mut() = Some((a, n, open));
                true
            })
            .is_some()
        );
        assert_eq!(*opened.borrow(), Some((0x30000, 0x2000, true)));
        assert!(
            t.disarm(armed, |_, _, _| panic!("disarmed twice"))
                .is_none()
        );
        assert!(t.take(armed).is_none());
        assert!(t.touch(0x31000, false, 1, 0, (1, 1), |_| true));
        assert_eq!(t.late.load(Relaxed), 1);
        assert_eq!(t.by_class()[0], [0; TOUCHES]);
    }

    #[test]
    fn a_forgotten_range_is_not_ours_and_its_old_arm_cannot_disarm_a_new_one() {
        let t = table();
        let old = t
            .arm(Class::BufferObject, 0x40000, 0x41000, 1, |_, _, _| true)
            .unwrap();
        t.forget(0x40800, 0x40900);
        assert!(!t.touch(0x40000, false, 1, 0, (1, 1), |_| true));
        assert!(
            t.disarm(old, |_, _, _| panic!(
                "a forgotten slot has no protection to give back"
            ))
            .is_none()
        );
        for _ in 0..4 {
            let new = t
                .arm(Class::BufferObject, 0x50000, 0x51000, 1, |_, _, _| true)
                .unwrap();
            assert_ne!(new, old);
            assert!(t.disarm(new, |_, _, _| true).is_some());
        }
    }

    #[test]
    fn a_full_table_or_a_failed_protection_arms_nothing() {
        let t = table();
        for i in 0..4 {
            assert!(
                t.arm(
                    Class::BufferObject,
                    0x1000 * (i + 1),
                    0x1000 * (i + 2),
                    1,
                    |_, _, _| true
                )
                .is_some()
            );
        }
        assert!(
            t.arm(Class::BufferObject, 0x9000, 0xa000, 1, |_, _, _| true)
                .is_none()
        );
        assert_eq!(t.full.load(Relaxed), 1);
        let t = table();
        assert!(
            t.arm(Class::BufferObject, 0x9000, 0xa000, 1, |_, _, _| false)
                .is_none()
        );
        assert_eq!(t.refused.load(Relaxed), 1);
        assert!(
            !t.touch(0x9000, false, 1, 0, (1, 1), |_| true),
            "a refused arm leaves no range"
        );
    }

    #[test]
    fn nothing_armed_answers_with_one_load_and_the_first_touches_are_said_once_in_order() {
        let t = table();
        assert!(!t.touch(0x1000, false, 1, 0, (1, 1), |_| panic!(
            "nothing to restore"
        )));
        t.arm(
            Class::BufferObject,
            0x60000,
            0x60000 + PAGE * (FIRST_SAID + 2),
            1,
            |_, _, _| true,
        )
        .unwrap();
        for i in 0..FIRST_SAID + 2 {
            assert!(
                t.touch(0x60000 + PAGE * i, i % 2 == 1, 0x70 + i, 0, (1, 1), |_| {
                    true
                })
            );
        }
        let mut said = Vec::new();
        t.drain_first(|f| said.push(f));
        assert_eq!(said.len(), FIRST_SAID);
        assert_eq!(said[0], [0, 0x60000, 0x70, READ]);
        assert_eq!(said[1], [0, 0x61000, 0x71, WRITE]);
        t.drain_first(|_| panic!("said twice"));
    }

    #[test]
    fn only_whole_pages_inside_a_range_are_armed() {
        assert_eq!(inner_pages(0x1000, 0x3000), Some((0x1000, 0x4000)));
        assert_eq!(inner_pages(0x1010, 0x3000), Some((0x2000, 0x4000)));
        assert_eq!(
            inner_pages(0x1010, 0x1ff0),
            Some((0x2000, 0x3000)),
            "ends on a page edge"
        );
        assert_eq!(inner_pages(0x1010, 0x1fe0), None);
        assert_eq!(inner_pages(0x1800, 0x1000), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_host_protection_call_takes_access_away_and_gives_it_back() {
        // SAFETY: an anonymous private mapping of two pages of our own.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * PAGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED);
        let at = base as usize;
        // SAFETY: the mapping above.
        unsafe { (at as *mut u8).write(0x5a) };
        let t = table();
        let armed = t
            .arm(Class::BufferObject, at, at + 2 * PAGE, 1, protect)
            .unwrap();
        let mut vec = 0u8;
        // SAFETY: a residency query of our own mapping.
        assert_eq!(
            unsafe { libc::mincore(base, PAGE, &mut vec) },
            0,
            "kept: still mapped"
        );
        assert!(t.disarm(armed, protect).is_some());
        // SAFETY: readable and writable again.
        assert_eq!(
            unsafe { (at as *const u8).read() },
            0x5a,
            "the bytes are kept"
        );
        // SAFETY: the mapping above.
        unsafe { libc::munmap(base, 2 * PAGE) };
    }
}
