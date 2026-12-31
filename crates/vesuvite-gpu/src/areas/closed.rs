//! The CPU side of card-only areas: addresses with no memory. A lock of the title's opens its buffer's pages as RAM first ([`open`]); any other touch faults, is counted, and that one page opens as RAM, whose bytes never reach the card.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::ordered::{Answer, Pages};
use crate::regions::RangeSet;

const PAGE: usize = 4096;
/// As many as the areas' addresses hold, so an ask takes no lock: the handler asks.
static CLOSED: RangeSet<{ super::live::PLACES }> = RangeSet::new();
static LEFT_OPEN: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.areas", "left_open").what("times the pages of a card-only buffer could not be closed");
static TOUCHED: AtomicU64 = AtomicU64::new(0);

/// The first touches, for a thread that may log: address, code and whether it wrote.
const KEPT: usize = 8;
static FIRST: [[AtomicUsize; 3]; KEPT] = [const { [const { AtomicUsize::new(0) }; 3] }; KEPT];
static SAID: AtomicUsize = AtomicUsize::new(0);

pub(super) fn add(at: u64, len: u64) {
    CLOSED.add(at as usize, len as usize);
}

pub(super) fn holds(at: usize) -> bool {
    CLOSED.contains(at, 1)
}

/// Pages touched that no lock had opened, since the start (must be 0).
pub(super) fn touched() -> u64 {
    TOUCHED.load(Relaxed)
}

/// Gives the pages of `[at, at + len)` RAM of their own, open to reads and writes; false if the system refused. Also from the fault handler.
pub(super) fn commit(at: u64, len: u64) -> bool {
    // SAFETY: addresses the start reserved for the areas; this changes no other page.
    #[cfg(target_os = "linux")]
    return unsafe { crate::os::commit(at as *mut _, len as usize) };
    #[cfg(windows)]
    commit_as(at, len, windows_sys::Win32::System::Memory::PAGE_READWRITE)
}

/// Commits the pages of `[at, at + len)` that are not yet, then gives all of them `access`: neither call alone does both.
#[cfg(windows)]
fn commit_as(at: u64, len: u64, access: u32) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, VirtualAlloc};
    // SAFETY: as in [`commit`]; pages committed before keep their bytes.
    unsafe { !VirtualAlloc(at as *const _, len as usize, MEM_COMMIT, access).is_null() && crate::os::protect(at as *mut _, len as usize, access) }
}

/// Opens the pages of `[at, at + len)`; false, and said, if the system refused.
pub(super) fn open(at: u64, len: u64) -> bool {
    let opened = commit(at, len);
    if !opened {
        tracing::error!(at = format_args!("{at:#x}"), len, error = %std::io::Error::last_os_error(), "areas: the pages of a card-only buffer could not be opened to be written");
    }
    opened
}

/// Closes the pages of `[at, at + len)` again and keeps their bytes: a touch outside a lock faults as before.
pub(super) fn shut(at: u64, len: u64) {
    #[cfg(target_os = "linux")]
    let none = libc::PROT_NONE;
    #[cfg(windows)]
    let none = windows_sys::Win32::System::Memory::PAGE_NOACCESS;
    // SAFETY: addresses the start reserved for the areas, whole pages of one buffer.
    let _ = closed(at, len, unsafe { crate::os::protect(at as *mut _, len as usize, none) });
}

/// Closes the pages of `[at, at + len)` to writes alone; their bytes stay, zero if they had none. False if they are still open, or not there.
pub(super) fn read_only(at: u64, len: u64) -> bool {
    // SAFETY: as in [`shut`].
    #[cfg(target_os = "linux")]
    let done = unsafe { crate::os::protect(at as *mut _, len as usize, libc::PROT_READ) };
    #[cfg(windows)]
    let done = commit_as(at, len, windows_sys::Win32::System::Memory::PAGE_READONLY);
    closed(at, len, done)
}

/// Counts and says it if the pages were not `closed`.
fn closed(at: u64, len: u64, closed: bool) -> bool {
    if !closed {
        let left = LEFT_OPEN.hit();
        if vesuvite_core::faults::should_warn_pow2(left) {
            tracing::error!(at = format_args!("{at:#x}"), len, error = %std::io::Error::last_os_error(), left, "areas: the pages of a card-only buffer could not be closed (counted; said at each count that doubles)");
        }
    }
    closed
}

/// Gives the pages of a freed buffer back: whole pages of its own.
pub(super) fn close(at: u64, len: u64) {
    // SAFETY: as in [`open`]; the title has freed the buffer.
    if !unsafe { crate::os::decommit(at as *mut _, len as usize) } {
        tracing::error!(at = format_args!("{at:#x}"), len, error = %std::io::Error::last_os_error(), "areas: the pages of a freed card-only buffer could not be closed");
    }
}

/// In the fault handler: atomic stores and the page's protection alone.
pub(super) fn touch(at: usize, code: usize, write: bool) -> bool {
    if !holds(at) {
        return false;
    }
    if !commit((at & !(PAGE - 1)) as u64, PAGE as u64) {
        return false;
    }
    let n = TOUCHED.fetch_add(1, Relaxed) as usize;
    if let Some([address, from, wrote]) = FIRST.get(n) {
        from.store(code, Relaxed);
        wrote.store(usize::from(write), Relaxed);
        address.store(at, Relaxed);
    }
    true
}

/// Says the touches the handler kept.
pub(super) fn say() {
    let said = SAID.load(Relaxed);
    if said >= KEPT || touched() as usize <= said {
        return;
    }
    let [address, code, wrote] = &FIRST[said];
    let at = address.load(Relaxed);
    if at == 0 || SAID.compare_exchange(said, said + 1, Relaxed, Relaxed).is_err() {
        return;
    }
    let maker = super::POOL.get().and_then(|pool| pool.book().holding(at as u64).map(|(start, b, _)| (start, b.asked, b.maker)));
    tracing::error!(
        at = format_args!("{at:#x}"),
        code = format_args!("{:#x}", code.load(Relaxed)),
        wrote = wrote.load(Relaxed) != 0,
        buffer = ?maker,
        "areas: the CPU touched a card-only buffer outside a lock; its page is RAM now and the card does not see it"
    );
}

/// Whether the thread whose access of `at` faulted goes on: `ordered` is asked first, and what it refuses no page is opened for. In the fault handler.
pub(super) fn answered(ordered: Option<&Pages>, at: usize, code: usize, write: bool) -> bool {
    match ordered.map_or(Answer::Nobodys, |pages| pages.fault(at as u64, write)) {
        Answer::Opened => true,
        Answer::Refused => false,
        Answer::Nobodys => touch(at, code, write),
    }
}

fn in_play() -> Option<&'static Pages> {
    super::POOL.get().map(|pool| &pool.ordered)
}

/// Puts the fault handler in, once a process; an error if the system did not take it.
pub(super) fn install() -> Result<(), String> {
    static HANDLE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    registered(*HANDLE.get_or_init(|| register() as usize))
}

pub(super) fn registered(handle: usize) -> Result<(), String> {
    if handle == 0 {
        return Err("the buffer areas' fault handler could not be registered: a write to a closed page would end the game".into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn register() -> *mut std::ffi::c_void {
    use vesuvite_loader::linux::seh::ExceptionPointers;
    use vesuvite_loader::linux::signal::{EXCEPTION_ACCESS_VIOLATION, add_vectored_exception_handler};
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    unsafe extern "win64" fn on_fault(info: *mut ExceptionPointers) -> i32 {
        // SAFETY: the dispatcher passes the exception being handled.
        let r = unsafe { &*(*info).exception_record };
        if r.exception_code != EXCEPTION_ACCESS_VIOLATION || r.number_parameters < 2 {
            return CONTINUE_SEARCH;
        }
        let (what, at) = (r.exception_information[0], r.exception_information[1]);
        if what <= 1 && answered(in_play(), at, r.exception_address as usize, what == 1) { CONTINUE_EXECUTION } else { CONTINUE_SEARCH }
    }
    add_vectored_exception_handler(1, on_fault)
}

#[cfg(windows)]
fn register() -> *mut std::ffi::c_void {
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS};
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being handled.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what <= 1 && answered(in_play(), at, r.ExceptionAddress as usize, what == 1) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH }
    }
    // SAFETY: a handler that lives as long as the process.
    unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) }
}
