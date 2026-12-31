use std::cell::Cell;
use std::ffi::c_void;
use std::io;
use std::ptr::{self, null_mut};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Mutex, Once};

use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

use super::seh::{
    CONTEXT_FULL, ExceptionPointers, ExceptionRecord, M128A, Win64Context, rtl_dispatch_exception,
};

pub type VehHandler = unsafe extern "win64" fn(*mut ExceptionPointers) -> i32;

pub const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const EXCEPTION_IN_PAGE_ERROR: u32 = 0xC000_0006;
pub const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
pub const EXCEPTION_GUARD_PAGE: u32 = 0x8000_0001;
pub const EXCEPTION_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
pub const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
pub const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;
pub const EXCEPTION_FLT_DIVIDE_BY_ZERO: u32 = 0xC000_008E;
pub const EXCEPTION_FLT_INEXACT_RESULT: u32 = 0xC000_008F;
pub const EXCEPTION_FLT_INVALID_OPERATION: u32 = 0xC000_0090;
pub const EXCEPTION_FLT_OVERFLOW: u32 = 0xC000_0091;
pub const EXCEPTION_FLT_UNDERFLOW: u32 = 0xC000_0093;
pub const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
pub const EXCEPTION_INT_OVERFLOW: u32 = 0xC000_0095;
pub const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
pub const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;

const VEH_CONTINUE_EXECUTION: i32 = -1;
const ALTSTACK_SIZE: usize = 64 * 1024;

const BUS_ADRALN: libc::c_int = 1;
const TRAP_TRACE: libc::c_int = 2;
const TRAP_HWBKPT: libc::c_int = 4;
const FPE_INTDIV: libc::c_int = 1;
const FPE_INTOVF: libc::c_int = 2;
const FPE_FLTDIV: libc::c_int = 3;
const FPE_FLTOVF: libc::c_int = 4;
const FPE_FLTUND: libc::c_int = 5;
const FPE_FLTRES: libc::c_int = 6;
const FPE_FLTINV: libc::c_int = 7;

#[derive(Clone, Copy)]
struct VehEntry {
    id: usize,
    handler: VehHandler,
}

struct VehTable {
    entries: Box<[VehEntry]>,
}

static VEH_TABLE: AtomicPtr<VehTable> = AtomicPtr::new(ptr::null_mut());
// Retired tables are kept forever so a signal handler still walking one never reads freed memory; registrations are rare.
static VEH_WRITERS: Mutex<Vec<&'static VehTable>> = Mutex::new(Vec::new());
static VEH_TABLES_PUBLISHED: FaultCounter =
    FaultCounter::new(FaultKind::Count, "veh", "tables_published").what("VEH table publications");
static ALTSTACK_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "veh", "altstack_failed")
        .what("sigaltstack setup failures");
static NEXT_VEH_ID: AtomicUsize = AtomicUsize::new(1);
static UEF: AtomicUsize = AtomicUsize::new(0);
static ABORT_HOOK: AtomicUsize = AtomicUsize::new(0);
static GUARD_FAULT_HOOK: AtomicUsize = AtomicUsize::new(0);
static SIGNALS_INSTALLED: Once = Once::new();

struct AltStackGuard(*mut c_void);

impl Drop for AltStackGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let disable = libc::stack_t {
                ss_sp: null_mut(),
                ss_flags: libc::SS_DISABLE,
                ss_size: 0,
            };
            unsafe {
                libc::sigaltstack(&disable, null_mut());
                libc::munmap(self.0, ALTSTACK_SIZE);
            }
            self.0 = null_mut();
        }
    }
}

thread_local! {
    static ALTSTACK_INSTALLED: Cell<bool> = const { Cell::new(false) };
    static ALTSTACK_GUARD: std::cell::RefCell<Option<AltStackGuard>> = const { std::cell::RefCell::new(None) };
    static IN_FAULT_HANDLER: Cell<bool> = const { Cell::new(false) };
}

struct FaultHandlerGuard;

impl Drop for FaultHandlerGuard {
    fn drop(&mut self) {
        let _ = IN_FAULT_HANDLER.try_with(|c| c.set(false));
    }
}

unsafe fn reraise_default(sig: libc::c_int) -> ! {
    vesuvite_core::log_queue::flush();
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(sig, &sa, null_mut());
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, sig);
        libc::sigprocmask(libc::SIG_UNBLOCK, &set, null_mut());
        libc::raise(sig);
        libc::_exit(128 + sig);
    }
}

pub fn install_thread_altstack() {
    let already = ALTSTACK_INSTALLED.try_with(|c| c.get()).unwrap_or(false);
    if already {
        return;
    }
    let mut old: libc::stack_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sigaltstack(std::ptr::null(), &mut old) } == 0
        && (old.ss_flags & libc::SS_DISABLE) == 0
        && old.ss_size >= ALTSTACK_SIZE
    {
        let _ = ALTSTACK_INSTALLED.try_with(|c| c.set(true));
        return;
    }
    let ptr = unsafe {
        libc::mmap(
            null_mut(),
            ALTSTACK_SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        altstack_failed("mmap", io::Error::last_os_error());
        return;
    }
    let ss = libc::stack_t {
        ss_sp: ptr,
        ss_flags: 0,
        ss_size: ALTSTACK_SIZE,
    };
    if unsafe { libc::sigaltstack(&ss, null_mut()) } != 0 {
        let err = io::Error::last_os_error();
        unsafe {
            libc::munmap(ptr, ALTSTACK_SIZE);
        }
        altstack_failed("sigaltstack", err);
        return;
    }
    let _ = ALTSTACK_GUARD.try_with(|g| *g.borrow_mut() = Some(AltStackGuard(ptr)));
    let _ = ALTSTACK_INSTALLED.try_with(|c| c.set(true));
}

#[cold]
fn altstack_failed(step: &str, err: io::Error) {
    let nth = ALTSTACK_FAILED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(
            step,
            nth,
            "signal alternate stack setup failed at {step}: {err}; this thread handles faults on its own stack"
        );
    }
}

pub fn install_signal_handlers() {
    install_thread_altstack();
    SIGNALS_INSTALLED.call_once(|| {
        let fault = fault_handler as *const () as usize;
        let on_stack = libc::SA_SIGINFO | libc::SA_ONSTACK;
        let actions = [
            (libc::SIGSEGV, fault, on_stack),
            (libc::SIGBUS, fault, on_stack),
            (libc::SIGILL, fault, on_stack),
            (libc::SIGTRAP, fault, on_stack),
            (libc::SIGFPE, fault, on_stack),
            (libc::SIGABRT, abort_handler as *const () as usize, on_stack),
            (
                libc::SIGUSR2,
                usr2_handler as *const () as usize,
                on_stack | libc::SA_RESTART,
            ),
        ];
        for (sig, handler, flags) in actions {
            if let Err(err) = install_action(sig, handler, flags) {
                vesuvite_core::invariant_failed!(
                    "veh",
                    "sigaction_failed",
                    "sigaction failed for signal {sig}: {err}"
                );
            }
        }
    });
}

fn install_action(sig: libc::c_int, handler: usize, flags: libc::c_int) -> io::Result<()> {
    let rc = unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler;
        sa.sa_flags = flags;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(sig, &sa, null_mut())
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

pub(crate) fn unblock_fault_signals() {
    let _ = IN_FAULT_HANDLER.try_with(|c| c.set(false));
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for sig in [
            libc::SIGSEGV,
            libc::SIGBUS,
            libc::SIGILL,
            libc::SIGTRAP,
            libc::SIGFPE,
        ] {
            libc::sigaddset(&mut set, sig);
        }
        libc::sigprocmask(libc::SIG_UNBLOCK, &set, null_mut());
    }
}

pub fn add_vectored_exception_handler(first: u32, handler: VehHandler) -> *mut c_void {
    let id = NEXT_VEH_ID.fetch_add(1, Ordering::Relaxed);
    let entry = VehEntry { id, handler };
    let mut retired = VEH_WRITERS.lock().unwrap_or_else(|e| e.into_inner());
    let current = published_entries();
    let mut entries = Vec::with_capacity(current.len() + 1);
    if first != 0 {
        entries.push(entry);
        entries.extend_from_slice(current);
    } else {
        entries.extend_from_slice(current);
        entries.push(entry);
    }
    publish_veh_table(&mut retired, entries);
    id as *mut c_void
}

pub fn remove_vectored_exception_handler(handle: *mut c_void) -> u32 {
    let id = handle as usize;
    if id == 0 {
        return 0;
    }
    let mut retired = VEH_WRITERS.lock().unwrap_or_else(|e| e.into_inner());
    let current = published_entries();
    if !current.iter().any(|e| e.id == id) {
        return 0;
    }
    let entries = current.iter().copied().filter(|e| e.id != id).collect();
    publish_veh_table(&mut retired, entries);
    1
}

fn published_entries() -> &'static [VehEntry] {
    let table = VEH_TABLE.load(Ordering::Acquire);
    if table.is_null() {
        &[]
    } else {
        unsafe { &(*table).entries }
    }
}

fn publish_veh_table(retired: &mut Vec<&'static VehTable>, entries: Vec<VehEntry>) {
    let table: &'static mut VehTable = Box::leak(Box::new(VehTable {
        entries: entries.into_boxed_slice(),
    }));
    let old = VEH_TABLE.swap(table, Ordering::AcqRel);
    if !old.is_null() {
        retired.push(unsafe { &*old });
    }
    VEH_TABLES_PUBLISHED.hit();
}

pub fn set_unhandled_exception_filter(handler: Option<VehHandler>) -> Option<VehHandler> {
    let next = handler.map_or(0, |f| f as usize);
    let prev = UEF.swap(next, Ordering::AcqRel);
    if prev == 0 {
        None
    } else {
        Some(unsafe { std::mem::transmute::<usize, VehHandler>(prev) })
    }
}

pub fn set_abort_hook(f: fn()) {
    ABORT_HOOK.store(f as usize, Ordering::Release);
}

/// What the guard hook made of a SIGSEGV address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardFaultOutcome {
    NotGuard,
    GuardFired,
    /// Another thread fired or a writer changed this page's guard meanwhile; re-run the faulting instruction.
    Retry,
}

pub fn set_guard_fault_hook(f: fn(usize) -> GuardFaultOutcome) {
    GUARD_FAULT_HOOK.store(f as usize, Ordering::Release);
}

// Walks the table published at entry with no lock or allocation, so it is safe inside a signal handler.
pub unsafe fn dispatch_veh(ptrs: *mut ExceptionPointers) -> bool {
    for entry in published_entries() {
        if unsafe { (entry.handler)(ptrs) } == VEH_CONTINUE_EXECUTION {
            return true;
        }
    }
    false
}

pub(crate) unsafe fn dispatch_unhandled(ptrs: *mut ExceptionPointers) {
    let prev = UEF.load(Ordering::Acquire);
    if prev != 0 {
        let func: VehHandler = unsafe { std::mem::transmute(prev) };
        let _ = unsafe { func(ptrs) };
    } else {
        unsafe { super::report_unhandled(ptrs) };
    }
}

pub(crate) unsafe fn ucontext_to_win64(uc: &libc::ucontext_t) -> Win64Context {
    let g = &uc.uc_mcontext.gregs;
    let mut ctx = Win64Context {
        context_flags: CONTEXT_FULL,
        r8: g[libc::REG_R8 as usize] as u64,
        r9: g[libc::REG_R9 as usize] as u64,
        r10: g[libc::REG_R10 as usize] as u64,
        r11: g[libc::REG_R11 as usize] as u64,
        r12: g[libc::REG_R12 as usize] as u64,
        r13: g[libc::REG_R13 as usize] as u64,
        r14: g[libc::REG_R14 as usize] as u64,
        r15: g[libc::REG_R15 as usize] as u64,
        rdi: g[libc::REG_RDI as usize] as u64,
        rsi: g[libc::REG_RSI as usize] as u64,
        rbp: g[libc::REG_RBP as usize] as u64,
        rbx: g[libc::REG_RBX as usize] as u64,
        rdx: g[libc::REG_RDX as usize] as u64,
        rax: g[libc::REG_RAX as usize] as u64,
        rcx: g[libc::REG_RCX as usize] as u64,
        rsp: g[libc::REG_RSP as usize] as u64,
        rip: g[libc::REG_RIP as usize] as u64,
        eflags: g[libc::REG_EFL as usize] as u32,
        ..Win64Context::default()
    };
    let fp = uc.uc_mcontext.fpregs;
    if !fp.is_null() {
        let fp = unsafe { &*fp };
        ctx.mx_csr = fp.mxcsr;
        for i in 0..16 {
            let e = fp._xmm[i].element;
            let lo = u64::from(e[0]) | (u64::from(e[1]) << 32);
            let hi = (u64::from(e[2]) | (u64::from(e[3]) << 32)) as i64;
            ctx.xmm[i] = M128A { low: lo, high: hi };
        }
    }
    ctx
}

pub(crate) unsafe fn win64_to_ucontext(ctx: &Win64Context, uc: &mut libc::ucontext_t) {
    let g = &mut uc.uc_mcontext.gregs;
    g[libc::REG_R8 as usize] = ctx.r8 as libc::greg_t;
    g[libc::REG_R9 as usize] = ctx.r9 as libc::greg_t;
    g[libc::REG_R10 as usize] = ctx.r10 as libc::greg_t;
    g[libc::REG_R11 as usize] = ctx.r11 as libc::greg_t;
    g[libc::REG_R12 as usize] = ctx.r12 as libc::greg_t;
    g[libc::REG_R13 as usize] = ctx.r13 as libc::greg_t;
    g[libc::REG_R14 as usize] = ctx.r14 as libc::greg_t;
    g[libc::REG_R15 as usize] = ctx.r15 as libc::greg_t;
    g[libc::REG_RDI as usize] = ctx.rdi as libc::greg_t;
    g[libc::REG_RSI as usize] = ctx.rsi as libc::greg_t;
    g[libc::REG_RBP as usize] = ctx.rbp as libc::greg_t;
    g[libc::REG_RBX as usize] = ctx.rbx as libc::greg_t;
    g[libc::REG_RDX as usize] = ctx.rdx as libc::greg_t;
    g[libc::REG_RAX as usize] = ctx.rax as libc::greg_t;
    g[libc::REG_RCX as usize] = ctx.rcx as libc::greg_t;
    g[libc::REG_RSP as usize] = ctx.rsp as libc::greg_t;
    g[libc::REG_RIP as usize] = ctx.rip as libc::greg_t;
    g[libc::REG_EFL as usize] = ctx.eflags as libc::greg_t;
    let fp = uc.uc_mcontext.fpregs;
    if !fp.is_null() {
        let fp = unsafe { &mut *fp };
        fp.mxcsr = ctx.mx_csr;
        for i in 0..16 {
            let lo = ctx.xmm[i].low;
            let hi = ctx.xmm[i].high as u64;
            fp._xmm[i].element = [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32];
        }
    }
}

fn is_stack_guard_fault(addr: usize) -> bool {
    if let Some(teb) = super::teb::current_teb() {
        let limit = unsafe { (*teb).stack_limit };
        if limit != 0 && addr < limit && limit.saturating_sub(addr) <= 64 * 1024 {
            return true;
        }
    }
    false
}

extern "C" fn fault_handler(sig: libc::c_int, info: *mut libc::siginfo_t, uctx: *mut c_void) {
    if uctx.is_null() {
        unsafe { reraise_default(sig) };
    }
    let already_in = IN_FAULT_HANDLER
        .try_with(|c| c.replace(true))
        .unwrap_or(true);
    if already_in {
        unsafe { reraise_default(sig) };
    }
    let _guard = FaultHandlerGuard;

    let has_altstack = ALTSTACK_INSTALLED.try_with(|c| c.get()).unwrap_or(false);
    if super::teb::current_teb().is_none() && !has_altstack {
        if (sig == libc::SIGSEGV || sig == libc::SIGBUS)
            && unsafe { try_native_veh(sig, info, uctx) }
        {
            return;
        }
        unsafe { reraise_default(sig) };
    }

    unsafe { fault_handler_win64(sig, info, uctx) };
}

#[inline(never)]
unsafe fn try_native_veh(sig: libc::c_int, info: *mut libc::siginfo_t, uctx: *mut c_void) -> bool {
    let uc = unsafe { &mut *(uctx as *mut libc::ucontext_t) };
    let mut ctx = unsafe { ucontext_to_win64(uc) };
    let fault_addr = if info.is_null() {
        0usize
    } else {
        unsafe { (*info).si_addr() as usize }
    };
    let si_code = if info.is_null() {
        0
    } else {
        unsafe { (*info).si_code }
    };
    let mut record = ExceptionRecord {
        exception_address: ctx.rip as *mut c_void,
        ..ExceptionRecord::default()
    };
    if sig == libc::SIGSEGV {
        let err = uc.uc_mcontext.gregs[libc::REG_ERR as usize] as u64;
        record.exception_code = EXCEPTION_ACCESS_VIOLATION;
        record.number_parameters = 2;
        record.exception_information[0] = if err & 0x10 != 0 {
            8
        } else if err & 2 != 0 {
            1
        } else {
            0
        };
        record.exception_information[1] = fault_addr;
    } else {
        if si_code == BUS_ADRALN {
            return false;
        }
        record.exception_code = EXCEPTION_IN_PAGE_ERROR;
        record.number_parameters = 3;
        record.exception_information[0] = 0;
        record.exception_information[1] = fault_addr;
        record.exception_information[2] = EXCEPTION_IN_PAGE_ERROR as usize;
    }
    let mut ptrs = ExceptionPointers {
        exception_record: &mut record,
        context_record: &mut ctx,
    };
    if unsafe { dispatch_veh(&mut ptrs) } {
        unsafe { win64_to_ucontext(&ctx, uc) };
        return true;
    }
    false
}

#[inline(never)]
unsafe fn fault_handler_win64(sig: libc::c_int, info: *mut libc::siginfo_t, uctx: *mut c_void) {
    let uc = unsafe { &mut *(uctx as *mut libc::ucontext_t) };
    let mut ctx = unsafe { ucontext_to_win64(uc) };
    let fault_addr = if info.is_null() {
        0usize
    } else {
        unsafe { (*info).si_addr() as usize }
    };
    let si_code = if info.is_null() {
        0
    } else {
        unsafe { (*info).si_code }
    };

    let mut record = ExceptionRecord {
        exception_address: ctx.rip as *mut c_void,
        ..ExceptionRecord::default()
    };

    match sig {
        libc::SIGSEGV => {
            let guard_hook = GUARD_FAULT_HOOK.load(Ordering::Acquire);
            let outcome = if guard_hook != 0 {
                let f: fn(usize) -> GuardFaultOutcome = unsafe { std::mem::transmute(guard_hook) };
                f(fault_addr)
            } else {
                GuardFaultOutcome::NotGuard
            };
            if outcome == GuardFaultOutcome::Retry {
                return;
            }
            if outcome == GuardFaultOutcome::GuardFired {
                let err = uc.uc_mcontext.gregs[libc::REG_ERR as usize] as u64;
                record.exception_code = EXCEPTION_GUARD_PAGE;
                record.number_parameters = 2;
                record.exception_information[0] = if err & 0x10 != 0 {
                    8
                } else if err & 2 != 0 {
                    1
                } else {
                    0
                };
                record.exception_information[1] = fault_addr;
            } else if is_stack_guard_fault(fault_addr) {
                record.exception_code = EXCEPTION_STACK_OVERFLOW;
            } else {
                let err = uc.uc_mcontext.gregs[libc::REG_ERR as usize] as u64;
                record.exception_code = EXCEPTION_ACCESS_VIOLATION;
                record.number_parameters = 2;
                record.exception_information[0] = if err & 0x10 != 0 {
                    8
                } else if err & 2 != 0 {
                    1
                } else {
                    0
                };
                record.exception_information[1] = fault_addr;
            }
        }
        libc::SIGBUS => {
            if si_code == BUS_ADRALN {
                record.exception_code = EXCEPTION_DATATYPE_MISALIGNMENT;
            } else {
                record.exception_code = EXCEPTION_IN_PAGE_ERROR;
                record.number_parameters = 3;
                record.exception_information[0] = 0;
                record.exception_information[1] = fault_addr;
                record.exception_information[2] = EXCEPTION_IN_PAGE_ERROR as usize;
            }
        }
        libc::SIGILL => {
            record.exception_code = EXCEPTION_ILLEGAL_INSTRUCTION;
        }
        libc::SIGTRAP => {
            if si_code == TRAP_TRACE || si_code == TRAP_HWBKPT {
                record.exception_code = EXCEPTION_SINGLE_STEP;
            } else {
                // Linux delivers SIGTRAP with RIP past the 0xCC byte; Windows points at it.
                ctx.rip = ctx.rip.saturating_sub(1);
                record.exception_address = ctx.rip as *mut c_void;
                record.exception_code = EXCEPTION_BREAKPOINT;
            }
        }
        libc::SIGFPE => {
            record.exception_code = match si_code {
                FPE_INTDIV => EXCEPTION_INT_DIVIDE_BY_ZERO,
                FPE_INTOVF => EXCEPTION_INT_OVERFLOW,
                FPE_FLTDIV => EXCEPTION_FLT_DIVIDE_BY_ZERO,
                FPE_FLTOVF => EXCEPTION_FLT_OVERFLOW,
                FPE_FLTUND => EXCEPTION_FLT_UNDERFLOW,
                FPE_FLTRES => EXCEPTION_FLT_INEXACT_RESULT,
                FPE_FLTINV => EXCEPTION_FLT_INVALID_OPERATION,
                _ => EXCEPTION_FLT_INVALID_OPERATION,
            };
        }
        _ => unsafe { reraise_default(sig) },
    }

    let mut ptrs = ExceptionPointers {
        exception_record: &mut record,
        context_record: &mut ctx,
    };

    if unsafe { dispatch_veh(&mut ptrs) } {
        unsafe { win64_to_ucontext(&ctx, uc) };
        return;
    }

    if unsafe { rtl_dispatch_exception(&mut record, &mut ctx) } {
        unsafe { win64_to_ucontext(&ctx, uc) };
        return;
    }

    unsafe { dispatch_unhandled(&mut ptrs) };
    unsafe { reraise_default(sig) };
}

extern "C" fn abort_handler(_sig: libc::c_int, _info: *mut libc::siginfo_t, _uctx: *mut c_void) {
    let hook = ABORT_HOOK.load(Ordering::Acquire);
    if hook != 0 {
        let f: fn() = unsafe { std::mem::transmute(hook) };
        f();
    }
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGABRT, &sa, null_mut());
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGABRT);
        libc::sigprocmask(libc::SIG_UNBLOCK, &set, null_mut());
        libc::raise(libc::SIGABRT);
    }
}

extern "C" fn usr2_handler(_sig: libc::c_int, _info: *mut libc::siginfo_t, uctx: *mut c_void) {
    super::threads::on_stack_dump_signal(uctx as *const libc::ucontext_t);
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_CODE: u32 = 0xE04C_5652;

    static SERIAL: Mutex<()> = Mutex::new(());
    static LOG: Mutex<Vec<char>> = Mutex::new(Vec::new());
    static HITS: AtomicUsize = AtomicUsize::new(0);
    static SELF_HANDLE: AtomicUsize = AtomicUsize::new(0);
    static VICTIM_HANDLE: AtomicUsize = AtomicUsize::new(0);

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        LOG.lock().unwrap().clear();
        HITS.store(0, Ordering::SeqCst);
        guard
    }

    fn log() -> Vec<char> {
        LOG.lock().unwrap().clone()
    }

    unsafe fn is_test_exception(ptrs: *mut ExceptionPointers) -> bool {
        unsafe { (*(*ptrs).exception_record).exception_code == TEST_CODE }
    }

    fn dispatch_test_exception() -> bool {
        let mut record = ExceptionRecord {
            exception_code: TEST_CODE,
            ..ExceptionRecord::default()
        };
        let mut ctx = Win64Context::default();
        let mut ptrs = ExceptionPointers {
            exception_record: &mut record,
            context_record: &mut ctx,
        };
        unsafe { dispatch_veh(&mut ptrs) }
    }

    unsafe extern "win64" fn count_hit(ptrs: *mut ExceptionPointers) -> i32 {
        if unsafe { is_test_exception(ptrs) } {
            HITS.fetch_add(1, Ordering::SeqCst);
        }
        0
    }

    unsafe extern "win64" fn log_a(ptrs: *mut ExceptionPointers) -> i32 {
        if unsafe { is_test_exception(ptrs) } {
            LOG.lock().unwrap().push('a');
        }
        0
    }

    unsafe extern "win64" fn log_b(ptrs: *mut ExceptionPointers) -> i32 {
        if unsafe { is_test_exception(ptrs) } {
            LOG.lock().unwrap().push('b');
        }
        0
    }

    unsafe extern "win64" fn log_c(ptrs: *mut ExceptionPointers) -> i32 {
        if unsafe { is_test_exception(ptrs) } {
            LOG.lock().unwrap().push('c');
        }
        0
    }

    unsafe extern "win64" fn remove_self_and_victim(ptrs: *mut ExceptionPointers) -> i32 {
        if unsafe { is_test_exception(ptrs) } {
            LOG.lock().unwrap().push('r');
            let me = SELF_HANDLE.swap(0, Ordering::SeqCst);
            let victim = VICTIM_HANDLE.swap(0, Ordering::SeqCst);
            assert_eq!(remove_vectored_exception_handler(me as *mut c_void), 1);
            assert_eq!(remove_vectored_exception_handler(victim as *mut c_void), 1);
        }
        0
    }

    #[test]
    fn dispatch_sees_handlers_while_writer_lock_held() {
        let _serial = serial();
        let handle = add_vectored_exception_handler(0, count_hit);
        let writer = VEH_WRITERS.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!dispatch_test_exception());
        drop(writer);
        assert_eq!(HITS.load(Ordering::SeqCst), 1);
        assert_eq!(remove_vectored_exception_handler(handle), 1);
        assert_eq!(remove_vectored_exception_handler(handle), 0);
    }

    #[test]
    fn more_than_32_handlers_all_dispatch() {
        let _serial = serial();
        let handles: Vec<_> = (0..40)
            .map(|_| add_vectored_exception_handler(0, count_hit))
            .collect();
        assert!(!dispatch_test_exception());
        assert_eq!(HITS.load(Ordering::SeqCst), 40);
        for h in handles {
            assert_eq!(remove_vectored_exception_handler(h), 1);
        }
        assert!(!dispatch_test_exception());
        assert_eq!(HITS.load(Ordering::SeqCst), 40);
    }

    #[test]
    fn remove_while_dispatching_keeps_old_table_valid() {
        let _serial = serial();
        let remover = add_vectored_exception_handler(0, remove_self_and_victim);
        let victim = add_vectored_exception_handler(0, log_b);
        let survivor = add_vectored_exception_handler(0, log_c);
        SELF_HANDLE.store(remover as usize, Ordering::SeqCst);
        VICTIM_HANDLE.store(victim as usize, Ordering::SeqCst);
        assert!(!dispatch_test_exception());
        assert_eq!(log(), ['r', 'b', 'c']);
        assert!(!dispatch_test_exception());
        assert_eq!(log(), ['r', 'b', 'c', 'c']);
        assert_eq!(remove_vectored_exception_handler(remover), 0);
        assert_eq!(remove_vectored_exception_handler(victim), 0);
        assert_eq!(remove_vectored_exception_handler(survivor), 1);
    }

    #[test]
    fn first_flag_orders_front() {
        let _serial = serial();
        let normal = add_vectored_exception_handler(0, log_a);
        let front = add_vectored_exception_handler(1, log_b);
        let back = add_vectored_exception_handler(0, log_c);
        assert!(!dispatch_test_exception());
        assert_eq!(log(), ['b', 'a', 'c']);
        for h in [normal, front, back] {
            assert_eq!(remove_vectored_exception_handler(h), 1);
        }
    }

    #[test]
    fn null_handle_removes_nothing() {
        let _serial = serial();
        let published = VEH_TABLES_PUBLISHED.get();
        assert_eq!(remove_vectored_exception_handler(null_mut()), 0);
        assert_eq!(
            remove_vectored_exception_handler(usize::MAX as *mut c_void),
            0
        );
        assert_eq!(VEH_TABLES_PUBLISHED.get(), published);
    }
}
