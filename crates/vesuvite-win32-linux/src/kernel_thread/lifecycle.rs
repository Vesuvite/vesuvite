use super::*;
use vesuvite_loader::linux::threads::SuspendError;

pub(crate) fn spawn_win32_thread(
    stack_size: usize,
    entry: Win64StartRoutine,
    parameter: *mut c_void,
    suspended: bool,
    thread_id: *mut u32,
) -> Option<usize> {
    let obj = spawn_win64_thread(entry, parameter, stack_size, suspended, None).ok()?;
    let tid = obj.tid.load(Ordering::Acquire);
    if !thread_id.is_null() {
        unsafe { *thread_id = tid };
    }
    register_thread(&obj);
    Some(handles::insert_thread_wait(obj))
}

pub(super) unsafe extern "win64" fn create_thread(
    _security_attributes: *const c_void,
    stack_size: usize,
    start_address: Option<Win64StartRoutine>,
    parameter: *mut c_void,
    creation_flags: u32,
    thread_id: *mut u32,
) -> *mut c_void {
    let Some(entry) = start_address else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let suspended = (creation_flags & CREATE_SUSPENDED) != 0;
    match spawn_win32_thread(stack_size, entry, parameter, suspended, thread_id) {
        Some(h) => h as *mut c_void,
        None => {
            set_last_error(ERROR_ACCESS_DENIED);
            std::ptr::null_mut()
        }
    }
}

pub(super) unsafe extern "win64" fn get_current_thread() -> *mut c_void {
    CURRENT_THREAD_HANDLE as *mut c_void
}

pub(super) unsafe extern "win64" fn get_current_process() -> *mut c_void {
    CURRENT_PROCESS_HANDLE as *mut c_void
}

pub(super) unsafe extern "win64" fn get_current_thread_id() -> u32 {
    current_tid()
}

pub(super) unsafe extern "win64" fn get_current_process_id() -> u32 {
    unsafe { libc::getpid() as u32 }
}

pub(super) unsafe extern "win64" fn get_process_id(process: *mut c_void) -> u32 {
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { libc::getpid() as u32 }
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub(super) unsafe extern "win64" fn get_thread_id(thread: *mut c_void) -> u32 {
    if let Some(tid) = tid_for_thread_handle(thread) {
        tid
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub(super) unsafe extern "win64" fn open_thread(
    _desired_access: u32,
    _inherit_handle: i32,
    thread_id: u32,
) -> *mut c_void {
    if thread_id == current_tid() {
        return CURRENT_THREAD_HANDLE as *mut c_void;
    }
    let found = THREAD_REGISTRY
        .lock()
        .ok()
        .and_then(|reg| reg.get(&thread_id).and_then(Weak::upgrade))
        .filter(|obj| !obj.exited.load(Ordering::Acquire));
    if let Some(obj) = found {
        handles::insert_thread_wait(obj) as *mut c_void
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        std::ptr::null_mut()
    }
}

pub(super) unsafe extern "win64" fn resume_thread(thread: *mut c_void) -> u32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        return 0;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return u32::MAX;
    };
    obj.resume()
}

const ERROR_NOT_SUPPORTED: u32 = 50;

static SUSPEND_RUNNING: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "thread", "suspend_running")
        .what("SuspendThread on another running thread refused");
static PRIORITY_DENIED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "thread", "priority_denied")
        .what("setpriority calls denied by OS");

pub(super) unsafe extern "win64" fn suspend_thread(thread: *mut c_void) -> u32 {
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return u32::MAX;
    };
    let is_self = thread as usize == CURRENT_THREAD_HANDLE
        || obj.tid.load(Ordering::Acquire) == current_tid();
    if is_self {
        return obj.suspend_self();
    }
    match obj.try_suspend() {
        Ok(prev) => prev,
        Err(SuspendError::Running) => {
            set_last_error(ERROR_NOT_SUPPORTED);
            let nth = SUSPEND_RUNNING.hit();
            if should_warn_pow2(nth) {
                tracing::warn!(
                    tid = obj.tid.load(Ordering::Acquire),
                    name = %obj.name(),
                    nth,
                    "SuspendThread on a running thread refused"
                );
            }
            u32::MAX
        }
    }
}

pub(super) unsafe extern "win64" fn get_exit_code_thread(thread: *mut c_void, exit_code: *mut u32) -> i32 {
    if exit_code.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if thread as usize == CURRENT_THREAD_HANDLE {
        unsafe { *exit_code = STILL_ACTIVE };
        return 1;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let code = if obj.exited.load(Ordering::Acquire) {
        obj.exit_code.load(Ordering::Acquire)
    } else {
        STILL_ACTIVE
    };
    unsafe { *exit_code = code };
    1
}

pub(super) unsafe extern "win64" fn get_exit_code_process(process: *mut c_void, exit_code: *mut u32) -> i32 {
    if exit_code.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { *exit_code = STILL_ACTIVE };
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub(super) unsafe extern "win64" fn terminate_thread(thread: *mut c_void, exit_code: u32) -> i32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        unsafe { exit_thread(exit_code) };
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
}

pub(super) unsafe extern "win64" fn exit_thread(exit_code: u32) -> ! {
    vesuvite_loader::linux::threads::finish_current_thread(exit_code);
    unsafe { libc::pthread_exit((exit_code as usize) as *mut c_void) }
}

pub(super) unsafe extern "win64" fn exit_process(exit_code: u32) -> ! {
    crate::run_pre_exit_hook();
    unsafe { libc::_exit(exit_code as i32) }
}

pub(super) unsafe extern "win64" fn terminate_process(process: *mut c_void, exit_code: u32) -> i32 {
    if process as usize == CURRENT_PROCESS_HANDLE {
        crate::run_pre_exit_hook();
        unsafe { libc::_exit(exit_code as i32) }
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
}

pub(super) unsafe extern "win64" fn set_thread_priority(thread: *mut c_void, priority: i32) -> i32 {
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    obj.set_priority(priority);
    // Map Win32 thread priority (-15..+15) to Linux nice value best-effort.
    let nice = match priority {
        ..=-15 => 19,
        -14..=-2 => 10,
        -1 => 5,
        0 => 0,
        1 => -2,
        2 => -5,
        3.. => -10,
    };
    let apply = |who: libc::id_t| {
        let rc = unsafe { libc::setpriority(libc::PRIO_PROCESS, who, nice) };
        (rc != 0).then(|| std::io::Error::last_os_error().raw_os_error())
    };
    let (who, denied) = if thread as usize == CURRENT_THREAD_HANDLE {
        (0, apply(0))
    } else {
        let tid = obj.tid.load(Ordering::Acquire);
        (tid, obj.with_live(|| apply(tid as libc::id_t)).flatten())
    };
    if let Some(errno) = denied {
        let nth = PRIORITY_DENIED.hit();
        if should_warn_pow2(nth) {
            tracing::warn!(
                tid = who,
                priority,
                nice,
                ?errno,
                nth,
                "setpriority denied; stored priority kept"
            );
        }
    }
    1
}

pub(super) unsafe extern "win64" fn get_thread_priority(thread: *mut c_void) -> i32 {
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0x7FFF_FFFF;
    };
    obj.priority()
}

pub(super) unsafe extern "win64" fn set_process_priority_boost(
    _process: *mut c_void,
    _disable_boost: i32,
) -> i32 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    static HOLD: Barrier = Barrier::new(2);

    unsafe extern "win64" fn hold_entry(_param: *mut c_void) -> u32 {
        HOLD.wait();
        0
    }

    #[test]
    fn suspend_running_thread_sets_error_not_supported_and_counts() {
        let mut tid = 0u32;
        let handle = spawn_win32_thread(0, hold_entry, std::ptr::null_mut(), false, &mut tid)
            .expect("spawn") as *mut c_void;
        let before = SUSPEND_RUNNING.get();
        set_last_error(ERROR_SUCCESS);
        assert_eq!(unsafe { suspend_thread(handle) }, u32::MAX);
        assert_eq!(
            vesuvite_loader::linux::teb::get_last_error(),
            ERROR_NOT_SUPPORTED
        );
        assert!(SUSPEND_RUNNING.get() > before);
        let obj = thread_object_for_handle(handle).expect("handle resolves");
        assert_eq!(obj.suspend_count.load(Ordering::Acquire), 0);
        HOLD.wait();
        handles::close(handle as usize);
    }
}
