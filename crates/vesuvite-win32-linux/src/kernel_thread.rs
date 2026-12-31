use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_loader::linux::teb::{
    current_teb, fls_alloc, fls_free, fls_get_value, fls_set_value, set_last_error, tls_alloc,
    tls_free, tls_get_value, tls_set_value,
};
use vesuvite_loader::linux::threads::{
    ThreadObject, Win64StartRoutine, current_or_register_thread, spawn_win64_thread,
};

use crate::handles::{self, CURRENT_PROCESS_HANDLE, CURRENT_THREAD_HANDLE, WaitKind, current_tid};
use crate::kernel_fs::{FileTime, filetime_to_unix};

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
const STILL_ACTIVE: u32 = 259;

const CREATE_SUSPENDED: u32 = 0x0000_0004;

const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_NUMA_NODE: u32 = 1;
const RELATION_CACHE: u32 = 2;
const RELATION_PROCESSOR_PACKAGE: u32 = 3;
const RELATION_GROUP: u32 = 4;
const RELATION_ALL: u32 = 0xFFFF;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GroupAffinity {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ProcessorNumber {
    pub group: u16,
    pub number: u8,
    pub reserved: u8,
}

#[repr(C)]
struct StartupInfoW {
    cb: u32,
    reserved: *mut u16,
    desktop: *mut u16,
    title: *mut u16,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    std_input: *mut c_void,
    std_output: *mut c_void,
    std_error: *mut c_void,
}

#[repr(C)]
struct StartupInfoA {
    cb: u32,
    reserved: *mut c_char,
    desktop: *mut c_char,
    title: *mut c_char,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    std_input: *mut c_void,
    std_output: *mut c_void,
    std_error: *mut c_void,
}

static THREAD_REGISTRY: LazyLock<Mutex<HashMap<u32, Weak<ThreadObject>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(super) fn register_thread(obj: &Arc<ThreadObject>) {
    if obj.exited.load(Ordering::Acquire) {
        return;
    }
    let tid = obj.tid.load(Ordering::Acquire);
    let weak = Arc::downgrade(obj);
    let inserted = {
        let mut reg = THREAD_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if obj.exited.load(Ordering::Acquire) {
            false
        } else {
            let already = reg.get(&tid).is_some_and(|w| Weak::ptr_eq(w, &weak));
            if !already {
                reg.insert(tid, Weak::clone(&weak));
            }
            obj.mark_registered();
            !already
        }
    };
    if inserted {
        obj.add_exit_callback(Box::new(move || {
            let mut reg = THREAD_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            if reg.get(&tid).is_some_and(|w| Weak::ptr_eq(w, &weak)) {
                reg.remove(&tid);
            }
        }));
    }
}

pub(super) fn current_thread_object() -> Arc<ThreadObject> {
    let obj = current_or_register_thread();
    if !obj.is_registered() {
        register_thread(&obj);
    }
    obj
}

#[derive(Clone, Debug)]
pub(crate) struct CoreTopology {
    pub mask: u64,
    pub efficiency_class: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct CacheTopology {
    pub level: u8,
    pub associativity: u8,
    pub line_size: u16,
    pub size_bytes: u32,
    pub cache_type: u32,
    pub mask: u64,
}

unsafe fn utf16_to_string(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        Some(String::from_utf16_lossy(std::slice::from_raw_parts(
            ptr, len,
        )))
    }
}

unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { Some(CStr::from_ptr(ptr).to_string_lossy().into_owned()) }
}
mod sched_probe;
mod topology;
mod lifecycle;
mod affinity;
mod misc;
mod env;
mod threadpool;
pub(crate) use sched_probe::*;
pub(crate) use topology::*;
pub(crate) use lifecycle::*;
use affinity::*;
pub(crate) use misc::*;
use env::*;
pub(crate) use threadpool::*;

pub fn resolve(name: &str) -> Option<usize> {
    let addr: usize = match name {
        "CallbackMayRunLong" => callback_may_run_long as *const () as usize,
        "CloseThreadpoolTimer" => close_threadpool_timer as *const () as usize,
        "CloseThreadpoolWork" => close_threadpool_work as *const () as usize,
        "CreateThread" => create_thread as *const () as usize,
        "CreateThreadpoolTimer" => create_threadpool_timer as *const () as usize,
        "CreateThreadpoolWork" => create_threadpool_work as *const () as usize,
        "DisassociateCurrentThreadFromCallback" => {
            disassociate_current_thread_from_callback as *const () as usize
        }
        "ExitProcess" => exit_process as *const () as usize,
        "ExitThread" => exit_thread as *const () as usize,
        "FlsAlloc" => win_fls_alloc as *const () as usize,
        "FlsFree" => win_fls_free as *const () as usize,
        "FlsGetValue" => win_fls_get_value as *const () as usize,
        "FlsSetValue" => win_fls_set_value as *const () as usize,
        "FreeEnvironmentStringsW" => free_environment_strings_w as *const () as usize,
        "GetCommandLineA" => get_command_line_a as *const () as usize,
        "GetCommandLineW" => get_command_line_w as *const () as usize,
        "GetCurrentDirectoryA" => get_current_directory_a as *const () as usize,
        "GetCurrentDirectoryW" => get_current_directory_w as *const () as usize,
        "GetCurrentProcess" => get_current_process as *const () as usize,
        "GetCurrentProcessId" => get_current_process_id as *const () as usize,
        "GetCurrentProcessorNumber" => get_current_processor_number as *const () as usize,
        "GetCurrentProcessorNumberEx" => get_current_processor_number_ex as *const () as usize,
        "GetCurrentThread" => get_current_thread as *const () as usize,
        "GetCurrentThreadId" => get_current_thread_id as *const () as usize,
        "GetCurrentThreadStackLimits" => get_current_thread_stack_limits as *const () as usize,
        "GetEnvironmentStringsW" => get_environment_strings_w as *const () as usize,
        "GetEnvironmentVariableA" => get_environment_variable_a as *const () as usize,
        "GetEnvironmentVariableW" => get_environment_variable_w as *const () as usize,
        "GetExitCodeProcess" => get_exit_code_process as *const () as usize,
        "GetExitCodeThread" => get_exit_code_thread as *const () as usize,
        "GetLogicalProcessorInformationEx" => {
            get_logical_processor_information_ex as *const () as usize
        }
        "GetProcessAffinityMask" => get_process_affinity_mask as *const () as usize,
        "GetProcessId" => get_process_id as *const () as usize,
        "GetStartupInfoA" => get_startup_info_a as *const () as usize,
        "GetStartupInfoW" => get_startup_info_w as *const () as usize,
        "GetThreadDescription" => get_thread_description as *const () as usize,
        "GetThreadGroupAffinity" => get_thread_group_affinity as *const () as usize,
        "GetThreadId" => get_thread_id as *const () as usize,
        "GetThreadPriority" => get_thread_priority as *const () as usize,
        "IsProcessorFeaturePresent" => is_processor_feature_present as *const () as usize,
        "IsThreadpoolTimerSet" => is_threadpool_timer_set as *const () as usize,
        "OpenThread" => open_thread as *const () as usize,
        "ResumeThread" => resume_thread as *const () as usize,
        "SetCurrentDirectoryA" => set_current_directory_a as *const () as usize,
        "SetCurrentDirectoryW" => set_current_directory_w as *const () as usize,
        "SetEnvironmentVariableA" => set_environment_variable_a as *const () as usize,
        "SetEnvironmentVariableW" => set_environment_variable_w as *const () as usize,
        "SetProcessPriorityBoost" => set_process_priority_boost as *const () as usize,
        "SetThreadAffinityMask" => set_thread_affinity_mask as *const () as usize,
        "SetThreadDescription" => set_thread_description as *const () as usize,
        "SetThreadGroupAffinity" => set_thread_group_affinity as *const () as usize,
        "SetThreadIdealProcessor" => set_thread_ideal_processor as *const () as usize,
        "SetThreadIdealProcessorEx" => set_thread_ideal_processor_ex as *const () as usize,
        "SetThreadPriority" => set_thread_priority as *const () as usize,
        "SetThreadpoolTimer" => set_threadpool_timer as *const () as usize,
        "SubmitThreadpoolWork" => submit_threadpool_work as *const () as usize,
        "SuspendThread" => suspend_thread as *const () as usize,
        "SwitchToThread" => switch_to_thread as *const () as usize,
        "TerminateProcess" => terminate_process as *const () as usize,
        "TerminateThread" => terminate_thread as *const () as usize,
        "TlsAlloc" => win_tls_alloc as *const () as usize,
        "TlsFree" => win_tls_free as *const () as usize,
        "TlsGetValue" => win_tls_get_value as *const () as usize,
        "TlsSetValue" => win_tls_set_value as *const () as usize,
        "TrySubmitThreadpoolCallback" => try_submit_threadpool_callback as *const () as usize,
        "WaitForThreadpoolTimerCallbacks" => {
            wait_for_threadpool_timer_callbacks as *const () as usize
        }
        "WaitForThreadpoolWorkCallbacks" => {
            wait_for_threadpool_work_callbacks as *const () as usize
        }
        _ => return None,
    };
    Some(addr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Barrier, mpsc};

    fn wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn read_description(handle: *mut c_void) -> String {
        let mut ptr: *mut u16 = std::ptr::null_mut();
        let hr = unsafe { get_thread_description(handle, &mut ptr) };
        assert_eq!(hr, 0);
        assert!(!ptr.is_null());
        let name = unsafe { utf16_to_string(ptr) }.unwrap_or_default();
        unsafe { crate::kernel_mem::LocalFree(ptr.cast()) };
        name
    }

    #[test]
    fn adopted_thread_finishes_before_exit() {
        let (obj, tid) = std::thread::spawn(|| {
            let name = wide_nul("adopted-worker");
            let hr = unsafe { set_thread_description(CURRENT_THREAD_HANDLE as *mut c_void, name.as_ptr()) };
            assert_eq!(hr, 0);
            assert_eq!(
                unsafe { set_thread_priority(CURRENT_THREAD_HANDLE as *mut c_void, 1) },
                1
            );
            assert_eq!(
                read_description(CURRENT_THREAD_HANDLE as *mut c_void),
                "adopted-worker"
            );
            assert_eq!(
                unsafe { get_thread_priority(CURRENT_THREAD_HANDLE as *mut c_void) },
                1
            );
            let obj = current_or_register_thread();
            let tid = obj.tid.load(Ordering::Acquire);
            assert_eq!(obj.with_live(|| 42), Some(42));
            let reg_has_obj = THREAD_REGISTRY
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&tid)
                .and_then(Weak::upgrade)
                .is_some_and(|found| Arc::ptr_eq(&found, &obj));
            assert!(reg_has_obj);
            (obj, tid)
        })
        .join()
        .expect("adopted thread panicked");

        assert!(obj.exited.load(Ordering::Acquire));
        assert_eq!(obj.exit_code.load(Ordering::Acquire), 0);
        assert_eq!(obj.with_live(|| 42), None);
        assert_eq!(obj.name(), "adopted-worker");
        assert_eq!(obj.priority(), 1);
        let still_registered = THREAD_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&tid);
        assert!(!still_registered);
        assert!(unsafe { open_thread(0, 0, tid) }.is_null());
    }

    #[test]
    fn tid_reuse_cannot_alias_metadata() {
        let (obj1, tid1) = std::thread::spawn(|| {
            let name = wide_nul("old-thread");
            assert_eq!(
                unsafe { set_thread_description(CURRENT_THREAD_HANDLE as *mut c_void, name.as_ptr()) },
                0
            );
            assert_eq!(
                unsafe { set_thread_priority(CURRENT_THREAD_HANDLE as *mut c_void, 2) },
                1
            );
            let obj = current_or_register_thread();
            let tid = obj.tid.load(Ordering::Acquire);
            (obj, tid)
        })
        .join()
        .expect("first thread panicked");

        assert!(obj1.exited.load(Ordering::Acquire));
        let h1 = handles::insert_thread_wait(Arc::clone(&obj1)) as *mut c_void;

        let ready = Arc::new(Barrier::new(2));
        let done = Arc::new(Barrier::new(2));
        let (tx, rx) = mpsc::channel();
        let ready_t2 = Arc::clone(&ready);
        let done_t2 = Arc::clone(&done);
        let t2 = std::thread::spawn(move || {
            let obj2 = current_or_register_thread();
            obj2.tid.store(tid1, Ordering::Release);
            register_thread(&obj2);
            let name = wide_nul("new-thread");
            assert_eq!(
                unsafe { set_thread_description(CURRENT_THREAD_HANDLE as *mut c_void, name.as_ptr()) },
                0
            );
            assert_eq!(
                unsafe { set_thread_priority(CURRENT_THREAD_HANDLE as *mut c_void, -1) },
                1
            );
            let h2 = handles::insert_thread_wait(Arc::clone(&obj2));
            tx.send((obj2, h2)).unwrap();
            ready_t2.wait();
            done_t2.wait();
        });

        let (obj2, h2_raw) = rx.recv().unwrap();
        let h2 = h2_raw as *mut c_void;
        ready.wait();

        assert_eq!(unsafe { get_thread_id(h1) }, tid1);
        assert_eq!(unsafe { get_thread_id(h2) }, tid1);
        assert_eq!(read_description(h1), "old-thread");
        assert_eq!(unsafe { get_thread_priority(h1) }, 2);
        assert_eq!(read_description(h2), "new-thread");
        assert_eq!(unsafe { get_thread_priority(h2) }, -1);

        let updated_old = wide_nul("stale-old");
        assert_eq!(unsafe { set_thread_description(h1, updated_old.as_ptr()) }, 0);
        assert_eq!(unsafe { set_thread_priority(h1, 5) }, 1);
        assert_eq!(read_description(h1), "stale-old");
        assert_eq!(unsafe { get_thread_priority(h1) }, 5);
        assert_eq!(read_description(h2), "new-thread");
        assert_eq!(unsafe { get_thread_priority(h2) }, -1);

        let h_open = unsafe { open_thread(0, 0, tid1) };
        assert!(!h_open.is_null());
        let opened_obj = thread_object_for_handle(h_open).expect("opened handle must resolve");
        assert!(Arc::ptr_eq(&opened_obj, &obj2));
        assert_eq!(read_description(h_open), "new-thread");
        assert_eq!(unsafe { get_thread_priority(h_open) }, -1);

        done.wait();
        t2.join().expect("second thread panicked");

        assert!(obj2.exited.load(Ordering::Acquire));
        let reg_has_tid = THREAD_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&tid1);
        assert!(!reg_has_tid);

        handles::close(h1 as usize);
        handles::close(h2 as usize);
        handles::close(h_open as usize);

        let race_tid = 0x7fff_1234u32;
        let old_ready = Arc::new(Barrier::new(2));
        let old_exit = Arc::new(Barrier::new(2));
        let new_ready = Arc::new(Barrier::new(2));
        let new_exit = Arc::new(Barrier::new(2));
        let (old_tx, old_rx) = mpsc::channel();
        let (new_tx, new_rx) = mpsc::channel();

        let old_ready_c = Arc::clone(&old_ready);
        let old_exit_c = Arc::clone(&old_exit);
        let t_old = std::thread::spawn(move || {
            let obj = current_or_register_thread();
            obj.tid.store(race_tid, Ordering::Release);
            obj.set_name("race-old".to_string());
            register_thread(&obj);
            old_tx.send(obj).unwrap();
            old_ready_c.wait();
            old_exit_c.wait();
        });
        let old_race = old_rx.recv().unwrap();
        old_ready.wait();

        let new_ready_c = Arc::clone(&new_ready);
        let new_exit_c = Arc::clone(&new_exit);
        let t_new = std::thread::spawn(move || {
            let obj = current_or_register_thread();
            obj.tid.store(race_tid, Ordering::Release);
            obj.set_name("race-replacement".to_string());
            register_thread(&obj);
            new_tx.send(obj).unwrap();
            new_ready_c.wait();
            new_exit_c.wait();
        });
        let replacement = new_rx.recv().unwrap();
        new_ready.wait();

        old_exit.wait();
        t_old.join().expect("old race thread panicked");
        assert!(old_race.exited.load(Ordering::Acquire));

        let h_race = unsafe { open_thread(0, 0, race_tid) };
        assert!(!h_race.is_null());
        let race_obj = thread_object_for_handle(h_race).expect("replacement handle must survive old cleanup");
        assert!(Arc::ptr_eq(&race_obj, &replacement));
        assert_eq!(read_description(h_race), "race-replacement");
        handles::close(h_race as usize);

        new_exit.wait();
        t_new.join().expect("replacement race thread panicked");
        assert!(replacement.exited.load(Ordering::Acquire));
        assert!(unsafe { open_thread(0, 0, race_tid) }.is_null());
    }

    #[test]
    fn pseudo_handle_is_tls_object() {
        std::thread::spawn(|| {
            let from_pseudo = thread_object_for_handle(CURRENT_THREAD_HANDLE as *mut c_void)
                .expect("pseudo handle must resolve");
            let from_loader = current_or_register_thread();
            assert!(Arc::ptr_eq(&from_pseudo, &from_loader));

            let dup = handles::duplicate(CURRENT_THREAD_HANDLE).expect("duplicate must succeed");
            let dup_ptr = dup as *mut c_void;
            let from_dup = thread_object_for_handle(dup_ptr).expect("dup handle must resolve");
            assert!(Arc::ptr_eq(&from_pseudo, &from_dup));

            let name = wide_nul("tls-identity");
            assert_eq!(
                unsafe { set_thread_description(CURRENT_THREAD_HANDLE as *mut c_void, name.as_ptr()) },
                0
            );
            assert_eq!(read_description(dup_ptr), "tls-identity");

            assert_eq!(unsafe { set_thread_priority(dup_ptr, -2) }, 1);
            assert_eq!(
                unsafe { get_thread_priority(CURRENT_THREAD_HANDLE as *mut c_void) },
                -2
            );

            handles::close(dup);
        })
        .join()
        .expect("pseudo handle thread panicked");
    }
}
