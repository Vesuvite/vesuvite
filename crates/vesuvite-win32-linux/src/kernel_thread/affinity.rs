use super::*;

fn sched_tid_for_handle(h: *mut c_void) -> Option<libc::pid_t> {
    if h as usize == CURRENT_THREAD_HANDLE {
        return Some(0);
    }
    thread_object_for_handle(h).map(|obj| obj.tid.load(Ordering::Acquire) as libc::pid_t)
}

fn mask_to_cpuset(mask: usize) -> libc::cpu_set_t {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for bit in 0..usize::BITS.min(64) {
            if (mask & (1usize << bit)) != 0 {
                libc::CPU_SET(bit as usize, &mut set);
            }
        }
        set
    }
}

fn cpuset_to_mask(set: &libc::cpu_set_t) -> usize {
    let mut mask = 0usize;
    for bit in 0..usize::BITS.min(64) {
        if unsafe { libc::CPU_ISSET(bit as usize, set) } {
            mask |= 1usize << bit;
        }
    }
    mask
}

pub(super) fn thread_affinity_mask(pid: libc::pid_t) -> Option<usize> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::sched_getaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    (rc == 0).then(|| cpuset_to_mask(&set))
}

static SETAFFINITY_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "sched", "setaffinity_failed")
        .what("sched_setaffinity failures");

fn apply_thread_affinity(thread: *mut c_void, affinity_mask: usize) -> Option<usize> {
    if !validate_affinity_mask(affinity_mask, sched_probe().process_mask) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return None;
    }
    let Some(pid) = sched_tid_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return None;
    };
    let Some(prev) = thread_affinity_mask(pid) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return None;
    };
    let set = mask_to_cpuset(affinity_mask);
    if unsafe { libc::sched_setaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0 {
        let errno = std::io::Error::last_os_error().raw_os_error();
        set_last_error(ERROR_INVALID_PARAMETER);
        let nth = SETAFFINITY_FAILED.hit();
        if should_warn_pow2(nth) {
            tracing::warn!(tid = pid, mask = affinity_mask, ?errno, nth, "sched_setaffinity failed");
        }
        return None;
    }
    Some(prev)
}

pub(super) unsafe extern "win64" fn set_thread_affinity_mask(
    thread: *mut c_void,
    affinity_mask: usize,
) -> usize {
    apply_thread_affinity(thread, affinity_mask).unwrap_or(0)
}

pub(super) unsafe extern "win64" fn set_thread_group_affinity(
    thread: *mut c_void,
    group_affinity: *const GroupAffinity,
    previous_group_affinity: *mut GroupAffinity,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ga = unsafe { *group_affinity };
    if ga.group != 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(prev_mask) = apply_thread_affinity(thread, ga.mask) else {
        return 0;
    };
    if !previous_group_affinity.is_null() {
        unsafe {
            *previous_group_affinity = GroupAffinity {
                mask: prev_mask,
                group: 0,
                reserved: [0; 3],
            };
        }
    }
    1
}

pub(super) unsafe extern "win64" fn get_thread_group_affinity(
    thread: *mut c_void,
    group_affinity: *mut GroupAffinity,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(pid) = sched_tid_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let Some(mask) = thread_affinity_mask(pid) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    unsafe {
        *group_affinity = GroupAffinity {
            mask,
            group: 0,
            reserved: [0; 3],
        };
    }
    1
}

pub(super) unsafe extern "win64" fn get_process_affinity_mask(
    process: *mut c_void,
    process_affinity_mask: *mut usize,
    system_affinity_mask: *mut usize,
) -> i32 {
    if process as usize != CURRENT_PROCESS_HANDLE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let probe = sched_probe();
    let (proc_mask, sys_mask) = (probe.process_mask as usize, probe.online_mask as usize);
    unsafe {
        if !process_affinity_mask.is_null() {
            *process_affinity_mask = proc_mask;
        }
        if !system_affinity_mask.is_null() {
            *system_affinity_mask = sys_mask;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_loader::linux::teb::get_last_error;

    #[test]
    fn get_process_affinity_mask_stays_process_wide_after_thread_pin() {
        let process = sched_probe().process_mask as usize;
        let one = 1usize << process.trailing_zeros();
        std::thread::spawn(move || {
            let me = CURRENT_THREAD_HANDLE as *mut c_void;
            assert_eq!(unsafe { set_thread_affinity_mask(me, one) }, process);
            let (mut proc_mask, mut sys_mask) = (0usize, 0usize);
            let pseudo = CURRENT_PROCESS_HANDLE as *mut c_void;
            assert_eq!(
                unsafe { get_process_affinity_mask(pseudo, &mut proc_mask, &mut sys_mask) },
                1
            );
            assert_eq!(proc_mask, process);
            assert_eq!(sys_mask as u64, sched_probe().online_mask);
        })
        .join()
        .expect("affinity thread panicked");
    }

    #[test]
    fn set_thread_group_affinity_rejects_nonzero_group() {
        let process = sched_probe().process_mask as usize;
        std::thread::spawn(move || {
            let me = CURRENT_THREAD_HANDLE as *mut c_void;
            let wrong_group = GroupAffinity {
                mask: process,
                group: 1,
                reserved: [0; 3],
            };
            let mut prev = GroupAffinity::default();
            assert_eq!(
                unsafe { set_thread_group_affinity(me, &wrong_group, &mut prev) },
                0
            );
            assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
            let empty = GroupAffinity {
                mask: 0,
                ..wrong_group
            };
            assert_eq!(unsafe { set_thread_group_affinity(me, &empty, &mut prev) }, 0);
            let mut ga = GroupAffinity::default();
            assert_eq!(unsafe { get_thread_group_affinity(me, &mut ga) }, 1);
            assert_eq!(ga.mask, process);
        })
        .join()
        .expect("group affinity thread panicked");
    }
}
