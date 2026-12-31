#![allow(dead_code)]

use vesuvite_core::faults::{FaultCounter, FaultKind};

pub(crate) static DISK_FREE_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.os", "disk_free_failed")
        .what("host free-space queries that failed");
pub(crate) static ANSI_DECODE_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.os", "ansi_decode_failed")
        .what("ANSI paths the host could not decode to UTF-16");
pub(crate) static LOGICAL_DRIVES_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.os", "logical_drives_failed")
        .what("host drive-mask queries that failed");
pub(crate) static PROCESS_COMMIT_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.os", "process_commit_failed")
        .what("process commit queries that failed");
pub(crate) static THREAD_PRIORITY_REFUSED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.os", "thread_priority_refused")
        .what("thread priority changes the host refused");
pub(crate) static PROCESS_START_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.os", "process_start_failed")
        .what("process start time queries that failed");

fn counted(counter: &'static FaultCounter, error: std::io::Error) -> std::io::Error {
    counter.hit();
    error
}

pub mod fs {
    use std::fs::{File, Metadata, OpenOptions};
    use std::io;
    use std::path::Path;

    use super::{ANSI_DECODE_FAILED, DISK_FREE_FAILED, counted};

    pub fn file_read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, offset)
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, offset)
        }
    }

    pub fn file_write_at(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            file.seek_write(buf, offset)
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileExt;
            file.write_at(buf, offset)
        }
    }

    pub fn file_meta_size_and_mtime_100ns(meta: &Metadata) -> (u64, u64) {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            (meta.file_size(), meta.last_write_time())
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            const WINDOWS_TICK_EPOCH_SECS: i64 = 11_644_473_600;
            let secs = meta.mtime().saturating_add(WINDOWS_TICK_EPOCH_SECS).max(0) as u64;
            let nsec = meta.mtime_nsec().max(0) as u64;
            let mtime = secs.saturating_mul(10_000_000).saturating_add(nsec / 100);
            (meta.len(), mtime)
        }
    }

    pub fn open_shared(opts: &mut OpenOptions, read: bool, write: bool) {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};
            let mut mode = 0u32;
            if read {
                mode |= FILE_SHARE_READ;
            }
            if write {
                mode |= FILE_SHARE_WRITE;
            }
            opts.share_mode(mode);
        }
        #[cfg(target_os = "linux")]
        {
            let _ = (opts, read, write);
        }
    }

    pub fn disk_free_bytes(dir: &Path) -> io::Result<u64> {
        disk_free_query(dir).map_err(|e| counted(&DISK_FREE_FAILED, e))
    }

    fn disk_free_query(dir: &Path) -> io::Result<u64> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
            if wide[..wide.len() - 1].contains(&0) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "path contains a NUL",
                ));
            }
            let mut free = 0u64;
            let null = std::ptr::null_mut();
            let ok = unsafe {
                windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                    wide.as_ptr(),
                    &mut free,
                    null,
                    null,
                )
            };
            if ok != 0 {
                Ok(free)
            } else {
                Err(io::Error::last_os_error())
            }
        }
        #[cfg(target_os = "linux")]
        {
            let cpath = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains a NUL"))?;
            let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statvfs(cpath.as_ptr(), &mut st) } == 0 {
                Ok((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
            } else {
                Err(io::Error::last_os_error())
            }
        }
    }

    pub fn path_to_utf16(path: &Path) -> Vec<u16> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            path.as_os_str().encode_wide().collect()
        }
        #[cfg(target_os = "linux")]
        {
            path.to_string_lossy().encode_utf16().collect()
        }
    }

    pub fn ansi_to_utf16(bytes: &[u8]) -> io::Result<Vec<u16>> {
        ansi_decode(bytes).map_err(|e| counted(&ANSI_DECODE_FAILED, e))
    }

    fn ansi_decode(bytes: &[u8]) -> io::Result<Vec<u16>> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar};
            if bytes.is_empty() {
                return Ok(Vec::new());
            }
            let src_len = i32::try_from(bytes.len()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ANSI path exceeds i32::MAX bytes",
                )
            })?;
            let len = unsafe {
                MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), src_len, std::ptr::null_mut(), 0)
            };
            if len <= 0 {
                return Err(io::Error::last_os_error());
            }
            let mut out = vec![0u16; len as usize];
            let written = unsafe {
                MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), src_len, out.as_mut_ptr(), len)
            };
            if written != len {
                return Err(io::Error::last_os_error());
            }
            Ok(out)
        }
        #[cfg(target_os = "linux")]
        {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            Ok(text.encode_utf16().collect())
        }
    }

    /// Linux has no host drives, so its mask is 0 by design.
    pub fn logical_drives_mask() -> io::Result<u32> {
        #[cfg(windows)]
        {
            let mask = unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() };
            if mask == 0 {
                return Err(counted(
                    &super::LOGICAL_DRIVES_FAILED,
                    io::Error::last_os_error(),
                ));
            }
            Ok(mask)
        }
        #[cfg(target_os = "linux")]
        {
            Ok(0)
        }
    }
}

pub mod mem {
    use std::ffi::c_void;
    use std::io;

    pub unsafe fn virtual_protect(
        addr: *const c_void,
        size: usize,
        protect: u32,
        old: *mut u32,
    ) -> bool {
        #[cfg(windows)]
        {
            unsafe {
                windows_sys::Win32::System::Memory::VirtualProtect(addr, size, protect, old) != 0
            }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "VirtualProtect": unsafe extern "win64" fn(*const c_void, usize, u32, *mut u32) -> i32
            );
            unsafe { f(addr, size, protect, old) != 0 }
        }
    }

    pub unsafe fn virtual_alloc(
        addr: *const c_void,
        size: usize,
        alloc_type: u32,
        protect: u32,
    ) -> *mut c_void {
        #[cfg(windows)]
        {
            unsafe {
                windows_sys::Win32::System::Memory::VirtualAlloc(addr, size, alloc_type, protect)
            }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "VirtualAlloc": unsafe extern "win64" fn(*const c_void, usize, u32, u32) -> *mut c_void
            );
            unsafe { f(addr, size, alloc_type, protect) }
        }
    }

    pub unsafe fn virtual_free(addr: *mut c_void, size: usize, free_type: u32) -> bool {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(addr, size, free_type) != 0 }
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "VirtualFree": unsafe extern "win64" fn(*mut c_void, usize, u32) -> i32
            );
            unsafe { f(addr, size, free_type) != 0 }
        }
    }

    pub fn process_commit_bytes() -> io::Result<usize> {
        commit_query().map_err(|e| super::counted(&super::PROCESS_COMMIT_FAILED, e))
    }

    fn commit_query() -> io::Result<usize> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::ProcessStatus::{
                K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut counters = PROCESS_MEMORY_COUNTERS {
                cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                ..Default::default()
            };
            let ok =
                unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(counters.PagefileUsage)
        }
        #[cfg(target_os = "linux")]
        {
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if page_size <= 0 {
                return Err(io::Error::other(format!(
                    "sysconf(_SC_PAGESIZE) returned {page_size}"
                )));
            }
            let statm = std::fs::read_to_string("/proc/self/statm")?;
            let pages = statm
                .split_whitespace()
                .nth(1)
                .and_then(|field| field.parse::<usize>().ok())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "unparseable /proc/self/statm")
                })?;
            Ok(pages.saturating_mul(page_size as usize))
        }
    }
}

pub mod sys {
    use std::ffi::c_void;
    use std::io;
    use std::time::Instant;

    pub fn sleep_ms(ms: u32) {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
        }
        #[cfg(target_os = "linux")]
        {
            if ms == 0 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_millis(u64::from(ms)));
            }
        }
    }

    pub fn current_tid() -> u32 {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
        }
        #[cfg(target_os = "linux")]
        {
            unsafe { libc::syscall(libc::SYS_gettid) as u32 }
        }
    }

    pub fn set_current_thread_priority(win_prio: i32) -> io::Result<()> {
        let result = (|| {
            #[cfg(windows)]
            {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
                if unsafe { SetThreadPriority(GetCurrentThread(), win_prio) } == 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            }
            #[cfg(target_os = "linux")]
            {
                let nice = match win_prio {
                    p if p >= 15 => -15,
                    2..=14 => -10,
                    1 => -5,
                    0 => 0,
                    -1 => 5,
                    -2 => 10,
                    _ => 15,
                };
                if unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            }
        })();
        result.map_err(|e| super::counted(&super::THREAD_PRIORITY_REFUSED, e))
    }

    pub fn terminate_current_process(code: u32) -> ! {
        vesuvite_core::log_queue::flush();
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
            unsafe { TerminateProcess(GetCurrentProcess(), code) };
            unreachable!("the process has ended")
        }
        #[cfg(target_os = "linux")]
        {
            unsafe { libc::_exit(code as i32) }
        }
    }

    pub fn get_last_error() -> u32 {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::Foundation::GetLastError() }
        }
        #[cfg(target_os = "linux")]
        {
            vesuvite_loader::linux::teb::get_last_error()
        }
    }

    pub fn set_last_error(code: u32) {
        #[cfg(windows)]
        {
            unsafe { windows_sys::Win32::Foundation::SetLastError(code) };
        }
        #[cfg(target_os = "linux")]
        {
            vesuvite_loader::linux::teb::set_last_error(code);
        }
    }

    #[must_use = "the event handle must be closed"]
    pub fn create_event(manual_reset: bool, initial_state: bool) -> io::Result<usize> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::CreateEventW;
            let handle = unsafe {
                CreateEventW(
                    std::ptr::null(),
                    i32::from(manual_reset),
                    i32::from(initial_state),
                    std::ptr::null(),
                )
            } as usize;
            if handle == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(handle)
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "CreateEventW": extern "win64" fn(*const c_void, i32, i32, *const u16) -> usize
            );
            let handle = f(
                std::ptr::null(),
                i32::from(manual_reset),
                i32::from(initial_state),
                std::ptr::null(),
            );
            if handle == 0 {
                return Err(io::Error::other(format!(
                    "CreateEventW failed (Win32 error {})",
                    get_last_error()
                )));
            }
            Ok(handle)
        }
    }

    #[must_use = "a failed SetEvent leaves its waiters unsignalled"]
    pub fn set_event(handle: usize) -> io::Result<()> {
        #[cfg(windows)]
        {
            if unsafe { windows_sys::Win32::System::Threading::SetEvent(handle as *mut c_void) }
                == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(target_os = "linux")]
        {
            let f = crate::modules::files::host!(
                "kernel32.dll",
                "SetEvent": extern "win64" fn(usize) -> i32
            );
            if f(handle) == 0 {
                return Err(io::Error::other(format!(
                    "SetEvent failed (Win32 error {})",
                    get_last_error()
                )));
            }
            Ok(())
        }
    }

    #[must_use = "a failed close leaks the handle"]
    pub fn close_handle(handle: usize) -> io::Result<()> {
        #[cfg(windows)]
        {
            if unsafe { windows_sys::Win32::Foundation::CloseHandle(handle as *mut c_void) } == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(target_os = "linux")]
        {
            if !vesuvite_win32_linux::handles::close(handle) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "not an open handle",
                ));
            }
            Ok(())
        }
    }

    pub fn capture_backtrace(skip: u32, out: &mut [*mut c_void]) -> usize {
        if out.is_empty() {
            return 0;
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
            let n = unsafe {
                RtlCaptureStackBackTrace(
                    skip,
                    out.len() as u32,
                    out.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            usize::from(n)
        }
        #[cfg(target_os = "linux")]
        {
            let n = unsafe {
                vesuvite_loader::linux::seh::rtl_capture_stack_back_trace(
                    skip,
                    out.len() as u32,
                    out.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            usize::from(n)
        }
    }

    pub fn process_start_instant() -> io::Result<Instant> {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        if let Some(start) = START.get() {
            return Ok(*start);
        }
        let start = start_query().map_err(|e| super::counted(&super::PROCESS_START_FAILED, e))?;
        Ok(*START.get_or_init(|| start))
    }

    fn start_query() -> io::Result<Instant> {
        #[cfg(windows)]
        {
            use std::time::{Duration, SystemTime, UNIX_EPOCH};
            use windows_sys::Win32::Foundation::FILETIME;
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
            let zero = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
            let ok = unsafe {
                GetProcessTimes(
                    GetCurrentProcess(),
                    &mut created,
                    &mut exited,
                    &mut kernel,
                    &mut user,
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let now = Instant::now();
            let created =
                (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
            let created = Duration::from_nanos(created.saturating_mul(100));
            let since_unix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(io::Error::other)?;
            let since_1601 = since_unix + Duration::from_secs(11_644_473_600);
            since_1601
                .checked_sub(created)
                .and_then(|age| now.checked_sub(age))
                .ok_or_else(|| io::Error::other("process creation time is after the clock"))
        }
        #[cfg(target_os = "linux")]
        {
            let now = Instant::now();
            let ticks_per_sec = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
            if ticks_per_sec <= 0 {
                return Err(io::Error::other(format!(
                    "sysconf(_SC_CLK_TCK) returned {ticks_per_sec}"
                )));
            }
            let ticks_per_sec = ticks_per_sec as f64;
            let stat = std::fs::read_to_string("/proc/self/stat")?;
            let start_ticks = stat
                .rsplit_once(')')
                .and_then(|(_, rest)| rest.split_whitespace().nth(19)?.parse::<u64>().ok())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "unparseable /proc/self/stat")
                })?;
            let uptime = std::fs::read_to_string("/proc/uptime")?
                .split_whitespace()
                .next()
                .and_then(|field| field.parse::<f64>().ok())
                .filter(|secs| secs.is_finite())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "unparseable /proc/uptime")
                })?;
            let age_secs = uptime - start_ticks as f64 / ticks_per_sec;
            if age_secs < -1.0 / ticks_per_sec {
                return Err(io::Error::other(
                    "process start is later than the system uptime",
                ));
            }
            now.checked_sub(std::time::Duration::from_secs_f64(age_secs.max(0.0)))
                .ok_or_else(|| io::Error::other("process age exceeds the monotonic clock"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn disk_free_of_a_real_folder_is_known() {
        let free = fs::disk_free_bytes(&std::env::temp_dir()).unwrap();
        assert!(free > 0);
    }

    #[test]
    fn disk_free_fails_and_counts_on_a_missing_path() {
        let missing = std::env::temp_dir().join(format!("vesuvite-os-absent-{}", std::process::id()));
        let before = DISK_FREE_FAILED.get();
        let err = fs::disk_free_bytes(&missing).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(DISK_FREE_FAILED.get() > before);
    }

    #[test]
    fn disk_free_fails_and_counts_on_a_nul_in_the_path() {
        let before = DISK_FREE_FAILED.get();
        let err = fs::disk_free_bytes(Path::new("a\0b")).unwrap_err();
        assert!(matches!(
            err.kind(),
            std::io::ErrorKind::InvalidInput | std::io::ErrorKind::NotFound
        ));
        assert!(DISK_FREE_FAILED.get() > before);
    }

    #[test]
    fn ansi_to_utf16_decodes_ascii_and_empty() {
        let expected: Vec<u16> = "C:\\save".encode_utf16().collect();
        assert_eq!(fs::ansi_to_utf16(b"C:\\save").unwrap(), expected);
        assert_eq!(fs::ansi_to_utf16(b"").unwrap(), Vec::<u16>::new());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ansi_to_utf16_rejects_invalid_utf8_and_counts() {
        let before = ANSI_DECODE_FAILED.get();
        let err = fs::ansi_to_utf16(b"caf\xe9").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(ANSI_DECODE_FAILED.get() > before);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ansi_to_utf16_keeps_valid_multibyte_utf8() {
        let expected: Vec<u16> = "café".encode_utf16().collect();
        assert_eq!(fs::ansi_to_utf16("café".as_bytes()).unwrap(), expected);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn logical_drives_mask_is_empty_on_linux_by_design() {
        let before = LOGICAL_DRIVES_FAILED.get();
        assert_eq!(fs::logical_drives_mask().unwrap(), 0);
        assert_eq!(LOGICAL_DRIVES_FAILED.get(), before);
    }

    #[test]
    fn process_commit_bytes_reads_this_process() {
        assert!(mem::process_commit_bytes().unwrap() > 0);
    }

    #[test]
    fn process_start_is_not_in_the_future_and_is_stable() {
        let first = sys::process_start_instant().unwrap();
        assert!(first <= std::time::Instant::now());
        assert_eq!(sys::process_start_instant().unwrap(), first);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn thread_priority_zero_is_accepted_and_a_boost_is_judged_by_the_host() {
        std::thread::spawn(|| {
            let before = THREAD_PRIORITY_REFUSED.get();
            sys::set_current_thread_priority(0).expect("nice 0 is always allowed");
            assert_eq!(THREAD_PRIORITY_REFUSED.get(), before);
            let boost = sys::set_current_thread_priority(15);
            assert_eq!(boost.is_err(), THREAD_PRIORITY_REFUSED.get() > before);
        })
        .join()
        .unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn events_roundtrip_and_an_invalid_handle_is_an_error() {
        let handle = sys::create_event(true, false).unwrap();
        assert_ne!(handle, 0);
        sys::set_event(handle).unwrap();
        sys::close_handle(handle).unwrap();
        assert!(
            sys::close_handle(handle).is_err(),
            "a closed handle cannot be closed again"
        );
        assert!(
            sys::set_event(handle).is_err(),
            "a closed handle cannot be signalled"
        );
        assert!(sys::set_event(0).is_err());
        assert!(sys::close_handle(0).is_err());
    }
}
