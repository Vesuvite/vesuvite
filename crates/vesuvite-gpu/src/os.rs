//! Cross-platform OS shims for vesuvite-gpu (Windows Win32 vs native Linux).

/// Ends the process for a fault of ours already said, named `reason` in its end.
pub(crate) fn end_run(reason: &'static str) -> ! {
    #[cfg(target_os = "linux")]
    vesuvite_win32_linux::end_process_and_park(vesuvite_win32_linux::ProcessEnd { code: 1, reason, suspend_title: false, detach_images: false });
    #[cfg(not(target_os = "linux"))]
    {
        tracing::error!(reason, "ending the process");
        std::process::abort()
    }
}

/// What Windows can still give this process: RAM, and commit (RAM and page file together).
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeMemory {
    pub ram: u64,
    pub commit: u64,
}

#[cfg(any(windows, test))]
impl FreeMemory {
    pub fn room(self) -> u64 {
        self.ram.min(self.commit)
    }
}

#[cfg(target_os = "linux")]
pub mod imp {
    use std::ffi::c_void;

    pub fn user_space_bounds() -> (usize, usize) {
        (0x1_0000, 0x0000_7fff_ffff_0000)
    }

    pub fn set_event(handle: usize) -> bool {
        if let Some(entry) = vesuvite_win32_linux::handles::get_wait(handle) {
            return vesuvite_win32_linux::handles::set_event_entry(&entry);
        }
        false
    }

    pub fn qpc_now() -> i64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        (ts.tv_sec as i64) * 10_000_000 + (ts.tv_nsec as i64) / 100
    }

    pub fn qpc_freq() -> i64 {
        10_000_000
    }

    pub fn current_tid() -> u32 {
        unsafe { libc::syscall(libc::SYS_gettid) as u32 }
    }

    pub fn thread_name(tid: u32) -> Option<String> {
        let s = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm")).ok()?;
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    }

    pub fn set_below_normal_priority() {
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, 0, 5);
        }
    }

    pub unsafe fn commit(addr: *mut c_void, size: usize) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        unsafe { libc::mprotect(page as *mut c_void, end - page, libc::PROT_READ | libc::PROT_WRITE) == 0 }
    }

    /// Gives the pages back and makes them inaccessible; false if the system refused either step.
    pub unsafe fn decommit(addr: *mut c_void, size: usize) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        let len = end - page;
        unsafe {
            libc::madvise(page as *mut c_void, len, libc::MADV_DONTNEED) == 0
                && libc::mprotect(page as *mut c_void, len, libc::PROT_NONE) == 0
        }
    }

    /// Gives the pages' content back to the system, leaving them accessible; whether it did.
    pub unsafe fn discard(addr: *mut c_void, size: usize) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        unsafe { libc::madvise(page as *mut c_void, end - page, libc::MADV_DONTNEED) == 0 }
    }

    /// Keeps the range out of huge pages so a part's `MADV_DONTNEED` frees its 4 KiB pages; whether it was set.
    pub unsafe fn advise_no_hugepage(addr: *mut c_void, size: usize) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        unsafe { libc::madvise(page as *mut c_void, end - page, libc::MADV_NOHUGEPAGE) == 0 }
    }

    pub unsafe fn protect(addr: *mut c_void, size: usize, prot: libc::c_int) -> bool {
        let page = (addr as usize) & !0xFFF;
        let end = (addr as usize + size + 0xFFF) & !0xFFF;
        unsafe { libc::mprotect(page as *mut c_void, end - page, prot) == 0 }
    }

    pub fn avail_ram_bytes() -> u64 {
        let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
            return 0;
        };
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    return kb * 1024;
                }
            }
        }
        0
    }

    pub fn process_rss_bytes() -> u64 {
        let Ok(text) = std::fs::read_to_string("/proc/self/statm") else {
            return 0;
        };
        let pages = text
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        pages * 4096
    }

    /// Reads this process's memory at `at` through the kernel: memory that is not there, or not to be read, is a no and never a fault, on any thread.
    pub fn read_mapped(at: u64, into: &mut [u8]) -> bool {
        let (local, remote) = (libc::iovec { iov_base: into.as_mut_ptr().cast(), iov_len: into.len() }, libc::iovec { iov_base: at as *mut c_void, iov_len: into.len() });
        // SAFETY: `local` is the caller's memory; the kernel checks `remote`.
        unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) == into.len() as isize }
    }

    pub fn capture_backtrace(skip: u32, out: &mut [*mut c_void]) -> usize {
        unsafe {
            vesuvite_loader::linux::seh::rtl_capture_stack_back_trace(
                skip,
                out.len() as u32,
                out.as_mut_ptr(),
                std::ptr::null_mut(),
            ) as usize
        }
    }
}

#[cfg(windows)]
pub mod imp {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::Debug::{ReadProcessMemory, RtlCaptureStackBackTrace};
    use windows_sys::Win32::System::Memory::{
        DiscardVirtualMemory, MEM_COMMIT, MEM_DECOMMIT, MEM_RESET, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Performance::{
        QueryPerformanceCounter, QueryPerformanceFrequency,
    };
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{
        GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, GetThreadDescription, OpenThread,
        SetEvent, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        THREAD_QUERY_LIMITED_INFORMATION,
    };

    pub fn user_space_bounds() -> (usize, usize) {
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        unsafe { GetSystemInfo(&mut info) };
        (
            info.lpMinimumApplicationAddress as usize,
            info.lpMaximumApplicationAddress as usize,
        )
    }

    pub fn set_event(handle: usize) -> bool {
        unsafe { SetEvent(handle as HANDLE) != 0 }
    }

    pub fn qpc_now() -> i64 {
        let mut count = 0i64;
        unsafe { QueryPerformanceCounter(&mut count) };
        count
    }

    pub fn qpc_freq() -> i64 {
        let mut freq = 0i64;
        unsafe { QueryPerformanceFrequency(&mut freq) };
        freq
    }

    pub fn current_tid() -> u32 {
        unsafe { GetCurrentThreadId() }
    }

    pub fn thread_name(tid: u32) -> Option<String> {
        unsafe {
            let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
            if handle.is_null() {
                return None;
            }
            let mut text: *mut u16 = std::ptr::null_mut();
            let ok = GetThreadDescription(handle, &mut text) >= 0 && !text.is_null();
            let name = if ok {
                let mut n = 0;
                while *text.add(n) != 0 && n < 256 {
                    n += 1;
                }
                let s = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
                LocalFree(text.cast());
                if s.is_empty() { None } else { Some(s) }
            } else {
                None
            };
            CloseHandle(handle);
            name
        }
    }

    pub fn set_below_normal_priority() {
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }

    pub unsafe fn commit(addr: *mut c_void, size: usize) -> bool {
        !unsafe { VirtualAlloc(addr.cast_const(), size, MEM_COMMIT, PAGE_READWRITE) }.is_null()
    }

    pub unsafe fn decommit(addr: *mut c_void, size: usize) -> bool {
        unsafe { VirtualFree(addr, size, MEM_DECOMMIT) != 0 }
    }

    pub unsafe fn discard(addr: *mut c_void, size: usize) -> bool {
        if unsafe { DiscardVirtualMemory(addr, size) } == 0 {
            return true;
        }
        !unsafe { VirtualAlloc(addr.cast_const(), size, MEM_RESET, PAGE_READWRITE) }.is_null()
    }

    /// Windows has no transparent huge pages: nothing to keep a range out of.
    pub unsafe fn advise_no_hugepage(_addr: *mut c_void, _size: usize) -> bool {
        true
    }

    pub unsafe fn protect(addr: *mut c_void, size: usize, prot: u32) -> bool {
        let mut old = 0u32;
        unsafe { VirtualProtect(addr.cast_const(), size, prot, &mut old) != 0 }
    }

    /// `None` if Windows does not answer.
    pub fn free_memory() -> Option<super::FreeMemory> {
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
            return None;
        }
        Some(super::FreeMemory { ram: m.ullAvailPhys, commit: m.ullAvailPageFile })
    }

    pub fn avail_ram_bytes() -> u64 {
        free_memory().map_or(0, |free| free.ram)
    }

    pub fn process_rss_bytes() -> u64 {
        let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
            return 0;
        }
        c.WorkingSetSize as u64
    }

    /// Reads this process's memory at `at` through the kernel: memory that is not there, or not to be read, is a no and never a fault, on any thread.
    pub fn read_mapped(at: u64, into: &mut [u8]) -> bool {
        let mut read = 0;
        // SAFETY: `into` is the caller's memory; the kernel checks `at`.
        let whole = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const c_void, into.as_mut_ptr().cast(), into.len(), &mut read) };
        whole != 0 && read == into.len()
    }

    pub fn capture_backtrace(skip: u32, out: &mut [*mut c_void]) -> usize {
        unsafe {
            RtlCaptureStackBackTrace(skip, out.len() as u32, out.as_mut_ptr(), std::ptr::null_mut())
                as usize
        }
    }
}

pub use imp::*;

#[cfg(test)]
mod read_tests {
    #[test]
    fn reading_through_the_kernel_copies_what_is_there_and_refuses_what_is_not() {
        let (from, mut into) = ([7u8, 8, 9], [0u8; 3]);
        assert!(super::read_mapped(from.as_ptr() as u64, &mut into));
        assert_eq!(into, from);
        assert!(!super::read_mapped(0x100, &mut into));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::imp::*;
    use std::ffi::c_void;

    const MIB: usize = 1 << 20;
    const HUGE: usize = 2 * MIB;

    /// A read-write extent at a 2 MiB boundary between inaccessible guards, a mapping of its own in smaps.
    struct Extent {
        map: *mut c_void,
        map_len: usize,
        at: usize,
        len: usize,
    }

    impl Extent {
        fn new(len: usize) -> Extent {
            let map_len = len + 2 * HUGE;
            // SAFETY: an anonymous private mapping of our own.
            let map = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert_ne!(map, libc::MAP_FAILED);
            let at = (map as usize + HUGE) & !(HUGE - 1);
            // SAFETY: inside the mapping above.
            assert_eq!(unsafe { libc::mprotect(at as *mut c_void, len, libc::PROT_READ | libc::PROT_WRITE) }, 0);
            Extent { map, map_len, at, len }
        }

        fn touch(&self) {
            for off in (0..self.len).step_by(4096) {
                // SAFETY: inside the read-write extent.
                unsafe { ((self.at + off) as *mut u8).write_volatile(1) };
            }
        }

        /// The `(Rss, AnonHugePages)` in bytes of the mappings inside the extent (a decommit splits it).
        fn smaps(&self) -> (usize, usize) {
            let text = std::fs::read_to_string("/proc/self/smaps").unwrap();
            let (mut inside, mut rss, mut huge) = (false, 0, 0);
            for l in text.lines() {
                if l.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit()) {
                    let (lo, hi) = l.split_whitespace().next().unwrap().split_once('-').unwrap();
                    let (lo, hi) = (usize::from_str_radix(lo, 16).unwrap(), usize::from_str_radix(hi, 16).unwrap());
                    inside = lo >= self.at && hi <= self.at + self.len;
                } else if inside {
                    let kb = |key: &str| {
                        l.strip_prefix(key).map(|r| r.split_whitespace().next().unwrap().parse::<usize>().unwrap() * 1024)
                    };
                    rss += kb("Rss:").unwrap_or(0);
                    huge += kb("AnonHugePages:").unwrap_or(0);
                }
            }
            (rss, huge)
        }
    }

    impl Drop for Extent {
        fn drop(&mut self) {
            // SAFETY: the mapping made in `new`.
            unsafe { libc::munmap(self.map, self.map_len) };
        }
    }

    #[test]
    fn nohugepage_makes_a_sub_huge_page_discard_free_its_pages() {
        let extent = Extent::new(4 * HUGE);
        let base = extent.at as *mut c_void;
        // SAFETY: the extent is ours.
        assert!(unsafe { advise_no_hugepage(base, extent.len) });
        extent.touch();
        let (rss, huge) = extent.smaps();
        assert_eq!(rss, extent.len);
        assert_eq!(huge, 0, "a range advised NOHUGEPAGE is never backed by huge pages");
        // Give back a 64 KiB run and a 4 KiB page inside the first huge page, and decommit one more.
        let (run, page, gone) = (extent.at + 64 * 1024, extent.at + 512 * 1024, extent.at + MIB);
        // SAFETY: inside the extent.
        unsafe {
            assert!(discard(run as *mut c_void, 64 * 1024));
            assert!(discard(page as *mut c_void, 4096));
            assert!(decommit(gone as *mut c_void, 64 * 1024));
        }
        let freed = 64 * 1024 + 4096 + 64 * 1024;
        let (after, huge) = extent.smaps();
        assert_eq!(rss - after, freed, "what was given back is what left the resident set");
        assert_eq!(huge, 0);
    }

    #[test]
    fn advise_and_release_report_what_the_system_did() {
        let extent = Extent::new(HUGE);
        // Below `vm.mmap_min_addr`, where no other test's mapping can land.
        let unmapped = 4096 as *mut c_void;
        // SAFETY: madvise of ranges that are mapped or not is refused or done, never faulted.
        unsafe {
            assert!(advise_no_hugepage(extent.at as *mut c_void, 4096));
            assert!(!advise_no_hugepage(unmapped, 4096));
            assert!(!discard(unmapped, 4096));
            assert!(!decommit(unmapped, 4096));
        }
    }
}
