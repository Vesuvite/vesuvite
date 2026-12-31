//! Pages of a test's own at addresses it chooses, as the title's memory lies there, for both systems.

use std::ffi::c_void;

/// What the CPU may do with a page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Access {
    None,
    Read,
    Write,
}

/// Maps `len` new bytes of zeros where nothing is, at `at` or anywhere if that is 0; kept for the process.
pub(crate) fn map(at: u64, len: usize, access: Access) -> u64 {
    let made = imp::map(at as *mut c_void, len, access);
    assert!(!made.is_null(), "no {len:#x} bytes at {at:#x} for a test: {}", std::io::Error::last_os_error());
    assert!(at == 0 || made as u64 == at, "{at:#x} is not free in this process");
    made as u64
}

/// As [`map`], in place of what the same test mapped at `at` before with that length, if it did.
pub(crate) fn map_again(at: u64, len: usize) {
    assert_eq!(imp::map_again(at as *mut c_void, len) as u64, at, "{}", std::io::Error::last_os_error());
}

pub(crate) fn protect(at: u64, len: usize, access: Access) {
    // SAFETY: the kernel checks the range; what the page may be used for is the test's to know.
    let done = unsafe { crate::os::protect(at as *mut c_void, len, imp::bits(access)) };
    assert!(done, "{at:#x}, {len:#x} bytes: {}", std::io::Error::last_os_error());
}

pub(crate) fn readable(at: u64) -> bool {
    crate::os::read_mapped(at, &mut [0])
}

/// Whether the CPU may write at `at`; the byte there stays.
pub(crate) fn writable(at: u64) -> bool {
    imp::writable(at)
}

/// Makes the layer's own fault handlers work in a test's process, as the start of the game does.
pub(crate) fn faults_are_handled() {
    #[cfg(target_os = "linux")]
    vesuvite_loader::linux::signal::install_signal_handlers();
    // Windows gives a fault to every vectored handler by itself.
}

#[cfg(target_os = "linux")]
mod imp {
    use super::{Access, c_void};

    pub fn bits(access: Access) -> libc::c_int {
        match access {
            Access::None => libc::PROT_NONE,
            Access::Read => libc::PROT_READ,
            Access::Write => libc::PROT_READ | libc::PROT_WRITE,
        }
    }

    /// Null if the system refused.
    pub fn map(at: *mut c_void, len: usize, access: Access) -> *mut c_void {
        let fixed = if at.is_null() { 0 } else { libc::MAP_FIXED_NOREPLACE };
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | fixed;
        // SAFETY: a new mapping that replaces none.
        let made = unsafe { libc::mmap(at, len, bits(access), flags, -1, 0) };
        if made == libc::MAP_FAILED { std::ptr::null_mut() } else { made }
    }

    pub fn map_again(at: *mut c_void, len: usize) -> *mut c_void {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED;
        // SAFETY: over the caller's own pages, or none.
        unsafe { libc::mmap(at, len, bits(Access::Write), flags, -1, 0) }
    }

    /// The kernel writes the byte that is there, from a pipe.
    pub fn writable(at: u64) -> bool {
        let mut ends = [0; 2];
        // SAFETY: a pipe of the test's own; the kernel refuses an address it may not write.
        unsafe {
            assert_eq!(libc::pipe(ends.as_mut_ptr()), 0);
            assert_eq!(libc::write(ends[1], at as *const _, 1), 1);
            let got = libc::read(ends[0], at as *mut _, 1);
            libc::close(ends[0]);
            libc::close(ends[1]);
            got == 1
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::{Access, c_void};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualQuery,
    };

    pub fn bits(access: Access) -> u32 {
        match access {
            Access::None => PAGE_NOACCESS,
            Access::Read => PAGE_READONLY,
            Access::Write => PAGE_READWRITE,
        }
    }

    /// Null if the system refused, as it does for more than RAM and page file hold: Linux gives those pages at their first use.
    pub fn map(at: *mut c_void, len: usize, access: Access) -> *mut c_void {
        // SAFETY: a new range that replaces none.
        unsafe { VirtualAlloc(at, len, MEM_RESERVE | MEM_COMMIT, bits(access)) }
    }

    pub fn map_again(at: *mut c_void, len: usize) -> *mut c_void {
        if asked(at).State != MEM_FREE {
            // SAFETY: the caller's own range.
            assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        }
        map(at, len, Access::Write)
    }

    fn asked(at: *const c_void) -> MEMORY_BASIC_INFORMATION {
        // SAFETY: plain data, filled by the call.
        let mut there: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of_val(&there);
        // SAFETY: as above; any address may be asked about.
        assert_eq!(unsafe { VirtualQuery(at, &mut there, size) }, size);
        there
    }

    pub fn writable(at: u64) -> bool {
        let there = asked(at as *const c_void);
        there.State == MEM_COMMIT && there.Protect == PAGE_READWRITE
    }
}

#[test]
fn a_tests_page_says_what_may_be_done_with_it() {
    let at = map(0, 8192, Access::Write);
    assert!(readable(at) && writable(at) && writable(at + 8191));
    protect(at + 4096, 4096, Access::Read);
    assert!(readable(at + 4096) && !writable(at + 4096) && writable(at + 4095));
    protect(at, 8192, Access::None);
    assert!(!readable(at) && !readable(at + 4096));
}
