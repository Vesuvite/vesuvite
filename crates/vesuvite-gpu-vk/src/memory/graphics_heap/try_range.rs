//! Addresses for a try of the start: those the title's start reserved, or, in a process that reserved none (a preparation), addresses reserved for the try alone.

/// What the system has in a range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum There {
    Nothing,
    /// Addresses without memory, all of them.
    Reserved,
    /// Something else, in the system's words.
    Taken(String),
}

/// A reserved range, given back when dropped if it was reserved here.
#[derive(Debug)]
pub(super) struct TryRange {
    at: usize,
    len: usize,
    ours: bool,
}

impl TryRange {
    /// `[at, at + len)` on 64 KiB; an error if something lies there that is no reservation, and then nothing is touched.
    pub(super) fn get(at: usize, len: usize) -> Result<Self, String> {
        let ours = match os::there(at, len)? {
            There::Reserved => false,
            There::Nothing => {
                os::reserve(at, len).map_err(|error| format!("the addresses {at:#x}+{len:#x} could not be reserved for a try: {error}"))?;
                true
            }
            There::Taken(what) => return Err(format!("something in this process lies at {at:#x}+{len:#x}: {what}")),
        };
        Ok(Self { at, len, ours })
    }

    pub(super) fn ptr(&self) -> *mut u8 {
        self.at as *mut u8
    }
}

impl Drop for TryRange {
    fn drop(&mut self) {
        if self.ours && let Err(error) = os::free(self.at, self.len) {
            tracing::error!(at = format_args!("{:#x}", self.at), len = self.len, %error, "a try's addresses could not be given back; they stay reserved");
        }
    }
}

#[cfg(unix)]
mod os {
    use std::io::{Error, Result};

    use super::There;

    pub(super) fn there(at: usize, len: usize) -> std::result::Result<There, String> {
        let maps = std::fs::read_to_string("/proc/self/maps").map_err(|error| format!("what lies at {at:#x} cannot be read: {error}"))?;
        in_maps(&maps, at, len)
    }

    /// [`there`] by the text of `/proc/self/maps`, whose lines are in order.
    pub(super) fn in_maps(maps: &str, at: usize, len: usize) -> std::result::Result<There, String> {
        let mut reserved = 0;
        for line in maps.lines() {
            let strange = || format!("a line of /proc/self/maps that is none: {line}");
            let mut fields = line.split_whitespace();
            let (start, end) = fields.next().and_then(|range| range.split_once('-')).ok_or_else(strange)?;
            let [start, end] = [start, end].map(|n| usize::from_str_radix(n, 16));
            let (start, end) = (start.map_err(|_| strange())?, end.map_err(|_| strange())?);
            if end <= at || start >= at + len {
                continue;
            }
            // Access, offset, device, inode; a name only where it is of something.
            let access = fields.next().ok_or_else(strange)?;
            if access != "---p" || fields.nth(3).is_some() {
                return Ok(There::Taken(line.to_owned()));
            }
            reserved += end.min(at + len) - start.max(at);
        }
        Ok(match reserved {
            0 => There::Nothing,
            all if all == len => There::Reserved,
            part => There::Taken(format!("a reservation of {part:#x} bytes of it")),
        })
    }

    pub(super) fn reserve(at: usize, len: usize) -> Result<()> {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
        // SAFETY: it replaces nothing.
        let got = unsafe { libc::mmap(at as *mut _, len, libc::PROT_NONE, flags, -1, 0) };
        if got == libc::MAP_FAILED {
            return Err(Error::last_os_error());
        }
        if got as usize != at {
            // A kernel that does not know the flag takes the address as a hint.
            free(got as usize, len)?;
            return Err(Error::other(format!("the system reserved {got:p} instead")));
        }
        Ok(())
    }

    pub(super) fn free(at: usize, len: usize) -> Result<()> {
        // SAFETY: a range reserved by `reserve`, which nothing uses any more.
        if unsafe { libc::munmap(at as *mut _, len) } == 0 { Ok(()) } else { Err(Error::last_os_error()) }
    }
}

#[cfg(windows)]
mod os {
    use std::io::{Error, Result};

    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualFree, VirtualQuery};

    use super::There;

    pub(super) fn there(at: usize, len: usize) -> std::result::Result<There, String> {
        let (mut next, mut reserved) = (at, 0);
        while next < at + len {
            // SAFETY: plain numbers, for which zero is a value.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let size = std::mem::size_of_val(&info);
            // SAFETY: a question about an address; the answer goes into `info`.
            if unsafe { VirtualQuery(next as *const _, &mut info, size) } != size {
                return Err(format!("what lies at {next:#x} cannot be read: {}", Error::last_os_error()));
            }
            let end = (info.BaseAddress as usize + info.RegionSize).min(at + len);
            match info.State {
                MEM_FREE => {}
                MEM_RESERVE => reserved += end - next,
                state => return Ok(There::Taken(format!("memory at {:p}+{:#x}, state {state:#x}, type {:#x}", info.BaseAddress, info.RegionSize, info.Type))),
            }
            next = end;
        }
        Ok(match reserved {
            0 => There::Nothing,
            all if all == len => There::Reserved,
            part => There::Taken(format!("a reservation of {part:#x} bytes of it")),
        })
    }

    pub(super) fn reserve(at: usize, len: usize) -> Result<()> {
        // SAFETY: it replaces nothing.
        if unsafe { VirtualAlloc(at as *const _, len, MEM_RESERVE, PAGE_NOACCESS) }.is_null() { Err(Error::last_os_error()) } else { Ok(()) }
    }

    pub(super) fn free(at: usize, _len: usize) -> Result<()> {
        // SAFETY: a range reserved by `reserve`, which nothing uses any more.
        if unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) } != 0 { Ok(()) } else { Err(Error::last_os_error()) }
    }
}

#[cfg(test)]
#[path = "try_range_tests.rs"]
mod tests;
