//! Whether this process can keep the title's CPU addresses.

use crate::ranges::{CPU_RANGES, GIB};

/// Keeps `[at, at + len)` with no memory behind it; the error says what the system answered.
#[cfg(unix)]
pub fn keep(at: u64, len: u64) -> Result<(), String> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
    let got = unsafe { libc::mmap(at as *mut _, len as usize, libc::PROT_NONE, flags, -1, 0) };
    if got == libc::MAP_FAILED {
        return Err(format!("{} ({})", last_error(), holder(at, len)));
    }
    if got as u64 != at {
        unsafe { libc::munmap(got, len as usize) };
        return Err(format!("the system gave {got:p} ({})", holder(at, len)));
    }
    Ok(())
}

#[cfg(unix)]
pub fn free(at: u64, len: u64) -> Result<(), String> {
    if unsafe { libc::munmap(at as *mut _, len as usize) } == 0 { Ok(()) } else { Err(last_error()) }
}

/// Puts RAM at `[at, at + len)`, for [`free`] to take away.
#[cfg(unix)]
pub fn commit(at: u64, len: u64) -> Result<(), String> {
    keep(at, len)?;
    if unsafe { libc::mprotect(at as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
        let why = last_error();
        free(at, len)?;
        return Err(why);
    }
    Ok(())
}

/// What lies in the range, with no file names.
#[cfg(unix)]
fn holder(at: u64, len: u64) -> String {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else { return "what lies there is unknown".into() };
    for line in maps.lines() {
        let mut words = line.split_whitespace();
        let Some((start, end)) = words.next().and_then(|r| r.split_once('-')) else { continue };
        let (Ok(start), Ok(end)) = (u64::from_str_radix(start, 16), u64::from_str_radix(end, 16)) else { continue };
        if start < at + len && at < end {
            let what = match words.nth(4) {
                Some(name) if name.starts_with('[') => name,
                Some(_) => "a file",
                None => "memory without a name",
            };
            return format!("{what} lies at {start:#x}");
        }
    }
    "nothing lies there".into()
}

#[cfg(windows)]
use windows_sys::Win32::System::{Memory, Threading::GetCurrentProcess};

/// As vesuvite does it: a placeholder.
#[cfg(windows)]
pub fn keep(at: u64, len: u64) -> Result<(), String> {
    let kind = Memory::MEM_RESERVE | Memory::MEM_RESERVE_PLACEHOLDER;
    let got = unsafe { Memory::VirtualAlloc2(GetCurrentProcess(), at as *const _, len as usize, kind, Memory::PAGE_NOACCESS, std::ptr::null_mut(), 0) };
    if got.is_null() {
        return Err(format!("{} ({})", last_error(), holder(at, len)));
    }
    if got as u64 != at {
        let freed = free(got as u64, len);
        return Err(format!("the system gave {got:p}{}", freed.err().map_or(String::new(), |why| format!(", and does not take it back: {why}"))));
    }
    Ok(())
}

/// Puts RAM at `[at, at + len)`, for [`free`] to take away; as plain memory, since Windows commits no pages in a placeholder.
#[cfg(windows)]
pub fn commit(at: u64, len: u64) -> Result<(), String> {
    let got = unsafe { Memory::VirtualAlloc(at as *const _, len as usize, Memory::MEM_RESERVE | Memory::MEM_COMMIT, Memory::PAGE_READWRITE) };
    if got.is_null() {
        return Err(format!("{} ({})", last_error(), holder(at, len)));
    }
    if got as u64 != at {
        free(got as u64, len)?;
        return Err(format!("the system gave {got:p}"));
    }
    Ok(())
}

#[cfg(windows)]
pub fn free(at: u64, _len: u64) -> Result<(), String> {
    if unsafe { Memory::VirtualFree(at as *mut _, 0, Memory::MEM_RELEASE) } != 0 { Ok(()) } else { Err(last_error()) }
}

#[cfg(windows)]
fn holder(at: u64, len: u64) -> String {
    let mut from = at;
    while from < at + len {
        let mut info = Memory::MEMORY_BASIC_INFORMATION::default();
        if unsafe { Memory::VirtualQuery(from as *const _, &mut info, size_of_val(&info)) } == 0 {
            return "what lies there is unknown".into();
        }
        if info.State != Memory::MEM_FREE {
            let what = match info.Type {
                Memory::MEM_IMAGE => "a program or library",
                Memory::MEM_MAPPED => "mapped memory",
                _ => "private memory",
            };
            return format!("{what} lies at {:#x}", info.BaseAddress as u64);
        }
        from = info.BaseAddress as u64 + info.RegionSize as u64;
    }
    "nothing lies there".into()
}

/// The number alone: the system's own sentence is in the user's language.
fn last_error() -> String {
    let error = std::io::Error::last_os_error();
    format!("system error {}", error.raw_os_error().unwrap_or(0))
}

/// The title's ranges, kept as vesuvite keeps them: before the driver is loaded, and held while it is.
pub struct Held {
    ranges: Vec<(u64, u64)>,
    /// What could not be kept, one line each.
    pub failed: Vec<String>,
}

impl Held {
    /// Asks for every range, then holds each window by itself, as vesuvite does.
    pub fn take() -> Self {
        let mut held = Self { ranges: Vec::new(), failed: failures() };
        // The last range is the windows' in one piece, which vesuvite does not hold.
        for &(name, at, len) in &CPU_RANGES[..CPU_RANGES.len() - 1] {
            match keep(at, len) {
                Ok(()) => held.ranges.push((at, len)),
                Err(why) if held.failed.is_empty() => held.failed.push(format!("{name}, {at:#x}: NO, {why}")),
                Err(_) => {}
            }
        }
        held
    }

    /// Gives back what lies at `from` or above.
    pub fn give_back(&mut self, from: u64) {
        self.ranges.retain(|&(at, len)| {
            let goes = at >= from;
            if goes && let Err(why) = free(at, len) {
                println!("CPU addresses at {at:#x} are not given back: {why}");
            }
            !goes
        });
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.give_back(0);
    }
}

/// Held by a test that puts memory at the title's addresses, which exist once in a process.
#[cfg(test)]
pub static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Keeps each range and gives it back; one line of what failed, or none.
pub fn failures() -> Vec<String> {
    let mut failed = Vec::new();
    for (name, at, len) in CPU_RANGES {
        if let Err(why) = keep(at, len).and_then(|()| free(at, len)) {
            failed.push(format!("{name}, {at:#x} + {:.2} GiB: NO, {why}", len as f64 / GIB as f64));
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As a driver that takes addresses while it is loaded.
    #[test]
    fn what_is_held_nobody_else_gets_until_it_is_given_back() {
        let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut held = Held::take();
        assert!(held.failed.is_empty(), "{:?}", held.failed);
        let driver = (6 * GIB, 1 << 20);
        let window = (crate::ranges::LISTS_AT, 1 << 20);
        assert!(keep(driver.0, driver.1).is_err() && keep(window.0, window.1).is_err());
        held.give_back(64 * GIB);
        keep(window.0, window.1).unwrap();
        free(window.0, window.1).unwrap();
        assert!(keep(driver.0, driver.1).is_err(), "what no try needs stays held");
        keep(window.0, window.1).unwrap();
        let taken = Held::take();
        assert!(taken.failed.iter().any(|line| line.contains("list memory")), "{:?}", taken.failed);
        drop((held, taken));
        free(window.0, window.1).unwrap();
        keep(driver.0, driver.1).unwrap();
        free(driver.0, driver.1).unwrap();
    }

    #[test]
    fn a_range_is_kept_once_and_who_has_it_is_said() {
        let (at, len) = (40 * GIB, 1 << 20);
        keep(at, len).unwrap();
        let why = keep(at, len).unwrap_err();
        assert!(why.contains(&format!("lies at {at:#x}")), "{why}");
        free(at, len).unwrap();
        keep(at, len).unwrap();
        free(at, len).unwrap();
    }
}
