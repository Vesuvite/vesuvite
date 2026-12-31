//! The system's name, and what a window that closes by itself needs.

#[cfg(unix)]
pub fn name() -> String {
    let release = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    let distribution = release.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=")).map_or("Linux of unknown name", |n| n.trim_matches('"'));
    // Behind the numbers a kernel may carry its builder's name.
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let numbers: String = kernel.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    format!("{distribution}, Linux {numbers}")
}

#[cfg(windows)]
pub fn name() -> String {
    use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;
    let mut v = OSVERSIONINFOW { dwOSVersionInfoSize: size_of::<OSVERSIONINFOW>() as u32, ..Default::default() };
    unsafe { RtlGetVersion(&mut v) };
    let wine = unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
    };
    format!("Windows {}.{} build {}{}", v.dwMajorVersion, v.dwMinorVersion, v.dwBuildNumber, if wine { " (WINE, not a real Windows)" } else { "" })
}

/// Bytes of RAM that can still be had.
#[cfg(unix)]
pub fn free_ram() -> Result<u64, String> {
    let all = std::fs::read_to_string("/proc/meminfo").map_err(|e| format!("{:?}", e.kind()))?;
    let line = all.lines().find_map(|l| l.strip_prefix("MemAvailable:")).ok_or("no MemAvailable")?;
    let kib: u64 = line.trim().trim_end_matches(" kB").parse().map_err(|_| "MemAvailable is no number")?;
    Ok(kib << 10)
}

/// Bytes of RAM that can still be had: free, and within what Windows lets a process commit.
#[cfg(windows)]
pub fn free_ram() -> Result<u64, String> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return Err("GlobalMemoryStatusEx failed".into());
    }
    Ok(m.ullAvailPhys.min(m.ullAvailPageFile))
}

/// Ends this process at once: no destructor of ours or of a driver's runs, and nobody waits for the card.
pub fn end_now() -> ! {
    #[cfg(unix)]
    // SAFETY: ends the process.
    unsafe {
        libc::_exit(0)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        // SAFETY: ends this process.
        unsafe { TerminateProcess(GetCurrentProcess(), 0) };
        std::process::abort()
    }
}

/// Waits for Enter where the window would close with the program: started by a double click.
pub fn hold_window() {
    #[cfg(windows)]
    {
        let mut ids = [0u32; 2];
        if unsafe { windows_sys::Win32::System::Console::GetConsoleProcessList(ids.as_mut_ptr(), 2) } == 1 {
            println!("\nSelect the text above, press Enter to copy it. Then press Enter once more to close.");
            let mut line = String::new();
            if let Err(error) = std::io::stdin().read_line(&mut line) {
                eprintln!("no keyboard to wait for: {error}");
            }
        }
    }
}
