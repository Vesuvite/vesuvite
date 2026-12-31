//! What Windows alone has: which libraries came in before the ranges were kept, what lies in a range that is taken, and the end of a process that waits for the one it started.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::Relaxed};

use vesuvite_gpu::graphics_heap::TitleRange;
use vesuvite_gpu::shader_interface::StartRefused;
use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT, SetConsoleCtrlHandler};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION,
    VirtualQuery,
};
use windows_sys::Win32::System::ProcessStatus::{K32EnumProcessModules, K32GetMappedFileNameW};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Set once the ranges are kept: the libraries that came in between the process's start and then.
static KEPT: OnceLock<Vec<String>> = OnceLock::new();

/// As many libraries as are told apart; vesuvite.exe names some thirty.
const LIBRARIES: usize = 512;
/// Those the system had loaded for us before any code of ours ran.
static FIRST: [AtomicPtr<std::ffi::c_void>; LIBRARIES] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; LIBRARIES];
static FIRST_COUNT: AtomicUsize = AtomicUsize::new(0);

/// The C runtime calls it before `main`; it allocates nothing.
#[used]
#[unsafe(link_section = ".CRT$XCU")]
static NOTE: extern "C" fn() = {
    extern "C" fn note() {
        let (all, count) = libraries();
        for (at, library) in FIRST.iter().zip(&all[..count]) {
            at.store(*library, Relaxed);
        }
        FIRST_COUNT.store(count, Relaxed);
    }
    note
};

/// The libraries loaded now, and how many of the places they fill; 0 if the system does not say.
fn libraries() -> ([HMODULE; LIBRARIES], usize) {
    let mut all = [std::ptr::null_mut(); LIBRARIES];
    let mut bytes = 0;
    // SAFETY: writes at most the array's bytes.
    let said = unsafe {
        K32EnumProcessModules(
            GetCurrentProcess(),
            all.as_mut_ptr(),
            size_of_val(&all) as u32,
            &mut bytes,
        )
    } != 0;
    let count = if said {
        (bytes as usize / size_of::<HMODULE>()).min(LIBRARIES)
    } else {
        0
    };
    (all, count)
}

fn loaded_since() -> Vec<String> {
    let (all, count) = libraries();
    let first = &FIRST[..FIRST_COUNT.load(Relaxed)];
    if count == 0 || first.is_empty() {
        return vec!["(Windows does not say which)".into()];
    }
    let new = all[..count]
        .iter()
        .filter(|library| first.iter().all(|old| old.load(Relaxed) != **library));
    new.map(|&library| {
        let mut name = [0u16; 1024];
        // SAFETY: writes at most the array's length.
        let len = unsafe { GetModuleFileNameW(library, name.as_mut_ptr(), name.len() as u32) };
        String::from_utf16_lossy(&name[..len as usize])
    })
    .collect()
}

/// Keeps every range of the title's, first of all that `main` does. The exit code of the process started in place of this one, if there was one; an error ends the start.
pub fn at_start() -> Result<Option<i32>, StartRefused> {
    super::keep(reserve).map_err(crate::ending::taken)
}

pub(super) fn reserve() -> Result<(), String> {
    let before = loaded_since();
    for (range, keep) in crate::hooks::title_ranges() {
        keep().map_err(|why| format!("{why}: {}", what_lies_in(range)))?;
    }
    KEPT.set(before)
        .map_err(|_| "the title's addresses were kept twice".to_owned())
}

/// Whether [`at_start`] kept the ranges; no run may go on without.
pub fn kept() -> Result<(), String> {
    KEPT.get()
        .map(drop)
        .ok_or_else(|| "the title's addresses were not kept at the start of the process".into())
}

/// For the log, once it is there. A program that puts itself into others may show here too.
pub fn say() {
    match KEPT.get().map(Vec::as_slice) {
        None => {}
        Some([]) => tracing::info!(
            "addresses: the title's ranges were kept before this process loaded a library"
        ),
        Some(before) => {
            tracing::warn!(
                ?before,
                "addresses: libraries were loaded before the title's ranges were kept"
            );
            println!(
                "addresses      loaded before they were kept: {}",
                before.join(", ")
            );
        }
    }
}

fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut region = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: asks about our own address space.
    (unsafe { VirtualQuery(at as *const _, &mut region, size_of_val(&region)) } != 0)
        .then_some(region)
}

/// The first thing in `range`, a range that could not be reserved.
pub(super) fn what_lies_in(range: TitleRange) -> String {
    let mut at = range.at;
    while at < range.end() {
        let Some(region) = query(at) else {
            return format!("Windows does not say what lies at {at:#x}");
        };
        if region.State != MEM_FREE {
            return describe(&region);
        }
        at = region.BaseAddress as u64 + region.RegionSize as u64;
    }
    "nothing lies there any more".into()
}

fn describe(region: &MEMORY_BASIC_INFORMATION) -> String {
    let base = region.AllocationBase as u64;
    let mut end = base;
    let mut committed = 0;
    while let Some(part) = query(end).filter(|part| part.AllocationBase as u64 == base) {
        committed += if part.State == MEM_COMMIT {
            part.RegionSize
        } else {
            0
        };
        end += part.RegionSize as u64;
    }
    let kind = match region.Type {
        MEM_PRIVATE => "private memory",
        MEM_MAPPED => "a mapped file or section",
        MEM_IMAGE => "a program or library",
        _ => "memory of an unknown kind",
    };
    let mut name = [0u16; 1024];
    // SAFETY: writes at most the array's length.
    let len = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            region.BaseAddress,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    } as usize;
    let name = if len == 0 {
        String::new()
    } else {
        format!(" ({})", String::from_utf16_lossy(&name[..len]))
    };
    format!(
        "{kind}{name} at {base:#x}+{:#x}, {committed:#x} of it committed",
        end - base
    )
}

/// Ctrl+C reaches the started process as well, which ends as it does without us; this one waits on for its code. So does it when the window closes: Windows gives both the same few seconds.
pub(super) fn leave_the_end_to_the_child() {
    unsafe extern "system" fn on_event(event: u32) -> i32 {
        if event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT {
            // Windows ends the process once this returns.
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
        1
    }
    // SAFETY: a handler that lives as long as the process.
    if unsafe { SetConsoleCtrlHandler(Some(on_event), 1) } == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "addresses: Ctrl+C ends this process before the one it started");
    }
}

/// Ends `child` with this process, however that ends; what `child` starts is left alone, as the title may start `vesuvite` anew and end. A child that starts itself again ties that one to itself, so a chain ends link by link.
///
/// Known and left: ended by force or by Ctrl+C between the child's start and this call, this process leaves it running.
pub(super) fn tie(child: &std::process::Child) -> std::io::Result<OwnedHandle> {
    let done = |ok: i32| {
        if ok == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    };
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK;
    // SAFETY: a job of our own, which nobody else has; it is owned at once.
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let job = OwnedHandle::from_raw_handle(job);
        done(SetInformationJobObject(
            job.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of_val(&limits) as u32,
        ))?;
        done(AssignProcessToJobObject(
            job.as_raw_handle(),
            child.as_raw_handle(),
        ))?;
        Ok(job)
    }
}
