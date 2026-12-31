//! Who plays, and on which computer, as the system says it.

/// The name of the account this process runs in.
#[cfg(target_os = "linux")]
pub(super) fn account() -> Option<String> {
    let mut entry = std::mem::MaybeUninit::<libc::passwd>::uninit();
    let mut text = vec![0; 16 * 1024];
    let mut found = std::ptr::null_mut();
    // SAFETY: all of it is ours and lives until the name is copied; `found` stays null where there is no entry.
    unsafe {
        let error = libc::getpwuid_r(libc::getuid(), entry.as_mut_ptr(), text.as_mut_ptr(), text.len(), &mut found);
        if error != 0 || found.is_null() || (*found).pw_name.is_null() {
            return None;
        }
        Some(std::ffi::CStr::from_ptr((*found).pw_name).to_string_lossy().into_owned())
    }
}

#[cfg(target_os = "linux")]
pub(super) fn computer() -> Option<String> {
    ["/proc/sys/kernel/hostname", "/etc/hostname"].iter().find_map(|file| {
        let name = std::fs::read_to_string(file).ok()?.trim().to_owned();
        (!name.is_empty()).then_some(name)
    })
}

/// Windows says both in the environment.
#[cfg(not(target_os = "linux"))]
pub(super) fn account() -> Option<String> {
    None
}

#[cfg(not(target_os = "linux"))]
pub(super) fn computer() -> Option<String> {
    None
}
