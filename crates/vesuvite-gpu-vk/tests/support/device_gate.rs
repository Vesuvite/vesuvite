//! What a device test does when it cannot run its body: a gate run fails, any other run says that it skipped.
//! Shared by the crate's unit tests and `vk_smoke` through `#[path]`; it holds no `#[test]`.

use std::fmt::Display;

/// Set to `1` by gates: every device test must run its body.
pub const ENV_REQUIRE_DEVICE: &str = "VSV_VK_REQUIRE_DEVICE";

pub fn device_required() -> bool {
    std::env::var(ENV_REQUIRE_DEVICE).is_ok_and(|v| v.trim() == "1")
}

/// Records that the calling test cannot run its body. Panics when a gate requires the device.
#[track_caller]
pub fn skip(why: impl Display) {
    assert!(!device_required(), "{ENV_REQUIRE_DEVICE}=1 but the test body cannot run: {why}");
    eprintln!("SKIPPED {}: {why}", std::thread::current().name().unwrap_or("test"));
}

/// Records that the calling test ran on its device, which gave it nothing to check: no failure, also where a gate requires the device. Said on the process's own stderr, as the test harness shows nothing of a test that passes, with how many there were so far.
#[allow(dead_code)] // Each user of this file has its own copy of it.
pub fn nothing_to_check(why: impl Display) {
    use std::io::Write;
    use std::sync::atomic::{AtomicU32, Ordering};
    static SO_FAR: AtomicU32 = AtomicU32::new(0);
    let so_far = SO_FAR.fetch_add(1, Ordering::Relaxed) + 1;
    let _ = writeln!(std::io::stderr(), "NOTHING CHECKED ({so_far} so far) {}: {why}", std::thread::current().name().unwrap_or("test"));
}

/// Whether the Vulkan loader is given llvmpipe's driver file and no other, by its variables: no Vulkan call, so it can be asked before anything is made.
#[allow(dead_code)]
pub fn llvmpipe_alone() -> bool {
    only_llvmpipes_file(std::env::var_os("VK_DRIVER_FILES").or_else(|| std::env::var_os("VK_ICD_FILENAMES")).as_deref())
}

/// [`llvmpipe_alone`] of the variable's value: one file, `lvp_icd*.json` where the system installs drivers.
#[allow(dead_code)]
pub fn only_llvmpipes_file(files: Option<&std::ffi::OsStr>) -> bool {
    files.is_some_and(|files| {
        let files: Vec<_> = std::env::split_paths(files).collect();
        matches!(&files[..], [one] if one.parent() == Some(std::path::Path::new("/usr/share/vulkan/icd.d")) && one.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with("lvp_icd") && name.ends_with(".json")))
    })
}

/// For a case that starts a child with a time limit: it runs on llvmpipe, or in the card frame, which puts no limit of ours on it. The frame's mark is `CARD_STOP_FILE`, set by `card_step.sh` and nobody else; `VSV_TEST_CARD` only names a card. Anywhere else the limit could end a process with work under way, so this says to use `runner` and is true: the case does nothing.
#[allow(dead_code)]
pub fn refused_without_a_frame(runner: &str) -> bool {
    if llvmpipe_alone() || std::env::var_os("CARD_STOP_FILE").is_some() {
        return false;
    }
    nothing_to_check(format_args!("on a real card this case runs only under {runner}: a time limit of its own could kill a process with work under way"));
    true
}

/// The device a test needs, or `None` after `skip`.
#[track_caller]
pub fn require_device<T, E: Display>(device: Result<T, E>) -> Option<T> {
    device.map_err(|e| skip(format_args!("no Vulkan device: {e}"))).ok()
}
