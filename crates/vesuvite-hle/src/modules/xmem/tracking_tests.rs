//! Reservation tracking as `VSV_TITLE_MEMORY` sets it. The setting is read once per process, so each case runs in its own.
use super::*;

const CHILD: &str = "VSV_TEST_XMEM_TRACKING";
const SIZE: usize = 4 * MIB;

/// Runs `test` alone in a new process with `VSV_TITLE_MEMORY` set to `value`, or unset. True in that process.
fn in_child(test: &str, value: Option<&str>) -> bool {
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let name = format!("{}::{test}", module_path!().split_once("::").expect("a path in the crate").1);
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("test exe"));
    cmd.args(["--exact", &name, "--nocapture", "--test-threads=1"]).env(CHILD, "1").env_remove("VSV_TITLE_MEMORY");
    if let Some(value) = value {
        cmd.env("VSV_TITLE_MEMORY", value);
    }
    let out = cmd.output().expect("test child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{name}: {stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("1 passed"), "{name} did not run: {stdout}");
    false
}

/// `XMemVirtualAlloc` records a reservation of its own but not a
/// placeholder for 64 KiB pages, and the 32-bit default allocator's
/// block is a reservation forgotten at `XMemFreeDefault`.
#[test]
fn title_mode_records_reservations_but_not_placeholders() {
    if !in_child("title_mode_records_reservations_but_not_placeholders", Some("title")) {
        return;
    }
    assert!(tracking());
    let at = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE) as usize;
    assert_ne!(at, 0);
    assert_eq!(reservations().get(&at).map(|r| r.size), Some(SIZE));
    assert_ne!(title_virtual_free(at as *mut c_void, 0, MEM_RELEASE), 0);
    assert!(!reservations().contains_key(&at));
    assert!(records(MEM_RESERVE) && records(MEM_RESERVE | MEM_COMMIT));
    assert!(!records(MEM_COMMIT) && !records(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER));
    let placeholder = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
    assert_ne!(placeholder, 0);
    assert!(!reservations().contains_key(&placeholder), "a placeholder is not recorded");
    let block = XMemAllocDefault(SIZE, ALLOC_32BIT);
    assert!(!block.is_null());
    assert!(reservations().contains_key(&(block as usize)), "a 32-bit block is a reservation");
    XMemFreeDefault(block, ALLOC_32BIT);
    assert!(!reservations().contains_key(&(block as usize)), "forgotten at its free");
}

/// By default nothing is recorded, and both kinds of reservation are still released.
#[test]
fn default_mode_records_nothing_and_still_releases() {
    if !in_child("default_mode_records_nothing_and_still_releases", None) {
        return;
    }
    assert!(!tracking());
    let at = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE) as usize;
    assert_ne!(at, 0);
    assert!(reservations().is_empty());
    assert_ne!(title_virtual_free(at as *mut c_void, 0, MEM_RELEASE), 0);
    let block = XMemAllocDefault(SIZE, ALLOC_32BIT);
    assert!(!block.is_null());
    assert!(reservations().is_empty());
    let live = |at: usize| query_region(at).is_some_and(|r| r.state != MEM_FREE);
    assert!(live(block as usize));
    XMemFreeDefault(block, ALLOC_32BIT);
    assert!(!live(block as usize), "the block is released though it was never recorded");
}

/// A read that begins while the system takes the pages must hear of the release, or it takes them for a hole; and pages the card may read stay until it is done.
#[cfg(windows)]
#[test]
fn title_pages_go_only_unheld_and_as_a_release_in_progress() {
    use std::sync::atomic::AtomicUsize;
    use super::tracking::WIN_FREES_HELD;
    static TOLD: AtomicUsize = AtomicUsize::new(0);
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    fn free(at: *mut c_void, len: usize, kind: u32) -> bool {
        CALLS.fetch_add(1, Ordering::Relaxed);
        TOLD.fetch_add(usize::from(vesuvite_gpu::title_memory_being_released_for_test(at as usize, HOST_PAGE)), Ordering::Relaxed);
        // SAFETY: the test's own pages, as the title's call names them.
        unsafe { crate::os::mem::virtual_free(at, len, kind) }
    }
    let ran = || (CALLS.load(Ordering::Relaxed), TOLD.load(Ordering::Relaxed));
    let _guard = super::tests::HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _shim = install_win_free_shim(free);
    let size = 4 * HOST_PAGE;
    // SAFETY: new pages, anywhere.
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    let state = |at| query_region(at).map(|r| r.state);

    assert_ne!(title_virtual_free(base as *mut c_void, HOST_PAGE, FREE_DECOMMIT), 0);
    assert_eq!((ran(), state(base)), ((1, 1), Some(MEM_RESERVE)), "nothing holds the page: at once");

    let page = base + HOST_PAGE;
    let _run = vesuvite_gpu::titlepages::register(page, page + HOST_PAGE, vesuvite_gpu::titlepages::Held::HostImport, Box::new(())).ok().expect("free pages");
    let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();
    let held = WIN_FREES_HELD.get();
    assert_ne!(title_virtual_free(page as *mut c_void, HOST_PAGE, FREE_DECOMMIT), 0);
    assert_eq!((ran(), state(page)), ((1, 1), Some(MEM_COMMIT)), "the card may read it still");
    assert!(WIN_FREES_HELD.get() > held);
    pin.release();
    assert_eq!((ran(), state(page)), ((2, 2), Some(MEM_RESERVE)));
    assert!(guest_free(base, 0, MEM_RELEASE));
}
