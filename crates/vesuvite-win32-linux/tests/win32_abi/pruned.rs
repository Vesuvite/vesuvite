use super::*;

use vesuvite_win32_linux::kernel_mem::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEM_RESET, MEM_RESET_UNDO, PAGE_READWRITE, VirtualAlloc,
    VirtualFree,
};

const THREADPOOL_WAIT_SYMBOLS: &[&str] = &[
    "CreateThreadpoolWait",
    "SetThreadpoolWait",
    "WaitForThreadpoolWaitCallbacks",
    "CloseThreadpoolWait",
];

#[test]
fn pruned_imports_do_not_resolve() {
    let pruned: &[(&str, &[&str])] = &[
        (
            "bcrypt.dll",
            &[
                "BCryptGetProperty",
                "BCryptCreateHash",
                "BCryptHashData",
                "BCryptFinishHash",
                "BCryptDestroyHash",
                "BCryptDeriveKeyPBKDF2",
            ],
        ),
        ("user32.dll", &["GetMessageA", "GetMessageW"]),
        (
            "ext-ms-win-rtcore-ntuser-window-l1-1-0.dll",
            &["GetMessageA", "GetMessageW"],
        ),
        ("kernel32.dll", THREADPOOL_WAIT_SYMBOLS),
        ("api-ms-win-core-threadpool-l1-2-0.dll", THREADPOOL_WAIT_SYMBOLS),
    ];
    for (dll, names) in pruned {
        for name in *names {
            assert!(
                vesuvite_win32_linux::resolve(dll, &sym_name(name)).is_none(),
                "pruned symbol still resolves: {dll}!{name}"
            );
        }
    }
}

#[test]
fn kept_imports_still_resolve() {
    resolve_required("bcrypt.dll", "BCryptGenRandom");
    resolve_required("user32.dll", "PeekMessageA");
    resolve_required("kernel32.dll", "CreateThreadpoolWork");
}

#[test]
fn virtual_alloc_mem_reset_undo_fails() {
    let len = 64 * 1024;
    let ptr = unsafe { VirtualAlloc(null_mut(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!ptr.is_null());
    let reset = unsafe { VirtualAlloc(ptr, len, MEM_RESET, PAGE_READWRITE) };
    assert_eq!(reset, ptr);

    vesuvite_loader::linux::teb::set_last_error(0);
    let undo = unsafe { VirtualAlloc(ptr, len, MEM_RESET_UNDO, PAGE_READWRITE) };
    assert!(undo.is_null());
    assert_eq!(vesuvite_loader::linux::teb::get_last_error(), 487);
    assert_eq!(unsafe { VirtualFree(ptr, 0, MEM_RELEASE) }, 1);
}

#[test]
fn thread_handle_wait_wakes_on_exit() {
    type BeginThreadExFn = unsafe extern "win64" fn(
        *mut c_void,
        u32,
        Option<unsafe extern "win64" fn(*mut c_void) -> u32>,
        *mut c_void,
        u32,
        *mut u32,
    ) -> usize;

    unsafe extern "win64" fn worker(_arg: *mut c_void) -> u32 {
        std::thread::sleep(Duration::from_millis(50));
        0
    }

    let beginthreadex: BeginThreadExFn = unsafe {
        std::mem::transmute(vesuvite_win32_linux::crt_runtime::resolve("_beginthreadex").unwrap())
    };
    let mut tid = 0u32;
    let h = unsafe { beginthreadex(null_mut(), 0, Some(worker), null_mut(), 0, &mut tid) };
    assert_ne!(h, 0);

    let start = std::time::Instant::now();
    assert_eq!(unsafe { WaitForSingleObject(h, 2_000) }, WAIT_OBJECT_0);
    assert!(
        start.elapsed() < Duration::from_millis(1_000),
        "wait returned after {:?}",
        start.elapsed()
    );
    assert_eq!(unsafe { CloseHandle(h) }, 1);
}
