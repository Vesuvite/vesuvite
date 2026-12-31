use std::sync::atomic::Ordering;

use super::*;

const LEAK_VUID: &str = "VUID-vkDestroyDevice-device-05137";

#[track_caller]
pub(super) fn backend_or_skip() -> Option<VulkanBackend> {
    crate::device_gate::require_device(VulkanBackend::new(WindowSurfaceDesc::Headless))
}

impl VulkanBackend {
    /// The raw images, buffers, their views and the query pools it has made and that live now. What else it makes (samplers, the final set's own buffer, semaphores, the profiler's pools) is not among them.
    pub(crate) fn raw_handles_made(&self) -> Vec<u64> {
        use ash::vk::Handle;
        self.resources.raw_handles().into_iter().chain(self.timing.raw_pools().into_iter().map(Handle::as_raw)).collect()
    }

    pub(crate) fn swapchain_manager(&self) -> &crate::swapchain::SwapchainManager {
        &self.swapchain
    }
}

fn touch_children(backend: &VulkanBackend) {
    let buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, 4096, false, false)
        .expect("create_buffer");
    let list = backend.create_cmd_list(QueueKind::Graphics, true).expect("create_cmd_list");
    backend.destroy_cmd_list(list);
    backend.destroy_buffer(buf);
}

fn spawn_child(test: &str) -> (std::process::ExitStatus, String) {
    let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args(["--exact", test, "--ignored", "--nocapture", "--test-threads=1"])
        .env("VSV_VK_DEBUG", "1")
        .env("VSV_VK_SMOKE_CHILD", "1")
        .env_remove("VSV_VK_DESTROY_DEVICE_AT_EXIT")
        .output()
        .expect("spawn teardown child");
    (out.status, String::from_utf8_lossy(&out.stdout).into_owned())
}

fn child_leaks(backend: VulkanBackend, finish: impl FnOnce(VulkanBackend)) {
    let instance = Arc::clone(&backend.device.instance);
    let validation_active = instance.validation_active();
    touch_children(&backend);
    finish(backend);
    let msgs = instance.take_debug_messages();
    let leaks = msgs.iter().filter(|m| m.contains(LEAK_VUID)).count();
    for m in msgs.iter().filter(|m| m.contains(LEAK_VUID)).take(8) {
        println!("LEAK {}", m.lines().next().unwrap_or_default());
    }
    println!(
        "VALIDATION_ACTIVE={} LEAKS_05137={leaks} total_validation_messages={}",
        u8::from(validation_active),
        msgs.len()
    );
}

fn run_child(test: &str) {
    let (status, stdout) = spawn_child(test);
    assert!(status.success(), "{test} child failed:\n{stdout}");
    if stdout.contains("CHILD_SKIPPED") {
        return crate::device_gate::skip("no Vulkan device in the child");
    }
    assert!(
        stdout.contains("VALIDATION_ACTIVE=1 "),
        "VSV_VK_DEBUG=1 did not activate VK_LAYER_KHRONOS_validation and debug messenger:\n{stdout}"
    );
    assert!(
        stdout.contains("LEAKS_05137=0 "),
        "{LEAK_VUID} leaked child handles at vkDestroyDevice:\n{stdout}"
    );
}

#[test]
fn destroy_device_children_twice_then_drop_is_clean() {
    let Some(backend) = backend_or_skip() else { return };
    touch_children(&backend);
    assert!(backend.destroy_device_children(), "settled teardown must report true");
    assert!(backend.descriptors.is_torn_down(), "descriptors must be torn down");
    assert_eq!(backend.prof.pool_count(), 0, "profiler query pools must be taken");
    assert!(backend.destroy_device_children(), "repeated teardown must stay idempotent");
    assert!(backend.descriptors.is_torn_down());
    drop(backend);
}

#[test]
fn create_swapchain_after_shutdown_is_rejected() {
    let Some(backend) = backend_or_skip() else { return };
    backend.shutdown();
    assert!(
        backend.create_swapchain(64, 64, DxgiFormat::R8G8B8A8_UNORM, false).is_err(),
        "create_swapchain must fail once shutdown has closed WSI admission"
    );
    drop(backend);
}

#[test]
fn shutdown_twice_then_drop_is_clean() {
    let Some(backend) = backend_or_skip() else { return };
    touch_children(&backend);
    backend.shutdown();
    assert!(backend.device.is_destroyed(), "shutdown must destroy the device by default");
    assert!(backend.descriptors.is_torn_down(), "descriptors must be destroyed before the device");
    backend.shutdown();
    drop(backend);
}

#[test]
fn drop_without_shutdown_destroys_the_device_after_its_children() {
    let Some(backend) = backend_or_skip() else { return };
    touch_children(&backend);
    let device = Arc::clone(&backend.device);
    assert!(!device.is_destroyed());
    drop(backend);
    assert!(!device.is_destroyed(), "an outstanding Arc keeps the device alive past the managers");
    drop(device);
}

#[test]
fn concurrent_shutdowns_serialize_and_leave_the_device_destroyed_once() {
    let Some(backend) = backend_or_skip() else { return };
    touch_children(&backend);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| backend.shutdown());
        }
    });
    assert!(backend.device.is_destroyed());
    drop(backend);
}

#[test]
fn shutdown_then_drop_reports_no_leaked_device_children_under_validation() {
    run_child("vk_backend::teardown_tests::shutdown_child");
}

#[test]
fn drop_only_reports_no_leaked_device_children_under_validation() {
    run_child("vk_backend::teardown_tests::drop_only_child");
}

#[test]
#[ignore]
fn shutdown_child() {
    if std::env::var("VSV_VK_SMOKE_CHILD").as_deref() != Ok("1") {
        return;
    }
    let Some(backend) = backend_or_skip() else {
        println!("CHILD_SKIPPED");
        return;
    };
    child_leaks(backend, |b| {
        b.shutdown();
        assert!(b.device.destroyed.load(Ordering::Acquire));
        b.shutdown();
    });
}

#[test]
#[ignore]
fn drop_only_child() {
    if std::env::var("VSV_VK_SMOKE_CHILD").as_deref() != Ok("1") {
        return;
    }
    let Some(backend) = backend_or_skip() else {
        println!("CHILD_SKIPPED");
        return;
    };
    child_leaks(backend, drop);
}

/// New memory of the test's own, kept for the process.
#[cfg(target_os = "linux")]
fn new_pages(len: usize) -> *mut std::ffi::c_void {
    // SAFETY: a new mapping that replaces none.
    let at = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(at, libc::MAP_FAILED);
    at
}

/// New memory of the test's own, kept for the process.
#[cfg(windows)]
fn new_pages(len: usize) -> *mut std::ffi::c_void {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a new range that replaces none.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!at.is_null(), "{}", std::io::Error::last_os_error());
    at
}

/// Our count of the PC's memory against the driver's own figure, for whole blocks, single buffers and imports, and what is left when the backend has ended.
#[test]
#[ignore = "alone on the card: --ignored --nocapture --test-threads=1"]
fn what_is_taken_of_the_driver_is_what_it_counts_and_all_goes_back() {
    const MB: u64 = 1 << 20;
    const LEN: u64 = 256 * MB;
    let Some(backend) = backend_or_skip() else { return };
    let device = Arc::clone(&backend.device);
    let look = |backend: &VulkanBackend| {
        let taken = backend.ram_taken().expect("counted");
        assert_eq!(taken.begun, taken.ended, "nothing is under way");
        (taken, backend.video_memory_info().expect("the driver's figures").non_local_usage)
    };
    let rose = |after: u64, before: u64| (after as i64 - before as i64) / MB as i64;
    let (ours, theirs) = look(&backend);
    println!("at the start: ours {} MB, the driver's {} MB", ours.bytes / MB, theirs / MB);
    let make = |kind, pool, len| backend.create_buffer(kind, pool, len, false, false).expect("a buffer");
    let large = make(MemoryKind::ReadBack, MemoryPool::ReadBack, LEN);
    let small: Vec<_> = (0..64).map(|_| make(MemoryKind::ReadBack, MemoryPool::ReadBack, 300 << 10)).collect();
    let (with, driver) = look(&backend);
    println!("256 MB and 64 small ones: ours +{} MB, the driver's +{} MB", rose(with.bytes, ours.bytes), rose(driver, theirs));
    assert!(rose(with.bytes, ours.bytes) >= 256 && (rose(with.bytes, ours.bytes) - rose(driver, theirs)).abs() <= 4);
    let card = make(MemoryKind::Card, MemoryPool::Copies, LEN);
    assert_eq!(look(&backend).0.bytes, with.bytes, "card memory is none of the PC's");
    backend.destroy_buffer(card);
    small.into_iter().chain([large]).for_each(|buffer| backend.destroy_buffer(buffer));
    let (after, driver) = look(&backend);
    println!("given back: ours +{} MB, the driver's +{} MB", rose(after.bytes, ours.bytes), rose(driver, theirs));
    assert!((rose(after.bytes, ours.bytes) - rose(driver, theirs)).abs() <= 4);

    // NVIDIA counts imported memory too, so it is ours like the rest.
    let at = new_pages(LEN as usize);
    match backend.import_host_memory(at.cast(), LEN) {
        Ok(range) => {
            let (with, driver_with) = look(&backend);
            println!("256 MB imported: ours +{} MB, the driver's +{} MB", rose(with.bytes, after.bytes), rose(driver_with, driver));
            assert!((rose(with.bytes, after.bytes) - rose(driver_with, driver)).abs() <= 4);
            backend.release_import(range.buffer);
            assert_eq!(look(&backend).0.bytes, after.bytes);
        }
        Err(e) => println!("no import here: {e}"),
    }
    drop(backend);
    let (left, [on_card, in_ram]) = device.first_card.rest();
    assert_eq!((left, on_card, in_ram), (0, 0, 0), "all is given back");
}
