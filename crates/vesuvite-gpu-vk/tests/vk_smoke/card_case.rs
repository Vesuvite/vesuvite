//! What the cases of `scripts/vk_shared_ram_cases.sh` share: a worker that never ends while the card may work, which card it may run on, and the checked end of its device.

use super::*;

/// Set by the runner: this process runs one case and nothing else.
const ISOLATED: &str = "VSV_TEST_ISOLATED";
/// Set by the runner for a card run: the device's name, which the driver has to be NVIDIA's for.
const CARD: &str = "VSV_TEST_CARD";
/// Set by the card frame: once a file is there, a case submits nothing more.
pub(super) const STOP_FILE: &str = "CARD_STOP_FILE";
/// A case ended by the stop file, with all it had submitted done.
pub(super) const STOPPED_EXIT: i32 = 86;
/// The frame's `card_program` looks for this text in the program, and refuses one without it.
const CHANNEL: &str = "card_step channel 1";

/// The title's start as the cases expect it; they are used from here alone.
pub(super) mod start_numbers {
    /// The areas line: what is mapped card memory, RAM and card-only memory, on a card with room and as on a small one.
    pub const LINE_WITH_ROOM: &str = "0 MiB mapped, 256 MiB in RAM, 384 MiB card-only";
    pub const LINE_SMALL: &str = "0 MiB mapped, 96 MiB in RAM, 0 MiB card-only";
    /// Areas of what the CPU writes that the start makes, in RAM: as many as of mapped card memory where that is to be had, 4 of 64 MiB or 6 of 16.
    pub const RAM_AREAS_WITH_ROOM: u64 = 4;
    pub const RAM_AREAS_SMALL: u64 = 6;
    /// Areas and their MiB after each of four buffers that need an area each, with room, where the card's own stand behind the last; and how many of them were made in play.
    pub const AREAS_AFTER_BUFFERS: [(u64, u64); 4] = [(4, 256); 4];
    pub const MADE_IN_PLAY: u64 = 0;
}

/// Whether a device of this process has nothing under way.
type Idle = Arc<dyn Fn() -> bool + Send + Sync>;

static DEVICES: std::sync::Mutex<Vec<Idle>> = std::sync::Mutex::new(Vec::new());
/// How long a panic waits for the card.
const CARD_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

fn watch(idle: impl Fn() -> bool + Send + Sync + 'static) {
    DEVICES.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::new(idle));
}

/// From here on a panic waits for this backend's device.
pub(super) fn watch_backend(backend: &'static VulkanBackend) {
    watch(move || backend.wait_idle_checked());
}

/// As [`watch_backend`], of a device without a backend.
pub(super) fn watch_device(device: &Arc<VkDevice>) {
    let device = Arc::downgrade(device);
    watch(move || device.upgrade().is_none_or(|device| device.wait_idle_checked()));
}

/// A planted fault's: a device that never says it is idle.
pub(super) fn watch_nothing_idle() {
    watch(|| false);
}

/// Whether every watched device said within [`CARD_WAIT`] that nothing is under way. Asked on a thread of its own: the panicking one may hold a lock the question needs.
fn card_is_idle() -> bool {
    let devices = DEVICES.try_lock().map(|d| d.clone());
    let Ok(devices) = devices else { return false };
    let (say, said) = std::sync::mpsc::channel();
    let asker = std::thread::Builder::new().spawn(move || say.send(devices.iter().all(|idle| idle())));
    asker.is_ok() && said.recv_timeout(CARD_WAIT).unwrap_or(false)
}

/// Ends the process with `code` once the card has nothing under way, with nothing destroyed and no page given back. A card that does not say so keeps the process alive, so that whoever holds the card's lock keeps it.
fn end_behind_the_card(code: i32) -> ! {
    eprintln!("case worker: waiting for the card before it ends, {} s at most", CARD_WAIT.as_secs());
    if card_is_idle() {
        eprintln!("case worker: nothing is under way; ending with no destructors");
        // SAFETY: ends the process.
        unsafe { libc::_exit(code) };
    }
    eprintln!("!!! case worker: the card does not say it is idle. This process STAYS ALIVE so that nothing else gets the card. Kill nothing, reset nothing; tell the lead.");
    loop {
        std::thread::park();
    }
}

/// Asked before every submission of a case: with the stop file there nothing more is submitted, and the process ends behind the card. A file that cannot be asked about counts as there.
pub(super) fn may_submit() {
    let Some(path) = std::env::var_os(STOP_FILE) else { return };
    if std::path::Path::new(&path).try_exists().is_ok_and(|there| !there) {
        return;
    }
    eprintln!("case worker: STOPPED by {}: nothing more is submitted", path.display());
    end_behind_the_card(STOPPED_EXIT);
}

/// A parent whose child the stop file ended ends the same way, so that the code reaches whoever started the program.
pub(super) fn passed_on(status: std::process::ExitStatus) {
    if status.code() == Some(STOPPED_EXIT) {
        eprintln!("case worker: the case's own process was stopped by the stop file");
        end_behind_the_card(STOPPED_EXIT);
    }
}

/// In a process of one case: a panic prints, and the process ends behind the card. The stop file is asked before anything of the case's runs.
pub(super) fn worker() {
    static HOOK: std::sync::Once = std::sync::Once::new();
    if std::env::var_os(STOP_FILE).is_some() {
        eprintln!("{CHANNEL}: the stop file is looked at before each submission");
    }
    may_submit();
    if std::env::var_os(ISOLATED).is_none() {
        return;
    }
    HOOK.call_once(|| {
        let said = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            said(info);
            end_behind_the_card(101);
        }));
    });
}

/// The one way a case starts a child of this test. On llvmpipe it runs `limit` seconds at most. On a real card nothing ends it from outside, as that could end it with work under way: its own fence waits bound it.
pub(super) fn child(limit: &str) -> std::process::Command {
    launcher(device_gate::llvmpipe_alone(), limit)
}

/// [`child`] by whether this is llvmpipe.
pub(super) fn launcher(llvmpipe: bool, limit: &str) -> std::process::Command {
    let exe = std::env::current_exe().expect("current_exe");
    if !llvmpipe {
        return std::process::Command::new(exe);
    }
    let mut command = std::process::Command::new("timeout");
    command.args(["-k", "5", limit]).arg(exe);
    command
}

/// Whether this process runs one case and nothing else, so that its panic ends it with nothing destroyed.
pub(super) fn isolated() -> bool {
    std::env::var_os(ISOLATED).is_some()
}

/// [`device_gate::refused_without_a_frame`] for the cases of `scripts/vk_shared_ram_cases.sh`.
pub(super) fn refused_here() -> bool {
    device_gate::refused_without_a_frame("scripts/vk_shared_ram_cases.sh --card")
}

/// For a case called without the runner: `test` in a process of its own, isolated, with what it said passed on. `runners`: the case is the runner's and on a real card runs there alone; an older test stays checked there, in a child that nothing ends from outside.
pub(super) fn in_a_process_of_its_own(test: &str, runners: bool) {
    if runners && refused_here() {
        return;
    }
    let out = child("50").args(["--exact", test, "--nocapture", "--test-threads=1"]).env(ISOLATED, "1").output().expect("the case's process");
    print!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    passed_on(out.status);
    assert!(out.status.success(), "{test}: {}", out.status);
}

/// Fails on another device than the runner named; the line that says which this is.
pub(super) fn on_the_named_card(name: &str, driver: &str) -> String {
    if let Ok(wanted) = std::env::var(CARD) {
        assert!(name == wanted && driver.starts_with("NVIDIA "), "this is {name} by {driver}, the run is for {wanted} by NVIDIA's driver");
    }
    format!("card: {name} by {driver}")
}

/// Whether every byte of `[at, at + len)` is mapped with `access`.
pub(super) fn mapped_as(at: u64, len: u64, access: &str) -> bool {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("maps");
    let mut covered = 0;
    for line in maps.lines() {
        let (range, rest) = line.split_once(' ').expect("a line");
        let (start, end) = range.split_once('-').expect("a range");
        let [start, end] = [start, end].map(|n| u64::from_str_radix(n, 16).expect("hex"));
        let shared = end.min(at + len).saturating_sub(start.max(at));
        if shared > 0 && !rest.starts_with(access) {
            return false;
        }
        covered += shared;
    }
    covered == len
}

/// No range of `windows`, the title's reserved addresses, has pages any more, and all stay reserved.
pub(super) fn pages_are_back(windows: &[(u64, u64)]) {
    for &(at, len) in windows {
        assert!(mapped_as(at, len, "---p"), "{at:#x}+{len:#x}: pages are not given back, or the addresses not kept");
    }
}

/// The backend's end, checked: each queue answers an empty submission, the shutdown says it reached idle and destroyed the device, the pages are back and the instance is destroyed. Nothing may call the backend's Vulkan side afterwards.
pub(super) fn end(backend: &VulkanBackend, windows: &[(u64, u64)]) {
    for queue in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy] {
        let cmd = backend.create_cmd_list(queue, true).expect("a list");
        submit_and_wait(backend, queue, cmd);
        backend.destroy_cmd_list(cmd);
    }
    backend.wait_idle();
    let done = backend.shutdown_checked();
    assert!(done.idle && done.destroyed, "the shutdown did not end the device: {done:?}");
    pages_are_back(windows);
    assert!(backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, 4096, false, false).is_err(), "a buffer after the shutdown");
    // SAFETY: the case ends here; nothing calls the backend's Vulkan objects again.
    assert!(unsafe { backend.destroy_instance() }, "the device stands");
    println!("ended: idle reached, device destroyed, instance destroyed, {} windows without pages", windows.len());
}

/// As [`end`], of a device without a backend, whose objects the caller destroyed; this is its last owner.
pub(super) fn end_device(device: Arc<VkDevice>) {
    let done = device.destroy_checked();
    assert!(done.idle && done.destroyed, "the device did not end: {done:?}");
    assert_eq!(Arc::strong_count(&device), 1, "something still holds the device");
    let instance = Arc::clone(&device.instance);
    drop(device);
    assert_eq!(Arc::strong_count(&instance), 1, "something still holds the instance");
    // Its drop destroys the debug messenger and the instance.
    drop(instance);
    println!("ended: idle reached, device destroyed, instance destroyed");
}
