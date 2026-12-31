//! A scene's turn on the title's script thread: the interpreter's entry hooked, one tick a frame.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/script_hook.rs`, GPL-3.0): the tick runs only
//! before a script's outermost call, so no title frame is on the stack under it, with the title told
//! that script is the current one. The entry hook is our loader's (`callhook`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, ensure};
use vesuvite_game::hooks::{Native, ScriptVm};
use vesuvite_hle::modules::{dstorage, gameinput, lifecycle};
use vesuvite_hle::settings::{CapturePhase, CaptureRequest, capture_hooks};
use vesuvite_loader::callhook::{self, Regs};

use vesuvite_perf_format::{StretchRow, recorder};

use super::fire::Starter;
use super::go::Reads;
use super::runner::{End, Host, Recorder, Runner};
use super::world::Natives;
use super::script::{Fire, Step};
use super::{NOT_SAVED, Scene, addresses, camera};

/// The menus and the first loading, a cold pipeline cache included.
const ENTER_MOST: Duration = Duration::from_secs(900);
/// The scripts have not run for this long: the title stands.
const STILL_MOST: Duration = Duration::from_secs(120);

struct Hook {
    base: usize,
    vm: ScriptVm,
    handlers: [usize; Native::COUNT],
    runner: Mutex<Runner>,
    layer: Layer,
    /// The title's frame number at the last tick.
    frame: AtomicU32,
    busy: AtomicBool,
    /// Milliseconds after the start of the last tick; 0 before the first.
    ticked: AtomicU64,
}

static HOOK: OnceLock<Hook> = OnceLock::new();

/// Checks every address the scene uses and places its hook. An error must end the start.
///
/// # Safety
/// `image` is the title of `hash`, mapped and bound, and none of its threads runs yet.
pub(crate) unsafe fn install(scene: Scene, hash: &str, image: &vesuvite_loader::LoadedImage) -> Result<()> {
    let vm = vesuvite_game::hooks::hooks(hash)
        .and_then(|h| h.script_vm)
        .with_context(|| format!("a scene needs the title 1.0.2.1; this one is another build (BLAKE3 {hash})"))?;
    ensure!(vesuvite_loader::title_tls_index().is_some(), "the title has no thread-local storage index");
    let info = image.info();
    let section = |name: &str| {
        let found = info.sections.iter().find(|s| s.name == name);
        found.map(|s| s.rva as usize..(s.rva + s.virtual_size) as usize).with_context(|| format!("the title has no {name} section"))
    };
    let (text, pdata) = (section(".text")?, section(".pdata")?);
    let size = info.size_of_image as usize;
    ensure!(
        text.end <= size && pdata.end <= size && vm.frame_number + 4 <= size && vm.player_ped + 8 <= size,
        "the title's image is too small for the scene's addresses"
    );
    // SAFETY: both sections lie in the mapped image, and nothing runs that could write them.
    let (code, pdata) = unsafe {
        (
            std::slice::from_raw_parts(image.base() as *const u8, text.end),
            std::slice::from_raw_parts((image.base() + pdata.start) as *const u8, pdata.len()),
        )
    };
    let found = addresses::handlers(code, text, &addresses::functions(pdata), vm.natives).map_err(anyhow::Error::msg).context("the title's script functions")?;
    if scene.steps.iter().any(|s| matches!(s, Step::Fly(_))) {
        // SAFETY: the caller's promise, and `code` is the mapped code.
        unsafe { camera::install(image.base(), code, vm.camera) }.context("the flight's camera")?;
    }
    if scene.steps.iter().any(|s| matches!(s, Step::Fire(Fire::Ground { .. }))) {
        Starter::check(code, vm.camera).context("the scene's fire on the ground")?;
    }
    if scene.steps.contains(&Step::Reset) {
        camera::check(code, &[vm.reset.ask, vm.reset.begins, vm.reset.ends]).context("the scene's frame reset")?;
        ensure!(vm.reset.running.max(vm.reset.request) < size, "the title's image is too small for the scene's frame reset");
    }
    let reset = [vm.reset.request, vm.reset.running].map(|rva| image.base() + rva);
    let hook = Hook {
        base: image.base(),
        vm,
        handlers: found.map(|rva| image.base() + rva),
        runner: Mutex::new(Runner::new(scene.steps)),
        layer: Layer { start: Instant::now(), reset, shots: scene.shots, entered: AtomicBool::new(false), over: AtomicBool::new(false), summary: Arc::default() },
        frame: AtomicU32::new(0),
        busy: AtomicBool::new(false),
        ticked: AtomicU64::new(0),
    };
    ensure!(HOOK.set(hook).is_ok(), "a scene is already installed");
    gameinput::scene::arm();
    // SAFETY: the caller's promise; the entry's bytes are compared before anything is written.
    unsafe { callhook::hook_entry(image.base() + vm.call.rva, vm.call.entry, entered_call) }.context("the title's script interpreter")?;
    std::thread::Builder::new().name("scene: watch".into()).spawn(watch).context("starting the scene's watch")?;
    crate::hooks::manifest::record("scene", crate::hooks::manifest::HookState::Armed);
    tracing::info!(natives = vm.natives.len(), "scene: script functions checked, hook placed");
    Ok(())
}

/// What the runner needs from the layer.
struct Layer {
    start: Instant,
    /// Where the title's two bytes of its frame reset are: asked for, running.
    reset: [usize; 2],
    shots: PathBuf,
    entered: AtomicBool,
    /// The script has ended, well or not.
    over: AtomicBool,
    summary: Arc<Mutex<Option<Result<String, String>>>>,
}

impl Host for Layer {
    fn ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    fn reads(&self) -> Reads {
        let (asked, waiting, loaded) = dstorage::reads();
        Reads { asked, waiting, loaded }
    }

    fn held(&self) -> u64 {
        vesuvite_gpu::streamed_textures()
    }

    fn say(&self, line: &str) {
        vesuvite_core::log_queue::say(line);
        tracing::info!("{line}");
    }

    fn entered(&self) {
        gameinput::scene::entered();
        self.entered.store(true, Ordering::Relaxed);
    }

    fn nudge(&self) {
        gameinput::scene::nudge();
    }

    fn dive(&self, on: bool) {
        gameinput::scene::dive(on);
    }

    fn shoot(&self, name: &str) {
        vesuvite_gpu::capture::shoot(self.shots.join(format!("{name}.png")));
    }

    fn shot(&self) -> Option<Result<PathBuf, String>> {
        vesuvite_gpu::capture::shot()
    }

    fn reset(&self) {
        // SAFETY: the byte the title's own request writes, as `mov byte [..], 1`; its code was compared at the start.
        unsafe { (self.reset[0] as *mut u8).write_volatile(1) };
    }

    fn resetting(&self) -> bool {
        // SAFETY: two bytes of the title's data. The request is read first: the reset sets the second byte before it clears the first.
        self.reset.iter().any(|&at| unsafe { (at as *const u8).read_volatile() } != 0)
    }

    fn recorder(&self) -> Recorder {
        let Some(hooks) = capture_hooks() else { return Recorder::Closed };
        // The controller is changing its state this moment.
        let Some(status) = (hooks.status)() else { return Recorder::Busy };
        match status.phase {
            _ if status.pending => Recorder::Busy,
            CapturePhase::Unavailable | CapturePhase::Closed => Recorder::Closed,
            CapturePhase::Starting | CapturePhase::Stopping => Recorder::Busy,
            CapturePhase::Recording => Recorder::Recording(status.path.clone().unwrap_or_default()),
            CapturePhase::Idle => {
                let issue = status.issue.as_ref().map(|i| (i.fatal, format!("{}: {}", i.stage, i.message)));
                match issue {
                    Some((true, why)) => Recorder::Idle(Some(why)),
                    Some((false, why)) => {
                        self.say(&format!("WARNING: the recording has a gap: {why}"));
                        Recorder::Idle(None)
                    }
                    None => Recorder::Idle(None),
                }
            }
        }
    }

    fn record(&self, on: bool) -> bool {
        let Some(hooks) = capture_hooks() else { return false };
        let Some(status) = (hooks.status)() else { return false };
        let answer = if on { (hooks.start)(status.revision) } else { (hooks.stop)(status.revision, status.session_id) };
        answer == CaptureRequest::Accepted
    }

    fn recorded_ns(&self) -> Option<u64> {
        recorder::elapsed_ns_for(recorder::session_id())
    }

    fn stretch(&self, row: &StretchRow) -> bool {
        recorder::record_stretch_for(recorder::session_id(), row.clone()) == recorder::Publish::Accepted
    }

    /// On a thread of its own: reading a long recording back takes seconds, and the title goes on.
    fn summarize(&self, recording: &Path) {
        let (slot, recording) = (Arc::clone(&self.summary), recording.to_owned());
        let give = move |page| *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(page);
        let failed = give.clone();
        let work = move || give(sum_up(&recording));
        if let Err(e) = std::thread::Builder::new().name("scene: summary".into()).spawn(work) {
            failed(Err(format!("no thread for it: {e}")));
        }
    }

    fn summary(&self) -> Option<Result<String, String>> {
        self.summary.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// The page on a finished recording, also written beside it.
fn sum_up(recording: &Path) -> Result<String, String> {
    let read = vesuvite_perf_format::read_capture_file(recording).map_err(|e| format!("{}: {e}", recording.display()))?;
    let page = vesuvite_perf::format_flight(&vesuvite_perf::flight_report(&read))?;
    let file = recording.with_extension("txt");
    std::fs::write(&file, &page).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(format!("\n{page}\nrecording      {}\nthis page      {}", recording.display(), file.display()))
}

impl Layer {
    /// What follows the script's end, once.
    fn end(&self, end: End) {
        if self.over.swap(true, Ordering::AcqRel) {
            return;
        }
        gameinput::scene::entered();
        let (code, reason) = match end {
            End::Done => {
                self.say(&format!("scene: done; the game stays open, {NOT_SAVED}"));
                return;
            }
            End::Exit => {
                self.say("scene: done; ending the game");
                (0, "the scene's exit")
            }
            End::Lost(why) => {
                tracing::error!("scene: failed: {why}");
                self.say(&format!("scene: FAILED: {why}; ending the game"));
                (1, "the scene failed")
            }
        };
        lifecycle::end_process(lifecycle::EndRequest { code, reason, why: lifecycle::EndWhy::WindowClosed });
    }
}

/// Before each call of the title's script interpreter; `rcx` is the script's thread.
unsafe extern "C" fn entered_call(regs: *mut Regs) {
    let Some(hook) = HOOK.get() else { return };
    // SAFETY: the title's frame number, in its data.
    let frame = unsafe { ((hook.base + hook.vm.frame_number) as *const u32).read_volatile() };
    if frame == hook.frame.load(Ordering::Relaxed) || hook.busy.swap(true, Ordering::Acquire) {
        return;
    }
    // SAFETY: the thunk's saved registers.
    let thread = unsafe { (*regs).rcx } as usize;
    // SAFETY: `thread` is the first argument of a call of the interpreter on this thread.
    let tick = std::panic::AssertUnwindSafe(|| unsafe { hook.tick(thread, frame) });
    let end = std::panic::catch_unwind(tick).unwrap_or_else(|_| Some(End::Lost("a fault of the scene's own (see the log)".to_owned())));
    hook.busy.store(false, Ordering::Release);
    if let Some(end) = end {
        hook.layer.end(end);
    }
}

/// The title's current script, put back when the tick is over.
struct Current {
    thread: *mut usize,
    was_thread: usize,
    id: *mut u32,
    was_id: u32,
}

impl Drop for Current {
    fn drop(&mut self) {
        // SAFETY: both lie in this thread's own TLS block, which outlives the call it is in.
        unsafe {
            self.id.write(self.was_id);
            self.thread.write(self.was_thread);
        }
    }
}

impl Hook {
    /// # Safety
    /// Runs on a title thread before the interpreter's call for the script `thread`.
    unsafe fn tick(&self, thread: usize, frame: u32) -> Option<End> {
        let vm = &self.vm;
        let block = crate::hooks::title_tls_block()?;
        // SAFETY: the offsets are this build's, in the live TLS block and script threads.
        unsafe {
            let current = (block + vm.tls_thread) as *mut usize;
            let was_thread = current.read();
            let calling = |t: usize| t != 0 && ((t + vm.thread_calls) as *const u32).read() != 0;
            if thread == 0 || ((block + vm.tls_ready) as *const u8).read() == 0 || calling(thread) || calling(was_thread) {
                return None;
            }
            let instance = ((thread + vm.thread_instance) as *const usize).read();
            if instance == 0 {
                return None;
            }
            self.frame.store(frame, Ordering::Relaxed);
            self.ticked.store(self.layer.ms().max(1), Ordering::Relaxed);
            let ped = ((self.base + vm.player_ped) as *const usize).read_volatile() != 0;
            let id = (block + vm.tls_id) as *mut u32;
            let _current = Current { thread: current, was_thread, id, was_id: id.read() };
            current.write(thread);
            id.write(((instance + vm.instance_id) as *const u32).read());
            let natives = Natives::new(&self.handlers, self.base, vm.camera);
            let mut runner = self.runner.lock().unwrap_or_else(|e| e.into_inner());
            runner.tick(ped, &natives, &self.layer)
        }
    }
}

/// Ends a run that would otherwise stand for ever: one that never gets into the world, or whose title stopped.
fn watch() {
    let Some(hook) = HOOK.get() else { return };
    while !hook.layer.over.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_secs(1));
        if let Some(why) = standing(hook.layer.start.elapsed(), hook.layer.entered.load(Ordering::Relaxed), hook.ticked.load(Ordering::Relaxed)) {
            hook.layer.end(End::Lost(why));
        }
    }
}

fn standing(now: Duration, entered: bool, ticked_ms: u64) -> Option<String> {
    if !entered && now >= ENTER_MOST {
        return Some(format!("the world was not reached from the menu in {} s", ENTER_MOST.as_secs()));
    }
    let still = now.saturating_sub(Duration::from_millis(ticked_ms));
    (entered && still >= STILL_MOST).then(|| format!("the title's scripts have stood for {} s", still.as_secs()))
}

#[cfg(test)]
mod tests;
