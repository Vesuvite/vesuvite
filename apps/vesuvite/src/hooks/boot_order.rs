//! The title's boot order around its frame heaps: one-shot lines for the frame heap layout, render init, global tables creation and the first table rewrite, and the gate that holds a global table rewrite until the frame heaps are laid out (the title's out-of-space trap at `title+0x31f50` otherwise).

use std::array;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use vesuvite_game::hooks::FrameHeapGlobals;
use vesuvite_loader::PatchOp;

use super::budgets::detour_op;
use super::manifest::{self, Absent, HookState};

static START: OnceLock<Instant> = OnceLock::new();
const LAYOUT: usize = 0;
const RENDER_INIT: usize = 1;
const TABLES_CREATE: usize = 2;
static ORIGINALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static ENTERED: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];
static ENDED: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];
static HEAPS: OnceLock<(FrameHeapGlobals, usize)> = OnceLock::new();
static LAYOUT_COUNT_1: AtomicUsize = AtomicUsize::new(0);
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);
static BIND_BEFORE_LAYOUT: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static LONGEST_HOLD_MS: AtomicU64 = AtomicU64::new(0);
static FIRST_REWRITE: AtomicBool = AtomicBool::new(false);
static FIRST_HOLD: AtomicBool = AtomicBool::new(false);
static GAVE_UP: AtomicBool = AtomicBool::new(false);
static FIRST_FLIP: AtomicBool = AtomicBool::new(false);
static GATE: LayoutGate = LayoutGate::new();

/// How long a rewrite waits for the layout before it goes on to the title's own path (under the title's 30 s watchdog).
const HOLD_BOUND: Duration = Duration::from_secs(20);
/// How often a held rewrite feeds the title's watchdog.
const FEED_EVERY: Duration = Duration::from_millis(500);

thread_local! {
    /// This thread is inside render init or the frame heap layout, which a held rewrite waits for.
    static INITIALISING: Cell<u32> = const { Cell::new(0) };
}

/// Starts the clock the boot order lines count their age from.
pub fn boot_clock() {
    START.get_or_init(Instant::now);
}

/// Detours the title's frame heap layout, render init and global tables creation, watches the frame heaps' counts from the global table binds, and holds a rewrite bind until the layout ends, if it is a build we have them for. Call before the title runs.
pub fn boot_order(blake3_hex: &str, base: usize) {
    let hooks = vesuvite_game::hooks::hooks(blake3_hex);
    match hooks.and_then(|h| h.heap_events.as_ref()) {
        Some(events) => {
            let globals = events.frame_heaps;
            LAYOUT_COUNT_1.store(base + globals.counts + 4, Ordering::Relaxed);
            let _ = HEAPS.set((globals, base));
        }
        None => tracing::warn!(
            "hook: none for this build (frame heap globals): the boot order lines carry no heap state"
        ),
    }
    if let Some(at) = blake3::Hash::from_hex(blake3_hex)
        .ok()
        .and_then(|h| vesuvite_loader::watchdog_heartbeat(base, &h))
    {
        HEARTBEAT.store(at, Ordering::Relaxed);
    }
    let Some(b) = hooks.and_then(|h| h.boot_order) else {
        tracing::warn!(
            "hook: none for this build (boot order): the frame heap layout and the first table rewrite are neither logged nor ordered"
        );
        manifest::record("boot_order", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let steps = [
        (
            "frameheap_init_layout",
            b.frame_heap_layout,
            frame_heap_layout as *const () as usize,
        ),
        (
            "render init",
            b.render_init,
            render_init as *const () as usize,
        ),
        (
            "desc_global_tables_create",
            b.tables_create,
            tables_create as *const () as usize,
        ),
    ];
    let ops: Vec<PatchOp> = steps
        .iter()
        .zip(&ORIGINALS)
        .map(|((_, f, hook), original)| detour_op(base, f, *hook, original))
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            for (name, f, _) in &steps {
                tracing::debug!("hook: {name} at title+{:#x} (boot order)", f.rva);
            }
            GATE.arm();
        }
        Err(e) => {
            let name = steps.get(e.index).map_or("?", |s| s.0);
            tracing::warn!("hook: {name} not placed: {e} (boot order); no step of the boot order is hooked");
        }
    }
    manifest::record_result("boot_order", res);
    if GATE.phase() == Phase::Unarmed {
        tracing::warn!(
            "boot order: the frame heap layout is not hooked: a global table rewrite before it is not held"
        );
    }
}

/// Says once that the title's first frame heap flip ran.
pub fn first_flip() {
    if !FIRST_FLIP.load(Ordering::Relaxed) && !FIRST_FLIP.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "boot order: first frame heap flip, global table rewrites before the layout {}, held for it {} (longest {} \
             ms) ({})",
            BIND_BEFORE_LAYOUT.load(Ordering::Relaxed),
            HELD.load(Ordering::Relaxed),
            LONGEST_HOLD_MS.load(Ordering::Relaxed),
            who()
        );
    }
}

/// A global table rewrite bind of `block` on queue `n`, before it runs: one not `inside` another bind (which holds the table lock) waits here for the frame heaps' layout, and one that still runs before it is counted.
pub(super) fn rewrite_bind(n: usize, block: u64, inside: bool) {
    let queue = if n == 0 { "graphics" } else { "compute" };
    if !FIRST_REWRITE.load(Ordering::Relaxed) && !FIRST_REWRITE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "boot order: first global table rewrite bind, block {block} on the {queue} queue ({})",
            who()
        );
    }
    let passed = if inside {
        Passed::Inside
    } else {
        GATE.pass(HOLD_BOUND, FEED_EVERY, feed_watchdog)
    };
    match passed {
        Passed::Waited(d) | Passed::TimedOut(d) => {
            HELD.fetch_add(1, Ordering::Relaxed);
            LONGEST_HOLD_MS.fetch_max(d.as_millis() as u64, Ordering::Relaxed);
        }
        _ => {}
    }
    match passed {
        Passed::Waited(d) if !FIRST_HOLD.swap(true, Ordering::Relaxed) => tracing::info!(
            "boot order: a global table rewrite (block {block} on the {queue} queue) waited {} ms for the frame heaps' \
             layout ({})",
            d.as_millis(),
            who()
        ),
        Passed::TimedOut(d) if !GAVE_UP.swap(true, Ordering::Relaxed) => tracing::error!(
            "boot order: a global table rewrite (block {block} on the {queue} queue) waited {} ms for the frame heaps' \
             layout, which has not run (render init begun {}, ended {}); it goes on to the title's own path, whose \
             allocator traps on an empty frame heap 1 at title+0x31f50 ({})",
            d.as_millis(),
            ENTERED[RENDER_INIT].load(Ordering::Relaxed),
            ENDED[RENDER_INIT].load(Ordering::Relaxed),
            who()
        ),
        _ => {}
    }
    let at = LAYOUT_COUNT_1.load(Ordering::Relaxed);
    // SAFETY: counts[1] of the title's frame heaps, aligned, in its mapped image.
    if at != 0
        && unsafe { (at as *const u32).read_volatile() } == 0
        && BIND_BEFORE_LAYOUT.fetch_add(1, Ordering::Relaxed) == 0
    {
        tracing::warn!(
            "boot order: global table rewrite before the frame heaps are laid out: block {block}, inside another bind \
             {inside}, gate {passed:?} ({})",
            who()
        );
    }
}

fn feed_watchdog() {
    let at = HEARTBEAT.load(Ordering::Relaxed);
    if at != 0 {
        // SAFETY: the heartbeat of this build of the title (`vesuvite_loader::watchdog_heartbeat`), an aligned 8-byte value in its mapped data that the title only stores times to and compares.
        unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
    }
}

fn tid() -> String {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the thread id system call takes no arguments.
        unsafe { libc::syscall(libc::SYS_gettid) }.to_string()
    }
    #[cfg(not(target_os = "linux"))]
    {
        format!("{:?}", std::thread::current().id())
    }
}

fn who() -> String {
    let age = START.get_or_init(Instant::now).elapsed().as_millis();
    format!(
        "tid {}, thread {}, process age {age} ms",
        tid(),
        std::thread::current().name().unwrap_or("-")
    )
}

fn layout_state() -> String {
    let Some((g, image)) = HEAPS.get() else {
        return "frame heap globals unknown for this build".into();
    };
    // SAFETY: the title's per-heap globals, aligned, in its mapped image.
    let (sizes, counts, state) = unsafe {
        (
            array::from_fn::<u32, 6, _>(|i| {
                ((image + g.sizes + 4 * i) as *const u32).read_volatile()
            }),
            array::from_fn::<u32, 6, _>(|i| {
                ((image + g.counts + 4 * i) as *const u32).read_volatile()
            }),
            ((image + g.state + 8) as *const u64).read_volatile(),
        )
    };
    format!("sizes {sizes:?}, counts {counts:?}, heap 1 state {state:#x}")
}

fn entered(which: usize) -> bool {
    !ENTERED[which].swap(true, Ordering::Relaxed)
}

extern "win64" fn frame_heap_layout(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; the registers of its arguments are passed on as they came.
    let original: extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(ORIGINALS[LAYOUT].load(Ordering::Acquire)) };
    let first = entered(LAYOUT);
    let _initialising = Initialising::enter();
    if first {
        GATE.layout_begins();
        tracing::info!("boot order: frame heaps layout begins ({})", who());
    }
    let result = original(a, b, c, d);
    if first {
        ENDED[LAYOUT].store(true, Ordering::Relaxed);
        let waiting = GATE.layout_ends();
        tracing::info!(
            "boot order: frame heaps laid out: {}, global table rewrites before the layout {}, rewrites released {waiting} \
             ({})",
            layout_state(),
            BIND_BEFORE_LAYOUT.load(Ordering::Relaxed),
            who()
        );
    }
    result
}

fn timed(which: usize, name: &str, original: extern "win64" fn() -> u64) -> u64 {
    let first = entered(which);
    let began = Instant::now();
    if first {
        tracing::info!("boot order: {name} begins ({})", who());
    }
    let result = original();
    if first {
        ENDED[which].store(true, Ordering::Relaxed);
        tracing::info!(
            "boot order: {name} ends after {} ms ({})",
            began.elapsed().as_millis(),
            who()
        );
    }
    result
}

extern "win64" fn render_init() -> u64 {
    // SAFETY: the function as it was, no arguments.
    let original: extern "win64" fn() -> u64 =
        unsafe { std::mem::transmute(ORIGINALS[RENDER_INIT].load(Ordering::Acquire)) };
    let _initialising = Initialising::enter();
    timed(RENDER_INIT, "render init", original)
}

extern "win64" fn tables_create() -> u64 {
    // SAFETY: the function as it was, no arguments.
    let original: extern "win64" fn() -> u64 =
        unsafe { std::mem::transmute(ORIGINALS[TABLES_CREATE].load(Ordering::Acquire)) };
    timed(TABLES_CREATE, "global tables creation", original)
}

/// This thread is inside render init or the layout while it is held: a rewrite bind on it is never held, as the layout it would wait for is this thread's own.
struct Initialising;

impl Initialising {
    fn enter() -> Self {
        INITIALISING.set(INITIALISING.get() + 1);
        Self
    }
}

impl Drop for Initialising {
    fn drop(&mut self) {
        INITIALISING.set(INITIALISING.get() - 1);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Phase {
    /// The layout is not hooked: nothing would open the gate, so nothing is held.
    Unarmed,
    /// Hooked, the layout not begun.
    Before,
    /// The layout under way on its thread.
    Laying,
    /// The layout ended.
    Open,
    /// A held rewrite gave up at the bound: no later one is held.
    Abandoned,
}

/// How a rewrite bind went past the gate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Passed {
    Unarmed,
    Open,
    Abandoned,
    /// Inside another bind, which went past the gate first.
    Inside,
    /// On the thread of render init or the layout.
    Initialising,
    /// Held until the layout ended.
    Waited(Duration),
    /// Held to the bound with the layout not ended.
    TimedOut(Duration),
}

/// Holds threads until the frame heap layout ends; its phase is read with one load once the layout has ended.
struct LayoutGate {
    phase: AtomicU8,
    /// Threads held now, changed under `lock`.
    waiting: AtomicU32,
    lock: Mutex<()>,
    changed: Condvar,
}

impl LayoutGate {
    const fn new() -> Self {
        Self {
            phase: AtomicU8::new(Phase::Unarmed as u8),
            waiting: AtomicU32::new(0),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    fn phase(&self) -> Phase {
        match self.phase.load(Ordering::Acquire) {
            0 => Phase::Unarmed,
            1 => Phase::Before,
            2 => Phase::Laying,
            3 => Phase::Open,
            _ => Phase::Abandoned,
        }
    }

    /// Moves the phase to `to` if it is one of `from`; the threads held at that moment.
    fn set(&self, from: &[Phase], to: Phase) -> u32 {
        let _held = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        if from.contains(&self.phase()) {
            self.phase.store(to as u8, Ordering::Release);
            self.changed.notify_all();
        }
        self.waiting.load(Ordering::Relaxed)
    }

    fn arm(&self) {
        self.set(&[Phase::Unarmed], Phase::Before);
    }

    fn layout_begins(&self) {
        self.set(&[Phase::Before], Phase::Laying);
    }

    /// Opens the gate; the threads it releases.
    fn layout_ends(&self) -> u32 {
        self.set(
            &[
                Phase::Unarmed,
                Phase::Before,
                Phase::Laying,
                Phase::Abandoned,
            ],
            Phase::Open,
        )
    }

    /// Waits until the layout ends, at most `bound`, calling `feed` every `every` meanwhile; a thread inside render init or the layout is never held.
    fn pass(&self, bound: Duration, every: Duration, mut feed: impl FnMut()) -> Passed {
        match self.phase() {
            Phase::Unarmed => return Passed::Unarmed,
            Phase::Open => return Passed::Open,
            Phase::Abandoned => return Passed::Abandoned,
            Phase::Before | Phase::Laying => {}
        }
        if INITIALISING.get() != 0 {
            return Passed::Initialising;
        }
        let began = Instant::now();
        let mut held = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let passed = loop {
            match self.phase() {
                Phase::Open => break Passed::Waited(began.elapsed()),
                Phase::Abandoned => break Passed::TimedOut(began.elapsed()),
                Phase::Unarmed | Phase::Before | Phase::Laying => {}
            }
            let left = bound.saturating_sub(began.elapsed());
            if left.is_zero() {
                self.phase.store(Phase::Abandoned as u8, Ordering::Release);
                self.changed.notify_all();
                break Passed::TimedOut(began.elapsed());
            }
            feed();
            held = self
                .changed
                .wait_timeout(held, left.min(every))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        };
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        passed
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc;

    use super::*;

    const LONG: Duration = Duration::from_secs(30);

    fn armed() -> Arc<LayoutGate> {
        let gate = Arc::new(LayoutGate::new());
        gate.arm();
        gate
    }

    #[test]
    fn unarmed_gate_holds_nothing() {
        let gate = LayoutGate::new();
        let mut fed = 0;
        assert_eq!(
            gate.pass(LONG, Duration::from_millis(1), || fed += 1),
            Passed::Unarmed
        );
        assert_eq!(fed, 0);
        assert_eq!(gate.layout_ends(), 0);
        assert_eq!(gate.phase(), Phase::Open);
    }

    #[test]
    fn after_the_layout_a_rewrite_passes_with_no_wait() {
        let gate = armed();
        gate.layout_begins();
        assert_eq!(gate.layout_ends(), 0);
        let mut fed = 0;
        assert_eq!(
            gate.pass(LONG, Duration::from_millis(1), || fed += 1),
            Passed::Open
        );
        assert_eq!(fed, 0);
    }

    #[test]
    fn a_rewrite_on_another_thread_waits_until_the_layout_ends() {
        let gate = armed();
        let _initialising = Initialising::enter();
        gate.layout_begins();
        let (fed, feeds) = mpsc::channel();
        let waiter = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.pass(LONG, Duration::from_millis(2), || fed.send(()).unwrap())
            })
        };
        feeds.recv().unwrap();
        feeds.recv().unwrap();
        assert!(!waiter.is_finished());
        assert_eq!(gate.phase(), Phase::Laying);
        assert_eq!(gate.layout_ends(), 1);
        let Passed::Waited(waited) = waiter.join().unwrap() else {
            panic!("the rewrite was not held until the layout")
        };
        assert!(waited < LONG);
        assert_eq!(
            gate.pass(LONG, Duration::from_millis(1), || panic!(
                "fed after the layout"
            )),
            Passed::Open
        );
    }

    #[test]
    fn a_rewrite_before_the_layout_is_held_until_it_ends() {
        let gate = armed();
        let (fed, feeds) = mpsc::channel();
        let waiter = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.pass(LONG, Duration::from_millis(2), || fed.send(()).unwrap())
            })
        };
        feeds.recv().unwrap();
        let _initialising = Initialising::enter();
        gate.layout_begins();
        feeds.recv().unwrap();
        assert!(!waiter.is_finished());
        gate.layout_ends();
        assert!(matches!(waiter.join().unwrap(), Passed::Waited(_)));
    }

    #[test]
    fn the_layout_thread_is_never_held() {
        let gate = armed();
        let mut fed = 0;
        {
            let _render_init = Initialising::enter();
            assert_eq!(
                gate.pass(LONG, Duration::from_millis(1), || fed += 1),
                Passed::Initialising
            );
            let _layout = Initialising::enter();
            gate.layout_begins();
            assert_eq!(
                gate.pass(LONG, Duration::from_millis(1), || fed += 1),
                Passed::Initialising
            );
        }
        assert_eq!(INITIALISING.get(), 0);
        assert_eq!(fed, 0);
        assert_eq!(gate.phase(), Phase::Laying);
    }

    #[test]
    fn a_hold_gives_up_at_the_bound_and_later_rewrites_are_not_held() {
        let gate = armed();
        let mut fed = 0;
        let bound = Duration::from_millis(30);
        let Passed::TimedOut(waited) = gate.pass(bound, Duration::from_millis(5), || fed += 1)
        else {
            panic!("the hold did not end at its bound")
        };
        assert!(waited >= bound);
        assert!(fed >= 1);
        assert_eq!(gate.phase(), Phase::Abandoned);
        assert_eq!(
            gate.pass(LONG, Duration::from_millis(1), || panic!(
                "held after giving up"
            )),
            Passed::Abandoned
        );
        gate.layout_begins();
        assert_eq!(gate.phase(), Phase::Abandoned);
        gate.layout_ends();
        assert_eq!(gate.phase(), Phase::Open);
    }

    #[test]
    fn every_waiter_goes_on_when_one_gives_up() {
        let gate = armed();
        let (fed, feeds) = mpsc::channel();
        let patient = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.pass(LONG, Duration::from_millis(2), || fed.send(()).unwrap())
            })
        };
        feeds.recv().unwrap();
        assert!(matches!(
            gate.pass(Duration::from_millis(10), Duration::from_millis(2), || {}),
            Passed::TimedOut(_)
        ));
        assert!(matches!(patient.join().unwrap(), Passed::TimedOut(_)));
    }
}
