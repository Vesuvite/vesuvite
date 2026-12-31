//! Frame pacing clock, frame-origin tokens, and single-domain backend `FenceBook` serial reclamation (`[gfx, compute, copy]`, aliased via `owner[queue]`; host timeline values are GPU wait/signal only and never compared with serials).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};
use crate::reclaim::{EpochTicket, HOST, ReclaimEpoch, Reclaimed, release};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out so the title starts the frame early.
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
const LOW_LOAD_WORK_THRESHOLD: u64 = 128;
const LOW_LOAD_ENTER_FRAMES: u32 = 10;
pub const DEFAULT_LOADING_FPS_CAP: u32 = 60;

static UNCAPPED_SETTING: AtomicU8 = AtomicU8::new(0);
static LOADING_FPS_CAP: AtomicU32 = AtomicU32::new(DEFAULT_LOADING_FPS_CAP);
static LOW_LOAD: AtomicBool = AtomicBool::new(true);

/// Configures the FPS cap applied during loading screens and light 2D menus when gameplay is uncapped (`0` disables the cap; default `60`).
pub fn set_loading_fps_cap(fps: u32) {
    LOADING_FPS_CAP.store(fps, Ordering::Release);
}

/// Returns the active loading/menu FPS cap (`0` = uncapped/off, default `60`).
pub fn loading_fps_cap() -> u32 {
    LOADING_FPS_CAP.load(Ordering::Acquire)
}

fn loading_interval_for_fps(fps: u32) -> Option<Duration> {
    if fps == 0 {
        None
    } else {
        Some(Duration::from_micros((1_000_000u64 / u64::from(fps)).max(1)))
    }
}

struct LowLoadDetector {
    active: bool,
    low_streak: u32,
    last_work: u64,
    last_origin: Option<Instant>,
}

impl LowLoadDetector {
    const fn new() -> Self {
        Self {
            active: true,
            low_streak: LOW_LOAD_ENTER_FRAMES,
            last_work: 0,
            last_origin: None,
        }
    }

    fn observe(&mut self, total_work: u64) -> (bool, bool) {
        let delta = total_work.saturating_sub(self.last_work);
        self.last_work = total_work;
        let prev = self.active;
        if delta >= LOW_LOAD_WORK_THRESHOLD {
            self.low_streak = 0;
            self.active = false;
            self.last_origin = None;
        } else {
            self.low_streak = self.low_streak.saturating_add(1).min(LOW_LOAD_ENTER_FRAMES);
            if self.low_streak >= LOW_LOAD_ENTER_FRAMES {
                self.active = true;
            }
        }
        (self.active, self.active != prev)
    }

    fn wait_for_interval(&self, now: Instant, interval: Duration) -> Duration {
        match self.last_origin {
            Some(prev) => interval.saturating_sub(now.saturating_duration_since(prev)),
            None => Duration::ZERO,
        }
    }
}

static LOW_LOAD_STATE: Mutex<LowLoadDetector> = Mutex::new(LowLoadDetector::new());

/// Returns whether the title is currently in a loading screen or light 2D frame (below 3D draw/dispatch workload).
pub fn is_low_load() -> bool {
    LOW_LOAD.load(Ordering::Acquire)
}

fn record_frame_work(total_work: u64, now: Instant, paced: bool) -> (bool, bool) {
    let mut state = LOW_LOAD_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (active, changed) = state.observe(total_work);
    if active && (paced || state.last_origin.is_none()) {
        state.last_origin = Some(now);
    }
    LOW_LOAD.store(active, Ordering::Release);
    (active, changed)
}

fn low_load_origin_wait(now: Instant) -> Duration {
    let Some(interval) = loading_interval_for_fps(loading_fps_cap()) else {
        return Duration::ZERO;
    };
    let state = LOW_LOAD_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.active {
        state.wait_for_interval(now, interval)
    } else {
        Duration::ZERO
    }
}

/// Sets uncapped frame pacing from settings (`frame_rate = 0` in `settings.ini` or F10 UI); `VSV_UNCAP=1` still forces uncapped.
pub fn set_uncapped(on: bool) {
    UNCAPPED_SETTING.store(if on { 2 } else { 1 }, Ordering::Release);
}

fn uncapped_with_env(env_uncap: bool, setting: u8, env_zero: bool) -> bool {
    if env_uncap {
        return true;
    }
    match setting {
        2 => true,
        1 => false,
        _ => env_zero,
    }
}

fn uncapped() -> bool {
    static ENV_UNCAP: OnceLock<bool> = OnceLock::new();
    let env_uncap = *ENV_UNCAP.get_or_init(|| std::env::var("VSV_UNCAP").is_ok_and(|v| v.trim() == "1"));
    static ENV_ZERO: OnceLock<bool> = OnceLock::new();
    let env_zero = *ENV_ZERO.get_or_init(|| std::env::var("VSV_FRAME_RATE").is_ok_and(|v| v.trim() == "0"));
    uncapped_with_env(env_uncap, UNCAPPED_SETTING.load(Ordering::Acquire), env_zero)
}

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: sets the title's requested frame interval in microseconds.
pub(crate) extern "win64" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    tracing::info!(?interval, "frame interval: asked by the title");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    S_OK
}

/// Device method: schedules events at every tick.
pub(crate) extern "win64" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended): the title's pacing, never when the host's work on something is done ([`ticket`]).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Begins the next frame with no wait; for tests alone in their process.
#[cfg(test)]
pub(crate) fn begin_for_test() {
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Backend `FenceBook` line serials `[gfx, compute, copy]` (aliased via `owner[queue]`) reserved per slot; host timeline values are GPU wait/signal only and never compared with serials.
pub(crate) fn submitted() -> [u64; 3] {
    crate::backend::backend().map_or([0; 3], |b| b.submitted_values())
}

/// Backend `FenceBook` line serials completed per slot `[gfx, compute, copy]`, in the same domain as [`submitted`].
pub(crate) fn completed() -> [u64; 3] {
    crate::backend::backend().map_or([0; 3], |b| b.completed_values())
}

/// A ticket of the host-wide epoch for what no list can find from now on: it waits for the lists live now and the batches submitted now.
pub(crate) fn ticket() -> EpochTicket {
    HOST.ticket(submitted())
}

/// Lets `item` go once a [`ticket`] taken now is reached ([`reap`]).
pub(crate) fn retire(item: impl Send + 'static) {
    release(HOST.retire_now(submitted(), [Reclaimed::boxed(item)]).ready);
}

/// Releases what waited in the host-wide epoch for the batches finished by now.
pub(crate) fn reap() {
    release(HOST.reap(completed()).ready);
}

/// Snapshot of the recording frontier and completed backend `FenceBook` line serials `[gfx, compute, copy]` (never host timeline values) for tickets kept outside the epoch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reached {
    frontier: u64,
    completed: [u64; 3],
}

impl Reached {
    pub(crate) fn now() -> Self {
        Self::of(&HOST, completed())
    }

    /// As the host-wide epoch was told last: no question to the backend, so it may lag. Under any lock.
    pub(crate) fn told() -> Self {
        Self::of(&HOST, HOST.completed())
    }

    pub(crate) fn of<T>(epoch: &ReclaimEpoch<T>, completed: [u64; 3]) -> Self {
        Self { frontier: epoch.frontier(), completed }
    }

    /// Whether every list `ticket` waits for has ended and every batch it waits for has finished.
    pub(crate) fn covers(&self, ticket: &EpochTicket) -> bool {
        ticket.recording() < self.frontier && ticket.queues().iter().zip(&self.completed).all(|(want, done)| done >= want)
    }
}

/// Per event kind (origin, vblank, flip): the last tick a wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// Computes the next tick, remaining wait duration, and active frame interval under one clock lock.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        c.interval,
    )
}

/// Device method: blocks until the next absolute tick (or timeout), issuing a new frame token on origin events.
pub(crate) extern "win64" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    vesuvite_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for a tick that already passed returns immediately instead of sleeping to the next interval.
    if uncapped() {
        wait = if origin && is_low_load() {
            low_load_origin_wait(Instant::now())
        } else {
            Duration::ZERO
        };
    } else if limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let hr = if wait > limit {
        if !limit.is_zero() {
            std::thread::sleep(limit);
        }
        TIMEOUT
    } else {
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        let total_work = crate::draw::drawn().saturating_add(crate::draw::dispatched());
        let (low_load, changed) = record_frame_work(total_work, Instant::now(), hr == S_OK);
        if changed {
            tracing::info!(low_load, frame, "frame pacing: workload mode changed");
        }
        // The title's frame as it begins one: the origin event's new token.
        vesuvite_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::refresh();
        reap();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "win64" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reached_waits_for_the_lists_live_at_the_ticket_and_every_queue() {
        let epoch: ReclaimEpoch<()> = ReclaimEpoch::new();
        let live = epoch.begin();
        let ticket = epoch.ticket([3, 0, 2]);
        assert!(!Reached::of(&epoch, [9, 9, 9]).covers(&ticket), "a list live at the ticket");
        let _ = epoch.end(live);
        assert!(!Reached::of(&epoch, [3, 0, 1]).covers(&ticket));
        assert!(Reached::of(&epoch, [3, 0, 2]).covers(&ticket));
        let later = epoch.begin();
        assert!(Reached::of(&epoch, [3, 0, 2]).covers(&ticket), "a list made live after the ticket");
        let _ = epoch.end(later);
    }

    #[test]
    fn a_reached_read_while_no_list_is_live_does_not_cover_a_later_ticket() {
        let epoch: ReclaimEpoch<()> = ReclaimEpoch::new();
        let at = Reached::of(&epoch, [0; 3]);
        let list = epoch.begin();
        let ticket = epoch.ticket([0; 3]);
        assert!(!at.covers(&ticket), "list {list} was live at the ticket");
        let _ = epoch.end(list);
        assert!(!at.covers(&ticket), "a stale snapshot never covers more later");
        assert!(Reached::of(&epoch, [0; 3]).covers(&ticket));
    }

    #[test]
    fn a_reached_read_while_no_list_is_live_covers_tickets_taken_before_it() {
        let epoch: ReclaimEpoch<()> = ReclaimEpoch::new();
        let list = epoch.begin();
        let ticket = epoch.ticket([0; 3]);
        let _ = epoch.end(list);
        let at = Reached::of(&epoch, [0; 3]);
        let _later = epoch.begin();
        assert!(at.covers(&ticket));
    }

    #[derive(Clone, Copy)]
    enum Linger {
        Snapshot,
        Ticket,
        Check,
        Begin,
        Name,
    }

    fn deleted_oldest_live(epoch: &ReclaimEpoch<()>) -> u64 {
        epoch.report().oldest.unwrap_or(u64::MAX)
    }

    fn linger(order: &[Linger], snapshot: fn(&ReclaimEpoch<()>) -> u64) -> [bool; 2] {
        let epoch = ReclaimEpoch::<()>::new();
        for _ in 0..7 {
            let serial = epoch.begin();
            let _ = epoch.end(serial);
        }
        let (mut at, mut ticket, mut list, mut named, mut released) = (None, None, 0, false, false);
        let mut premature = [false; 2];
        for step in order {
            match step {
                Linger::Snapshot => at = Some(Reached { frontier: snapshot(&epoch), completed: [0; 3] }),
                Linger::Ticket => ticket = Some(epoch.ticket([0; 3])),
                Linger::Check => {
                    let ticket = ticket.expect("ticket before check");
                    let named_live = named && epoch.is_live(list);
                    released = at.expect("snapshot before check").covers(&ticket);
                    premature = [released && named_live, Reached::of(&epoch, [0; 3]).covers(&ticket) && named_live];
                }
                Linger::Begin => list = epoch.begin(),
                Linger::Name => named |= !released,
            }
        }
        premature
    }

    #[test]
    fn a_stale_reached_never_releases_what_a_fresh_one_would_keep() {
        let all = crate::reclaim::tests::schedules(&[
            &[Linger::Snapshot, Linger::Ticket, Linger::Check],
            &[Linger::Begin, Linger::Name],
        ]);
        assert_eq!(all.len(), 10);
        let count = |snapshot: fn(&ReclaimEpoch<()>) -> u64| {
            all.iter().map(|order| linger(order, snapshot)).fold([0, 0], |[s, f], [a, b]| [s + usize::from(a), f + usize::from(b)])
        };
        assert_eq!(count(deleted_oldest_live), [3, 1], "the u64::MAX snapshot releases while a later list names it");
        assert_eq!(count(ReclaimEpoch::frontier), [1, 1], "the frontier is as safe as a fresh snapshot");
        for order in &all {
            let [stale, fresh] = linger(order, ReclaimEpoch::frontier);
            assert!(!stale || fresh);
        }
    }

    #[test]
    fn uncapped_honors_live_settings_and_env_precedence() {
        assert!(!uncapped_with_env(false, 0, false));
        assert!(uncapped_with_env(false, 0, true), "unset setting falls back to VSV_FRAME_RATE=0");
        assert!(uncapped_with_env(false, 2, false), "settings frame_rate=0 uncaps without env");
        assert!(!uncapped_with_env(false, 1, true), "live capped setting overrides initial env");
        assert!(uncapped_with_env(true, 1, false), "VSV_UNCAP=1 always forces uncapped");
        set_uncapped(true);
        assert_eq!(UNCAPPED_SETTING.load(Ordering::Acquire), 2);
        set_uncapped(false);
        assert_eq!(UNCAPPED_SETTING.load(Ordering::Acquire), 1);
        UNCAPPED_SETTING.store(0, Ordering::Release);
    }

    #[test]
    fn low_load_detector_caps_loading_exits_instantly_on_3d_and_hysteresis_reenters() {
        let mut d = LowLoadDetector::new();
        assert!(d.active, "boot starts in low-load loading mode");
        let t0 = Instant::now();
        let cap60 = loading_interval_for_fps(60).expect("60 fps interval");
        let cap30 = loading_interval_for_fps(30).expect("30 fps interval");
        let cap120 = loading_interval_for_fps(120).expect("120 fps interval");
        assert!(loading_interval_for_fps(0).is_none(), "0 disables loading cap");
        assert_eq!(cap30, Duration::from_micros(33_333));
        assert_eq!(cap60, Duration::from_micros(16_666));
        assert_eq!(cap120, Duration::from_micros(8_333));
        assert_eq!(d.wait_for_interval(t0, cap60), Duration::ZERO, "first frame has no prior origin");
        d.last_origin = Some(t0);
        assert_eq!(d.wait_for_interval(t0 + Duration::from_millis(2), cap60), cap60 - Duration::from_millis(2));
        assert_eq!(d.wait_for_interval(t0 + cap60, cap60), Duration::ZERO);

        set_loading_fps_cap(0);
        assert_eq!(loading_fps_cap(), 0);
        set_loading_fps_cap(120);
        assert_eq!(loading_fps_cap(), 120);
        set_loading_fps_cap(DEFAULT_LOADING_FPS_CAP);
        assert_eq!(loading_fps_cap(), 60);

        let mut work = 0u64;
        for _ in 0..5 {
            work += 1;
            let (active, changed) = d.observe(work);
            assert!(active && !changed, "1-draw loading frames stay low-load");
        }

        work += 2500;
        let (active, changed) = d.observe(work);
        assert!(!active && changed, "first 3D frame exits low-load immediately");
        assert!(d.last_origin.is_none(), "3D exit clears loading-pace deadline");

        for _ in 0..(LOW_LOAD_ENTER_FRAMES - 1) {
            work += 10;
            let (active, changed) = d.observe(work);
            assert!(!active && !changed, "brief light frames do not prematurely cap 3D");
        }

        work += 10;
        let (active, changed) = d.observe(work);
        assert!(active && changed, "sustained light frames re-enter loading cap");
    }
}
