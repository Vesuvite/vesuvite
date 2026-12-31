//! Closed Win32/CRT/MSVC/WSI/Audio import shim for native Linux ELF execution.

#[cfg(target_os = "linux")]
pub mod audio_media;
#[cfg(target_os = "linux")]
pub mod crt_math;
#[cfg(target_os = "linux")]
pub mod crt_misc;
#[cfg(target_os = "linux")]
pub mod crt_runtime;
#[cfg(target_os = "linux")]
pub mod crt_stdio;
#[cfg(target_os = "linux")]
pub mod crt_string;
#[cfg(target_os = "linux")]
pub mod handles;
#[cfg(target_os = "linux")]
pub mod kernel_fs;
#[cfg(target_os = "linux")]
pub mod kernel_mem;
#[cfg(target_os = "linux")]
pub mod kernel_misc;
#[cfg(target_os = "linux")]
pub mod kernel_sync;
#[cfg(target_os = "linux")]
pub mod kernel_thread;
#[cfg(target_os = "linux")]
pub mod msvcp_io;
#[cfg(target_os = "linux")]
pub mod msvcp_misc;
#[cfg(target_os = "linux")]
pub mod msvcp_sync;
#[cfg(target_os = "linux")]
pub mod net_stub;
#[cfg(target_os = "linux")]
pub mod vcruntime;
#[cfg(target_os = "linux")]
pub mod wsi_sdl3;

#[cfg(target_os = "linux")]
pub use kernel_mem::{
    DecommitHook, FreeExtent, PendingKind, Retirement, set_decommit_defer_hook, virtual_free_with,
};

#[cfg(target_os = "linux")]
pub struct InfraOptions {
    pub wsi: bool,
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub enum InfraError {
    Spawn {
        what: &'static str,
        source: std::io::Error,
    },
    Wsi(String),
}

#[cfg(target_os = "linux")]
impl std::fmt::Display for InfraError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn { what, source } => write!(f, "failed to start {what}: {source}"),
            Self::Wsi(reason) => write!(f, "window system setup failed: {reason}"),
        }
    }
}

#[cfg(target_os = "linux")]
impl std::error::Error for InfraError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn { source, .. } => Some(source),
            Self::Wsi(_) => None,
        }
    }
}

#[cfg(target_os = "linux")]
pub fn start_infra(opts: InfraOptions) -> Result<(), InfraError> {
    kernel_thread::start_threadpool().map_err(|source| InfraError::Spawn {
        what: "threadpool",
        source,
    })?;
    kernel_thread::start_timer_scheduler().map_err(|source| InfraError::Spawn {
        what: "timer_scheduler",
        source,
    })?;
    if opts.wsi {
        wsi_sdl3::start_wsi_actor().map_err(InfraError::Wsi)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
static PRE_EXIT_HOOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(target_os = "linux")]
static PRE_EXIT_RAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(target_os = "linux")]
pub fn set_pre_exit_hook(f: fn()) {
    PRE_EXIT_HOOK.store(f as usize, std::sync::atomic::Ordering::Release);
}

#[cfg(target_os = "linux")]
pub fn run_pre_exit_hook() {
    use std::sync::atomic::Ordering;
    if PRE_EXIT_RAN.swap(true, Ordering::AcqRel) {
        return;
    }
    let f = PRE_EXIT_HOOK.load(Ordering::Acquire);
    if f != 0 {
        let hook = unsafe { std::mem::transmute::<usize, fn()>(f) };
        hook();
    }
    vesuvite_core::log_queue::flush();
}

#[cfg(target_os = "linux")]
mod process_end {
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const DEFAULT_WATCHDOG_DEADLINE: Duration = Duration::from_secs(10);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ProcessEnd {
        pub code: i32,
        pub reason: &'static str,
        pub suspend_title: bool,
        pub detach_images: bool,
    }

    impl ProcessEnd {
        pub const fn window_closed(reason: &'static str) -> Self {
            Self {
                code: 0,
                reason,
                suspend_title: true,
                detach_images: false,
            }
        }

        pub const fn title_exit(code: i32, reason: &'static str) -> Self {
            Self {
                code,
                reason,
                suspend_title: false,
                detach_images: true,
            }
        }

        pub const fn terminate(code: i32, reason: &'static str) -> Self {
            Self {
                code,
                reason,
                suspend_title: false,
                detach_images: false,
            }
        }

        pub const fn restart(reason: &'static str) -> Self {
            Self {
                code: 0,
                reason,
                suspend_title: true,
                detach_images: false,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum EndRequested {
        Started,
        AlreadyEnding,
        NoHook,
    }

    const CLAIM_IDLE: u32 = 0;
    const CLAIM_RESERVING: u32 = 2;

    // Claimed words are odd: 1 | (code byte << 8); claims overtake IDLE/RESERVING in one CAS and never wait.
    const fn claimed_word(code: i32) -> u32 {
        1 | ((code as u8 as u32) << 8)
    }

    const fn decode_code(word: u32) -> i32 {
        ((word >> 8) & 0xff) as i32
    }

    struct EndSeam {
        claim: AtomicU32,
        hook: AtomicUsize,
    }

    impl EndSeam {
        const fn new() -> Self {
            Self {
                claim: AtomicU32::new(CLAIM_IDLE),
                hook: AtomicUsize::new(0),
            }
        }

        fn set_hook(&self, hook: fn(ProcessEnd)) {
            self.hook.store(hook as usize, Ordering::Release);
        }

        fn is_ending(&self) -> bool {
            (self.claim.load(Ordering::Acquire) & 1) != 0
        }

        fn winning_code(&self) -> Option<i32> {
            let word = self.claim.load(Ordering::Acquire);
            ((word & 1) != 0).then(|| decode_code(word))
        }

        fn claim_status(&self, code: i32) -> (bool, i32) {
            let new = claimed_word(code);
            let mut cur = self.claim.load(Ordering::Acquire);
            loop {
                if (cur & 1) != 0 {
                    return (false, decode_code(cur));
                }
                match self
                    .claim
                    .compare_exchange_weak(cur, new, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => return (true, decode_code(new)),
                    Err(seen) => cur = seen,
                }
            }
        }

        fn claim_and_arm(&self, wd: &Watchdog, now_us: u64, after: Duration, code: i32) -> (bool, i32) {
            let (won, winning) = self.claim_status(code);
            wd.arm(now_us, after, winning);
            (won, winning)
        }

        fn try_reserve(&self) -> bool {
            self.claim
                .compare_exchange(CLAIM_IDLE, CLAIM_RESERVING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        }

        fn abort_reserve(&self) {
            let _ = self.claim.compare_exchange(
                CLAIM_RESERVING,
                CLAIM_IDLE,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }

        fn commit_reserve(&self, code: i32) -> bool {
            self.claim
                .compare_exchange(CLAIM_RESERVING, claimed_word(code), Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        }

        fn request_with(
            &self,
            req: ProcessEnd,
            arm: impl FnOnce(i32),
            on_claim: impl FnOnce(ProcessEnd),
            on_no_hook: fn(ProcessEnd),
        ) -> EndRequested {
            let (won, winning) = self.claim_status(req.code);
            arm(winning);
            if !won {
                return EndRequested::AlreadyEnding;
            }
            on_claim(req);
            self.dispatch(req, on_no_hook)
        }

        fn dispatch(&self, req: ProcessEnd, on_no_hook: fn(ProcessEnd)) -> EndRequested {
            let raw = self.hook.load(Ordering::Acquire);
            if raw == 0 {
                on_no_hook(req);
                return EndRequested::NoHook;
            }
            let hook = unsafe { std::mem::transmute::<usize, fn(ProcessEnd)>(raw) };
            hook(req);
            EndRequested::Started
        }
    }

    static PROCESS_END: EndSeam = EndSeam::new();

    pub fn set_process_end_hook(hook: fn(ProcessEnd)) {
        PROCESS_END.set_hook(hook);
    }

    pub fn is_process_ending() -> bool {
        PROCESS_END.is_ending()
    }

    fn current_thread_name() -> String {
        let mut buf = [0u8; 16];
        let rc = unsafe { libc::prctl(libc::PR_GET_NAME, buf.as_mut_ptr() as libc::c_ulong, 0, 0, 0) };
        if rc != 0 {
            return String::from("?");
        }
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).into_owned()
    }

    fn no_hook_exit(req: ProcessEnd) {
        vesuvite_core::invariant_failed!(
            "win32.exit",
            "no_process_end_hook",
            "reason={} code={}",
            req.reason,
            req.code
        );
        super::run_pre_exit_hook();
        unsafe { libc::_exit(req.code) }
    }

    fn note_claimed(req: ProcessEnd) {
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        tracing::warn!(
            tid,
            thread = %current_thread_name(),
            reason = req.reason,
            code = req.code,
            "process end requested"
        );
    }

    fn note_duplicate(req: ProcessEnd) {
        tracing::info!(reason = req.reason, code = req.code, "process end already in progress");
    }

    pub fn claim_and_arm_exit_watchdog(after: Duration, code: i32) -> (bool, i32) {
        let (won, winning) = PROCESS_END.claim_and_arm(&WATCHDOG, monotonic_us(), after, code);
        wake_watchdog();
        (won, winning)
    }

    pub fn arm_exit_watchdog_for_winning_claim(after: Duration, fallback_code: i32) -> i32 {
        let code = PROCESS_END.winning_code().unwrap_or(fallback_code as u8 as i32);
        arm_exit_watchdog(after, code);
        code
    }

    pub fn dispatch_claimed_process_end(req: ProcessEnd) -> EndRequested {
        note_claimed(req);
        PROCESS_END.dispatch(req, no_hook_exit)
    }

    pub fn try_reserve_process_end() -> bool {
        PROCESS_END.try_reserve()
    }

    pub fn abort_process_end_reservation() {
        PROCESS_END.abort_reserve();
    }

    pub fn commit_process_end_reservation(req: ProcessEnd) -> bool {
        commit_process_end_reservation_with(req, || {})
    }

    pub fn commit_process_end_reservation_with(req: ProcessEnd, before_log: impl FnOnce()) -> bool {
        if !PROCESS_END.commit_reserve(req.code) {
            return false;
        }
        arm_exit_watchdog(DEFAULT_WATCHDOG_DEADLINE, req.code);
        before_log();
        note_claimed(req);
        true
    }

    pub fn try_claim_process_end(req: ProcessEnd) -> bool {
        let (won, _) = claim_and_arm_exit_watchdog(DEFAULT_WATCHDOG_DEADLINE, req.code);
        if won {
            note_claimed(req);
        } else {
            note_duplicate(req);
        }
        won
    }

    // Joinable workers (including p3f) must call this, then unwind; end_process_and_park is for threads nobody joins.
    pub fn request_process_end(req: ProcessEnd) -> EndRequested {
        let arm = |winning| arm_exit_watchdog(DEFAULT_WATCHDOG_DEADLINE, winning);
        let requested = PROCESS_END.request_with(req, arm, note_claimed, no_hook_exit);
        if requested == EndRequested::AlreadyEnding {
            note_duplicate(req);
        }
        requested
    }

    pub fn end_process_and_park(req: ProcessEnd) -> ! {
        let _ = request_process_end(req);
        loop {
            std::thread::park();
        }
    }

    const MAX_WATCHDOG_US: u64 = u64::MAX >> 8;

    // One word so the deadline and its exit code are always read together: 0 = disarmed, else (deadline_us << 8) | code byte.
    struct Watchdog {
        word: AtomicU64,
    }

    impl Watchdog {
        const fn new() -> Self {
            Self { word: AtomicU64::new(0) }
        }

        fn pack(deadline_us: u64, code: i32) -> u64 {
            (deadline_us << 8) | u64::from(code as u8)
        }

        fn unpack(word: u64) -> (u64, i32) {
            (word >> 8, (word & 0xff) as i32)
        }

        fn arm(&self, now_us: u64, after: Duration, code: i32) -> bool {
            let after_us = after.as_micros().min(u128::from(MAX_WATCHDOG_US)) as u64;
            let target_us = now_us.saturating_add(after_us).min(MAX_WATCHDOG_US).max(1);
            let new = Self::pack(target_us, code);
            let mut cur = self.word.load(Ordering::Acquire);
            loop {
                if cur != 0 && Self::unpack(cur).0 <= target_us {
                    return false;
                }
                match self
                    .word
                    .compare_exchange_weak(cur, new, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => return true,
                    Err(seen) => cur = seen,
                }
            }
        }

        fn is_armed(&self) -> bool {
            self.word.load(Ordering::Acquire) != 0
        }

        fn due(&self, now_us: u64) -> Option<i32> {
            let word = self.word.load(Ordering::Acquire);
            if word == 0 {
                return None;
            }
            let (deadline_us, code) = Self::unpack(word);
            (now_us >= deadline_us).then_some(code)
        }

        fn remaining_us(&self, now_us: u64) -> Option<u64> {
            let word = self.word.load(Ordering::Acquire);
            if word == 0 {
                return None;
            }
            Some(Self::unpack(word).0.saturating_sub(now_us))
        }
    }

    static WATCHDOG: Watchdog = Watchdog::new();
    static WATCHDOG_THREAD: OnceLock<std::thread::Thread> = OnceLock::new();
    static WATCHDOG_START: Mutex<()> = Mutex::new(());
    static WATCHDOG_EPOCH: OnceLock<Instant> = OnceLock::new();

    fn monotonic_us() -> u64 {
        let epoch = *WATCHDOG_EPOCH.get_or_init(Instant::now);
        let elapsed = Instant::now().saturating_duration_since(epoch).as_micros();
        elapsed.min(u128::from(MAX_WATCHDOG_US - 1)) as u64 + 1
    }

    fn watchdog_force_exit(code: i32) -> ! {
        vesuvite_core::log_queue::flush();
        unsafe { libc::_exit(code) }
    }

    fn watchdog_loop(wd: &Watchdog, now: fn() -> u64, force_exit: fn(i32) -> !) -> ! {
        loop {
            let t = now();
            if let Some(code) = wd.due(t) {
                force_exit(code);
            }
            match wd.remaining_us(t) {
                None => std::thread::park(),
                Some(left) => std::thread::park_timeout(Duration::from_micros(left)),
            }
        }
    }

    pub fn start_exit_watchdog() -> std::io::Result<()> {
        let _guard = WATCHDOG_START.lock().unwrap_or_else(|e| e.into_inner());
        if WATCHDOG_THREAD.get().is_some() {
            return Ok(());
        }
        WATCHDOG_EPOCH.get_or_init(Instant::now);
        let handle = std::thread::Builder::new()
            .name("vesuvite: exit watchdog".into())
            .spawn(|| watchdog_loop(&WATCHDOG, monotonic_us, watchdog_force_exit))?;
        let thread = WATCHDOG_THREAD.get_or_init(|| handle.thread().clone());
        if WATCHDOG.is_armed() {
            thread.unpark();
        }
        Ok(())
    }

    fn wake_watchdog() {
        if let Some(thread) = WATCHDOG_THREAD.get() {
            thread.unpark();
        }
    }

    pub fn arm_exit_watchdog(after: Duration, code: i32) {
        if WATCHDOG.arm(monotonic_us(), after, code) {
            wake_watchdog();
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::Duration;

        use super::{
            EndRequested, EndSeam, ProcessEnd, Watchdog, arm_exit_watchdog, start_exit_watchdog,
        };

        static CLAIM_CALLS: AtomicUsize = AtomicUsize::new(0);

        fn counting_claim(_: ProcessEnd) {
            CLAIM_CALLS.fetch_add(1, Ordering::SeqCst);
        }

        fn no_claim(_: ProcessEnd) {}

        fn no_arm(_: i32) {}

        static HOOK_CALLS: AtomicUsize = AtomicUsize::new(0);
        static NO_HOOK_CALLS: AtomicUsize = AtomicUsize::new(0);

        fn counting_hook(_: ProcessEnd) {
            HOOK_CALLS.fetch_add(1, Ordering::SeqCst);
        }

        fn counting_no_hook(_: ProcessEnd) {
            NO_HOOK_CALLS.fetch_add(1, Ordering::SeqCst);
        }

        fn unreachable_no_hook(_: ProcessEnd) {
            panic!("fallback must not run when a hook is installed");
        }

        #[test]
        fn repeated_and_concurrent_requests_call_the_hook_once() {
            let seam = EndSeam::new();
            seam.set_hook(counting_hook);
            let req = ProcessEnd::window_closed("test");
            let results: Vec<EndRequested> = std::thread::scope(|s| {
                let workers: Vec<_> = (0..8)
                    .map(|_| s.spawn(|| seam.request_with(req, no_arm, counting_claim, unreachable_no_hook)))
                    .collect();
                workers.into_iter().map(|w| w.join().unwrap()).collect()
            });
            let started = results.iter().filter(|r| **r == EndRequested::Started).count();
            let already = results.iter().filter(|r| **r == EndRequested::AlreadyEnding).count();
            assert_eq!((started, already), (1, 7));
            assert_eq!(seam.request_with(req, no_arm, counting_claim, unreachable_no_hook), EndRequested::AlreadyEnding);
            assert_eq!(seam.request_with(req, no_arm, counting_claim, unreachable_no_hook), EndRequested::AlreadyEnding);
            assert!(seam.is_ending());
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 1);
            assert_eq!(CLAIM_CALLS.load(Ordering::SeqCst), 1);
        }

        #[test]
        fn claim_runs_before_the_hook_or_fallback() {
            let seam = EndSeam::new();
            let claimed = AtomicBool::new(false);
            let req = ProcessEnd::terminate(3, "test");
            let on_claim = |_| claimed.store(true, Ordering::SeqCst);
            assert_eq!(seam.request_with(req, no_arm, on_claim, no_claim), EndRequested::NoHook);
            assert!(claimed.load(Ordering::SeqCst));
        }

        #[test]
        fn request_without_a_hook_runs_the_fallback_once() {
            let seam = EndSeam::new();
            let req = ProcessEnd::terminate(3, "test");
            assert!(!seam.is_ending());
            assert_eq!(seam.request_with(req, no_arm, no_claim, counting_no_hook), EndRequested::NoHook);
            assert_eq!(seam.request_with(req, no_arm, no_claim, counting_no_hook), EndRequested::AlreadyEnding);
            assert_eq!(NO_HOOK_CALLS.load(Ordering::SeqCst), 1);
        }

        #[test]
        fn claim_allows_only_one_winner_across_threads() {
            let seam = EndSeam::new();
            let results: Vec<(i32, bool, i32)> = std::thread::scope(|s| {
                let seam = &seam;
                let workers: Vec<_> = (0..16i32)
                    .map(|code| s.spawn(move || {
                        let (won, winning) = seam.claim_status(code);
                        (code, won, winning)
                    }))
                    .collect();
                workers.into_iter().map(|w| w.join().unwrap()).collect()
            });
            let winners: Vec<i32> = results.iter().filter(|r| r.1).map(|r| r.0).collect();
            assert_eq!(winners.len(), 1);
            assert!(results.iter().all(|r| r.2 == winners[0]));
            assert_eq!(seam.winning_code(), Some(winners[0]));
            assert_eq!(seam.claim_status(99), (false, winners[0]));
            assert!(seam.is_ending());
            assert_eq!(seam.request_with(ProcessEnd::terminate(1, "test"), no_arm, no_claim, unreachable_no_hook), EndRequested::AlreadyEnding);
        }

        #[test]
        fn losing_request_never_arms_watchdog_with_its_own_status() {
            let seam = EndSeam::new();
            let wd = Watchdog::new();
            assert_eq!(seam.claim_status(0), (true, 0));
            assert_eq!(seam.claim_and_arm(&wd, 1000, Duration::from_secs(10), 7), (false, 0));
            assert_eq!(wd.due(1000 + 10_000_000), Some(0));
            wd.arm(2000, Duration::from_secs(10), 0);
            assert_eq!(wd.due(1000 + 10_000_000), Some(0));
        }

        #[test]
        fn request_arms_watchdog_with_winning_code_for_losers() {
            let seam = EndSeam::new();
            let armed = std::sync::Mutex::new(Vec::new());
            let arm = |code| armed.lock().unwrap().push(code);
            assert_eq!(seam.request_with(ProcessEnd::window_closed("w"), arm, no_claim, no_claim), EndRequested::NoHook);
            let arm = |code| armed.lock().unwrap().push(code);
            assert_eq!(seam.request_with(ProcessEnd::terminate(7, "t"), arm, no_claim, no_claim), EndRequested::AlreadyEnding);
            assert_eq!(*armed.lock().unwrap(), vec![0, 0]);
        }

        #[test]
        fn reservation_abort_restores_idle_and_close_overtakes_reservation() {
            let seam = EndSeam::new();
            assert!(seam.try_reserve());
            assert!(!seam.try_reserve());
            assert!(!seam.is_ending());
            assert_eq!(seam.winning_code(), None);
            seam.abort_reserve();
            assert!(seam.try_reserve());
            assert_eq!(seam.claim_status(0), (true, 0));
            assert!(seam.is_ending());
            assert!(!seam.commit_reserve(0));
            seam.abort_reserve();
            assert!(seam.is_ending());

            let fresh = EndSeam::new();
            assert!(fresh.try_reserve());
            assert!(fresh.commit_reserve(0));
            assert!(fresh.is_ending());
            assert_eq!(fresh.claim_status(7), (false, 0));
            assert!(!fresh.try_reserve());
        }

        #[test]
        fn urgent_close_immediately_overtakes_reservation_without_blocking() {
            let seam = EndSeam::new();
            let wd = Watchdog::new();
            let (reserved_tx, reserved_rx) = std::sync::mpsc::channel();
            let (closed_tx, closed_rx) = std::sync::mpsc::channel::<()>();
            std::thread::scope(|s| {
                let seam = &seam;
                let wd = &wd;
                let restart = s.spawn(move || {
                    assert!(seam.try_reserve());
                    reserved_tx.send(()).unwrap();
                    closed_rx.recv().unwrap();
                    seam.commit_reserve(0)
                });
                reserved_rx.recv().unwrap();
                let closer = s.spawn(move || seam.claim_and_arm(wd, 1000, Duration::from_secs(10), 7));
                assert_eq!(closer.join().unwrap(), (true, 7));
                assert_eq!(wd.due(1000 + 10_000_000), Some(7));
                assert_eq!(seam.winning_code(), Some(7));
                closed_tx.send(()).unwrap();
                assert!(!restart.join().unwrap());
            });
            assert_eq!(seam.winning_code(), Some(7));
        }

        #[test]
        fn claimed_code_round_trips_the_exit_status_byte() {
            for (code, byte) in [(0, 0), (7, 7), (255, 255), (-1, 255), (256, 0)] {
                let seam = EndSeam::new();
                assert_eq!(seam.claim_status(code), (true, byte));
                assert_eq!(seam.winning_code(), Some(byte));
            }
        }

        #[test]
        fn watchdog_due_only_after_deadline_with_requested_code() {
            let wd = Watchdog::new();
            assert_eq!(wd.due(u64::MAX), None);
            assert_eq!(wd.remaining_us(0), None);

            assert!(wd.arm(1_000, Duration::from_micros(500), 7));
            assert_eq!(wd.due(0), None);
            assert_eq!(wd.due(1_499), None);
            assert_eq!(wd.remaining_us(1_200), Some(300));
            assert_eq!(wd.due(1_500), Some(7));
            assert_eq!(wd.due(9_999), Some(7));
            assert_eq!(wd.remaining_us(9_999), Some(0));

            assert!(!wd.arm(1_000, Duration::from_micros(900), 9));
            assert_eq!(wd.due(1_500), Some(7));

            assert!(wd.arm(1_000, Duration::from_micros(100), -1));
            assert_eq!(wd.due(1_099), None);
            assert_eq!(wd.due(1_100), Some(255));

            let far = Watchdog::new();
            assert!(far.arm(u64::MAX, Duration::MAX, 3));
            assert_eq!(far.due(u64::MAX), Some(3));
            assert_eq!(far.due(u64::MAX >> 8), Some(3));
            assert_eq!(far.due((u64::MAX >> 8) - 1), None);
        }

        #[test]
        fn concurrent_arms_keep_the_earliest_deadline_with_its_code() {
            const BASE: u64 = 1_000_000;
            let wd = Watchdog::new();
            let stop = AtomicBool::new(false);
            std::thread::scope(|s| {
                let reader = s.spawn(|| {
                    while !stop.load(Ordering::Acquire) {
                        let word = wd.word.load(Ordering::Acquire);
                        if word != 0 {
                            let (deadline_us, code) = Watchdog::unpack(word);
                            assert_eq!(deadline_us, BASE + code as u64 * 10);
                        }
                    }
                });
                let arms: Vec<_> = (1..=32i32)
                    .rev()
                    .map(|code| {
                        let wd = &wd;
                        s.spawn(move || {
                            for _ in 0..1_000 {
                                wd.arm(BASE, Duration::from_micros(code as u64 * 10), code);
                            }
                        })
                    })
                    .collect();
                for arm in arms {
                    arm.join().unwrap();
                }
                stop.store(true, Ordering::Release);
                reader.join().unwrap();
            });
            assert_eq!(wd.due(BASE + 9), None);
            assert_eq!(wd.due(BASE + 10), Some(1));
            assert!(!wd.arm(BASE, Duration::from_micros(10), 2));
            assert_eq!(wd.due(BASE + 10), Some(1));
        }

        #[test]
        fn watchdog_full_stderr_child() {
            if std::env::var_os("VSV_WATCHDOG_FULL_STDERR_CHILD").is_none() {
                return;
            }
            start_exit_watchdog().unwrap();
            arm_exit_watchdog(Duration::from_millis(100), 42);
            loop {
                std::thread::park();
            }
        }

        #[test]
        fn watchdog_forces_exit_even_when_stderr_pipe_is_full() {
            use std::os::fd::{FromRawFd, OwnedFd};
            use std::process::{Command, Stdio};

            let mut fds = [0 as libc::c_int; 2];
            assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
            let read_end = unsafe { OwnedFd::from_raw_fd(fds[0]) };
            let write_end = unsafe { OwnedFd::from_raw_fd(fds[1]) };
            let wr = fds[1];
            let flags = unsafe { libc::fcntl(wr, libc::F_GETFL) };
            assert_eq!(unsafe { libc::fcntl(wr, libc::F_SETFL, flags | libc::O_NONBLOCK) }, 0);
            let chunk = [0u8; 4096];
            loop {
                let n = unsafe { libc::write(wr, chunk.as_ptr().cast(), chunk.len()) };
                if n < 0 {
                    assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::EAGAIN));
                    break;
                }
            }
            assert_eq!(unsafe { libc::fcntl(wr, libc::F_SETFL, flags & !libc::O_NONBLOCK) }, 0);

            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "process_end::tests::watchdog_full_stderr_child", "--nocapture"])
                .env("VSV_WATCHDOG_FULL_STDERR_CHILD", "1")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::from(write_end))
                .spawn()
                .unwrap();
            let pid = child.id() as libc::pid_t;
            let (done, finished) = std::sync::mpsc::channel();
            let reaper = std::thread::spawn(move || {
                let _ = done.send(child.wait());
            });
            let status = finished.recv_timeout(Duration::from_secs(4));
            if status.is_err() {
                unsafe { libc::kill(pid, libc::SIGKILL) };
            }
            reaper.join().unwrap();
            drop(read_end);
            let status = status.expect("watchdog did not force exit with a full stderr pipe").unwrap();
            assert_eq!(status.code(), Some(42));
        }
    }
}

#[cfg(target_os = "linux")]
pub use process_end::{
    EndRequested, ProcessEnd, abort_process_end_reservation, arm_exit_watchdog,
    arm_exit_watchdog_for_winning_claim, claim_and_arm_exit_watchdog,
    commit_process_end_reservation, commit_process_end_reservation_with,
    dispatch_claimed_process_end, end_process_and_park,
    is_process_ending, request_process_end, set_process_end_hook, start_exit_watchdog,
    try_claim_process_end, try_reserve_process_end,
};

#[cfg(target_os = "linux")]
pub fn resolve(dll: &str, symbol: &vesuvite_pe::ImportSymbol) -> Option<usize> {
    let key = dll.to_ascii_lowercase();
    let stem = key.strip_suffix(".dll").unwrap_or(&key);
    let name = match symbol {
        vesuvite_pe::ImportSymbol::Name { name, .. } => Some(name.as_str()),
        vesuvite_pe::ImportSymbol::Ordinal(_) => None,
    };

    if stem == "xaudio2_9" || stem == "mfplat" || stem == "mfreadwrite" {
        return audio_media::resolve(&key, symbol);
    }
    if matches!(stem, "ws2_32" | "winhttp" | "bcrypt" | "crypt32" | "advapi32") {
        return net_stub::resolve(&key, symbol);
    }

    let name = name?;
    if stem.starts_with("api-ms-win-crt-math-") {
        crt_math::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-string-") || stem.starts_with("api-ms-win-core-string-") {
        crt_string::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-stdio-") || stem.starts_with("api-ms-win-crt-filesystem-") {
        crt_stdio::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-runtime-") || stem.starts_with("api-ms-win-crt-heap-") {
        crt_runtime::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-convert-")
        || stem.starts_with("api-ms-win-crt-locale-")
        || stem.starts_with("api-ms-win-crt-time-")
        || stem.starts_with("api-ms-win-crt-utility-")
    {
        crt_misc::resolve(name)
    } else if stem == "ucrtbase" {
        crt_stdio::resolve(name)
            .or_else(|| crt_runtime::resolve(name))
            .or_else(|| crt_string::resolve(name))
            .or_else(|| crt_math::resolve(name))
            .or_else(|| crt_misc::resolve(name))
    } else if stem == "vcruntime140" || stem == "vcruntime140_1" {
        vcruntime::resolve(name)
    } else if stem == "msvcp140" || stem.starts_with("msvcp140_") {
        msvcp_sync::resolve(name)
            .or_else(|| msvcp_io::resolve(name))
            .or_else(|| msvcp_misc::resolve(name))
    } else if stem.starts_with("api-ms-win-core-memory-")
        || stem.starts_with("api-ms-win-core-heap-")
        || stem.starts_with("api-ms-win-core-interlocked-")
    {
        kernel_mem::resolve(name)
    } else if stem.starts_with("api-ms-win-core-synch-") {
        kernel_sync::resolve(name)
    } else if stem.starts_with("api-ms-win-core-file-") || stem.starts_with("api-ms-win-core-namedpipe-") {
        kernel_fs::resolve(name)
    } else if stem.starts_with("api-ms-win-core-handle-") {
        handles::resolve(name)
    } else if stem.starts_with("api-ms-win-core-processthreads-")
        || stem.starts_with("api-ms-win-core-processtopology-")
        || stem.starts_with("api-ms-win-core-processenvironment-")
    {
        kernel_thread::resolve(name)
    } else if stem.starts_with("api-ms-win-core-com-") || stem == "ole32" {
        net_stub::resolve_com(name)
    } else if stem.starts_with("api-ms-win-core-") {
        kernel_misc::resolve(name)
    } else if matches!(stem, "kernel32" | "kernelbase" | "ntdll") {
        handles::resolve(name)
            .or_else(|| kernel_sync::resolve(name))
            .or_else(|| kernel_fs::resolve(name))
            .or_else(|| kernel_thread::resolve(name))
            .or_else(|| kernel_mem::resolve(name))
            .or_else(|| crt_string::resolve(name))
            .or_else(|| kernel_misc::resolve(name))
    } else if stem.starts_with("ext-ms-win-rtcore-ntuser-") || stem == "user32" {
        wsi_sdl3::resolve(name)
    } else {
        None
    }
}

#[cfg(not(target_os = "linux"))]
pub fn resolve(_dll: &str, _symbol: &vesuvite_pe::ImportSymbol) -> Option<usize> {
    None
}
