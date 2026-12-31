//! The layer's background workers on a host split between CCDs.
//!
//! On native Linux, the HLE's thread placement (`vesuvite_hle::modules::placement`)
//! may split a host whose process spans two or more L3 cache domains (CCDs):
//! the frame's threads (the title's recording, render and submit threads as
//! [`roles`] finds them, and the layer's frame threads) on one, the layer's
//! background workers on the others, the title's other threads on any. It
//! decides once, before any title code runs, and gives this module the
//! processors ([`set_split`]). The pipeline compilers, the refresh workers
//! and the storage workers pin themselves as each starts
//! ([`pin_worker_thread_to_background_ccd`]); the pipeline compilers take
//! the whole process again while the title is held at its menu, where it
//! has little to do ([`pin_worker_thread`]). The refresh workers' jobs are
//! waited on by the thread that hands them out: they leave the frame's CCD
//! to its threads, not the frame.
//!
//! A Linux thread starts with its creator's mask, so a worker started by a
//! frame thread would otherwise run on the frame's CCD. A worker that started
//! before the split was decided, or a host that is not split, or Windows,
//! pins nothing. The list workers do start before; where they run is
//! `VSV_HELPERS_ON`'s to say ([`helpers`]).

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

#[cfg(target_os = "linux")]
pub(crate) mod held;
pub(crate) mod helpers;
pub mod roles;

/// The frame threads' processors; 0 while the host is not split.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// The background workers' processors; 0 while the host is not split.
static BACKGROUND: AtomicU64 = AtomicU64::new(0);

/// The process's processors, where the host is split.
static PROCESS: AtomicU64 = AtomicU64::new(0);

/// Pins made so far, and pins the host refused.
static PINS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Splits the host: `frame`'s processors for the frame's threads and
/// `background`'s for the background workers, of `process`'s, the process's
/// (one bit for each of processors 0 to 63).
/// Called once by the thread placement on a split host.
pub fn set_split(frame: u64, background: u64, process: u64) {
    FRAME.store(frame, Relaxed);
    PROCESS.store(process, Relaxed);
    BACKGROUND.store(background, Release);
}

/// A split host's processors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Halves {
    frame: u64,
    background: u64,
    process: u64,
}

fn halves() -> Option<Halves> {
    split_processors().map(|(background, process)| Halves { frame: FRAME.load(Relaxed), background, process })
}

/// The thread placement is decided, with [`set_split`] or without. Called once, before the title's first thread; the layer's threads that started with the device run already.
pub fn placement_decided() {
    helpers::decided(halves());
    #[cfg(target_os = "linux")]
    held::say("when the placement is decided");
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
pub fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// Binds the calling thread, one of the title's that works on the frame, to
/// the frame's processors. Returns whether it did: false where the host is
/// not split or refused (said once).
fn pin_frame_thread() -> bool {
    split_processors().is_some() && pin_counted(FRAME.load(Relaxed))
}

/// The background workers' processors and the process's, where the host is
/// split.
pub fn split_processors() -> Option<(u64, u64)> {
    let background = BACKGROUND.load(Acquire);
    (background != 0).then(|| (background, PROCESS.load(Relaxed)))
}

/// Processors a background pool runs on, as (in steady state, while the
/// title is held at its menu): the split's where the host is split,
/// otherwise `available`, the calling thread's, for both. (A pool sized from
/// its creator's processors would count the title's CCD where a title thread
/// starts it.)
pub fn worker_processors(available: usize) -> (usize, usize) {
    processors_of(split_processors(), available)
}

fn processors_of(split: Option<(u64, u64)>, available: usize) -> (usize, usize) {
    match split {
        Some((background, process)) => (
            background.count_ones() as usize,
            process.count_ones() as usize,
        ),
        None => (available, available),
    }
}

/// Pins the calling thread, a background worker, to the background's
/// processors. Returns whether it did: false where the host is not split,
/// on Windows, or where the host refused (said once).
pub fn pin_worker_thread_to_background_ccd() -> bool {
    pin_worker_thread(false)
}

/// Pins the calling thread, a background worker, to the whole process's
/// processors (`whole`) or to the background's ([`pin_worker_thread_to_background_ccd`]).
pub fn pin_worker_thread(whole: bool) -> bool {
    let Some((background, process)) = split_processors() else {
        return false;
    };
    pin_counted(if whole { process } else { background })
}

/// Pins the calling thread to `mask`, counting the pin or the refusal.
fn pin_counted(mask: u64) -> bool {
    match confine(0, mask) {
        Ok(()) => {
            PINS[0].fetch_add(1, Relaxed);
            true
        }
        Err(error) => {
            if PINS[1].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    %error,
                    mask = format_args!("{mask:#x}"),
                    "thread placement: the host refused to pin a thread; it runs where it did before"
                );
            }
            false
        }
    }
}

/// Pins made so far and pins the host refused.
pub fn background_pins() -> (u64, u64) {
    (PINS[0].load(Relaxed), PINS[1].load(Relaxed))
}

/// Confines thread `tid` of the process, 0 for the calling one, to `mask`'s processors (`sched_setaffinity`).
#[cfg(target_os = "linux")]
pub(crate) fn confine(tid: u32, mask: u64) -> std::io::Result<()> {
    // SAFETY: `cpu_set_t` is plain data; zeroed is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for cpu in (0..64).filter(|cpu| mask >> cpu & 1 == 1) {
        // SAFETY: `cpu` is below 64, inside `CPU_SETSIZE`.
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    // SAFETY: `set` is a valid `cpu_set_t` of the size given.
    if unsafe { libc::sched_setaffinity(tid as libc::pid_t, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn confine(_tid: u32, _mask: u64) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// The processors, 0 to 63, that thread `tid`, 0 for the calling one, may run on (`sched_getaffinity`); `None` if it has ended.
#[cfg(target_os = "linux")]
fn held_by(tid: u32) -> Option<u64> {
    // SAFETY: `cpu_set_t` is plain data; zeroed is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is a valid `cpu_set_t` of the size given.
    let told = unsafe { libc::sched_getaffinity(tid as libc::pid_t, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    // SAFETY: every index is below 64, inside `CPU_SETSIZE`.
    (told == 0).then(|| (0..64).filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) }).fold(0, |all, cpu| all | 1 << cpu))
}

#[cfg(not(target_os = "linux"))]
fn held_by(_tid: u32) -> Option<u64> {
    None
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// The calling thread's processors, 0 to 63.
    fn current() -> u64 {
        held_by(0).expect("the calling thread runs")
    }

    /// The lowest and the highest of the calling thread's processors.
    fn ends() -> (u64, u64) {
        let allowed = current();
        assert_ne!(allowed, 0, "the test runs on some processor");
        (
            allowed & allowed.wrapping_neg(),
            1 << (63 - allowed.leading_zeros()),
        )
    }

    #[test]
    fn pinning_confines_the_calling_thread_to_the_mask() {
        // (On a thread of its own: the test harness's thread keeps its mask.)
        std::thread::spawn(|| {
            let (lowest, _) = ends();
            assert!(pin_counted(lowest), "a processor the thread may run on");
            assert_eq!(current(), lowest);
        })
        .join()
        .expect("the pinning thread");
    }

    #[test]
    fn a_worker_started_by_a_narrower_thread_takes_a_mask_of_its_own() {
        // A title thread bound to one CCD starts a worker: the worker starts
        // with the title's mask (Linux) and pins itself elsewhere.
        std::thread::spawn(|| {
            let all = current();
            let (lowest, highest) = ends();
            confine(0, lowest).expect("a processor the thread may run on");
            std::thread::spawn(move || {
                assert_eq!(
                    current(),
                    lowest,
                    "a Linux thread starts with its creator's mask"
                );
                assert!(pin_counted(highest));
                assert_eq!(current(), highest);
                assert!(pin_counted(all), "and may widen it again");
                assert_eq!(current(), all);
            })
            .join()
            .expect("the worker");
        })
        .join()
        .expect("the title thread");
    }

    #[test]
    fn pinning_to_no_usable_processor_is_refused_and_keeps_the_mask() {
        std::thread::spawn(|| {
            let before = current();
            assert!(!pin_counted(0), "an empty mask is refused");
            assert_eq!(current(), before);
        })
        .join()
        .expect("the pinning thread");
    }

    #[test]
    fn an_unsplit_host_pins_nothing() {
        assert_eq!(split_processors(), None);
        assert!(!pin_worker_thread_to_background_ccd());
        assert!(!pin_worker_thread(true));
    }

    #[test]
    fn pools_on_a_split_host_count_the_split_not_their_creator() {
        let (ccd0, ccd1) = (0x3_f03f, 0xfc_0fc0);
        assert_eq!(processors_of(Some((ccd1, ccd0 | ccd1)), 12), (12, 24));
        assert_eq!(processors_of(None, 24), (24, 24));
        assert_eq!(processors_of(None, 12), (12, 12));
    }
}
