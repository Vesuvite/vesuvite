//! Where a submit call's time goes ([`SUBMIT_PARTS`]).

use vesuvite_gpu_abi::SUBMIT_PARTS;
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const N: usize = SUBMIT_PARTS.len();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Part {
    Handover = 0,
    Lists = 1,
    // 2 to 6 are of the copies of set 0 of the slot lists, which no longer exist.
    Turn = 7,
    Assemble = 8,
    Send = 9,
    Driver = 10,
}

const _: () = assert!(Part::Driver as usize + 1 == N);

thread_local! {
    /// Parts inside another, of the call this thread is in.
    static INSIDE: Cell<[u64; N]> = const { Cell::new([0; N]) };
}

fn ns(t: Duration) -> u64 {
    u64::try_from(t.as_nanos()).unwrap_or(u64::MAX)
}

/// Adds the time since `from` to a part inside the running one, and gives the time now.
pub(crate) fn inside(part: Part, from: Instant) -> Instant {
    let now = Instant::now();
    INSIDE.with(|c| {
        let mut all = c.get();
        all[part as usize] += ns(now - from);
        c.set(all);
    });
    now
}

/// One submit call, lap by lap.
pub(crate) struct Laps {
    last: Instant,
    ns: [u64; N],
}

impl Laps {
    pub(crate) fn start(handover: Duration) -> Self {
        INSIDE.with(|c| c.set([0; N]));
        let mut all = [0; N];
        all[Part::Handover as usize] = ns(handover);
        Self { last: Instant::now(), ns: all }
    }

    /// Ends `part` here.
    pub(crate) fn end(&mut self, part: Part) {
        let now = Instant::now();
        self.ns[part as usize] += ns(now - self.last);
        self.last = now;
    }
}

#[derive(Default)]
pub(crate) struct SubmitParts {
    sums: [AtomicU64; N],
    /// The longest call since the last take, by its parts without those inside another.
    longest: Mutex<(u64, [u64; N])>,
}

impl SubmitParts {
    pub(crate) fn add(&self, laps: &Laps) {
        let inside = INSIDE.with(|c| c.replace([0; N]));
        let all: [u64; N] = std::array::from_fn(|i| laps.ns[i] + inside[i]);
        for (sum, &n) in self.sums.iter().zip(&all) {
            sum.fetch_add(n, Relaxed);
        }
        let total = laps.ns.iter().sum::<u64>();
        let mut longest = self.longest.lock().unwrap_or_else(|e| e.into_inner());
        if total > longest.0 {
            *longest = (total, all);
        }
    }

    pub(crate) fn sums(&self) -> [u64; N] {
        std::array::from_fn(|i| self.sums[i].load(Relaxed))
    }

    pub(crate) fn take_longest(&self) -> [u64; N] {
        std::mem::take(&mut *self.longest.lock().unwrap_or_else(|e| e.into_inner())).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_adds_its_parts_and_the_longest_is_judged_without_the_inner_ones() {
        let parts = SubmitParts::default();
        let call = |lists: u64, scan: u64| {
            let mut laps = Laps::start(Duration::from_nanos(5));
            laps.ns[Part::Lists as usize] = lists;
            INSIDE.with(|c| {
                let mut all = c.get();
                all[Part::Driver as usize] += scan;
                c.set(all);
            });
            parts.add(&laps);
        };
        call(100, 1);
        call(40, 900);
        let at = |a: [u64; N], p: Part| a[p as usize];
        let sums = parts.sums();
        assert_eq!((at(sums, Part::Handover), at(sums, Part::Lists), at(sums, Part::Driver)), (10, 140, 901));
        let longest = parts.take_longest();
        assert_eq!((at(longest, Part::Lists), at(longest, Part::Driver)), (100, 1));
        assert_eq!(parts.take_longest(), [0; N]);
    }
    #[test]
    #[ignore = "timing: build with --config profile.gpu-test.package.vesuvite-gpu-vk.opt-level=3"]
    fn measure_what_the_clock_costs_a_submit() {
        let parts = SubmitParts::default();
        const CALLS: u32 = 100_000;
        let from = Instant::now();
        for _ in 0..CALLS {
            let mut laps = Laps::start(Duration::ZERO);
            for part in [Part::Lists, Part::Turn, Part::Assemble, Part::Send] {
                laps.end(part);
            }
            inside(Part::Driver, Instant::now());
            parts.add(&laps);
        }
        println!("{:.0} ns a submit", from.elapsed().as_nanos() as f64 / f64::from(CALLS));
    }
}
