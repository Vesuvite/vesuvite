//! Counters for hot paths: each thread counts in a block of its own, so no line of memory is shared where it counts. The blocks are in the registry of [`faults`](crate::faults), whose snapshot adds up counters of one name, so a reader is short of nothing, whichever thread still lives.
//!
//! ```
//! use vesuvite_core::faults::{FaultCounter, FaultKind};
//! use vesuvite_core::thread_counts::{Mine, ThreadCounts};
//!
//! static COUNTS: ThreadCounts<1> = ThreadCounts::new(|| [FaultCounter::new(FaultKind::Count, "doc", "seen")]);
//! thread_local! {
//!     static MINE: Mine<1> = COUNTS.mine();
//! }
//! COUNTS.hit(&MINE, 0);
//! ```

use std::sync::Mutex;
use std::thread::LocalKey;

use crate::faults::FaultCounter;

#[repr(align(128))]
struct Block<const N: usize>([FaultCounter; N]);

/// `N` counts that every thread keeps for itself.
pub struct ThreadCounts<const N: usize> {
    make: fn() -> [FaultCounter; N],
    /// Blocks of threads that ended, for the next ones: what they hold stays counted.
    free: Mutex<Vec<&'static Block<N>>>,
}

/// A thread's block, until it ends.
pub struct Mine<const N: usize> {
    of: &'static ThreadCounts<N>,
    block: &'static Block<N>,
}

impl<const N: usize> ThreadCounts<N> {
    /// `make` gives the counters of one block, the same names each time.
    pub const fn new(make: fn() -> [FaultCounter; N]) -> Self {
        Self { make, free: Mutex::new(Vec::new()) }
    }

    pub fn mine(&'static self) -> Mine<N> {
        let free = self.free.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let block = free.unwrap_or_else(|| {
            let made: &'static Block<N> = Box::leak(Box::new(Block((self.make)())));
            made.0.iter().for_each(FaultCounter::register);
            made
        });
        Mine { of: self, block }
    }

    /// Counts one at `at`, in a block for the moment if the thread is past its own.
    #[inline]
    pub fn hit(&'static self, mine: &'static LocalKey<Mine<N>>, at: usize) {
        if mine.try_with(|mine| mine.block.0[at].hit()).is_err() {
            self.mine().block.0[at].hit();
        }
    }
}

impl<const N: usize> Mine<N> {
    /// What this block holds, of threads that had it before too.
    pub fn held(&self) -> [u64; N] {
        std::array::from_fn(|at| self.block.0[at].get())
    }
}

impl<const N: usize> Drop for Mine<N> {
    fn drop(&mut self) {
        self.of.free.lock().unwrap_or_else(|e| e.into_inner()).push(self.block);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;
    use crate::faults::{FaultKind, snapshot};

    static COUNTS: ThreadCounts<2> = ThreadCounts::new(|| ["a", "b"].map(|name| FaultCounter::new(FaultKind::Count, "thread_counts_test", name)));
    thread_local! {
        static MINE: Mine<2> = COUNTS.mine();
    }

    fn all() -> Vec<(&'static str, u64)> {
        snapshot().iter().filter(|row| row.subsystem == "thread_counts_test").map(|row| (row.name, row.count)).collect()
    }

    struct Late;

    impl Drop for Late {
        fn drop(&mut self) {
            COUNTS.hit(&MINE, 1);
        }
    }

    thread_local! {
        static LATE: Late = const { Late };
    }

    #[test]
    fn a_snapshot_has_what_every_thread_counted_dead_or_alive() {
        std::thread::spawn(|| (0..3).for_each(|_| COUNTS.hit(&MINE, 0))).join().unwrap();
        assert_eq!(all(), [("a", 3), ("b", 0)], "of a thread that ended");
        let (counted, wait) = (Barrier::new(3), Barrier::new(3));
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    let before = MINE.with(Mine::held);
                    (0..2).for_each(|at| COUNTS.hit(&MINE, at));
                    assert_eq!(MINE.with(Mine::held), before.map(|n| n + 1), "its own block alone");
                    counted.wait();
                    wait.wait();
                });
            }
            counted.wait();
            let now = all();
            wait.wait();
            assert_eq!(now, [("a", 5), ("b", 2)], "of threads that live");
        });
        for own_first in [true, false] {
            std::thread::spawn(move || {
                if own_first {
                    MINE.with(|_| ());
                }
                LATE.with(|_| ());
                MINE.with(|_| ());
            })
            .join()
            .unwrap();
        }
        assert_eq!(all(), [("a", 5), ("b", 4)], "of threads past or near their end");
    }
}
