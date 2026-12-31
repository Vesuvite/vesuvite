//! The device's writes into the persistent tables, counted as they begin and as they are done: a reader that finds none under way, and none done since, has the bytes of one moment.

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}, fence};
use std::time::{Duration, Instant};

use super::{PERSISTENT, Persistent};
use crate::descriptor::READ_SPINS;

/// Of one table: the writes under way in the bits below [`DONE`], the writes done in units of it.
#[derive(Default)]
pub(crate) struct Writes(AtomicU64);

const DONE: u64 = 1 << 16;

/// What [`Writes::settled`] saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settled(u64);

impl Settled {
    /// The writes done: [`super::writes`] of that moment.
    pub(crate) const fn done(self) -> u64 {
        self.0 / DONE
    }
}

impl Writes {
    pub(super) fn done(&self) -> u64 {
        self.0.load(Relaxed) / DONE
    }

    /// The state with no write under way, after a wait for those that are: `waited` is told how long, if there was one. Expects: no write of this thread's own.
    pub(crate) fn settled(&self, waited: impl FnOnce(Duration)) -> Settled {
        let (mut spins, mut since) = (READ_SPINS, None);
        loop {
            let seen = self.0.load(Acquire);
            if seen % DONE == 0 {
                if let Some(since) = since {
                    waited(Instant::elapsed(&since));
                }
                return Settled(seen);
            }
            since.get_or_insert_with(Instant::now);
            if spins > 0 {
                spins -= 1;
                std::hint::spin_loop();
            } else {
                // A writer that lost its core needs one to finish.
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    /// Whether what was read since `seen` was read with no write beside it.
    pub(crate) fn still(&self, seen: Settled) -> bool {
        // The table is read before the count is read again.
        fence(Acquire);
        self.0.load(Relaxed) == seen.0
    }

    fn begin(&self) {
        self.0.fetch_add(1, Relaxed);
        // The count is seen before any of the table's words.
        fence(Release);
    }

    fn end(&self, begun: bool) {
        self.0.fetch_add(DONE - u64::from(begun), Release);
    }
}

/// The device writes the view descriptors `[dst, dst + len)` (bytes) from [`writing`] on until this goes.
#[must_use]
pub(crate) struct Writing {
    dst: u64,
    len: u64,
    /// `None`: nobody read the title's tables before the write.
    begun: Option<&'static Persistent>,
}

/// Ahead of the first of those writes, and before a slot they replace is let go: whoever uses a version of a table it meets waits for the end. Holds no lock.
pub(crate) fn writing(dst: u64, len: u64) -> Writing {
    let begun = PERSISTENT.get();
    if let Some(tables) = begun {
        tables.meets(dst, len).for_each(Writes::begin);
    }
    Writing { dst, len, begun }
}

impl Drop for Writing {
    fn drop(&mut self) {
        if let Some(tables) = self.begun.or_else(|| PERSISTENT.get()) {
            tables.meets(self.dst, self.len).for_each(|writes| writes.end(self.begun.is_some()));
        }
    }
}
