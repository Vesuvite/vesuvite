//! What command pools keep of the driver's RAM.
//!
//! The NVIDIA driver writes the constants and descriptions of dispatches and draws into 2 MB pieces of system memory, about 440 bytes for a dispatch with its push constants. It never gives a piece back to the system, whatever is done to the pool. A pool that is reset keeps its parts of them; one that is reset with `RELEASE_RESOURCES` leaves them to other pools (24 Dec 2026: 100 pools of 3,000 dispatches take 130 MB, and 100 others after them nothing). So the RAM held is the most all pools ever kept at once, and each title list keeps a pool of its own: with plain resets each grows to the largest list it ever recorded, 900 MB in a tour of the city.
//!
//! A pool that had room for much more than it recorded for some recordings in a row gives it up. That costs 0.02 ms, and recording again no more than before. In a row, as some title lists take turns at large and small work: they would give up and take again every other frame.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

/// Fewer commands than these (some 100 KB) are not worth a release.
const LEAST: u32 = 256;
/// So many times what it records now a pool may have room for.
const MOST: u32 = 4;
/// The recordings in a row that have to be so small.
const IN_A_ROW: u8 = 8;

static HELD: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static RELEASED_ROOM: AtomicU64 = AtomicU64::new(0);

/// How many commands the pools have room for, and since the start the pools that gave theirs up and the commands that was for.
pub(crate) fn totals() -> [u64; 3] {
    [&HELD, &RELEASED, &RELEASED_ROOM].map(|n| n.load(Ordering::Relaxed))
}

/// One pool's, in draws, dispatches, copies and clears.
#[derive(Debug, Default)]
pub(crate) struct PoolRoom {
    recorded: u32,
    /// The most recorded since it last gave its memory up.
    room: u32,
    /// The recordings in a row that were small for it.
    small: u8,
}

impl PoolRoom {
    #[inline]
    pub(super) fn command(&mut self) {
        self.recorded = self.recorded.saturating_add(1);
    }

    /// The flags to reset the pool with, ahead of its next recording.
    pub(super) fn reset(&mut self) -> vk::CommandPoolResetFlags {
        let recorded = std::mem::take(&mut self.recorded);
        if recorded > self.room {
            HELD.fetch_add(u64::from(recorded - self.room), Ordering::Relaxed);
            self.room = recorded;
        }
        self.small = if self.room < LEAST || self.room / MOST < recorded { 0 } else { self.small + 1 };
        if self.small < IN_A_ROW {
            return vk::CommandPoolResetFlags::empty();
        }
        self.small = 0;
        RELEASED.fetch_add(1, Ordering::Relaxed);
        RELEASED_ROOM.fetch_add(u64::from(self.room), Ordering::Relaxed);
        HELD.fetch_sub(u64::from(std::mem::take(&mut self.room)), Ordering::Relaxed);
        vk::CommandPoolResetFlags::RELEASE_RESOURCES
    }
}

impl Drop for PoolRoom {
    fn drop(&mut self) {
        HELD.fetch_sub(u64::from(self.room), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_gives_its_room_up_when_it_records_much_less_for_a_while() {
        let mut pool = PoolRoom::default();
        let mut records = |n: u32| {
            (0..n).for_each(|_| pool.command());
            (pool.reset() == vk::CommandPoolResetFlags::RELEASE_RESOURCES, pool.room)
        };
        assert_eq!(records(0), (false, 0), "a new one");
        assert_eq!(records(4000), (false, 4000));
        assert_eq!(records(1001), (false, 4000), "a fourth is enough to keep it");
        for _ in 0..3 {
            (1..IN_A_ROW).for_each(|_| assert_eq!(records(1000), (false, 4000), "it may be large again"));
            assert_eq!(records(1500), (false, 4000));
        }
        (1..IN_A_ROW).for_each(|_| assert_eq!(records(1000), (false, 4000)));
        assert_eq!(records(0), (true, 0));
        assert_eq!(records(1000), (false, 1000), "it grows to what it needs");
        (1..IN_A_ROW).for_each(|_| assert_eq!(records(3), (false, 1000)));
        assert_eq!(records(3), (true, 0));
        assert_eq!(records(255), (false, 255));
        (0..IN_A_ROW * 2).for_each(|_| assert_eq!(records(0), (false, 255), "too little to matter"));
    }
}
