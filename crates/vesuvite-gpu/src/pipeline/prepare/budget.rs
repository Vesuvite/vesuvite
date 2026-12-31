//! How much memory a preparation may commit. No [`Budget`] is zero, and only this module makes one: without room there is no gate and no job.

use std::num::NonZeroU64;

#[cfg(any(windows, test))]
use crate::os::FreeMemory;

/// The percentage of the free memory the weighted phases may commit (what is free already excludes our own).
const PERCENT: u128 = 70;

/// The bytes the jobs of one phase may hold together; `u64::MAX` is no limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Budget(NonZeroU64);

/// Why nothing is prepared: one line, for the log and for the player.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoRoom(String);

impl NoRoom {
    /// The refusal of a worker process, in the words it left for the one that started it.
    pub fn of_worker(said: &str) -> Self {
        Self(said.lines().next().unwrap_or_default().to_owned())
    }
}

impl std::fmt::Display for NoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoRoom {}

impl From<NoRoom> for std::io::Error {
    fn from(why: NoRoom) -> Self {
        std::io::Error::new(std::io::ErrorKind::OutOfMemory, why)
    }
}

/// What one worker takes for the largest shaders: with less not even one pipeline after the other is sure to be made.
#[cfg(any(windows, test))]
const NEEDED: u64 = super::GIANT_SHARD_RAM_BYTES;

#[cfg(any(windows, test))]
fn answered(free: Option<FreeMemory>) -> Result<FreeMemory, NoRoom> {
    free.ok_or_else(|| {
        NoRoom("Cannot start: Windows does not say how much memory is free.".into())
    })
}

#[cfg(any(windows, test))]
fn too_little(free: FreeMemory) -> NoRoom {
    NoRoom(format!(
        "Cannot start: only {} MB of memory are free ({} MB of RAM, {} MB that Windows still gives to programs), and preparing the game's graphics needs {} MB. Close other programs and start again.",
        // Down, and what is needed up: the two never read the same.
        free.room() >> 20,
        free.ram >> 20,
        free.commit >> 20,
        NEEDED.div_ceil(1 << 20)
    ))
}

fn part_of(free: u64) -> Option<NonZeroU64> {
    NonZeroU64::new((u128::from(free) * PERCENT / 100) as u64)
}

impl Budget {
    const NO_LIMIT: Self = Self(NonZeroU64::MAX);

    /// Asks this computer now.
    pub(super) fn ask() -> Result<Self, NoRoom> {
        #[cfg(windows)]
        {
            Self::on_windows(crate::os::free_memory())
        }
        #[cfg(not(windows))]
        {
            Ok(Self::on_linux(super::detected_mem_available_bytes()))
        }
    }

    /// Windows promises no memory it does not have: no answer and no room both end the preparation.
    #[cfg(any(windows, test))]
    fn on_windows(free: Option<FreeMemory>) -> Result<Self, NoRoom> {
        let free = answered(free)?;
        part_of(free.room())
            .map(Self)
            .ok_or_else(|| too_little(free))
    }

    /// Whether Windows has [`NEEDED`]; the start asks it, before anything of ours is in memory.
    #[cfg(any(windows, test))]
    fn enough_on_windows(free: Option<FreeMemory>) -> Result<(), NoRoom> {
        let free = answered(free)?;
        if free.room() < NEEDED {
            return Err(too_little(free));
        }
        Ok(())
    }

    /// A kernel that does not say sets no limit. No job weighs one byte, so a limit of 1 admits what a limit of 0 would.
    #[cfg(any(not(windows), test))]
    fn on_linux(available: Option<u64>) -> Self {
        available.map_or(Self::NO_LIMIT, |free| {
            Self(part_of(free).unwrap_or(NonZeroU64::MIN))
        })
    }

    /// One worker's part of it; no limit stays none.
    pub(super) fn share(self, workers: usize) -> Self {
        if self == Self::NO_LIMIT {
            return self;
        }
        Self(NonZeroU64::new(self.bytes() / workers.max(1) as u64).unwrap_or(NonZeroU64::MIN))
    }

    /// What the parent gave this worker in its plan.
    pub(super) fn of_plan(bytes: u64) -> Result<Self, NoRoom> {
        NonZeroU64::new(bytes).map(Self).ok_or_else(|| {
            NoRoom(
                "Pipelines cannot be prepared: the worker's plan gives it 0 bytes of memory."
                    .into(),
            )
        })
    }

    pub(super) fn bytes(self) -> u64 {
        self.0.get()
    }
}

/// Whether this computer has room to prepare pipelines at all; asked before a preparation begins.
pub fn room_to_prepare() -> Result<(), NoRoom> {
    #[cfg(windows)]
    {
        Budget::enough_on_windows(crate::os::free_memory())
    }
    // `on_linux` has no refusal.
    #[cfg(not(windows))]
    {
        Ok(())
    }
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod budget_tests;
