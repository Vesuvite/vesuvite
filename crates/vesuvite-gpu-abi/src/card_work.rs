//! What a backend records on a list, told to whoever times the card's work ([`CardWorkWatch`]).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{BufferId, ImageId, QueryPoolHandle};

/// The image a clear, copy or layout change is of: its top size and its format's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkImage {
    pub width: u32,
    pub height: u32,
    pub format: &'static str,
}

/// One barrier command as the driver gets it, not as the title asked for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WorkBarrier {
    /// A barrier in it has ALL_COMMANDS as its source or its destination.
    pub all_commands: bool,
    /// How many image layout changes it holds.
    pub layouts: u32,
    /// The largest image it changes the layout of, when known.
    pub image: Option<WorkImage>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CardWork {
    Draw,
    Dispatch,
    Barrier(WorkBarrier),
    ClearColor(WorkImage),
    ClearDepth(WorkImage),
    CopyBuffer { bytes: u64 },
    CopyImage(WorkImage),
    BufferToImage(WorkImage),
    ImageToBuffer(WorkImage),
    Resolve(WorkImage),
    AccelBuild { top_level: bool },
    AccelCopy,
    AccelQuery,
    QueryResolve,
    /// The layer's own work, by its name.
    Layer(&'static str),
}

/// A barrier asked for: the list's next [`CardWork::Barrier`] holds it, alone or merged with others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BarrierAsk {
    /// The place in the backend that asks on its own account; `None` for a barrier the caller asked for.
    pub own: Option<&'static str>,
    /// It has ALL_COMMANDS as its source or its destination.
    pub all_commands: bool,
}

/// One side of a copy: the bytes of a buffer, or an image's subresource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CopyEnd {
    Buffer { buffer: BufferId, at: u64, bytes: u64 },
    Image { image: ImageId, subresource: u32 },
}

static COUNTING: AtomicBool = AtomicBool::new(false);
static UNLISTED: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

/// Counts the barrier commands that stand inside the backend's own work or outside every list, which no watch is told of.
pub fn count_unlisted_barriers(on: bool) {
    UNLISTED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    COUNTING.store(on, Ordering::Relaxed);
}

#[inline(always)]
pub fn unlisted_barrier(place: &'static str) {
    if COUNTING.load(Ordering::Relaxed) {
        *UNLISTED.lock().unwrap_or_else(|e| e.into_inner()).entry(place).or_default() += 1;
    }
}

/// The counts by place since the last call.
pub fn take_unlisted_barriers() -> BTreeMap<&'static str, u64> {
    std::mem::take(&mut *UNLISTED.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Told of each piece of work as it is recorded, under the backend's lock of the list: it must not call the backend.
pub trait CardWorkWatch: Send + Sync {
    /// `work` is the next command of the list; the timestamp to write ahead of it, if any.
    fn begins(&self, work: CardWork) -> Option<(QueryPoolHandle, u32)>;
    /// A barrier is asked for; it may be merged, so it is not yet a command.
    fn asked(&self, _ask: BarrierAsk) {}
    /// The next command copies `from` to `to`, maybe among others.
    fn copies(&self, _to: CopyEnd, _from: CopyEnd) {}
    /// The list ends here; the timestamp to write behind its last command, if any.
    fn ends(&self) -> Option<(QueryPoolHandle, u32)>;
}
