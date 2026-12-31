//! `VSV_LIGHT_COUNTS=1`: what the card has in the group counts of the title's ray tile classes directly behind the dispatch that makes them, on lists and on records alike. Off unless set; no shader and no key knows of it.
//!
//! In one frame of [`EVERY`] each dispatch of [`PROGRAM`] is followed by a copy of the buffer behind [`ENTRY`] of its root [`ROOT`] table, behind a barrier for all that ran before. The line comes once that list has left the card. The buffer is looked up with no ask, as in [`super::probe`]: a count that cannot be read is said, never left out in silence.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, CmdListHandle, CopyBufferRegion, GlobalBarrier, HostBackend, MemoryPool};

use super::super::{Root, State};
use super::late::memory_of;
use super::probe::{card_now, source};
use crate::host::{HostList, OwnedBuffer};
use crate::pipeline::host::HostPipeline;

const SETTING: &str = "VSV_LIGHT_COUNTS";
/// CS_ClassifyRayTiles.
const PROGRAM: &str = "690e2883f9dd25d8";
const EVERY: u64 = 60;
const ROOT: usize = 1;
const ENTRY: u64 = 9;
const CLASSES: usize = 32;
/// A class's groups: x first.
const STRIDE: usize = 32;
const BYTES: usize = CLASSES * STRIDE;
const ROOMS: usize = 64;
/// The tiles of a picture of 2,560 x 1,440.
const TILES: u64 = 4080;
/// What a room holds until the card writes it: no count is as large.
const BLANK: u8 = 0xa7;

/// A copy on its way.
struct Sample {
    room: usize,
    serial: u64,
    frame: u64,
    /// The how manieth of its frame.
    nth: u64,
    /// The title's address of the counts.
    title: u64,
    /// The view is shorter than all classes: so many bytes were copied.
    len: usize,
}

struct Counter {
    buffer: OwnedBuffer,
    data: *mut u8,
    free: Mutex<Vec<usize>>,
    open: Mutex<Vec<Sample>>,
    /// The last frame with a sample, and its samples.
    frame: Mutex<(Option<u64>, u64)>,
    unread: AtomicU64,
}

// SAFETY: a room's bytes belong to whoever took it, and to the card while its list runs.
unsafe impl Send for Counter {}
// SAFETY: as above.
unsafe impl Sync for Counter {}

fn locked<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let value = std::env::var_os(SETTING);
        let on = value.as_ref().is_some_and(|value| value == "1");
        if let Some(value) = value.filter(|value| !on && value != "0") {
            tracing::error!(?value, "light counts: OFF, {SETTING} is neither `1` nor `0`");
        }
        on
    })
}

/// `None` with the switch off, or without memory (said).
fn counter() -> Option<&'static Counter> {
    static COUNTER: OnceLock<Option<Counter>> = OnceLock::new();
    if !asked() {
        return None;
    }
    let made = COUNTER.get_or_init(|| {
        let made = Counter::make();
        if made.is_some() {
            tracing::warn!("light counts: ON ({SETTING}=1), behind program {PROGRAM} in one frame of {EVERY}");
        } else {
            tracing::error!("light counts: OFF, no memory for the CPU to read");
        }
        made
    });
    made.as_ref()
}

impl Counter {
    fn make() -> Option<Self> {
        let host = crate::host::host()?;
        let buffer = OwnedBuffer::new(host.read_back_buffer(MemoryPool::Diagnostics, (ROOMS * BYTES) as u64)?);
        let data = crate::backend::backend()?.buffer_mapped_ptr(buffer.id())?;
        Some(Self { buffer, data, free: Mutex::new((0..ROOMS).rev().collect()), open: Mutex::default(), frame: Mutex::default(), unread: AtomicU64::new(0) })
    }

    /// The how manieth dispatch of `frame` this is, if the frame is one to count.
    fn turn(&self, frame: u64) -> Option<u64> {
        let mut last = locked(&self.frame);
        if last.0 != Some(frame) {
            if last.0.is_some_and(|last| frame < last + EVERY) {
                return None;
            }
            *last = (Some(frame), 0);
        }
        last.1 += 1;
        Some(last.1)
    }

    fn unread(&self, frame: u64, why: &str) {
        // Not in the line itself: a line nobody listens to evaluates nothing.
        let so_far = self.unread.fetch_add(1, Relaxed) + 1;
        tracing::error!(frame, why, so_far, "light counts: a dispatch was not counted");
    }

    /// The lines of the samples whose list has left the card.
    fn settle(&self) -> Vec<String> {
        let frontier = crate::reclaim::HOST.frontier();
        let done: Vec<Sample> = locked(&self.open).extract_if(.., |sample| sample.serial < frontier).collect();
        let lines = done.iter().map(|sample| {
            // SAFETY: inside the mapping; the list is done, and the room is not given back yet.
            let bytes = unsafe { std::slice::from_raw_parts(self.data.add(sample.room * BYTES), BYTES) };
            let line = line(sample, bytes);
            locked(&self.free).push(sample.room);
            line
        });
        lines.collect()
    }
}

fn line(sample: &Sample, bytes: &[u8]) -> String {
    let head = format!("light_counts: frame={} dispatch={} records at={:#x}", sample.frame, sample.nth, sample.title);
    if bytes[..sample.len].iter().all(|&byte| byte == BLANK) {
        return format!("{head} NOT COUNTED: the list never ran");
    }
    let words = bytes[..sample.len].chunks_exact(STRIDE).map(|class| u32::from_ne_bytes(class[..4].try_into().expect("4 bytes")));
    let groups: Vec<u32> = words.collect();
    let sum: u64 = groups.iter().map(|&n| u64::from(n)).sum();
    let short = if groups.len() < CLASSES { format!(" ONLY {} classes in the view", groups.len()) } else { String::new() };
    format!("{head} groups={groups:?} sum={sum} (expected {TILES}){short}")
}

/// Says what is known by now, and at the end what never will be.
pub(super) fn report(at_the_end: bool) {
    if let Some(counter) = counter() {
        counter.settle().iter().for_each(|line| tracing::info!("{line}"));
        if at_the_end {
            let (open, unread, frame) = (locked(&counter.open).len(), counter.unread.load(Relaxed), locked(&counter.frame).0);
            tracing::warn!(open, unread, last_frame = ?frame, "light counts: at the end (open: copies whose list has not left the card; no last frame: the program was never dispatched)");
        }
    }
}

impl State {
    /// Behind a dispatch of `p` that is recorded on `list`.
    #[inline]
    pub(in crate::draw::linux) fn count_lights(&mut self, backend: &dyn HostBackend, cmd: CmdListHandle, list: &HostList, p: &HostPipeline) {
        if asked()
            && p.name.contains(PROGRAM)
            && let Some(counter) = counter()
        {
            report(false);
            let frame = crate::frame::current();
            if let Some(nth) = counter.turn(frame)
                && let Err(why) = self.copy_lights(counter, backend, cmd, list, (frame, nth))
            {
                counter.unread(frame, why);
            }
        }
    }

    fn copy_lights(&mut self, counter: &Counter, backend: &dyn HostBackend, cmd: CmdListHandle, list: &HostList, (frame, nth): (u64, u64)) -> Result<(), &'static str> {
        let Some(&Root::Table(table)) = self.roots_ref(true).get(ROOT) else { return Err("root 1 is no table") };
        let (key, _) = crate::descriptor::view_with_key(table + 32 * ENTRY, false);
        let view = crate::descriptor::held::view_held(key).ok_or("entry 9 names no view of memory")?.view();
        let (title, len) = memory_of(&view).ok_or("entry 9 shows no memory")?;
        // By the whole view, as the bind found its buffer.
        let card = card_now(title, len).ok_or("the card has the counts in no buffer we know")?;
        let from = source(title, card, len).ok_or("the buffer of the counts went away")?;
        let len = len.min(BYTES as u64).min(from.left) / STRIDE as u64 * STRIDE as u64;
        if len == 0 {
            return Err("the view is shorter than one class");
        }
        let room = locked(&counter.free).pop().ok_or("too many copies are on their way")?;
        // SAFETY: inside the mapping; the room is nobody else's.
        unsafe { std::ptr::write_bytes(counter.data.add(room * BYTES), BLANK, BYTES) };
        // Both keep the list's clock number, by which the copy is known to be done.
        match &from.copy {
            Some(copy) => list.retain_arc(copy),
            None => list.retain_arc(&Arc::new(())),
        }
        let global = |sync: [BarrierSync; 2], access: [BarrierAccess; 2]| GlobalBarrier { sync: sync.map(|s| s.0), access: access.map(|a| a.0) };
        backend.cmd_barrier(cmd, &[global([BarrierSync::ALL, BarrierSync::COPY], [BarrierAccess::COMMON, BarrierAccess::COPY_SOURCE])], &[], &[]);
        let region = CopyBufferRegion { dst_offset: (room * BYTES) as u64, src_offset: from.offset, size: len };
        backend.cmd_copy_buffer_regions(cmd, counter.buffer.id(), from.buffer, &[region]);
        // The title may write the counts next, and its own barriers do not know of the copy.
        let after = [
            global([BarrierSync::COPY, BarrierSync::HOST], [BarrierAccess::COPY_DEST, BarrierAccess::HOST_READ]),
            global([BarrierSync::COPY, BarrierSync::ALL], [BarrierAccess::COPY_SOURCE, BarrierAccess::COMMON]),
        ];
        backend.cmd_barrier(cmd, &after, &[], &[]);
        locked(&counter.open).push(Sample { room, serial: list.live_serial(), frame, nth, title, len: len as usize });
        Ok(())
    }
}

#[cfg(test)]
#[path = "light_counts_tests.rs"]
mod tests;
