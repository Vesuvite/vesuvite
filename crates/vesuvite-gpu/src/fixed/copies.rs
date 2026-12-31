//! The layer's own card copies whose place a record may name ([`super::CardAt::Copy`]): by title address, asked with no lock.
//!
//! **Which.** Copies whose bytes come by themselves, ahead of the submission that may read them ([`Shadow::fills_itself`]): buffer objects (`crate::bufobj`: their bytes go up as a write lock closes or a scan finds a write), buffers of the write-combined heap the GPU owns (`crate::wcheap`), and memory only the card writes. A mirrored copy is not one: its bytes come at a bind (`Shadow::refresh`), and a record makes none.
//!
//! **The same buffer a bind finds.** Every title buffer of the table (`crate::shadow`) is here too, named or not, by its key there, and an ask is answered by the one that would hold it there: the last by key, of those that start at or below the ask, that ends at or past its end. So a buffer inside another one answers for its own bytes, named or not, and the outer one again once it is gone.
//!
//! **When the answer changes** `descriptor::cardrec::memory_moved` is told, after the change: here as a copy is stored, and by `descriptor::stage::changed` in all other cases, whose callers have changed the table by then.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use arc_swap::ArcSwapOption;
use vesuvite_gpu_abi::address_map::SHADERS_REACH;

use crate::bufobj::Object;
use crate::shadow::Shadow;

/// The addresses that share an entry of [`BLOCKS`].
const BLOCK: u64 = 2 << 20;

/// A title buffer's key in the table: its start, and its resource.
type Key = (u64, usize);

/// A title buffer, to `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Buffer {
    key: Key,
    end: u64,
    /// Where the card has its first byte; `None` where its copy has no name, or is not made.
    card: Option<u64>,
    /// Whose copy that is, by address (0: no object's): it goes when the object leaves its class.
    object: usize,
}

/// By block of title addresses, the title buffers that meet it, by key. A change puts another list in its place, under [`CHANGING`].
static BLOCKS: [ArcSwapOption<Vec<Buffer>>; (SHADERS_REACH / BLOCK) as usize] = [const { ArcSwapOption::const_empty() }; (SHADERS_REACH / BLOCK) as usize];
static CHANGING: Mutex<()> = Mutex::new(());

/// Copies named now; since the start: named, and not any more.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Where the card has `[at, at + len)`, if the copy of the title buffer that holds it has a name.
pub(super) fn at(at: u64, len: u64) -> Option<u64> {
    let end = at.checked_add(len.max(1))?;
    let buffers = BLOCKS.get((at / BLOCK) as usize)?.load();
    let holder = buffers.as_ref()?.iter().rev().find(|b| b.key.0 <= at && end <= b.end)?;
    holder.card.map(|card| card + (at - holder.key.0))
}

fn blocks(start: u64, end: u64) -> &'static [ArcSwapOption<Vec<Buffer>>] {
    let last = (end.div_ceil(BLOCK) as usize).min(BLOCKS.len());
    &BLOCKS[((start / BLOCK) as usize).min(last)..last]
}

/// Changes the lists of the blocks `[start, end)` meets; [`CHANGING`] is held.
fn change(start: u64, end: u64, with: impl Fn(&mut Vec<Buffer>)) {
    for block in blocks(start, end) {
        let mut buffers = block.load().as_ref().map_or_else(Vec::new, |b| b.to_vec());
        with(&mut buffers);
        block.store((!buffers.is_empty()).then(|| buffers.into()));
    }
}

/// The buffer `key` of the table ends at `end` now and has no copy, or is `gone`; whatever it was.
fn put(key: Key, end: u64, gone: bool) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let old = blocks(key.0, key.0 + 1).first().and_then(|b| b.load().as_ref()?.iter().find(|b| b.key == key).copied());
    if let Some(old) = old {
        change(key.0, old.end, |buffers| buffers.retain(|b| b.key != key));
        if old.card.is_some() {
            COUNTS[0].fetch_sub(1, Relaxed);
            COUNTS[2].fetch_add(1, Relaxed);
        }
    }
    if !gone && key.0 < end {
        change(key.0, end, |buffers| {
            let at = buffers.partition_point(|b| b.key < key);
            buffers.insert(at, Buffer { key, end, card: None, object: 0 });
        });
    }
}

/// The table has a buffer `key` that ends at `end`, with no copy yet. Under the table's lock, as all that follows but [`left`].
pub(crate) fn registered(key: Key, end: u64) {
    put(key, end, false);
}

/// The table has the buffer `key`, which ended at `end`, no more.
pub(crate) fn unregistered(key: Key, end: u64) {
    put(key, end, true);
}

/// The table's buffer `key`, to `end`, has `copy` now, in the place of any it had.
pub(crate) fn stored(key: Key, end: u64, copy: &Shadow) {
    let object = copy.uploaded_object().map_or(0, |object| std::ptr::from_ref(object) as usize);
    {
        let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
        // Asked with the lock held: an object that leaves its class says so ahead of `left`, which waits for it.
        let named = copy.fills_itself() && !copy.left_class();
        name(key.0, end, |b| b.key == key, named.then(|| (copy.gpu(key.0), object)));
        if !named {
            return;
        }
    }
    crate::descriptor::cardrec::memory_moved(key.0, end);
}

/// `object`, over `[start, end)` of title memory, has left its class: nothing goes up to its copy any more. The caller tells of the change.
pub(crate) fn left(object: &Object, start: u64, end: u64) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    name(start, end, |b| b.object == std::ptr::from_ref(object) as usize, None);
}

/// The buffers `which` picks of those that meet `[start, end)` have the copy at `card` of that object, or none; [`CHANGING`] is held.
fn name(start: u64, end: u64, which: impl Fn(&Buffer) -> bool, card: Option<(u64, usize)>) {
    let mut met: Vec<Buffer> = Vec::new();
    for block in blocks(start, end) {
        met.extend(block.load().iter().flat_map(|b| b.iter()).filter(|b| which(b)));
    }
    met.sort_unstable_by_key(|b| b.key);
    met.dedup_by_key(|b| b.key);
    for old in met {
        if old.card.is_some() {
            COUNTS[0].fetch_sub(1, Relaxed);
            COUNTS[2].fetch_add(1, Relaxed);
        }
        if card.is_some() {
            COUNTS[0].fetch_add(1, Relaxed);
            COUNTS[1].fetch_add(1, Relaxed);
        }
        change(old.key.0, old.end, |buffers| {
            for b in buffers.iter_mut().filter(|b| b.key == old.key) {
                (b.card, b.object) = (card.map(|c| c.0), card.map_or(0, |c| c.1));
            }
        });
    }
}

/// The memory line of every ten seconds.
pub(crate) fn line() {
    let [now, named, gone] = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let told = crate::descriptor::cardrec::moves_told();
    let [bytes, most] = crate::shadow::leaving_bytes().map(|bytes| bytes as f64 / f64::from(1 << 20));
    tracing::info!("fixed[copies]: named={now} since_start[named={named} gone={gone} moves_told={told}] leaving={} leaving_mb={bytes:.1} leaving_most_mb={most:.1}", crate::shadow::leaving_now());
}

#[cfg(test)]
#[path = "copies_tests.rs"]
mod tests;
