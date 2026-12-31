//! The title's streaming allocator takes memory back that something of ours lay in, while lists hold packets: counted for the report, with each kind's first case in the log.
//!
//! These releases come under the title's locks, wait for no list and are not queued ([`super::releases`]): a waiting packet that names what went finds nothing there. Whether one does name it is not looked at, so the count is the most that can have gone wrong. Top-level ray structures are counted beside the others of theirs (`crate::rt`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{any_waiting, pending};

/// What lay in the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lay {
    /// Placed views' textures (`crate::texevents`), in a chunk the title gives back.
    ViewedInChunk,
    /// The same, in a block or small page the allocator takes back.
    ViewedInBlock,
    /// Textures without an object of the title's (`crate::resource`).
    Placed,
    /// Buffers' pieces (`crate::pieces`).
    Pieces,
}

const NAMES: [&str; 4] = ["viewed_in_chunk", "viewed_in_block", "placed", "pieces"];

/// By [`Lay`]: the releases that met something, those of them while lists held packets, and what these met.
static COUNTS: [[AtomicU64; 3]; NAMES.len()] = [const { [const { AtomicU64::new(0) }; 3] }; NAMES.len()];
/// By [`Lay`], the releases while lists held packets since the start.
static EVER: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

/// The memory `[at, at + len)` went back with `met` things of the kind `lay` in it, whose end came with it. Waits for nothing; with no lock of ours held but the allocator's.
pub(crate) fn pager_released(lay: Lay, at: u64, len: u64, met: usize) {
    if met == 0 {
        return;
    }
    let [releases, held, things] = &COUNTS[lay as usize];
    releases.fetch_add(1, Relaxed);
    if !any_waiting() {
        return;
    }
    held.fetch_add(1, Relaxed);
    things.fetch_add(met as u64, Relaxed);
    let n = EVER[lay as usize].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let recordings: Vec<u64> = pending().iter().flat_map(|lists| lists.serials()).collect();
        tracing::warn!(
            what = NAMES[lay as usize],
            at = format_args!("{at:#x}"),
            len,
            met,
            n,
            ?recordings,
            "title releases: the pager took memory back with something of ours in it while lists held packets; one that names it finds nothing"
        );
    }
}

/// For the report's line, what was counted since the last call, each count through `per`.
pub(super) fn take_text(per: impl Fn(u64) -> f64) -> String {
    let kinds: Vec<String> = NAMES
        .iter()
        .zip(&COUNTS)
        .map(|(name, counts)| {
            let [releases, held, things] = counts.each_ref().map(|count| per(count.swap(0, Relaxed)));
            format!("{name}=[n={releases:.2},while_held={held:.2},things={things:.2}]")
        })
        .collect();
    format!("pager_released=[{}]", kinds.join(","))
}

/// What was counted since the last call, by kind: what `release` counts with no list that holds packets, then with one, which still holds them behind it. Only in a process of its own.
#[cfg(test)]
pub(crate) fn test_counted(mut release: impl FnMut()) -> [Vec<(&'static str, [u64; 3])>; 2] {
    let taken = || {
        let counts = NAMES.iter().zip(&COUNTS).map(|(&name, counts)| (name, counts.each_ref().map(|count| count.swap(0, Relaxed))));
        counts.filter(|(_, counts)| *counts != [0; 3]).collect()
    };
    release();
    let free = taken();
    let list = crate::test_child::WaitingList::new();
    release();
    assert!(list.waits(), "a release waits for no list");
    [free, taken()]
}
