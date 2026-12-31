//! Binds of a piece's address after its piece was let go, by a list made or reset since: its bytes rest for older lists alone, so this one may read the next piece's. As the console's card reads memory the title has freed; counted, as we have no other sign of it.
//!
//! What such a bind gets: the buffer the space lies in, as any bind of its addresses, so the old piece's bytes until another is made there; nothing where the buffer is gone.
//!
//! A root view of a pipeline on records asks here itself ([`root_view`]): its address goes to the card as it is, with no buffer looked up. There the program is named too.
//!
//! **Not seen:** a view in a descriptor table, whose host slot is found again by its record with no look at the address (only its making is one); an address a list's draw state still has from a bind before; and one where another piece is by now.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::buffers::SLOTS;
use super::*;

/// Root views of pieces that were no more, by program and address, each said once; past [`MOST_NAMES`] they are only counted.
static NAMES: Mutex<BTreeSet<(String, u8, u64)>> = Mutex::new(BTreeSet::new());
const MOST_NAMES: usize = 256;

const fn counter(name: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Fault, "gpu.pieces", name)
}
static RESTING: FaultCounter = counter("stale_bind_resting").what("binds of a released piece by a list reset after the release, while its bytes were still there for older lists; views in tables are not seen");
static FREE: FaultCounter = counter("stale_bind_free").what("binds of a piece's address where none is any more: what is made there next is read instead; views in tables are not seen");

/// For the faults line of a run with records.
pub(crate) fn counters() -> [&'static FaultCounter; 2] {
    [&RESTING, &FREE]
}

/// Bits of a word of [`LIVE`].
const BITS: u64 = u64::BITS as u64;
/// By [`UNIT`] of the pieces' addresses: a live piece has it. Read at a bind without the table's lock.
static LIVE: [AtomicU64; SLOTS * (LARGE / UNIT / BITS) as usize] = [const { AtomicU64::new(0) }; SLOTS * (LARGE / UNIT / BITS) as usize];

/// The word and bit of `address`.
#[inline]
fn place(address: u64) -> (usize, u64) {
    let unit = address.wrapping_sub(RANGE[0].load(Relaxed)) / UNIT;
    ((unit / BITS) as usize, unit % BITS)
}

/// The piece `[address, address + len)` is live from now on, or no more; with the table locked.
pub(super) fn live(address: u64, len: u64, is: bool) {
    let ((mut word, mut bit), mut units) = (place(address), len / UNIT);
    while units > 0 {
        let n = units.min(BITS - bit);
        let mask = (u64::MAX >> (BITS - n)) << bit;
        let Some(live) = LIVE.get(word) else { return };
        if is { live.fetch_or(mask, Relaxed) } else { live.fetch_and(!mask, Relaxed) };
        (word, bit, units) = (word + 1, 0, units - n);
    }
}

/// `address`, one of the pieces', is asked for: counted if a list binds it that has no right to a piece's rest there.
#[inline]
pub(super) fn asked(address: u64) {
    let (word, bit) = place(address);
    if LIVE.get(word).is_some_and(|live| live.load(Relaxed) >> bit & 1 == 0) {
        stale(address, None);
    }
}

/// Root view `slot` of `program`, on records, is bound at `address`, any of the title's: as [`asked`], if it is one of the pieces'.
#[inline]
pub(crate) fn root_view(address: u64, program: &str, slot: u8) {
    if holds(address, 1) {
        let (word, bit) = place(address);
        if LIVE.get(word).is_some_and(|live| live.load(Relaxed) >> bit & 1 == 0) {
            stale(address, Some((program, slot)));
        }
    }
}

#[cold]
fn stale(address: u64, by: Option<(&str, u8)>) {
    // Only a run binds.
    let Some((list, recording, serial)) = crate::list::run_here() else { return };
    let released = state().as_ref().and_then(|s| s.rest_at(address));
    let (counter, now) = match released {
        // A list of before the release: the space rests for it.
        Some(last) if serial <= last => return,
        Some(_) => (&RESTING, "resting"),
        None => (&FREE, "free"),
    };
    let binds = counter.hit();
    let named = by.is_some_and(|(program, slot)| {
        let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        names.len() < MOST_NAMES && names.insert((program.to_owned(), slot, address))
    });
    if named || should_warn_pow2(binds) {
        let (program, slot) = by.unzip();
        tracing::warn!(program, root = slot, address = format_args!("{address:#x}"), now, list, recording, binds, "pieces: a list binds a piece the title let go of before the list was reset (counted; said at each count that doubles, and once a program and address on records)");
    }
}

/// The programs, root slots and addresses said by name.
#[cfg(test)]
pub(crate) fn names_said() -> Vec<(String, u8, u64)> {
    NAMES.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
}

/// The binds of a resting and of a free address so far.
#[cfg(test)]
pub(crate) fn stale_binds() -> [u64; 2] {
    counters().map(|counter| counter.get())
}
