//! How many views showed the picture before of a streamed texture, and for how long, in every build.
//!
//! The title loads a texture's levels into another range and writes the view of that over the old one, in the texture's own place. As long as the copy into the new range's image is not on the card's queue, the view keeps the slot of the picture before (`Links::link`); the submission that sends the copy gives it its own. A table filled in between names the picture before for good, as nobody writes a filled table again: what is drawn with it shows the same levels from the old range.
//!
//! Costs a fill one look at a count that is 0 but for these moments.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use super::*;
use crate::descriptor::cardrec::numbers::NUMBERS;

/// The views kept now, by number, since which frame and when.
pub(super) type Since = FastMap<Number, (u64, Instant)>;

/// A bit for each number of [`Since`], for fills, which take no lock; and how many there are.
static BITS: [AtomicU64; NUMBERS / 64] = [const { AtomicU64::new(0) }; NUMBERS / 64];
static NOW: AtomicUsize = AtomicUsize::new(0);

/// Since the start: views kept; those that got their own picture, and those that went before; of the ones that got it the frames and microseconds together, and the most.
static VIEWS: AtomicU64 = AtomicU64::new(0);
static GOT: AtomicU64 = AtomicU64::new(0);
static WENT: AtomicU64 = AtomicU64::new(0);
static ALL_OF: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Tables of fills that named one, and how often they did.
static TABLES: AtomicU64 = AtomicU64::new(0);
static ENTRIES: AtomicU64 = AtomicU64::new(0);

/// Whether any view is kept now.
#[inline]
pub(in crate::descriptor::cardrec) fn any() -> bool {
    NOW.load(Relaxed) != 0
}

/// A table was filled that names the images of `numbers`, while a view was kept.
#[cold]
pub(in crate::descriptor::cardrec) fn filled(numbers: impl Iterator<Item = u32>) {
    let kept = |&number: &u32| BITS.get(number as usize / 64).is_some_and(|bits| bits.load(Relaxed) >> (number % 64) & 1 != 0);
    let entries = numbers.filter(kept).count() as u64;
    if entries != 0 {
        TABLES.fetch_add(1, Relaxed);
        ENTRIES.fetch_add(entries, Relaxed);
    }
}

/// For the report's line of the faults.
pub(in crate::descriptor::cardrec) fn line() -> String {
    let [views, got, went, tables, entries] = [&VIEWS, &GOT, &WENT, &TABLES, &ENTRIES].map(|n| n.load(Relaxed));
    let ([frames, us], [most_frames, most_us]) = (ALL_OF.each_ref().map(|n| n.load(Relaxed)), MOST.each_ref().map(|n| n.load(Relaxed)));
    let mean = |all: u64| all as f64 / got.max(1) as f64;
    format!(
        "picture_before[views={views} got_own={got} went={went} now={}; until_own: longest_frames={most_frames} longest_ms={:.1} mean_frames={:.2} mean_ms={:.2}; table_fills={tables} entries={entries}]",
        NOW.load(Relaxed),
        most_us as f64 / 1e3,
        mean(frames),
        mean(us) / 1e3,
    )
}

/// `[views, got, went, longest frames, table fills, entries]`.
#[cfg(test)]
pub(in crate::descriptor::cardrec) fn seen() -> [u64; 6] {
    [&VIEWS, &GOT, &WENT, &MOST[0], &TABLES, &ENTRIES].map(|n| n.load(Relaxed))
}

impl Links {
    /// `number` shows the picture of `old`, whose place it takes, until its own is on the card. If `old` waited for its own as well, the picture is from before that.
    pub(super) fn keeps_before(&mut self, number: Number, old: Number) {
        let since = self.kept.get(&old).copied().unwrap_or_else(|| (crate::frame::current(), Instant::now()));
        self.kept.insert(number, since);
        VIEWS.fetch_add(1, Relaxed);
        self.note_kept(number, true);
    }

    /// `number` shows its own picture, or (not `got`) is gone.
    #[inline]
    pub(super) fn kept_over(&mut self, number: Number, got: bool) {
        if self.kept.is_empty() {
            return;
        }
        let Some((frame, at)) = self.kept.remove(&number) else { return };
        self.note_kept(number, false);
        if !got {
            WENT.fetch_add(1, Relaxed);
            return;
        }
        GOT.fetch_add(1, Relaxed);
        for (n, took) in [crate::frame::current().saturating_sub(frame), at.elapsed().as_micros() as u64].into_iter().enumerate() {
            ALL_OF[n].fetch_add(took, Relaxed);
            MOST[n].fetch_max(took, Relaxed);
        }
    }

    fn note_kept(&self, number: Number, is: bool) {
        if let Some(bits) = BITS.get(number.0 as usize / 64) {
            let bit = 1 << (number.0 % 64);
            _ = if is { bits.fetch_or(bit, Relaxed) } else { bits.fetch_and(!bit, Relaxed) };
        }
        NOW.store(self.kept.len(), Relaxed);
    }
}
