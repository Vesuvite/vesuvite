//! What takes up the final set, by kind of view, and the one warning of a run as it fills up.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::shared::CardRecords;
use super::slots::{Fill, NULL_SLOT, SLOTS, Slots};
use super::write::Kind;
use crate::descriptor::View;

const KINDS: [&str; 6] = ["constants", "raw", "structured", "typed", "images_read", "images_stored"];
const IMAGES: usize = 4;

/// By slot, the kind of view it shows, or showed last.
static SHOWS: [AtomicU8; SLOTS as usize] = [const { AtomicU8::new(0) }; SLOTS as usize];

fn note(slot: u32, kind: usize) {
    if let Some(shows) = SHOWS.get(slot as usize).filter(|_| slot != NULL_SLOT) {
        shows.store(kind as u8, Relaxed);
    }
}

/// `slot` is about to show the image of `view`.
pub(super) fn image(slot: u32, view: &View) {
    note(slot, IMAGES + usize::from(matches!(view, View::Unordered(..) | View::Placed(true, ..))));
}

/// `slot` is about to show the memory of `view`.
pub(super) fn memory(slot: u32, view: &View) {
    let kind = match Kind::of(view) {
        Kind::Constants => 0,
        Kind::Raw => 1,
        Kind::Structured => 2,
        Kind::Typed => 3,
    };
    note(slot, kind);
}

/// The set past three quarters.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Filling {
    pub(super) fill: Fill,
    pub(super) of: u32,
    /// By [`KINDS`]: slots in use, and idle ones that wait for the lists of their time.
    pub(super) kinds: [[u32; 2]; KINDS.len()],
}

/// The slots of a set of `of` that it is to stay under.
const fn limit(of: u32) -> u32 {
    of / 4 * 3
}

fn by_kind(slots: &Slots) -> [[u32; 2]; KINDS.len()] {
    let mut kinds = [[0; 2]; KINDS.len()];
    for (slot, in_use, width) in slots.out() {
        kinds[usize::from(SHOWS[slot as usize].load(Relaxed))][usize::from(!in_use)] += width;
    }
    kinds
}

impl Filling {
    #[cold]
    pub(super) fn say(&self) {
        let Fill { away, most_away } = self.fill;
        tracing::warn!(slots = away, most = most_away, of = self.of, limit = limit(self.of), in_use_and_idle = %self.said(), "final set: more than three quarters of its slots are taken (said once a run); once it is full, views show null until a slot comes free");
    }

    fn said(&self) -> String {
        let mut out = String::new();
        for (name, [in_use, idle]) in KINDS.iter().zip(self.kinds) {
            let _ = write!(out, "{}{name}={in_use}+{idle}", if out.is_empty() { "" } else { " " });
        }
        out
    }
}

impl CardRecords {
    /// Once: that more than three quarters of the set are taken as a submission looks, with what is in it then. Not by the most there ever was, in which a thread's whole hand of free slots counts for a moment.
    pub(super) fn filling(&self) -> Option<Filling> {
        if self.filling_said.load(Relaxed) {
            return None;
        }
        let (fill, of) = (self.slots.fill(), self.slots.count() as u32);
        if fill.away <= limit(of) || self.filling_said.swap(true, Relaxed) {
            return None;
        }
        Some(Filling { fill, of, kinds: by_kind(self.slots) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_warning_names_every_kind_and_the_limit_is_three_quarters() {
        assert_eq!((limit(393_216), limit(128)), (294_912, 96));
        let filling = Filling { fill: Fill { away: 100, most_away: 101 }, of: 128, kinds: [[1, 2], [3, 4], [5, 6], [8, 10], [9, 0], [0, 7]] };
        assert_eq!(filling.said(), "constants=1+2 raw=3+4 structured=5+6 typed=8+10 images_read=9+0 images_stored=0+7");
    }
}
