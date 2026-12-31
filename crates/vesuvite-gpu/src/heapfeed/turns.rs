//! The turns of the title's frame heaps, and the lists that hold on to them.
//!
//! A turn's bytes are its own until the title fills the buffer anew, which it does once the lists of that turn are done. So a write of a list stands in a line of the heap for whoever reads that turn or the one behind it, and for everybody as long as the list that writes lives: open, waiting, or on the card (`crate::reclaim::HOST`). How many flips went by says neither: a list may run, on a worker or at its submission, well after the title's calls.

use std::cell::Cell;
use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Release}};
use std::sync::{Mutex, MutexGuard};

use crate::reclaim::HOST;

/// Turns told apart at most, for a list the title leaves open: the oldest ones are one from then on, whose lists meet each other's writes. That errs towards the fault, never towards old bytes.
const MOST: usize = 64;

/// A turn, or the oldest ones together, from `from` on.
struct Kept {
    from: u32,
    turn: u32,
    /// The first serial of a list that began in it.
    first: u64,
    /// The lists that said a write in it, by serial.
    writers: BTreeSet<u64>,
}

/// Counts flips alone, unlike the lines' own turn.
pub(super) struct Turns {
    now: AtomicU32,
    /// The first one kept: no writer of a turn before it lives.
    oldest: AtomicU32,
    /// Oldest first; the last is the turn of now.
    kept: Mutex<VecDeque<Kept>>,
}

impl Turns {
    pub(super) fn new() -> Self {
        let first = Kept { from: 1, turn: 1, first: 0, writers: BTreeSet::new() };
        Self { now: AtomicU32::new(1), oldest: AtomicU32::new(1), kept: Mutex::new(VecDeque::from([first])) }
    }

    /// A leaf but for the epoch's lock, which is one.
    fn kept(&self) -> MutexGuard<'_, VecDeque<Kept>> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The title's frame heaps flipped.
    pub(super) fn turned(&self) {
        let (oldest_live, last) = (HOST.frontier(), HOST.ticket([0; 3]).recording());
        let mut kept = self.kept();
        let next = self.now.load(Acquire) + 1;
        kept.push_back(Kept { from: next, turn: next, first: last + 1, writers: BTreeSet::new() });
        for old in kept.iter_mut().take_while(|old| old.turn + 1 < next) {
            old.writers.retain(|&writer| HOST.is_live(writer));
        }
        // Once each live list began behind the oldest turn, so did whoever writes in it.
        while kept.len() > 2 && kept[1].first <= oldest_live {
            kept.pop_front();
        }
        if kept.len() > MOST {
            let Kept { from, first, mut writers, .. } = kept.pop_front().expect("more than one");
            let next = &mut kept[0];
            (next.from, next.first) = (from, first);
            next.writers.append(&mut writers);
        }
        self.oldest.store(kept[0].from, Release);
        self.now.store(next, Release);
    }

    /// The turn of now, in which the list live as `by` (0: none) says that it writes. Before the write stands in any line, so that who finds it there finds the list.
    pub(super) fn written_by(&self, by: u64) -> u32 {
        thread_local! {
            /// The last one of the thread: a list says thousands.
            static LAST: Cell<(usize, u32, u64)> = const { Cell::new((0, 0, 0)) };
        }
        let now = self.now.load(Acquire);
        let one = (std::ptr::from_ref(self) as usize, now, by);
        if by == 0 || LAST.get() == one {
            return now;
        }
        let mut kept = self.kept();
        // The title may have flipped since: then it is a write of the newer turn.
        let newest = kept.back_mut().expect("the turn of now is kept");
        newest.writers.insert(by);
        let turn = newest.turn;
        drop(kept);
        LAST.set((one.0, turn, by));
        turn
    }

    /// The first turn whose writes the list live as `reader` may meet: the one before that in which it began. 0, a list that is not live, reads what is written now.
    pub(super) fn since(&self, reader: u64) -> u32 {
        let now = self.now.load(Acquire);
        let began = if reader == 0 { now } else { self.kept().iter().rev().find(|kept| kept.first <= reader).map_or(0, |kept| kept.from) };
        began.min(now).saturating_sub(1).max(1)
    }

    /// Whether a list that writes in `turn` lives.
    pub(super) fn writers_live(&self, turn: u32) -> bool {
        turn >= self.oldest.load(Acquire) && self.kept().iter().find(|kept| (kept.from..=kept.turn).contains(&turn)).is_some_and(|kept| kept.writers.iter().any(|&writer| HOST.is_live(writer)))
    }
}
