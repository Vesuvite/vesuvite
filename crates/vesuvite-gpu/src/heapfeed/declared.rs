//! What of the heap lists are declared to write, from their recording on.
//!
//! [`Lines::stamp`](super::lines::Lines::stamp) says it from a list's submission on, as the title's write-backs need it. Who takes bytes from title memory while lists are recorded needs it before: the list that writes them is not sent yet, or is the very one being recorded. So this errs the other way: a word counts if any byte of it is written, from the turn of the frame heaps before the one in which the reading list began, or by a list that still lives ([`Turns`]).
//!
//! What it cannot say: a list recorded later that runs before.

use std::cell::Cell;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::lines::{CHUNK, LINE, WORD, WORDS_AT, zeroes};
use super::turns::Turns;

pub(super) struct Declared {
    start: usize,
    len: usize,
    /// By line: the turn, and above it a bit for each word.
    words: Box<[AtomicU64]>,
    /// By chunk: the last turn all of it was declared in one write; that stands in no line.
    whole: Box<[AtomicU32]>,
}

/// The words `stamp` has of a turn that `counts`; no line has one of turn 0.
fn words_if(stamp: u64, counts: impl Fn(u32) -> bool) -> u16 {
    let turn = stamp as u32;
    if turn != 0 && counts(turn) { (stamp >> WORDS_AT) as u16 } else { 0 }
}

/// The words of the line at `line` that meet `[from, to)`, which meets the line.
pub(super) fn touched(line: usize, from: usize, to: usize) -> u16 {
    let (first, end) = ((from.max(line) - line) / WORD, (to.min(line + LINE) - line).div_ceil(WORD));
    u16::MAX >> (LINE / WORD - (end - first)) << first
}

impl Declared {
    pub(super) fn new(start: usize, len: usize) -> Self {
        Self { start, len, words: zeroes(len.div_ceil(LINE)), whole: zeroes(len.div_ceil(CHUNK)) }
    }

    /// The parts of `size` that meet `[from, to)`: their numbers and addresses.
    fn parts(&self, size: usize, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
        let numbers: Range<usize> = (from - self.start) / size..(to - self.start).div_ceil(size);
        let start = self.start;
        numbers.map(move |n| (n, start + n * size))
    }

    /// The list live as `by` is declared to write `[from, to)`, inside the heap and not empty.
    pub(super) fn write(&self, turns: &Turns, from: usize, to: usize, by: u64) {
        let turn = turns.written_by(by);
        // The older words of a line go with its memory, which the title gives out again only once their readers are done. They stay from the turn before, whose lists come late, and those of a list that lives.
        let known = Cell::new((0, false));
        let stays = |older: u32| {
            older + 1 >= turn || {
                if known.get().0 != older {
                    known.set((older, turns.writers_live(older)));
                }
                known.get().1
            }
        };
        for (chunk, at) in self.parts(CHUNK, from, to) {
            if from <= at && at + CHUNK <= to {
                self.whole[chunk].store(turn, Relaxed);
                continue;
            }
            for (line, at) in self.parts(LINE, from.max(at), to.min(at + CHUNK)) {
                let words = touched(at, from, to);
                // Other threads declare other words of it.
                let _ = self.words[line].try_update(Relaxed, Relaxed, |was| {
                    let now = u64::from(words | words_if(was, stays)) << WORDS_AT | u64::from(turn);
                    (now != was).then_some(now)
                });
            }
        }
    }

    /// Whether a word of `[from, to)` is declared, for the list live as `reader`; 0 for whoever reads now.
    pub(super) fn meets(&self, turns: &Turns, from: usize, to: usize, reader: u64) -> bool {
        let (from, to) = (from.max(self.start), to.min(self.start + self.len));
        if to <= from {
            return false;
        }
        let since = turns.since(reader);
        let counts = |turn: u32| turn >= since || turns.writers_live(turn);
        let whole = |of: u32| of != 0 && counts(of);
        self.parts(CHUNK, from, to).any(|(chunk, _)| whole(self.whole[chunk].load(Relaxed)))
            || self.parts(LINE, from, to).any(|(line, at)| {
                let stamp = self.words[line].load(Relaxed);
                (stamp >> WORDS_AT) as u16 & touched(at, from, to) != 0 && words_if(stamp, counts) != 0
            })
    }
}
