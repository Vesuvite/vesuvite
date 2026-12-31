//! The numbers of images and ray structures, and the slot each shows at the moment.
//!
//! [`Numbers`] lives in lock C, so `&mut` of it is the proof that the caller holds it. The fill hook reads [`moment`] without any lock.
//!
//! After each call a number holds one use of the slot in its word, until its last place is gone ([`Numbers::end`]).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_core::invariant_failed;
use vesuvite_gpu_abi::view_record::SLOT_MASK;

use super::slots::{Leaving, NULL_SLOT, Slots, Unused};

#[cfg(test)]
#[path = "numbers_tests.rs"]
mod numbers_tests;

/// Numbers there are, with [`NULL_NUMBER`].
pub(crate) const NUMBERS: usize = 1 << 17;
/// Shows slot 0 for ever. What a full table hands out, and what records carry that no number is made for (`Linked::NULL`).
pub(crate) const NULL_NUMBER: Number = Number(0);
/// In a number's word: its image is not made yet, a fill that needs it asks.
pub(crate) const NOT_MADE: u32 = 1 << 31;
/// Frames of the title between an image's last view and the end of its memory (`g_frame_render_counter + 2`).
const LEAVING_FRAMES: u64 = 2;

/// Per number, the slot of the moment and [`NOT_MADE`]. Written under C only. Readers take no lock: a word is whole, and the slot before and the one after are both kept by the ticket of the list that is being filled.
static SLOT: [AtomicU32; NUMBERS] = [const { AtomicU32::new(0) }; NUMBERS];

const _: () = assert!(SLOT_MASK & NOT_MADE == 0);

/// The number of a view of an image or ray structure: word 2 of its record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Number(pub(crate) u32);

/// What a number is at (`step2-spec.md` 3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    Free,
    /// Nothing to show yet: slot 0.
    Waiting,
    Shown,
    /// Its image is gone. Still shows it, until the wait begun as `turn` is over.
    Leaving { turn: u32 },
    /// The wait is over, the question is asked again.
    Left,
    /// Its last place is gone. Its word stays for the lists that copied the record, and nothing moves it any more.
    Dropped,
}

/// The slot number `number` shows at the moment, and [`NOT_MADE`], from the words of its [`Numbers`]. **any**, no lock.
#[inline]
pub(crate) fn moment(words: &[AtomicU32], number: u32) -> u32 {
    match words.get(number as usize) {
        // Acquire: whoever reads a slot here also sees what was written before it was shown.
        Some(word) => word.load(Acquire),
        None => {
            invariant_failed!("gpu.cardrec", "number_unknown", "number {number} of a record is past the end");
            NULL_SLOT
        }
    }
}

/// The count of views that got [`NULL_NUMBER`] because all numbers are used.
pub(crate) fn full() -> &'static FaultCounter {
    static FULL: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "numbers_full").what("image views shown null: no number left");
    &FULL
}

/// Every number and what it is at. Lives in lock C: one for the process.
pub(crate) struct Numbers {
    words: &'static [AtomicU32],
    /// By number, the title's address of the ray structure its view names; 0 of an image. Written under C as the number is given out, before any record says it; read without a lock by whoever found the number in a record.
    structures: &'static [AtomicU64],
    /// Of the numbers ever given out, by number; the ones behind them are free.
    states: Vec<State>,
    free: Vec<Number>,
    turns: u32,
}

impl Numbers {
    /// Over the words the fill hook reads.
    pub(crate) fn new() -> Self {
        Self::over(&SLOT)
    }

    pub(super) fn over(words: &'static [AtomicU32]) -> Self {
        let structures = Vec::leak(words.iter().map(|_| AtomicU64::new(0)).collect());
        Self { words, structures, states: vec![State::Free], free: Vec::new(), turns: 0 }
    }

    /// The title's addresses of ray structures by number.
    pub(super) fn structures(&self) -> &'static [AtomicU64] {
        self.structures
    }

    /// `number`, just made, is of a view of the ray structure at `title`, or of an image (0). **C**
    pub(crate) fn names(&mut self, number: Number, title: u64) {
        // Release: whoever finds the number in a record finds this. A list that found it in its last life is done: that was its ticket.
        self.structures[number.0 as usize].store(title, Release);
    }

    /// The words [`moment`] reads.
    pub(super) fn words(&self) -> &'static [AtomicU32] {
        self.words
    }

    /// A new number, Waiting; [`NULL_NUMBER`] if none is left (said, counted). **C**
    pub(crate) fn make(&mut self) -> Number {
        if let Some(number) = self.free.pop() {
            self.states[number.0 as usize] = State::Waiting;
            return number;
        }
        if self.states.len() == self.words.len() {
            let count = full().hit();
            if should_warn_pow2(count) {
                tracing::error!(count, "image views: no number left, the view shows null (counted; said at each count that doubles)");
            }
            return NULL_NUMBER;
        }
        self.states.push(State::Waiting);
        Number(self.states.len() as u32 - 1)
    }

    /// `Show`: `number` shows `slot`, whose one use passes from the caller to it; what it showed is let go. **C**
    pub(crate) fn show(&mut self, number: Number, slot: u32, slots: &Slots) {
        if self.live(number) {
            self.set(number, if slot == NULL_SLOT { State::Waiting } else { State::Shown }, slot, slots);
        } else {
            slots.let_go(slot);
        }
    }

    /// `Keep`: what it shows stays, and a wait to end it is off. **C**
    pub(crate) fn keep(&mut self, number: Number) {
        self.stay(number, 0);
    }

    /// `NotMade`: as [`Self::keep`], and the next fill that needs it asks. **C**
    pub(crate) fn not_made(&mut self, number: Number) {
        self.stay(number, NOT_MADE);
    }

    /// `Gone`, at the title's `frame`: what it shows stays for the title's frames and a ticket, then [`super::slots::FreeQueue::left`] has the question asked again, and this same answer ends it. **C**
    pub(crate) fn gone(&mut self, number: Number, frame: u64, slots: &Slots) {
        if !self.live(number) {
            return;
        }
        match self.states[number.0 as usize] {
            State::Leaving { .. } => {}
            State::Shown => {
                self.turns = self.turns.wrapping_add(1);
                let turn = self.turns;
                self.stay(number, 0);
                self.states[number.0 as usize] = State::Leaving { turn };
                slots.note_leaving(Leaving { number, turn, from: frame.saturating_add(LEAVING_FRAMES) });
            }
            _ => self.set(number, State::Waiting, NULL_SLOT, slots),
        }
    }

    /// Its last place is overwritten or given back. The caller takes it out of every key's list in the same hold; the word stays until its ticket. **C**
    pub(crate) fn end(&mut self, number: Number, slots: &Slots) {
        if !self.live(number) {
            return;
        }
        self.states[number.0 as usize] = State::Dropped;
        // The number first: `free` puts its word to 0 before the slot in it can be anyone's.
        slots.note(Unused::Number(number));
        slots.let_go(self.words[number.0 as usize].load(Relaxed) & SLOT_MASK);
    }

    /// [`moment`] of `number`. **C**
    pub(crate) fn word(&self, number: Number) -> u32 {
        self.words[number.0 as usize].load(Relaxed)
    }

    /// The numbers ever given out, the free ones among them, are below this. **C**
    pub(crate) fn made(&self) -> u32 {
        self.states.len() as u32
    }

    /// What `number` is at. **C**
    pub(crate) fn state(&self, number: Number) -> State {
        self.states.get(number.0 as usize).copied().unwrap_or(State::Free)
    }

    /// Whether the wait of `turn` was still on; the number is [`State::Left`] then.
    pub(super) fn wait_over(&mut self, number: Number, turn: u32) -> bool {
        let state = &mut self.states[number.0 as usize];
        let on = *state == State::Leaving { turn };
        if on {
            *state = State::Left;
        }
        on
    }

    /// The ticket of a dropped number is reached.
    pub(super) fn free(&mut self, number: Number) {
        self.words[number.0 as usize].store(NULL_SLOT, Release);
        self.states[number.0 as usize] = State::Free;
        self.free.push(number);
    }

    /// Whether an answer may still move `number`. The null number takes every answer and shows nothing.
    fn live(&self, number: Number) -> bool {
        if number == NULL_NUMBER {
            return false;
        }
        let state = self.state(number);
        let live = !matches!(state, State::Free | State::Dropped);
        if !live {
            invariant_failed!("gpu.cardrec", "number_not_live", "{number:?} is {state:?} and was given an answer");
        }
        live
    }

    /// The same slot, with `asks` in the word.
    fn stay(&mut self, number: Number, asks: u32) {
        if !self.live(number) {
            return;
        }
        let word = &self.words[number.0 as usize];
        // Only C writes words, so the load and the store are one step.
        let slot = word.load(Relaxed) & SLOT_MASK;
        word.store(slot | asks, Release);
        self.states[number.0 as usize] = if slot == NULL_SLOT { State::Waiting } else { State::Shown };
    }

    fn set(&mut self, number: Number, state: State, slot: u32, slots: &Slots) {
        self.states[number.0 as usize] = state;
        // The word first, then the old slot: once it waits for a ticket no fill can find it here. Release: the slot's bytes were written before.
        let old = self.words[number.0 as usize].swap(slot, Release);
        slots.let_go(old & SLOT_MASK);
    }
}
