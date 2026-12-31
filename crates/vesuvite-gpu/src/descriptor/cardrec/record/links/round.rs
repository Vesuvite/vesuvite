//! The check that no view is lost: a few numbers and places after the uploads of a frame's first submission, round and round.
//!
//! A number whose answer is another than what it shows is only suspected at first: a state may be written and its key not noted yet. It is lost if that still holds [`SURE_FRAMES`] later. A place whose record, entry and number disagree is lost at once: every hold of C ends with them equal.

use vesuvite_core::faults::{FaultCounter, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{TAG, WORD_SLOT, WORD_TAG};

use super::*;
use crate::descriptor::cardrec::places::{For, Words};
use crate::descriptor::cardrec::report::{WAITING_REFUSED, WAITING_UNSENT};

/// Numbers asked, and places looked at, a frame.
const NUMBERS: u32 = 16;
const PLACES: u32 = 64;
/// Numbers passed over at most to find those that a place has.
const SCANNED: u32 = 256;
/// Places looked at for one number; the next round has the next ones.
const PLACES_OF_ONE: usize = 64;
/// Frames of the title a change may take from its state to its note.
const SURE_FRAMES: u64 = 8;
/// Frames after which an upload that is not queued is said to never come.
const LONG_FRAMES: u64 = 120;
const SUSPECTS: usize = 64;

/// A number seen with another answer than the one it shows.
struct Suspect {
    number: Number,
    life: u64,
    since: u64,
}

#[derive(Default)]
pub(super) struct Round {
    number: u32,
    laps: usize,
    place: u32,
    /// The last page of title memory seen to have a place that holds something.
    page: u64,
    suspects: Vec<Suspect>,
}

fn lost(what: &'static str, detail: &dyn std::fmt::Debug) {
    let count = report::LOST.hit();
    if should_warn_pow2(count) {
        tracing::error!(what, ?detail, count, "view records: a view is lost (counted; said at each count that doubles)");
    }
}

fn record_at(all: &CardRecords, place: Place) -> Words {
    read_words(all.places.handle(place))
}

fn stray(place: Place) {
    let count = report::STRAY.hit();
    if should_warn_pow2(count) {
        tracing::warn!(place, count, "view records: a record at an empty place (counted; said at each count that doubles)");
    }
}

fn waits_long(counter: &'static FaultCounter, frames: u64, hosted: &Hosted) {
    let count = counter.hit();
    if should_warn_pow2(count) {
        tracing::error!(texture = %hosted.said(), frames, refusals = hosted.refusals(), count, "view records: a view waits for an upload that does not come (counted; said at each count that doubles)");
    }
}

impl CardRecords {
    /// One frame's share. Expects: as [`CardRecords::work_off`], and called after it.
    pub(in crate::descriptor::cardrec) fn check_round(&self) {
        let mut hold = self.hold();
        hold.check_suspects();
        hold.check_numbers(self);
        hold.check_places(self);
    }
}

impl Links {
    /// Whether `number` shows what its question is answered now. Lists nothing, so a key the number is not listed under stays missing. Notes a wait that is long.
    pub(super) fn as_answered(&mut self, number: Number) -> bool {
        let node = &self.nodes[number.0 as usize];
        let mut list = |_| ();
        let mut look = Look::new(&mut list);
        let answer = now(&node.view, node.cell.as_ref(), &mut look);
        self.spent.extend(look.spent.drain(..).map(Spent::Cell));
        let (last, asks) = (node.last, self.numbers.word(number) & NOT_MADE != 0);
        match answer {
            Now::Show(image) => {
                let right = match last {
                    Last::Shown => self.shown.get(&self.slot(number)).is_some_and(|there| there.image.same_view(&image)) && !asks,
                    Last::NoSlot(id) => id == image.id(),
                    _ => false,
                };
                self.spent.push(Spent::Image(image));
                right
            }
            Now::Keep(hosted) => {
                let right = matches!(last, Last::Kept { texture, .. } if texture == TextureId::of(&hosted));
                let frames = |since: u64| crate::frame::current().saturating_sub(since);
                if let Last::Kept { texture, since, said: false } = last
                    && right
                    && frames(since) > LONG_FRAMES
                {
                    waits_long(if hosted.refusals() > 0 { &WAITING_REFUSED } else { &WAITING_UNSENT }, frames(since), &hosted);
                    self.nodes[number.0 as usize].last = Last::Kept { texture, since, said: true };
                }
                self.spent.push(Spent::Event(hosted));
                right
            }
            Now::NotMade => last == Last::NotMade && asks,
            Now::Gone(_) => matches!(last, Last::Gone(_)) && !asks,
        }
    }

    fn check_suspects(&mut self) {
        let frame = crate::frame::current();
        for i in (0..self.round.suspects.len()).rev() {
            let Suspect { number, life, since } = self.round.suspects[i];
            let there = self.node(number).is_some_and(|node| node.life == life);
            if there && !self.as_answered(number) {
                if frame < since + SURE_FRAMES {
                    continue;
                }
                let node = &self.nodes[number.0 as usize];
                lost("a number shows another image than its view", &(number, node.last, &node.view));
            }
            self.round.suspects.swap_remove(i);
        }
    }

    fn check_numbers(&mut self, all: &CardRecords) {
        let mut looked = 0;
        for _ in 0..SCANNED.min(self.numbers.made()) {
            if looked == NUMBERS {
                break;
            }
            if self.round.number >= self.numbers.made() {
                self.round.number = 0;
                self.round.laps += 1;
                report::NUMBERS_CHECKED.lap();
            }
            let number = Number(self.round.number);
            self.round.number += 1;
            let Some(node) = self.node(number) else { continue };
            looked += 1;
            let (places, life) = (node.places.len(), node.life);
            for k in 0..places.min(PLACES_OF_ONE) {
                let place = self.nodes[number.0 as usize].places[(self.round.laps * PLACES_OF_ONE + k) % places];
                self.check_record(number, place, read_words(all.places.handle(place)));
            }
            let right = self.as_answered(number);
            let seen = match self.nodes[number.0 as usize].last {
                Last::Kept { .. } => Some(&report::WAITED),
                Last::NotMade => Some(&report::NOT_MADE),
                Last::NoSlot(_) => Some(&report::NO_SLOT),
                Last::Shown | Last::Gone(_) => None,
            };
            if let Some(seen) = seen {
                seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if !right && self.round.suspects.len() < SUSPECTS && self.round.suspects.iter().all(|s| s.number != number) {
                self.round.suspects.push(Suspect { number, life, since: crate::frame::current() });
            }
        }
        report::NUMBERS_CHECKED.looked(looked);
    }

    fn lists_place(&self, number: Number, place: Place) -> bool {
        let at = self.at.get(&place);
        self.node(number).is_some_and(|node| at.and_then(|&at| node.places.get(at as usize)) == Some(&place))
    }

    fn check_record(&self, number: Number, place: Place, record: Words) {
        let right = record[WORD_SHAPE] & NUMBERED != 0 && record[WORD_SIZE] == number.0 && record[WORD_SLOT] == self.slot(number);
        if !right {
            lost("a place's record is not its number's", &(place, number, self.slot(number), record));
        }
    }

    fn check_places(&mut self, all: &CardRecords) {
        let mut looked = 0;
        for _ in 0..PLACES.min(all.places.sent()) {
            if self.round.place >= all.places.sent() {
                self.round.place = 0;
                report::PLACES_CHECKED.lap();
            }
            let place = self.round.place;
            self.round.place += 1;
            let page = all.places.handle(place) >> 12;
            if all.places.is_empty(place) {
                // Title memory nobody wrote may not be there: only a page with a place that holds something is read.
                if self.round.page == page && record_at(all, place)[WORD_TAG] == TAG && all.places.is_empty(place) {
                    stray(place);
                }
                continue;
            }
            self.round.page = page;
            // A place a writer has comes round again.
            let Some(busy) = all.places.try_take_for(place, For::Check) else { continue };
            let record = record_at(all, place);
            match busy.was() {
                Holds::Empty | Holds::Held(_) => continue,
                Holds::Buffer(slot) => {
                    if record[WORD_SLOT] & SLOT_MASK != slot {
                        lost("a buffer's record has another slot than its place", &(place, slot, record));
                    }
                }
                Holds::Number(number) => {
                    let number = Number(number);
                    if self.lists_place(number, place) {
                        self.check_record(number, place, record);
                    } else {
                        lost("a number does not list a place that has it", &(place, number, record));
                    }
                }
            }
            looked += 1;
        }
        report::PLACES_CHECKED.looked(looked);
    }
}
