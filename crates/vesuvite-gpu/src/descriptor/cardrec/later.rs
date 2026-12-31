//! View heap records whose memory the title released while lists may still pick them by index: the card keeps the old ones until those lists are done, as it does for places the title has freed ([`Holds::Held`]).
//!
//! A table has its records from the moment it was filled, but a pick reads the card's copy of the view heap as it is when the list runs, which may be long after the release. So title memory gets the null record at once, for tables filled from now on, and the place holds what the card has, its slot with it. With the lists of then over ([`Later::over`]) the place is written from the view that stands there, and the card gets that. The memory itself waits for both (`crate::shadow::leaving`).
//!
//! A list recorded after the release that runs before that finds the old record too, as the console's card reads memory the title has freed. A place the title writes meanwhile shows the new view at once, as ever; one that it frees stays held until it is given back.

use std::collections::{HashMap, VecDeque};

use super::*;
use crate::frame::Reached;
use crate::reclaim::EpochTicket;

struct Kept {
    ticket: EpochTicket,
    place: u32,
    key: u64,
    turn: u64,
}

/// The places kept for lists, in the order of their tickets.
#[derive(Default)]
pub(in crate::descriptor::cardrec) struct Later {
    kept: VecDeque<Kept>,
    /// By place, its newest turn: a place may be written and kept again while an older turn waits.
    turns: HashMap<u32, u64>,
    turn: u64,
}

impl Later {
    fn keep(&mut self, ticket: EpochTicket, place: u32, key: u64) {
        self.turn += 1;
        self.turns.insert(place, self.turn);
        self.kept.push_back(Kept { ticket, place, key, turn: self.turn });
    }

    /// Those whose lists are done.
    fn over(&mut self, reached: &Reached) -> Vec<Kept> {
        let mut over = Vec::new();
        while let Some(kept) = self.kept.pop_front_if(|kept| reached.covers(&kept.ticket)) {
            if self.turns.get(&kept.place) == Some(&kept.turn) {
                self.turns.remove(&kept.place);
                over.push(kept);
            }
        }
        over
    }
}

/// The key in the record at `handle`, if there is one.
fn key_at(handle: u64) -> Option<u64> {
    key_in(&read_words(handle))
}

impl CardRecords {
    /// Whether the card keeps `record`, at `place`, for lists that may pick it: one that shows memory, in the part of the view heap the card has. Not one of a piece: that goes only after the lists of its release.
    pub(super) fn picked_later(&self, place: u32, record: &Words) -> bool {
        let address = u64::from(record[WORD_ADDRESS + 1]) << 32 | u64::from(record[WORD_ADDRESS]);
        place < self.places.sent() && record[WORD_SIZE] != 0 && !names_no_slot(record) && HeapName::of(address) != HeapName::Pieces
    }

    /// The memory behind the record at the place `busy`, of the view `key`, was released: see the module.
    pub(super) fn keep_for_picks(&self, busy: PlaceBusy<'_>, handle: u64, key: u64, ticket: EpochTicket) {
        let place = busy.place();
        self.on_keep_for_picks(&busy);
        // An unsent record goes up all the same: it is read here, before the words change.
        let held = busy.hold(|number| unreachable!("number {number} is no memory"));
        store_view(handle, Record::null(key).words());
        self.later.lock().unwrap_or_else(|e| e.into_inner()).keep(ticket, place, key);
        drop(held);
    }

    /// Writes the places anew whose lists are done.
    pub(super) fn picks_over(&self, reached: &Reached) {
        let over = self.later.lock().unwrap_or_else(|e| e.into_inner()).over(reached);
        for Kept { place, key, .. } in over {
            let ready = self.ready_now(place);
            let busy = self.places.take_for(place, For::Later);
            let handle = self.places.handle(place);
            // Written again, or freed by the title, which clears the record.
            if !matches!(busy.was(), Holds::Held(_)) || key_at(handle) != Some(key) {
                continue;
            }
            let _writing = crate::tablefill::writing(handle, 32);
            match view_behind(key) {
                Some(behind) => self.put_behind(busy, handle, behind, key, ready.as_ref()),
                None => {
                    let dropped = self.on_picks_over_null(&busy);
                    let was = self.replace(busy, Written::Buffer(NULL_SLOT), || store_view(handle, Record::null(key).words()));
                    drop(dropped);
                    self.let_go(was);
                }
            }
        }
    }

    /// Whether any place is kept, of whatever memory: a range may be told a submission ahead of its memory's letting go, so memory that goes now may be what an older one names.
    pub(super) fn keeps_for_picks(&self) -> bool {
        !self.later.lock().unwrap_or_else(|e| e.into_inner()).kept.is_empty()
    }
}
