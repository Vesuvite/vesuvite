//! Buffer views that got no slot because the set was full, written again as slots come free. A bind of a table asks for them itself (`at_bind::slot_at_bind`), a pick by index cannot.

use std::collections::BTreeSet;

use super::*;

#[derive(Default)]
pub(in crate::descriptor::cardrec) struct Starved {
    /// Those of one slot and those of two, by [`Class`]: where no pair is left a single one may be. An entry is stale once its place was written again.
    places: [BTreeSet<u32>; 2],
    /// Slots that came free and no view was asked for yet.
    free: usize,
}

impl CardRecords {
    /// The view at the place `place` gets no slot for want of any: named, and its place waits.
    pub(super) fn starves(&self, place: u32, view: &View, class: Class, key: u64) {
        self.starved().places[class as usize].insert(place);
        super::super::slots::full_for(view, key, Some(place));
    }

    fn starved(&self) -> std::sync::MutexGuard<'_, Starved> {
        self.starved.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Views that wait for a slot: images, and the places of buffers.
    pub(in crate::descriptor::cardrec) fn slots_waiting(&self) -> [usize; 2] {
        [self.starved_images(), self.starved().places.iter().map(BTreeSet::len).sum()]
    }

    /// `slots` came free beside a submission: the next one asks for them. Under any lock.
    pub(in crate::descriptor::cardrec) fn more_free(&self, slots: usize) {
        self.starved().free += slots;
    }

    /// Point 1 freed `freed` slots: for as many, those left over from earlier ones with them, views without one are asked again, the images first and [`FED`] at most. Each kind stops at the first that gets none.
    pub(in crate::descriptor::cardrec) fn feed(&self, freed: usize) {
        // Taken out: what the tries below free beside it adds up anew.
        let free = freed + std::mem::take(&mut self.starved().free);
        if free == 0 {
            return;
        }
        let most = free.min(FED);
        let mut fed = self.feed_images(most);
        for class in [Class::Single, Class::Pair] {
            fed += self.feed_buffers(class, most - fed);
        }
        // Fewer than asked for: nobody waits any more, or nothing fits.
        if fed == most {
            self.starved().free += free - fed;
        }
    }

    /// Asks buffer views of `class` again, `most` of them. How many got their slot.
    fn feed_buffers(&self, class: Class, most: usize) -> usize {
        let mut fed = 0;
        while fed < most {
            let Some(place) = self.starved().places[class as usize].pop_first() else { break };
            let ready = self.ready_now(place);
            let busy = self.places.take_for(place, For::Later);
            // Written again since, freed, or its context's heap ended.
            if !matches!(busy.was(), Holds::Buffer(NULL_SLOT)) {
                continue;
            }
            let handle = self.places.handle(place);
            let record = read_words(handle);
            let Some((key, behind)) = key_in(&record).filter(|_| names_no_slot(&record)).and_then(|key| Some((key, view_behind(key)?))) else { continue };
            {
                let _writing = crate::tablefill::writing(handle, 32);
                self.put_behind(busy, handle, behind, key, ready.as_ref());
            }
            if self.starved().places[class as usize].contains(&place) {
                break;
            }
            fed += 1;
        }
        fed
    }
}

/// Views asked again in a submission: a slot's write costs a few hundred ns.
const FED: usize = 64;
