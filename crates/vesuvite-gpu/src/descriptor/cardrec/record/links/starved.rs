//! Images that got no slot because the set was full: asked again as slots come free. Nothing else would ask, as nothing about the image changes.

use super::*;

impl Links {
    /// `number` has no slot for want of any: named, and it waits.
    pub(super) fn starves(&mut self, number: Number) {
        self.starved.insert(number.0);
        let Node { view, key, places, .. } = &self.nodes[number.0 as usize];
        crate::descriptor::cardrec::slots::full_for(view, *key, places.first().copied());
    }

    /// The set is full: ends what is due since the last submission, before a view gets null. Whether slots came free; the caller takes one, the others go to those who wait.
    pub(super) fn free_for_one(&mut self, all: &CardRecords) -> bool {
        let freed = all.outside.reached().map_or(0, |reached| self.free_due(all, &reached).1);
        all.more_free(freed.saturating_sub(1));
        freed != 0
    }

    /// `number` waits no more: it has a slot, needs none, or is gone.
    pub(super) fn fed(&mut self, number: Number) {
        if !self.starved.is_empty() {
            self.starved.remove(&number.0);
        }
    }
}

impl CardRecords {
    /// A slot for a view of `class`: from the set, or of those that are due by now. [`NULL_SLOT`] if there is none. Expects: lock C not held.
    pub(in crate::descriptor::cardrec) fn take_slot(&self, class: Class) -> u32 {
        let slot = self.outside.take(class);
        if slot != NULL_SLOT || !self.hold().free_for_one(self) {
            return slot;
        }
        self.outside.take(class)
    }

    /// Images that wait for a slot.
    pub(in crate::descriptor::cardrec) fn starved_images(&self) -> usize {
        self.hold().starved.len()
    }

    /// Asks again for images without a slot, `most` of them, until one gets none again. How many got theirs. At point 1, once slots were freed, ahead of the card's copy.
    pub(in crate::descriptor::cardrec) fn feed_images(&self, most: usize) -> usize {
        let mut fed = 0;
        while fed < most {
            let mut hold = self.hold();
            let mut touched = 0;
            while touched < TOUCHED && fed < most {
                let Some(number) = hold.starved.pop_first().map(Number) else { return fed };
                touched += hold.ask_again(self, number);
                if hold.starved.contains(&number.0) {
                    return fed;
                }
                fed += 1;
            }
        }
        fed
    }
}
