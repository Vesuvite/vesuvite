//! Places of the view heap the title freed whose buffer copies stay for the lists that may still pick them: whether nothing else names a copy, so that a failed read of the title's memory behind it refuses no list ([`CardRecords::only_freed_slots_name`]).

use std::sync::Arc;

use super::{Buffers, CardRecords, State};
use crate::host::FastMap;
use crate::shadow::Shadow;

/// Under the lock of the copies it speaks of.
#[derive(Default)]
pub(super) struct Freed {
    /// By place that waits for its return to the title's pool, the copy it names.
    places: FastMap<u32, u64>,
    /// By copy, how many of those name it.
    by_copy: FastMap<u64, u32>,
}

impl Freed {
    fn wait(&mut self, place: u32, copy: u64) {
        if self.places.insert(place, copy).is_none() {
            *self.by_copy.entry(copy).or_insert(0) += 1;
        }
    }

    /// `place` waits no more; whether it did.
    fn over(&mut self, place: u32) -> bool {
        let Some(copy) = self.places.remove(&place) else { return false };
        let left = self.by_copy.get_mut(&copy).expect("a waiting place's copy is counted");
        *left -= 1;
        if *left == 0 {
            self.by_copy.remove(&copy);
        }
        true
    }
}

impl State {
    /// `place` was written or given back, which left nobody to name `last`.
    pub(super) fn shown_anew(&mut self, place: u32, last: Option<&Arc<Shadow>>) {
        let waited = self.freed.over(place);
        if let Some(copy) = last {
            copy.set_last_slot_freed(waited);
        }
    }

    #[cfg(test)]
    pub(super) fn assert_freed_consistent(&self) {
        let mut counts: FastMap<u64, u32> = FastMap::default();
        for (place, copy) in &self.freed.places {
            assert_eq!(self.by_place.get(place).map(|&(id, _)| id), Some(*copy), "a freed place {place} names another copy");
            *counts.entry(*copy).or_default() += 1;
        }
        assert_eq!(self.freed.by_copy, counts);
    }
}

impl Buffers {
    /// The title freed `place`, which keeps its copy until it is given back.
    pub(super) fn wait(&self, place: u32) {
        if place >= self.sent || !self.has(place) {
            return;
        }
        let mut state = self.lock();
        if let Some(&(copy, _)) = state.by_place.get(&place) {
            state.freed.wait(place, copy);
        }
    }

    /// Whether every place that names the copy `id` was freed; none if no place names it.
    pub(super) fn only_freed_name(&self, id: u64) -> Option<bool> {
        let state = self.lock();
        let named = state.unique.get(&id)?.places;
        Some(state.freed.by_copy.get(&id) == Some(&named))
    }
}

impl CardRecords {
    /// Whether no record of the view heap names `copy` but those the title freed: they wait for their return to its pool (`crate::slotfree`), or the last of them has gone back.
    pub(in crate::descriptor) fn only_freed_slots_name(&self, copy: &Shadow) -> bool {
        self.buffers.only_freed_name(copy.id()).unwrap_or_else(|| copy.last_slot_freed())
    }
}
