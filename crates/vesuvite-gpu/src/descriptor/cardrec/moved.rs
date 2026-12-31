//! Records of memory the card has nowhere, at another address than the title's, or at the title's for as long as the title has it ([`crate::fixed::may_go`]): found again when that answer changes.
//!
//! A writer notes the place **before** it asks for the address a second time ([`Unmoved::note`]), and what the place said until then stays noted as long as its record may. The mover tells its range ([`Unmoved::tell`]) after the answer changed, and the submit thread looks for the places in it later ([`Unmoved::take`]). A place noted after that look got the new answer to its second question.

use std::collections::{BTreeSet, HashMap};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, MutexGuard};

/// What a place's records say of memory: one entry a place.
#[derive(Clone, Copy)]
struct Of {
    /// The title address in the newest record. A place written with other memory since is looked at once more for nothing.
    at: u64,
    /// The address before that. Title memory may say it still: a writer notes the new one ahead of its record. It is forgotten only as the next writer notes, which has the place, so the last one's record stands.
    before: Option<u64>,
}

#[derive(Default)]
struct Noted {
    by_place: HashMap<u32, Of>,
    /// Both addresses of each place.
    by_address: BTreeSet<(u64, u32)>,
    /// Places whose memory was not at the title's address when they were written, and that address: what the counts at each submission look through, and take out where it holds no more ([`Unmoved::settled`]). The book above has every place whose memory may ever go.
    nowhere: HashMap<u32, u64>,
}

pub(super) struct Unmoved {
    /// A leaf: writers hold a place, and nothing is taken under it.
    noted: Mutex<Noted>,
    /// Ranges told and not looked at. A mover never waits: it runs under the locks of the title's buffers.
    ranges: Sender<(u64, u64)>,
    told: Mutex<Receiver<(u64, u64)>>,
}

impl Noted {
    /// The addresses of `place` that `gone` names are noted no more; what is left of the two stays.
    fn forget(&mut self, place: u32, gone: impl Fn(u64) -> bool) {
        // Told twice in one range, it is gone at the second look.
        let Some(Of { at, before }) = self.by_place.remove(&place) else { return };
        let mut left = Vec::new();
        for address in std::iter::once(at).chain(before) {
            if gone(address) {
                self.by_address.remove(&(address, place));
            } else {
                left.push(address);
            }
        }
        if let [at, ref before @ ..] = left[..] {
            self.by_place.insert(place, Of { at, before: before.first().copied() });
        }
    }
}

impl Default for Unmoved {
    fn default() -> Self {
        let (ranges, told) = channel();
        Self { noted: Mutex::default(), ranges, told: Mutex::new(told) }
    }
}

impl Unmoved {
    fn noted(&self) -> MutexGuard<'_, Noted> {
        self.noted.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The record at `place` will show memory at title address `at`, which may move or go. Expects: the place's writer, which stores the record after this call and before it lets the place go.
    pub(super) fn note(&self, place: u32, at: u64) {
        let mut noted = self.noted();
        let of = noted.by_place.entry(place).or_insert(Of { at, before: None });
        // The same once more says nothing of a record between: what is noted stays.
        if of.at != at {
            let stands = std::mem::replace(&mut of.at, at);
            if let Some(older) = of.before.replace(stands).filter(|&older| older != at) {
                noted.by_address.remove(&(older, place));
            }
        }
        noted.by_address.insert((at, place));
    }

    /// The place just noted got no final address. Expects: its writer.
    pub(super) fn nowhere(&self, place: u32, at: u64) {
        self.noted().nowhere.insert(place, at);
    }

    /// The record at `place` is one of a final address by now, or of no memory. Expects: whoever has the place, so that no writer says otherwise meanwhile.
    pub(super) fn settled(&self, place: u32) {
        self.noted().nowhere.remove(&place);
    }

    /// The places [`Self::nowhere`] was said of, with their title addresses.
    pub(super) fn all_nowhere(&self) -> Vec<(u32, u64)> {
        self.noted().nowhere.iter().map(|(&place, &at)| (place, at)).collect()
    }

    /// Where the card has `[start, end)` may have changed. **Any thread, under any lock: it waits for none.**
    pub(super) fn tell(&self, start: u64, end: u64) {
        self.ranges.send((start, end)).expect("the receiver lives as long");
    }

    /// The places in the ranges told since the last call, which are noted no more. A view lies in one range, so its first byte finds it.
    pub(super) fn take(&self) -> Vec<u32> {
        let told = self.told.lock().unwrap_or_else(|e| e.into_inner());
        let mut places = Vec::new();
        for (start, end) in told.try_iter() {
            let mut noted = self.noted();
            let first = places.len();
            places.extend(noted.by_address.range((start, 0)..(end.max(start), 0)).map(|&(_, place)| place));
            for &place in &places[first..] {
                noted.forget(place, |at| (start..end).contains(&at));
            }
            places.dedup();
        }
        places
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_stays_noted_until_the_writer_after_the_one_that_replaced_it() {
        let unmoved = Unmoved::default();
        let told = |at: u64| {
            unmoved.tell(at, at + 0x100);
            unmoved.take()
        };
        unmoved.note(1, 0x1000);
        unmoved.note(1, 0x2000);
        assert_eq!((told(0x1000), told(0x1000)), (vec![1], vec![]), "its record may name the old one still");
        assert_eq!((told(0x2000), told(0x2000)), (vec![1], vec![]));
        unmoved.note(1, 0x1000);
        unmoved.note(1, 0x2000);
        assert_eq!(told(0x2000), [1], "the new one goes ahead of the old");
        assert_eq!(told(0x1000), [1]);
        for at in [0x1000, 0x2000, 0x3000] {
            unmoved.note(1, at);
        }
        assert_eq!((told(0x1000), told(0x2000), told(0x3000)), (vec![], vec![1], vec![1]), "two writers ago");
        for at in [0x1000, 0x2000, 0x2000] {
            unmoved.note(1, at);
        }
        assert_eq!((told(0x1000), told(0x2000)), (vec![1], vec![1]), "one writer may note twice");
        unmoved.note(1, 0x1000);
        unmoved.note(1, 0x1000);
        unmoved.note(1, 0x1040);
        unmoved.tell(0x1000, 0x1100);
        assert!(unmoved.take().contains(&1), "both in one range");
        let noted = unmoved.noted();
        assert!(noted.by_place.is_empty() && noted.by_address.is_empty());
    }
}
