//! The queue of changed keys: a leaf. Whoever changes a state writes it, then notes its key here, under any lock. `CardRecords::work_off` (`record::links`) takes the keys inside lock C, oldest first.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};
use std::sync::{Mutex, MutexGuard};

use super::now::Key;

#[derive(Default)]
pub(super) struct Notes {
    keys: Mutex<VecDeque<Key>>,
    /// Keys ever noted: counted in the queue's lock, so the count of a note says its place in the queue.
    noted: AtomicU64,
    /// Of those, the ones every number listed under them was asked again for. Stored under lock C.
    done: AtomicU64,
}

impl Notes {
    fn keys(&self) -> MutexGuard<'_, VecDeque<Key>> {
        self.keys.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The state behind `key` is written. **Any thread, under any lock.**
    pub(super) fn note(&self, key: Key) {
        let mut keys = self.keys();
        keys.push_back(key);
        self.noted.fetch_add(1, Release);
    }

    pub(super) fn noted(&self) -> u64 {
        self.noted.load(Acquire)
    }

    /// Whoever sees a count here finds the work of that many keys in the numbers' words.
    pub(super) fn done(&self) -> u64 {
        self.done.load(Acquire)
    }

    /// Two loads: the keys noted whose work the numbers' words may not have yet.
    #[inline]
    pub(super) fn waiting(&self) -> u64 {
        // The done ones first: loaded after, they may count keys noted since the other load.
        let done = self.done();
        #[cfg(test)]
        super::record::links::stops::at(super::record::links::stops::Stop::BetweenCounts, None);
        self.noted() - done
    }

    /// The oldest key. Expects: lock C held until [`Self::finish`] counts it.
    pub(super) fn take(&self) -> Option<Key> {
        self.keys().pop_front()
    }

    /// `keys` more are worked off. Expects: lock C held.
    pub(super) fn finish(&self, keys: u64) {
        self.done.fetch_add(keys, Release);
    }
}
