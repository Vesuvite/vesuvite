//! What the title's calls change and a list's packets look up only when they run: each packet gets the answer that stood at its call, with no list made to run ahead of the change.
//!
//! Every change has a number, raised under its table's lock. A stream carries the number its packets were recorded at ([`Epoch`](crate::packets::kinds::Epoch)), and a table keeps what a change replaced until the lists that held packets then have run them.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::work::{PendingLists, pending};

#[cfg(test)]
#[path = "asof_tests.rs"]
mod tests;

/// The number of the last change of any [`Answers`].
static NUMBER: AtomicU64 = AtomicU64::new(0);

/// The number a packet appended now is recorded at: every change whose call returned before is in it.
#[inline]
pub(crate) fn number() -> u64 {
    NUMBER.load(Ordering::Acquire)
}

/// A number of its own with no change: packets appended from now on are recorded at it or a later one ([`super::numbered_apart`]).
pub(super) fn apart() -> u64 {
    NUMBER.fetch_add(1, Ordering::AcqRel) + 1
}

/// The number of a change that no [`Answers`] keeps: packets recorded at it or later came after it.
pub(super) fn raised() -> u64 {
    NUMBER.fetch_add(1, Ordering::AcqRel) + 1
}

/// Old answers a table keeps before [`Answers::full`] asks for the lists to run: an open list the title leaves alone would keep every change since.
const MOST_KEPT: usize = 1024;

/// A change that lists with packets from before it may still ask behind.
struct Change<K, V> {
    number: u64,
    /// What stood at each key it changed; none: nothing.
    was: Vec<(K, Option<V>)>,
    lists: PendingLists,
}

struct Table<K, V> {
    now: BTreeMap<K, V>,
    /// By number.
    changes: VecDeque<Change<K, V>>,
    /// The old answers in `changes`.
    kept: usize,
    counts: Counts,
}

/// What an [`Answers`] did since its last [`Answers::take_counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) changes: u64,
    /// Of `changes`, those made while lists held packets: what they replaced was kept.
    pub(crate) while_held: u64,
    /// The old answers kept now, and the most at once.
    pub(crate) kept: u64,
    pub(crate) most: u64,
    /// Lookups of packets answered with what a later change replaced.
    pub(crate) old: u64,
    /// Of `old`, those that found nothing where something stands now.
    pub(crate) early: u64,
}

/// A table that the title's calls change and packets ask, by title address or the like.
pub(crate) struct Answers<K, V>(Mutex<Table<K, V>>);

impl<K: Ord + Copy, V: Clone> Answers<K, V> {
    pub(crate) const fn new() -> Self {
        let counts = Counts { changes: 0, while_held: 0, kept: 0, most: 0, old: 0, early: 0 };
        Self(Mutex::new(Table { now: BTreeMap::new(), changes: VecDeque::new(), kept: 0, counts }))
    }

    fn table(&self) -> MutexGuard<'_, Table<K, V>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `value` stands at each of `keys` from here on.
    pub(crate) fn insert(&self, keys: &[K], value: &V) {
        if !keys.is_empty() {
            let gone = self.table().change(|now| keys.iter().map(|&key| (key, now.insert(key, value.clone()))).collect());
            drop(gone);
        }
    }

    /// Nothing stands in `range` from here on.
    pub(crate) fn remove(&self, range: Range<K>) {
        let mut table = self.table();
        let keys: Vec<K> = table.now.range(range).map(|(&key, _)| key).collect();
        if keys.is_empty() {
            return;
        }
        let gone = table.change(|now| keys.into_iter().map(|key| (key, now.remove(&key))).collect());
        drop(table);
        drop(gone);
    }

    /// What stood at `key` for a packet recorded at `number`.
    pub(crate) fn at(&self, key: K, number: u64) -> Option<V> {
        let mut table = self.table();
        let first = table.changes.partition_point(|change| change.number <= number);
        let mut later = table.changes.range(first..).flat_map(|change| &change.was);
        let Some(old) = later.find(|(at, _)| *at == key).map(|(_, old)| old.clone()) else { return table.now.get(&key).cloned() };
        table.counts.old += 1;
        table.counts.early += u64::from(old.is_none() && table.now.contains_key(&key));
        old
    }

    /// Whether so much is kept that the lists should run before the next change ([`super::settle_all`]): after that, nothing from before it is.
    pub(crate) fn full(&self) -> bool {
        let mut table = self.table();
        if table.kept < MOST_KEPT {
            return false;
        }
        let gone = table.over();
        let full = table.kept >= MOST_KEPT;
        drop(table);
        drop(gone);
        full
    }

    /// Lets go of every old answer; the number from which on packets still get theirs.
    pub(crate) fn forget(&self) -> u64 {
        let mut table = self.table();
        table.kept = 0;
        let gone = std::mem::take(&mut table.changes);
        let number = number();
        drop(table);
        drop(gone);
        number
    }

    /// Lets go of what no list can ask for any more, and gives the counts since the last call.
    pub(crate) fn take_counts(&self) -> Counts {
        let mut table = self.table();
        let gone = table.over();
        let kept = table.kept as u64;
        let counts = std::mem::replace(&mut table.counts, Counts { most: kept, ..Counts::default() });
        drop(table);
        drop(gone);
        Counts { kept, ..counts }
    }

    #[cfg(test)]
    pub(crate) fn now(&self, key: K) -> Option<V> {
        self.table().now.get(&key).cloned()
    }
}

/// Values a table let go of, to be dropped once it is unlocked: a value's end may take locks of the host's.
type Gone<K, V> = Vec<(K, Option<V>)>;

impl<K: Ord + Copy, V> Table<K, V> {
    /// Changes the answers with `change`, which gives what stood at each key it changed.
    #[must_use]
    fn change(&mut self, change: impl FnOnce(&mut BTreeMap<K, V>) -> Gone<K, V>) -> Gone<K, V> {
        let number = raised();
        let lists = pending();
        let was = change(&mut self.now);
        let mut gone = self.over();
        self.counts.changes += 1;
        match lists {
            Some(lists) => {
                self.counts.while_held += 1;
                self.kept += was.len();
                self.counts.most = self.counts.most.max(self.kept as u64);
                self.changes.push_back(Change { number, was, lists });
            }
            None => gone.extend(was),
        }
        gone
    }

    /// Takes out the changes whose lists have run.
    #[must_use]
    fn over(&mut self) -> Gone<K, V> {
        if self.changes.is_empty() {
            return Vec::new();
        }
        let (over, kept): (VecDeque<_>, _) = std::mem::take(&mut self.changes).into_iter().partition(|change| change.lists.done());
        self.changes = kept;
        let gone: Gone<K, V> = over.into_iter().flat_map(|change| change.was).collect();
        self.kept -= gone.len();
        gone
    }
}
