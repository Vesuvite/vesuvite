//! Which list has used the view heap's buffer copies, and which of them: a list that picks by index uses the whole set once, and again only after a copy joined it, gained its first view that writes, or a title copy went between.

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use crate::host::{FastMap, HeldCopySet};
use crate::shadow::Shadow;

/// The buffer copies the view heap's records name, by what a list does for each. Copies of no bytes are left out.
pub(super) struct SetCopies {
    /// Those a view that writes names.
    pub(super) uavs: Box<[Arc<Shadow>]>,
    pub(super) all_held: Arc<HeldCopySet>,
    pub(super) all_refresh: Box<[Arc<Shadow>]>,
    pub(super) uav_held: Arc<HeldCopySet>,
    pub(super) uav_refresh: Box<[Arc<Shadow>]>,
}

impl SetCopies {
    /// `named`: each copy once, and whether a view that writes names it.
    pub(super) fn of<'a>(named: impl Iterator<Item = (&'a Arc<Shadow>, bool)>) -> Self {
        let (written, read): (Vec<_>, Vec<_>) = named.filter(|(copy, _)| copy.span().1 > 0).partition(|&(_, uav)| uav);
        let split = |copies: Vec<(&Arc<Shadow>, bool)>| -> (Vec<Arc<Shadow>>, Vec<Arc<Shadow>>) { copies.into_iter().map(|(copy, _)| Arc::clone(copy)).partition(|copy| copy.only_held()) };
        let uavs = written.iter().map(|&(copy, _)| Arc::clone(copy)).collect();
        let ((uav_held, uav_refresh), (read_held, read_refresh)) = (split(written), split(read));
        let only_uavs = read_held.is_empty();
        let all_held = uav_held.iter().cloned().chain(read_held).collect();
        let uav_held = HeldCopySet::new(uav_held);
        Self {
            uavs,
            all_held: if only_uavs { Arc::clone(&uav_held) } else { HeldCopySet::new(all_held) },
            all_refresh: uav_refresh.iter().cloned().chain(read_refresh).collect(),
            uav_held,
            uav_refresh: uav_refresh.into(),
        }
    }
}

/// What a list still has to do for the set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Claim {
    /// The list did it already.
    Skip,
    /// Use every copy.
    Read,
    /// Use every copy, and declare those a view writes.
    Full,
    /// The list used every copy already, without a store: use and declare those a view writes.
    Stores,
}

pub(super) struct Marks {
    pub(super) generation: u64,
    /// By list id, the generation each used last, reading and storing; 0: never.
    lists: FastMap<u64, [u64; 2]>,
    /// The set as last read; none once it changed.
    pub(super) set: Option<Arc<SetCopies>>,
    /// Counts what ended a set, under the lock of the copies too.
    pub(super) version: u64,
}

/// The generation of no set ([`ListMarks::outdate`]).
const OLDER: u64 = u64::MAX;

/// One no set had before.
fn next_generation() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Relaxed) + 1
}

impl Marks {
    /// Notes that `list` does for the set what it still has to; and whether it had no entry before. A use that stores covers one that reads.
    pub(super) fn claim(&mut self, list: u64, stores: bool) -> (Claim, bool) {
        let generation = self.generation;
        let mut entered = false;
        let done = self.lists.entry(list).or_insert_with(|| {
            entered = true;
            [0; 2]
        });
        let [read, stored] = done.map(|done| done == generation);
        let claim = match (stores, read, stored) {
            (_, _, true) | (false, true, _) => Claim::Skip,
            (false, false, _) => Claim::Read,
            (true, true, _) => Claim::Stores,
            (true, false, _) => Claim::Full,
        };
        match claim {
            Claim::Skip => {}
            Claim::Read => done[0] = generation,
            Claim::Full | Claim::Stores => *done = [generation; 2],
        }
        (claim, entered)
    }
}

/// Its lock is a leaf.
pub(super) struct ListMarks {
    marks: Arc<Mutex<Marks>>,
    /// [`Marks::generation`], for a look with no lock.
    generation: AtomicU64,
}

/// Held by a list with an entry: takes it out as the list lets go of what it holds.
pub(super) struct Forget {
    marks: Weak<Mutex<Marks>>,
    list: u64,
}

impl Drop for Forget {
    fn drop(&mut self) {
        if let Some(marks) = self.marks.upgrade() {
            marks.lock().unwrap_or_else(|e| e.into_inner()).lists.remove(&self.list);
        }
    }
}

impl ListMarks {
    pub(super) fn new() -> Self {
        let generation = next_generation();
        Self { marks: Arc::new(Mutex::new(Marks { generation, lists: FastMap::default(), set: None, version: 0 })), generation: AtomicU64::new(generation) }
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, Marks> {
        self.marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn forget(&self, list: u64) -> Forget {
        Forget { marks: Arc::downgrade(&self.marks), list }
    }

    /// A copy joined the set or gained its first view that writes: every list uses it again.
    pub(super) fn renew(&self) {
        let mut marks = self.lock();
        marks.generation = next_generation();
        marks.set = None;
        marks.version += 1;
        // Release: whoever reads it finds the copy that joined.
        self.generation.store(marks.generation, Release);
    }

    /// A copy left the set or lost its last view that writes: nobody has anything to do again.
    pub(super) fn changed(&self) {
        let mut marks = self.lock();
        marks.set = None;
        marks.version += 1;
    }

    pub(super) fn stands(&self, generation: u64) -> bool {
        self.generation.load(Acquire) == generation
    }

    /// Whether `list`, not reset since, used the set with a store.
    pub(super) fn stored(&self, list: u64) -> bool {
        self.lock().lists.get(&list).is_some_and(|done| done[1] != 0)
    }

    /// What `list` did was for an older set; that it stored stays known.
    pub(super) fn outdate(&self, list: u64) {
        if let Some(done) = self.lock().lists.get_mut(&list) {
            done.iter_mut().filter(|generation| **generation != 0).for_each(|generation| *generation = OLDER);
        }
    }
}
