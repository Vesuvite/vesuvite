//! Ray structures that shaders pick from the view heap by an index nobody knows here: what they find in each one's memory when their list runs, and what that list holds of it.
//!
//! A slot shows a top level's memory at its card address. What is there when a list runs is the last build ahead of it, in the order the card runs them: of the batches before, of the lists before it in its own, or of its own before it picks. So each top level's memory notes where in that order its builds stand ([`Builds`]), and a list where it picks for the first time.
//!
//! The title sees one build at its address, and so does the card in ours, as long as the card address stays: the older build is there, and rays find that one. In memory nothing was built in yet the card faults, and says so nowhere else.

use std::sync::Weak;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::*;

static OLDER: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.rt", "picked_older_build")
    .what("top levels the view heap named, at a submission with a list that picks one there, that are built anew at the same card address only behind that pick: if it is picked, rays find the older build");
static UNBUILT: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.rt", "picked_before_built")
    .what("top levels the view heap named, at a submission with a list that picks one there, at a card address nothing is built at when that list runs, or what is built there nobody holds any more: if it is picked, the card faults");

static BATCHES: AtomicU64 = AtomicU64::new(0);

/// A point in the order the card runs what was sent: the batch, the list in it, and how many uses of structures that list had noted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct At {
    pub(super) batch: u64,
    pub(super) list: usize,
    pub(super) step: usize,
}

/// The next batch begins: its number. Under the submit lock.
pub(super) fn next_batch() -> u64 {
    BATCHES.fetch_add(1, Ordering::AcqRel) + 1
}

/// The builds of the lists sent so far in the memory of a top level.
#[derive(Default)]
pub(super) struct Builds {
    /// The last one of the batches before, and those of the last batch, in order.
    sent: Mutex<Vec<(At, Weak<Structure>)>>,
    /// The memory it stood in before, at the same card address: a larger one of the title's own room.
    grew_from: Mutex<Weak<AccelOwned>>,
}

impl Builds {
    fn sent_so_far(&self) -> std::sync::MutexGuard<'_, Vec<(At, Weak<Structure>)>> {
        self.sent.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn older(&self) -> std::sync::MutexGuard<'_, Weak<AccelOwned>> {
        self.grew_from.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn sent(&self, s: &Arc<Structure>, at: At) {
        if !s.top {
            return;
        }
        let mut sent = self.sent_so_far();
        if let Some(last) = sent.iter().rposition(|(before, _)| before.batch < at.batch) {
            sent.drain(..last);
        }
        sent.push((at, Arc::downgrade(s)));
    }

    /// A batch with a build here never ran: what is in the memory is not known any more.
    pub(super) fn unknown(&self) {
        self.sent_so_far().clear();
        *self.older() = Weak::new();
    }
}

/// `s` is recorded where `stood` stood.
pub(super) fn recorded_over(s: &Arc<Structure>, stood: &Arc<Structure>) {
    if s.top && stood.top && s.gpu == stood.gpu && !Arc::ptr_eq(&s.owned, &stood.owned) {
        *s.owned.memory.builds.older() = Arc::downgrade(&stood.owned);
    }
}

/// What a pick finds at a card address.
#[derive(Debug, PartialEq, Eq)]
enum Found {
    /// The build that stands there for all that was sent.
    Last,
    /// One before it: the last stands behind the pick, or is not sent yet.
    Older,
    Nothing,
    /// A build that ran and that nobody holds any more: what it names may be gone. Two lists that build in one memory and are sent the other way round leave the first one recorded there, and nothing but its list kept it.
    LetGo,
}

/// What a list that picks at `at` finds in `memory`, and the builds there it may read: that one, and those behind it, as a list may pick more than once.
fn found(memory: &Arc<AccelOwned>, at: At) -> (Found, Vec<Arc<Structure>>) {
    let (mut memory, mut late, mut builds) = (Arc::clone(memory), false, Vec::new());
    loop {
        if !memory.memory.is_lost() {
            for (sent, build) in memory.memory.builds.sent_so_far().iter().rev() {
                let held = build.upgrade();
                let there = held.is_some();
                builds.extend(held);
                if *sent < at {
                    let found = if late { Found::Older } else { Found::Last };
                    return (if there { found } else { Found::LetGo }, builds);
                }
                late = true;
            }
        }
        // Not in the arm: the guard would live as long as it.
        let older = memory.memory.builds.older().upgrade();
        let Some(older) = older else { return (Found::Nothing, builds) };
        late = true;
        memory = older;
    }
}

impl Top {
    /// Shaders of `list`, the `n`-th of the batch that is being sent, may pick it: the list holds its memory, and the builds there they may find with all these name. `named`: whether anything of the title's names it still; if not, what the card could reach is held and nothing is said.
    ///
    /// What is said can be wrong both ways, in cases nobody has seen. Too little: a view the title wrote over or ended behind the collection of the records, or one whose place was busy then, leaves the card with the slot before, which counts as not named. Too much: a structure that moved behind the collection, and one shown only by a view in a heap no shader sees, are said though the card does not find them.
    pub(crate) fn traced_as_built(&self, list: &HostList, n: usize, named: bool) {
        let Some(memory) = self.memory() else { return };
        let Some(step) = list.structures(|on| on.first_pick()) else { return };
        let (found, builds) = found(memory, At { batch: BATCHES.load(Ordering::Acquire), list: n, step });
        list.hold(Box::new((Arc::clone(memory), builds)));
        match found {
            _ if !named => {}
            Found::Last => {}
            Found::Older => {
                let count = OLDER.hit();
                if should_warn_pow2(count) {
                    tracing::info!(structure = ?self.handle(), list = list.id(), count, "host ray tracing: a list that picks its structure from the view heap goes ahead of the build of one the heap names; if it picks that one, its rays find the older build there (counted; said at counts that are a power of two)");
                }
            }
            Found::LetGo => {
                let count = UNBUILT.hit();
                if should_warn_pow2(count) {
                    tracing::error!(structure = ?self.handle(), list = list.id(), count, "host ray tracing: a list that picks its structure from the view heap goes while the heap names one whose build nobody holds any more; if it picks that one, the card may fault on what it names (counted; said at counts that are a power of two)");
                }
            }
            Found::Nothing => {
                let count = UNBUILT.hit();
                if should_warn_pow2(count) {
                    tracing::error!(structure = ?self.handle(), list = list.id(), count, "host ray tracing: a list that picks its structure from the view heap goes while the heap names one at an address nothing is built at yet; if it picks that one, the card faults (counted; said at counts that are a power of two)");
                }
            }
        }
    }
}
