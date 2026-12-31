//! One thread makes the block of memory that many lack.
//!
//! Upload memory is cut from a block of 32 MB; when it is full a new one is made, with the lock let go, as that is a driver call. Before, every thread that found it full made one: 16 loading threads made up to 16, one was used, and each of the others stayed in RAM until every list open at that moment had ended. Now the first of them makes it and the others wait for it.
//!
//! **Why a wait ends:** every caller once ran this making itself, with the same locks held as it waits with now. A lock is not taken twice by one thread, so a caller that held one the making takes would have locked itself out at each making. None does, whoever calls and whatever else it holds (a texture's own lock, the table of the title's textures, the submission's order). And who holds such a lock for a moment waits for nothing of the engine's: they are the backend's, a crate below that runs none of our code, and the list of users (`crate::uploadheld`), which calls nobody. The queue's own lock a waiter lets go. A making that failed or panicked lets its turn go, and the next who waits tries. **So a new making must take no lock that one of the callers holds.**
//!
//! **And if one does not:** who has waited [`PATIENCE`] times [`SLICE`] for the same maker says so as an error and makes a block of its own, as all did before; `overdue` counts it and is 0 in a sound run. Counted in slices, not by the clock: a process that is held for a minute has waited one of them. Who was outrun, so that [`MAKERS`] blocks came and were full again before it cut, gets a buffer of its own, of just its bytes, and takes no turn (`outrun`).
//!
//! **What is given back** (the full block) is let go after the lock and after the others were told: letting go takes the submission's lock.

use std::cell::Cell;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

/// 2 s for one making of 5 ms.
const SLICE: Duration = Duration::from_millis(50);
const PATIENCE: u32 = 40;
/// No piece in a block is over a quarter of it, so each block serves four threads at the least, and 16 threads cut there.
const MAKERS: u32 = 10;

static OVERDUE: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.upload", "block_overdue")
    .what("waits for an upload block given up because the thread that makes it had not come back: the waiter made one of its own");

/// What a cut lacks.
pub(crate) enum Lacks {
    /// A buffer of its own of so many bytes.
    Own(u64),
    /// Room in the block: a new one.
    Block,
}

/// The thread that makes a block now.
#[derive(Debug)]
pub(crate) struct Making {
    /// Its place among all makings, so that one that comes back late does not end another's turn.
    turn: u64,
    thread: String,
    since: Instant,
}

/// Whose time a wait takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who {
    /// Threads of ours no frame stands for: the storage workers and the texture thread.
    Loading,
    /// The list workers (`vesuvite-list-<i>`), who cut at a texture's first use.
    Lists,
    /// The title's threads, and any of ours that is not named above.
    Title,
    /// Whoever prepares a submission ([`submitting`]), a thread of the title's or of ours.
    Submission,
}

const WHO: usize = 4;
/// A wait over this of anyone but the loading threads is said: a frame may stand for it.
const LONG_WAIT: Duration = Duration::from_millis(10);

thread_local! {
    static SUBMITTING: Cell<bool> = const { Cell::new(false) };
}

/// This thread prepares a submission until this is dropped.
pub(crate) struct Submitting(bool);

pub(crate) fn submitting() -> Submitting {
    Submitting(SUBMITTING.replace(true))
}

impl Drop for Submitting {
    fn drop(&mut self) {
        SUBMITTING.set(self.0);
    }
}

impl Who {
    /// This thread. Its name is asked for, so only of one that waited.
    fn here() -> Who {
        if SUBMITTING.get() {
            return Who::Submission;
        }
        match std::thread::current().name() {
            Some(name) if name.starts_with("dstorage ") || name == "vesuvite-textures" => Who::Loading,
            Some(name) if name.starts_with("vsv-list-") => Who::Lists,
            _ => Who::Title,
        }
    }
}

/// This thread, for the log.
fn me() -> String {
    format!("{} ({})", std::thread::current().name().unwrap_or("a thread of the title's"), crate::os::current_tid())
}

/// What is under the lock.
pub(crate) trait Cuts: Default {
    /// Memory made for a [`Lacks`].
    type Made;
    type Cut;

    /// Who makes a block now.
    fn making(&mut self) -> &mut Option<Making>;
    /// `len` bytes from the block, or what must be made first; a block in `made` takes the place of the one that has no room. What is not used any more is handed back.
    fn cut(&mut self, len: u64, made: Option<Self::Made>) -> Result<(Self::Cut, Option<Self::Made>), Lacks>;
    /// All of a buffer made for one cut alone ([`Lacks::Own`]); none for a block.
    fn own(made: Self::Made) -> Option<Self::Cut>;
    /// A block no byte was cut from.
    fn unused(made: &Self::Made) -> bool;
}

/// Who waits for a block of one user's, and what came of it since the start.
pub(crate) struct Blocks {
    user: &'static str,
    told: Condvar,
    made: AtomicU64,
    unused: AtomicU64,
    waited: AtomicU64,
    /// By [`Who`].
    longest_us: [AtomicU64; WHO],
    /// Of all but the loading threads, over [`LONG_WAIT`].
    long: AtomicU64,
    overdue: AtomicU64,
    outrun: AtomicU64,
    turns: AtomicU64,
}

/// The making's turn is taken; let go when it panics.
struct Turn<'a, S: Cuts> {
    number: u64,
    blocks: &'a Blocks,
    lock: &'a Mutex<Option<S>>,
}

impl<'a, S: Cuts> Turn<'a, S> {
    /// The lock, with the turn free: what was made goes in before anyone else looks.
    fn ends(self) -> MutexGuard<'a, Option<S>> {
        let turn = std::mem::ManuallyDrop::new(self);
        turn.free()
    }

    fn free(&self) -> MutexGuard<'a, Option<S>> {
        let mut state = taken(self.lock);
        let making = state.get_or_insert_with(S::default).making();
        if making.as_ref().is_some_and(|m| m.turn == self.number) {
            *making = None;
        }
        self.blocks.told.notify_all();
        state
    }
}

impl<S: Cuts> Drop for Turn<'_, S> {
    /// The making panicked.
    fn drop(&mut self) {
        drop(self.free());
    }
}

fn taken<S>(lock: &Mutex<Option<S>>) -> MutexGuard<'_, Option<S>> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Blocks {
    pub(crate) const fn new(user: &'static str) -> Blocks {
        Blocks { user, told: Condvar::new(), made: AtomicU64::new(0), unused: AtomicU64::new(0), waited: AtomicU64::new(0), longest_us: [const { AtomicU64::new(0) }; WHO], long: AtomicU64::new(0), overdue: AtomicU64::new(0), outrun: AtomicU64::new(0), turns: AtomicU64::new(0) }
    }

    /// `len` bytes cut from what `lock` holds; `make` is called with no lock held. `Err(Some)`: a making's refusal; `Err(None)`: what was made still lacked room.
    #[track_caller]
    pub(crate) fn cut<S: Cuts, E>(&self, lock: &Mutex<Option<S>>, len: u64, make: impl Fn(Lacks) -> Result<S::Made, E>) -> Result<S::Cut, Option<E>> {
        self.cut_within(lock, len, make, [PATIENCE, MAKERS], |told, state, slice| told.wait_timeout(state, slice).unwrap_or_else(PoisonError::into_inner).0)
    }

    /// Waits at most `patience` slices for one maker and for `makers` of them. `wait`: one wait, of at most a slice; a test may stand in its own.
    #[track_caller]
    fn cut_within<'a, S: Cuts, E>(&self, lock: &'a Mutex<Option<S>>, len: u64, make: impl Fn(Lacks) -> Result<S::Made, E>, [patience, makers]: [u32; 2], wait: impl Fn(&Condvar, MutexGuard<'a, Option<S>>, Duration) -> MutexGuard<'a, Option<S>>) -> Result<S::Cut, Option<E>> {
        // Since when this thread waits, for which making, how many slices for that one, and for how many makings.
        let mut since: Option<Instant> = None;
        let (mut maker, mut slices, mut seen) = (None, 0, 0);
        let mut state = taken(lock);
        loop {
            let s = state.get_or_insert_with(S::default);
            match s.cut(len, None) {
                Ok((cut, _)) => {
                    drop(state);
                    self.waited_since(since);
                    return Ok(cut);
                }
                Err(Lacks::Own(bytes)) => {
                    drop(state);
                    return S::own(make(Lacks::Own(bytes)).map_err(Some)?).ok_or(None);
                }
                Err(Lacks::Block) => {}
            }
            if let Some(making) = s.making() {
                since.get_or_insert_with(Instant::now);
                if maker != Some(making.turn) {
                    (maker, slices, seen) = (Some(making.turn), 0, seen + 1);
                }
                if slices < patience && seen <= makers {
                    slices += 1;
                    state = wait(&self.told, state, SLICE);
                    continue;
                }
                if seen > makers {
                    let hits = self.outrun.fetch_add(1, Relaxed) + 1;
                    if should_warn_pow2(hits) {
                        tracing::warn!(user = self.user, makers, waiter = me(), bytes = len, hits, "upload memory: so many blocks came and were full before this thread cut from one; it gets a buffer of its own (said at each count that doubles)");
                    }
                    drop(state);
                    self.waited_since(since);
                    // Not a turn: that would be one more maker to all who wait, and they would be outrun by it.
                    return S::own(make(Lacks::Own(len)).map_err(Some)?).ok_or(None);
                }
                // The turn goes over to this thread: were the maker gone for good, a buffer of its own would leave the wait to every cut to come.
                self.overdue.fetch_add(1, Relaxed);
                let hits = OVERDUE.hit();
                tracing::error!(user = self.user, maker = making.thread, making_for_ms = making.since.elapsed().as_millis() as u64, waiter = me(), slices, hits, "upload memory: the thread that makes the next block has not come back; the waiter makes one of its own");
            }
            let number = self.turns.fetch_add(1, Relaxed) + 1;
            *s.making() = Some(Making { turn: number, thread: me(), since: Instant::now() });
            let turn = Turn { number, blocks: self, lock };
            drop(state);
            self.waited_since(since);
            let made = make(Lacks::Block);
            let mut state = turn.ends();
            let made = made.map_err(Some)?;
            self.made.fetch_add(1, Relaxed);
            let out = state.get_or_insert_with(S::default).cut(len, Some(made));
            drop(state);
            let (cut, back) = out.map_err(|_| None)?;
            if back.as_ref().is_some_and(S::unused) {
                self.unused.fetch_add(1, Relaxed);
            }
            return Ok(cut);
        }
    }

    #[track_caller]
    fn waited_since(&self, since: Option<Instant>) {
        let Some(since) = since else { return };
        let (waited, who) = (since.elapsed(), Who::here());
        self.waited.fetch_add(1, Relaxed);
        self.longest_us[who as usize].fetch_max(waited.as_micros() as u64, Relaxed);
        if waited > LONG_WAIT && who != Who::Loading {
            let hits = self.long.fetch_add(1, Relaxed) + 1;
            if should_warn_pow2(hits) {
                let role = crate::ccd::roles::known().get(&crate::os::current_tid()).copied();
                tracing::warn!(user = self.user, waited_ms = waited.as_millis() as u64, ?who, ?role, thread = me(), caller = %Location::caller(), hits, "upload memory: a thread a frame may stand for waited for another to make a block (said at each count that doubles)");
            }
        }
    }

    /// Since the start: blocks made, those of them given back unused (0 while `overdue` is), threads that waited for one, the longest of these waits by whose they were (by the clock), those over [`LONG_WAIT`] a frame may stand for, those given up ([`PATIENCE`]; 0 too), and threads that were outrun ([`MAKERS`]; a few at most).
    pub(crate) fn line(&self) -> String {
        let [made, unused, waited, long, overdue, outrun] = [&self.made, &self.unused, &self.waited, &self.long, &self.overdue, &self.outrun].map(|n| n.load(Relaxed));
        let [loading, lists, title, submission] = self.longest_us.each_ref().map(|n| n.load(Relaxed) as f64 / 1e3);
        format!("made={made} unused={unused} waited={waited} longest_ms[loading={loading:.1} lists={lists:.1} title={title:.1} submission={submission:.1}] over_10_ms={long} overdue={overdue} outrun={outrun}")
    }

    #[cfg(test)]
    fn counts(&self) -> [u64; 4] {
        [&self.made, &self.unused, &self.waited, &self.overdue].map(|n| n.load(Relaxed))
    }
}

#[cfg(test)]
#[path = "oneblock_tests.rs"]
mod tests;
