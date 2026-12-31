//! Upload memory held now, its peak and who holds it: a warning when it is much, and the end of a run that finished submissions no longer relieve.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_gpu_abi::{HostBackend, MemoryPool};

use crate::host::{BufferHeld, OwnedBuffer};

/// Healthy runs were seen at up to 912 MB while loading, and uploads waiting for a blocked recorder have no limit of their own.
const WARN: u64 = 1 << 30;
/// Over this once the card finished [`OVER_MOST`] more submissions the run ends: what waited for a submission is gone by then.
const END: u64 = 4 << 30;
/// About three frames, as many as lie between a submission and its end on the card.
const OVER_MOST: u32 = 32;
const NAMED: usize = 4;

static PEAK: AtomicU64 = AtomicU64::new(0);
/// The most since the last line.
static MOST_SINCE: AtomicU64 = AtomicU64::new(0);
static WATCH: Mutex<Watch> = Mutex::new(Watch { warned: false, seen: 0, over: 0 });
static USERS: Mutex<Users> = Mutex::new(Users { live: Vec::new(), look_at: 64 });

/// The upload buffers handed to a user, forgotten once the user let go of them.
struct Users {
    live: Vec<(&'static str, u64, BufferHeld)>,
    look_at: usize,
}

impl Users {
    fn add(&mut self, user: &'static str, bytes: u64, buffer: BufferHeld) {
        if self.live.len() >= self.look_at {
            self.live.retain(|(.., b)| b.held());
            self.look_at = (self.live.len() * 2).max(64);
        }
        self.live.push((user, bytes, buffer));
    }

    /// The largest users of `held` bytes; the rest is nobody's by name, or given back and waiting for the card.
    fn largest(&mut self, held: u64) -> String {
        self.live.retain(|(.., b)| b.held());
        let mut by: Vec<(&str, u64, usize)> = Vec::new();
        for &(user, bytes, _) in &self.live {
            match by.iter_mut().find(|u| u.0 == user) {
                Some(u) => (u.1, u.2) = (u.1 + bytes, u.2 + 1),
                None => by.push((user, bytes, 1)),
            }
        }
        by.sort_by_key(|u| std::cmp::Reverse(u.1));
        let named: u64 = by.iter().map(|u| u.1).sum();
        let mut said: Vec<String> =
            by.iter().take(NAMED).map(|(user, bytes, n)| format!("{user} {} MB in {n}", bytes >> 20)).collect();
        said.push(format!("others, or given back and waiting for the card {} MB", held.saturating_sub(named) >> 20));
        said.join("; ")
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Fine,
    Warn,
    End,
}

struct Watch {
    warned: bool,
    /// The last finished submission looked at.
    seen: u64,
    /// Finished submissions in a row that left more than [`END`].
    over: u32,
}

impl Watch {
    /// `held` bytes once all of submission `finished` was let go.
    fn look(&mut self, held: u64, finished: u64) -> Verdict {
        if held <= END {
            self.over = 0;
        } else if finished > self.seen {
            self.over += 1;
        }
        self.seen = self.seen.max(finished);
        if self.over >= OVER_MOST {
            return Verdict::End;
        }
        if held <= WARN / 2 {
            self.warned = false;
        }
        if held > WARN && !self.warned {
            self.warned = true;
            return Verdict::Warn;
        }
        Verdict::Fine
    }
}

fn held_now(backend: &dyn HostBackend) -> u64 {
    let held = backend.pool_memory(MemoryPool::Upload).iter().sum();
    PEAK.fetch_max(held, Relaxed);
    MOST_SINCE.fetch_max(held, Relaxed);
    held
}

/// Upload memory was taken by somebody who does not say who ([`made`]): the most hears of it.
pub(crate) fn grew(backend: &dyn HostBackend) {
    held_now(backend);
}

/// Upload memory held now, the most since the start, and the most since the last call, for the memory line alone.
pub(crate) fn now_and_peaks() -> [u64; 3] {
    let held = crate::backend::backend().map_or(0, held_now);
    [held, PEAK.load(Relaxed), MOST_SINCE.swap(held, Relaxed)]
}

/// `user` was given upload buffer `buffer` of `bytes`; only noted, so a caller may hold its own lock.
pub(crate) fn made(backend: &dyn HostBackend, user: &'static str, buffer: &OwnedBuffer, bytes: u64) {
    held_now(backend);
    USERS.lock().unwrap_or_else(|e| e.into_inner()).add(user, bytes, buffer.watched());
}

/// To call with no lock held, after what submissions up to `finished` held was let go.
pub(crate) fn after_reap(backend: &dyn HostBackend, finished: u64) {
    let held = held_now(backend);
    let verdict = WATCH.lock().unwrap_or_else(|e| e.into_inner()).look(held, finished);
    if verdict == Verdict::Fine {
        return;
    }
    let users = USERS.lock().unwrap_or_else(|e| e.into_inner()).largest(held);
    let (held_mb, peak_mb) = (held >> 20, PEAK.load(Relaxed) >> 20);
    if verdict == Verdict::Warn {
        tracing::warn!(held_mb, peak_mb, finished, "upload memory: over {} MB; largest users: {users}", WARN >> 20);
        return;
    }
    let why = format!(
        "upload memory over its limit: {held_mb} MB, more than {} MB still held after each of {OVER_MOST} finished submissions; largest users: {users}",
        END >> 20
    );
    tracing::error!(peak_mb, finished, "{why}; stopping");
    eprintln!("vesuvite: {why}; stopping");
    crate::os::end_run("upload memory over its limit");
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    fn fresh() -> Watch {
        Watch { warned: false, seen: 0, over: 0 }
    }

    #[test]
    fn a_high_load_is_warned_of_once_and_never_ends_the_run() {
        let mut w = fresh();
        assert_eq!(w.look(912 * MB, 1), Verdict::Fine);
        assert_eq!(w.look(1_100 * MB, 2), Verdict::Warn);
        for n in 3..200 {
            assert_eq!(w.look(END, n), Verdict::Fine, "at the limit, said once");
        }
        assert_eq!(w.look(100 * MB, 200), Verdict::Fine);
        assert_eq!(w.look(1_100 * MB, 201), Verdict::Warn, "said again after it was low");
    }

    #[test]
    fn only_finished_submissions_that_leave_it_over_end_the_run() {
        let mut w = fresh();
        w.look(END + 1, 1);
        for _ in 0..1_000 {
            assert_eq!(w.look(6 << 30, 1), Verdict::Fine, "a blocked recorder finishes no submission");
        }
        for n in 2..u64::from(OVER_MOST) {
            assert_eq!(w.look(6 << 30, n), Verdict::Fine);
        }
        assert_eq!(w.look(END, u64::from(OVER_MOST)), Verdict::Fine, "one relief starts the count again");
        let first = u64::from(OVER_MOST) + 1;
        for n in first..first + u64::from(OVER_MOST) - 1 {
            assert_eq!(w.look(6 << 30, n), Verdict::Fine);
        }
        assert_eq!(w.look(6 << 30, first + u64::from(OVER_MOST) - 1), Verdict::End);
    }

    #[test]
    fn the_largest_users_are_named_and_what_they_let_go_is_not_theirs() {
        let mut users = Users { live: Vec::new(), look_at: 64 };
        let buffer = |n: u32| OwnedBuffer::new(vesuvite_gpu_abi::BufferId::from_parts(0x7D00 + n, 1));
        let (mips, heap, gone) = (buffer(0), buffer(1), buffer(2));
        users.add("mips", 300 * MB, mips.watched());
        users.add("the heap", 174 * MB, heap.watched());
        users.add("mips", 100 * MB, mips.watched());
        users.add("the heap", 50 * MB, gone.watched());
        drop(gone);
        assert_eq!(
            users.largest(700 * MB),
            "mips 400 MB in 2; the heap 174 MB in 1; others, or given back and waiting for the card 126 MB"
        );
        drop((mips, heap));
        for _ in 0..64 {
            users.add("short", MB, buffer(3).watched());
        }
        assert!(users.live.len() <= 64, "forgotten without a report too");
    }
}
