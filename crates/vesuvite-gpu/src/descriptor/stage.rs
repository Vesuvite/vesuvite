//! The changes of the host copies that views find by address: a count and a log of the last of them, for what keeps an answer of `crate::shadow` from one use to the next.

use std::collections::VecDeque;
use std::hash::Hasher;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

/// Changes of host copies kept for those that ask what was told since a
/// count ([`met_since`]).
const LOG: usize = 4096;

/// On lines of memory of its own (64 bytes each): what recording threads
/// write, kept off the lines of what every one of them reads at each view
/// it names (a write to a line sends it from the other processors' caches).
#[repr(align(64))]
pub(super) struct Apart<T>(pub(super) T);

impl<T> std::ops::Deref for Apart<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

/// Changes of the host copies buffer views find by address: a count, and
/// the last [`LOG`] of them as (count after it, start, end).
static SEQ: AtomicU64 = AtomicU64::new(0);
static CHANGES: Mutex<VecDeque<(u64, u64, u64)>> = Mutex::new(VecDeque::new());

/// The host copy that answers for addresses in `[start, end)` may be
/// another from now on (`crate::shadow`): the answers the draw states keep
/// (`crate::draw`'s `Memo`) are dropped, and the title's records of that
/// memory are written anew. Called with the copies' table locked: it takes
/// no lock a making holds while it finds a copy.
pub(crate) fn changed(start: u64, end: u64) {
    if end <= start {
        return;
    }
    {
        let mut log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
        // Under the lock: the log's counts are in order. (After the change
        // itself: a making that began after this count saw the change.)
        let seq = SEQ.fetch_add(1, SeqCst) + 1;
        if log.len() == LOG {
            log.pop_front();
        }
        log.push_back((seq, start, end));
    }
    super::cardrec::memory_moved(start, end);
}

/// The count of changes told ([`changed`]): an answer of `crate::shadow`'s
/// `find` taken while it was this count is what `find` gives while it still
/// is.
pub(crate) fn seq() -> u64 {
    SEQ.load(SeqCst)
}

/// Whether a change told after `stamp` met `[start, end)`; true too if the
/// log no longer has them all.
pub(crate) fn met_since(stamp: u64, (start, end): (u64, u64)) -> bool {
    let log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    log.front().is_some_and(|c| c.0 > stamp + 1) || log.iter().rev().take_while(|c| c.0 > stamp).any(|c| c.1 < end && start < c.2)
}

/// Hashes a record's two words; and the keys of the per-list maps
/// (`crate::host::FastMap`): pointers, addresses and small numbers, each
/// word mixed once (no SipHash).
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, x: u64) {
        let h = (self.0 ^ x ^ (x >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 29);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
    fn write_u8(&mut self, x: u8) {
        self.write_u64(u64::from(x));
    }
}
