//! Buffer descriptors on their way into the final set. A thread puts them, encoded, into an outbox of its own in RAM, and whoever comes first writes them to the card in one go behind one store fence: the thread itself when its outbox is full or its list ends, or the thread that submits.
//!
//! Why not each at once: a store fence and the write-combined flush are most of what a view costs, and every locked instruction flushes as a fence does. So no locked instruction may stand between two of these writes, and there are several in each view call.
//!
//! **What protects an outbox that is sent while its owner adds to it.** Two counts that only grow cut the room in two. Descriptors `sent..put` are complete: senders read them, the owner does not touch them. The rest is the owner's: it writes one there and then moves `put` (Release), and it writes over an old one only after it read (Acquire) that `sent` has passed it. Only the owner moves `put`; only the holder of the lock `sending` moves `sent`, behind the store fence, so two senders never write one descriptor twice. A sender takes what `put` said when it had the lock; what the owner adds meanwhile is the next sender's.
//!
//! So whoever finds `sent` at `put` knows that all of it is on the card, and whoever learned a slot from its owner finds its descriptor counted in `put`.
//!
//! **Until it is sent, a slot's bytes in the set are those of its last life.** Nobody on the CPU may read them: a check compares records, or reads the set only behind a submission.

use std::cell::{RefCell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard};

/// Descriptors an outbox has room for: as many as a thread takes slots at a time, which lie in a row.
pub(super) const ROOM: u32 = 64;

#[repr(align(128))]
struct Apart<T>(T);

struct Outbox {
    /// A thread has it. Else the next thread that needs one takes it.
    owned: AtomicBool,
    /// Descriptors ever put in.
    put: Apart<AtomicU32>,
    /// Of those, the ones on the card.
    sent: Apart<AtomicU32>,
    sending: Mutex<()>,
    slots: [AtomicU32; ROOM as usize],
    /// `size` bytes for each of [`ROOM`] descriptors.
    bytes: Box<[UnsafeCell<u8>]>,
    size: usize,
}

// SAFETY: a descriptor's bytes are written by the owner alone and only outside `sent..put`, and read inside it.
unsafe impl Sync for Outbox {}
// SAFETY: as above; nothing in it belongs to a thread.
unsafe impl Send for Outbox {}

impl Outbox {
    fn new(size: usize) -> Self {
        Self {
            owned: AtomicBool::new(true),
            put: Apart(AtomicU32::new(0)),
            sent: Apart(AtomicU32::new(0)),
            sending: Mutex::new(()),
            slots: [const { AtomicU32::new(0) }; ROOM as usize],
            bytes: (0..size * ROOM as usize).map(|_| UnsafeCell::new(0)).collect(),
            size,
        }
    }

    fn at(&self, n: u32) -> *mut u8 {
        UnsafeCell::raw_get(self.bytes[(n % ROOM) as usize * self.size..][..self.size].as_ptr())
    }

    /// Puts in the descriptor of `slot`, which `encode` writes; whether it is full now. Expects: the owner, and room for it.
    fn put(&self, slot: u32, encode: impl FnOnce(&mut [u8])) -> bool {
        let n = self.put.0.load(Relaxed);
        let waiting = n.wrapping_sub(self.sent.0.load(Acquire));
        assert!(waiting < ROOM, "an outbox of the final set is full");
        // SAFETY: outside `sent..put`, so nobody reads it, and only the owner writes.
        encode(unsafe { std::slice::from_raw_parts_mut(self.at(n), self.size) });
        self.slots[(n % ROOM) as usize].store(slot, Relaxed);
        self.put.0.store(n.wrapping_add(1), Release);
        waiting + 1 == ROOM
    }

    /// Has `write` store every descriptor put in before the call that is not on the card yet, then `fence` once; how many.
    fn send(&self, write: &mut impl FnMut(u32, &[u8]), fence: impl FnOnce()) -> u32 {
        if self.sent.0.load(Acquire) == self.put.0.load(Acquire) {
            return 0;
        }
        let _sending = self.sending.lock().unwrap_or_else(|e| e.into_inner());
        let (sent, put) = (self.sent.0.load(Relaxed), self.put.0.load(Acquire));
        let count = put.wrapping_sub(sent);
        for n in (0..count).map(|n| sent.wrapping_add(n)) {
            // SAFETY: inside `sent..put`, which the owner leaves alone until `sent` moves.
            let bytes = unsafe { std::slice::from_raw_parts(self.at(n), self.size) };
            write(self.slots[(n % ROOM) as usize].load(Relaxed), bytes);
        }
        if count != 0 {
            fence();
            self.sent.0.store(put, Release);
        }
        count
    }
}

/// The outboxes of one set.
pub(super) struct Outboxes {
    /// Bytes of a descriptor.
    size: usize,
    all: Mutex<Vec<Arc<Outbox>>>,
}

/// The outbox a thread has, and of which set.
struct Mine {
    set: Arc<Outboxes>,
    own: Arc<Outbox>,
}

impl Drop for Mine {
    fn drop(&mut self) {
        // What is still in it goes with the next submission, or with its next owner.
        self.own.owned.store(false, Release);
    }
}

thread_local! {
    static MINE: RefCell<Option<Mine>> = const { RefCell::new(None) };
}

impl Outboxes {
    pub(super) fn new(size: usize) -> Arc<Self> {
        Arc::new(Self { size, all: Mutex::default() })
    }

    fn all(&self) -> MutexGuard<'_, Vec<Arc<Outbox>>> {
        self.all.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One that nobody has, or a new one.
    fn take(&self) -> Arc<Outbox> {
        let mut all = self.all();
        if let Some(left) = all.iter().find(|outbox| !outbox.owned.swap(true, AcqRel)) {
            return Arc::clone(left);
        }
        let new = Arc::new(Outbox::new(self.size));
        all.push(Arc::clone(&new));
        new
    }

    /// Runs `with` on the calling thread's outbox; `None` while the thread ends.
    fn mine<R>(self: &Arc<Self>, with: impl FnOnce(&Outbox) -> R) -> Option<R> {
        MINE.try_with(|mine| {
            let mut mine = mine.borrow_mut();
            if !mine.as_ref().is_some_and(|mine| Arc::ptr_eq(&mine.set, self)) {
                *mine = Some(Mine { set: Arc::clone(self), own: self.take() });
            }
            with(&mine.as_ref().expect("just set").own)
        })
        .ok()
    }

    /// Puts the descriptor of `slot`, which `encode` writes, into the calling thread's outbox, and has a full one sent as [`Self::send_own`] does. `false`: the thread ends and has none, and nothing was done.
    #[must_use]
    pub(super) fn put(self: &Arc<Self>, slot: u32, encode: impl FnOnce(&mut [u8]), mut write: impl FnMut(u32, &[u8]), fence: impl FnOnce()) -> bool {
        let put = self.mine(|mine| {
            if mine.put(slot, encode) {
                mine.send(&mut write, fence);
            }
        });
        put.is_some()
    }

    /// The calling thread's descriptors are on the card once this returns; how many this call wrote.
    pub(super) fn send_own(self: &Arc<Self>, mut write: impl FnMut(u32, &[u8]), fence: impl FnOnce()) -> u32 {
        // Not `mine`: a thread that never wrote a view needs no outbox.
        let own = MINE.try_with(|mine| mine.borrow().as_ref().filter(|mine| Arc::ptr_eq(&mine.set, self)).map(|mine| Arc::clone(&mine.own)));
        own.ok().flatten().map_or(0, |own| own.send(&mut write, fence))
    }

    /// Every descriptor put in by any thread before this call is on the card once it returns; how many this call wrote.
    pub(super) fn send_all(&self, mut write: impl FnMut(u32, &[u8]), fence: impl Fn()) -> u32 {
        self.all().iter().map(|outbox| outbox.send(&mut write, &fence)).sum()
    }
}

#[cfg(test)]
#[path = "outbox_tests.rs"]
mod tests;
