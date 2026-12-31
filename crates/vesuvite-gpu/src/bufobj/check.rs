use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use super::{CHANGED, CHECK_BYTES, CHECKS, Object, UNREADABLE, add, objects};
use crate::droptrap::{self, LAYER, READ, TOUCHES, WRITE, WRITE_IN_FLIGHT};
use crate::writers::DEPTH;

/// Title bytes hashed again per frame, at most.
const PER_FRAME: usize = 16 << 20;


pub(crate) use crate::packets::check::sum as hash;

/// The hash of `object`'s title bytes now; `None` if a page of them
/// cannot be read.
fn read(object: &Object) -> Option<u64> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.clear();
        s.resize(object.len, 0);
        crate::finals::reading(crate::finals::Reader::Check);
        if !crate::host::read_title(object.start as *const u8, &mut s) {
            return None;
        }
        add(CHECK_BYTES, object.len as u64);
        Some(hash(&s))
    })
}

/// `object`'s title bytes are as its last event left them: hashed now.
pub(crate) fn now(object: &Object) {
    let events = object.events.load(Relaxed);
    let sum = read(object);
    if sum.is_none() {
        add(UNREADABLE, 1);
    }
    *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, sum));
}

/// `bytes`, read from `object`'s title memory just now, went up.
pub(crate) fn sent(object: &Object, bytes: &[u8]) {
    let events = object.events.load(Relaxed);
    *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, Some(hash(bytes))));
}

/// Where the sweep goes on from, and the frame it last ran in.
static CURSOR: Mutex<(usize, u64)> = Mutex::new((0, u64::MAX));

/// Once a frame (called at each submission): up to [`PER_FRAME`] bytes
/// of objects with no write lock open hashed again, in address order
/// from where the last sweep stopped, and held against the hash of
/// their last event. A lock opened or an event made while hashing
/// leaves the object unjudged.
pub(crate) fn sweep() {
    let frame = crate::frame::current();
    let from = {
        let mut c = CURSOR.lock().unwrap_or_else(|e| e.into_inner());
        if c.1 == frame {
            return;
        }
        c.1 = frame;
        c.0
    };
    // The ring members the GPU owns in the write-combined heap, by the
    // same rule.
    crate::wcheap::check::sweep();
    let mut todo: Vec<Arc<Object>> = Vec::new();
    let mut bytes = 0usize;
    let mut next = 0usize;
    {
        let map = objects();
        for (&start, o) in map.range(from..).chain(map.range(..from)) {
            if bytes >= PER_FRAME {
                next = start;
                break;
            }
            if !o.in_class() || o.lock_open() || armed(o) {
                continue;
            }
            bytes += o.len;
            todo.push(o.clone());
        }
    }
    CURSOR.lock().unwrap_or_else(|e| e.into_inner()).0 = next;
    for o in todo {
        let before = o.events.load(Relaxed);
        let Some((at, Some(kept))) = *o.check.lock().unwrap_or_else(|e| e.into_inner()) else {
            continue;
        };
        if at != before || o.lock_open() {
            continue;
        }
        let now = read(&o);
        add(CHECKS, 1);
        // The lock state read again after hashing.
        if o.events.load(Relaxed) != before || o.lock_open() || !o.in_class() {
            continue;
        }
        match now {
            Some(now) if now != kept => changed(&o),
            _ => {}
        }
    }
}

/// `object`'s title bytes changed with no event: counted, said once
/// per creation chain.
fn changed(object: &Object) {
    add(CHANGED, 1);
    static SAID: Mutex<Vec<[u64; crate::writers::DEPTH]>> = Mutex::new(Vec::new());
    let first = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let first = !said.contains(&object.chain);
        if first {
            said.push(object.chain);
        }
        first
    };
    // Taken again: what it holds now is the next judge.
    now(object);
    if first {
        tracing::warn!(
            address = format_args!("{:#x}", object.start),
            size = object.len,
            bind = format_args!("{:#x}", object.bind),
            mem_flags = format_args!("{:#x}", object.mem_flags),
            heap = ?object.heap,
            created_by = crate::writers::chain_text(&object.chain),
            "buffer objects: an object's title bytes changed with no event of the title's (a write with no lock; \
                 said once per creation chain; counted)"
        );
    }
}

// ----- The census -----

/// The census's counts of one creation chain (`VSV_DIAG_CENSUS=1`, T1-L1).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Census {
    /// Objects created in the class, and their bytes by [`super::Heap`].
    objects: u64,
    bytes: [u64; 2],
    /// Times its objects' whole pages were armed after an upload (`crate::droptrap`), and the touches of them by kind.
    arms: u64,
    touches: [u64; TOUCHES],
    /// Write locks opened, and of them those opened while the submission that took the object's bytes up was started and had not landed.
    locks: u64,
    locks_in_flight: u64,
}

impl Census {
    fn lock_opened(&mut self, carried: u64, started: u64, finished: u64) -> bool {
        self.locks += 1;
        let in_flight = droptrap::in_flight(carried, started, finished);
        self.locks_in_flight += u64::from(in_flight);
        in_flight
    }

    fn touched(&mut self, touches: [u64; TOUCHES]) {
        for (sum, n) in self.touches.iter_mut().zip(touches) {
            *sum += n;
        }
    }

    /// What the report sorts chains by: title reads, then writes and locks in flight, then other writes.
    fn weight(&self) -> (u64, u64, u64) {
        (self.touches[READ], self.touches[WRITE_IN_FLIGHT] + self.locks_in_flight, self.touches[WRITE])
    }
}

/// The census's rows by creation chain.
static CENSUS: Mutex<std::collections::BTreeMap<[u64; DEPTH], Census>> = Mutex::new(std::collections::BTreeMap::new());

fn row(chain: [u64; DEPTH], f: impl FnOnce(&mut Census)) {
    f(CENSUS.lock().unwrap_or_else(|e| e.into_inner()).entry(chain).or_default());
}

/// The census: `object` was created in the class.
pub(crate) fn census_created(object: &Object) {
    if droptrap::census() {
        row(object.chain, |r| {
            r.objects += 1;
            r.bytes[object.heap as usize] += object.len as u64;
        });
    }
}

/// The census: `object`'s bytes went up for `why`, to be carried by the next submission (a dirty upload by the one being prepared): its whole pages are armed again, if it is in the class, no write lock is open and its memory is write-watched by the kernel (the trap's protection would take a protection-based watch's place).
pub(crate) fn census_sent(object: &Object, why: super::Sent) {
    if !droptrap::census() {
        return;
    }
    let started = crate::host::started();
    let carried = if matches!(why, super::Sent::Dirty) { started } else { started + 1 };
    object.carried.store(carried, Relaxed);
    let mut trap = object.trap.lock().unwrap_or_else(|e| e.into_inner());
    let before = trap.take().and_then(droptrap::disarm);
    let pages = (object.in_class() && !object.lock_open() && object.watched())
        .then(|| droptrap::inner_pages(object.start, object.len))
        .flatten();
    *trap = pages.and_then(|(from, to)| droptrap::arm(droptrap::Class::BufferObject, from, to, carried));
    let armed = trap.is_some();
    drop(trap);
    row(object.chain, |r| {
        r.arms += u64::from(armed);
        if let Some(t) = before {
            r.touched(t);
        }
    });
}

/// The census: a write lock opened on `object`, the title about to write it: counted, as in flight if the submission that took its bytes up was started and had not landed, and its pages disarmed.
pub(crate) fn census_lock_opened(object: &Object) {
    if !droptrap::census() {
        return;
    }
    let (started, finished) = (crate::host::started(), crate::host::finished());
    let carried = object.carried.load(Relaxed);
    let mut first = false;
    row(object.chain, |r| {
        first = r.lock_opened(carried, started, finished) && r.locks_in_flight == 1;
    });
    if first {
        tracing::info!(
            address = format_args!("{:#x}", object.start),
            size = object.len,
            carried,
            started,
            finished,
            created_by = super::rings::chain_words(&object.chain),
            "census: a write lock opened on a buffer object while the submission that took its bytes up was in flight (said once per creation chain; counted)"
        );
    }
    census_let_go(object);
}

/// The census: `object` leaves the class, is released or let go: its pages are disarmed and their touches kept.
pub(crate) fn census_let_go(object: &Object) {
    let Some(armed) = object.trap.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    if let Some(t) = droptrap::disarm(armed) {
        row(object.chain, |r| r.touched(t));
    }
}

/// Whether `object`'s pages are armed now: the check's sweep leaves it to the trap (its read would give the pages back).
pub(crate) fn armed(object: &Object) -> bool {
    object.trap.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// True bytes of `objects` (each its own length, not its card copy's): in the class and out of it, by [`super::Heap`], and the counts of each.
pub(crate) fn true_bytes<'a>(objects: impl Iterator<Item = &'a Object>) -> [[(u64, u64); 2]; 2] {
    let mut v = [[(0, 0); 2]; 2];
    for o in objects {
        let e = &mut v[usize::from(!o.in_class())][o.heap as usize];
        e.0 += 1;
        e.1 += o.len as u64;
    }
    v
}

/// The census's lines (`VSV_DIAG_CENSUS=1`): the touches of armed objects taken into their chains, true bytes by heap, the totals and the heaviest chains; then the drop trap's and the fed heap's lines.
pub(crate) fn census_report(frames: f64) {
    if !droptrap::census() {
        return;
    }
    let (bytes, armed): ([[(u64, u64); 2]; 2], Vec<Arc<Object>>) = {
        let map = objects();
        (true_bytes(map.values().map(|o| &**o)), map.values().filter(|o| armed(o)).cloned().collect())
    };
    for o in &armed {
        let taken = o.trap.lock().unwrap_or_else(|e| e.into_inner()).and_then(droptrap::take);
        if let Some(t) = taken {
            row(o.chain, |r| r.touched(t));
        }
    }
    let [copies, copy_bytes] = crate::shadow::uploaded_copies();
    let mb = |b: u64| b as f64 / 1e6;
    let rows: Vec<([u64; DEPTH], Census)> = CENSUS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(c, r)| (*c, *r)).collect();
    let mut total = Census::default();
    for (_, r) in &rows {
        total.objects += r.objects;
        total.arms += r.arms;
        total.locks += r.locks;
        total.locks_in_flight += r.locks_in_flight;
        total.touched(r.touches);
    }
    tracing::info!(
        "  census (VSV_DIAG_CENSUS=1), buffer objects' true bytes: in the class now {} in the write-combined heap ({:.2} MB), {} in the coherent heaps ({:.2} MB); left the class {} ({:.2} MB) and {} ({:.2} MB); their {copies} card copies hold {:.2} MB (each on 64 KiB); since the start {} objects in {} creation chains, {} arms of their whole pages ({} armed now), title reads of armed pages {}, title writes of them {} ({} while the submission that took the bytes up was in flight), in-place reads of ours {}, write locks opened {} ({} in flight); per frame {:.2} arms",
        bytes[0][0].0,
        mb(bytes[0][0].1),
        bytes[0][1].0,
        mb(bytes[0][1].1),
        bytes[1][0].0,
        mb(bytes[1][0].1),
        bytes[1][1].0,
        mb(bytes[1][1].1),
        mb(copy_bytes),
        total.objects,
        rows.len(),
        total.arms,
        armed.len(),
        total.touches[READ],
        total.touches[WRITE],
        total.touches[WRITE_IN_FLIGHT],
        total.touches[LAYER],
        total.locks,
        total.locks_in_flight,
        total.arms as f64 / frames,
    );
    let mut heaviest: Vec<&([u64; DEPTH], Census)> = rows.iter().filter(|(_, r)| r.weight() != (0, 0, 0)).collect();
    heaviest.sort_by_key(|(_, r)| std::cmp::Reverse(r.weight()));
    let said: Vec<String> = heaviest
        .iter()
        .take(12)
        .map(|(chain, r)| {
            format!(
                "{}: {} objects ({:.2} MB write-combined, {:.2} MB coherent), {} arms, reads {}, writes {} ({} in flight), in-place reads of ours {}, write locks {} ({} in flight)",
                super::rings::chain_words(chain),
                r.objects,
                mb(r.bytes[0]),
                mb(r.bytes[1]),
                r.arms,
                r.touches[READ],
                r.touches[WRITE],
                r.touches[WRITE_IN_FLIGHT],
                r.touches[LAYER],
                r.locks,
                r.locks_in_flight,
            )
        })
        .collect();
    tracing::info!(
        "  census, buffer objects by creation chain with title reads, writes or locks in flight since the start (the heaviest first): {}",
        if said.is_empty() { "none".to_owned() } else { said.join("; ") },
    );
    droptrap::report(frames);
}

#[cfg(test)]
mod census_tests {
    use super::super::Heap;
    use super::*;

    #[test]
    fn a_lock_opened_while_the_carrying_submission_is_in_flight_is_counted_as_such() {
        let mut r = Census::default();
        assert!(!r.lock_opened(0, 5, 4), "bytes never went up");
        assert!(!r.lock_opened(6, 5, 4), "the carrying submission not started");
        assert!(r.lock_opened(5, 5, 4));
        assert!(!r.lock_opened(5, 6, 5), "landed");
        assert_eq!((r.locks, r.locks_in_flight), (4, 1));
        assert_eq!(r.weight(), (0, 1, 0));
    }

    #[test]
    fn touches_add_up_by_kind_and_reads_weigh_first() {
        let mut a = Census::default();
        a.touched([2, 1, 0, 7]);
        a.touched([1, 0, 0, 1]);
        assert_eq!(a.touches, [3, 1, 0, 8]);
        let mut b = Census::default();
        b.touched([0, 9, 9, 0]);
        assert!(a.weight() > b.weight(), "a title read outweighs any write");
    }

    #[test]
    fn true_bytes_are_each_objects_length_by_class_and_heap() {
        let objects = [
            Object::new(0x1000, 0x10, 0, 0, Heap::WcHeap, true, false),
            Object::new(0x2000, 0x20, 0, 0, Heap::WcHeap, true, false),
            Object::new(0x3000, 0x40, 0, 0, Heap::Coherent, false, false),
            Object::new(0x4000, 0x80, 0, 0, Heap::Coherent, true, true),
        ];
        objects[3].left.store(super::super::Leave::ShaderWrites as u8, Relaxed);
        let v = true_bytes(objects.iter().map(|o| &**o));
        assert_eq!(v, [[(2, 0x30), (1, 0x40)], [(0, 0), (1, 0x80)]]);
    }

    #[test]
    fn an_object_never_armed_lets_go_of_nothing() {
        let o = Object::new(0x5000, 0x3000, 0, 0, Heap::WcHeap, true, false);
        assert!(!armed(&o));
        census_let_go(&o);
        assert!(!armed(&o));
    }
}
