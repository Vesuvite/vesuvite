//! A region the title writes back whole, over title memory of the test's and a card whose copies the test makes.

use super::lanes_tests::{Io, fill, sent};
use super::*;

const PART: usize = 64 << 10;
const END: usize = 8 * PART;
/// Not on a part's border at its end.
const REGION: (usize, usize) = (PART, 4 * PART + 4096);

struct World {
    lanes: Lanes,
    resent: Resent,
    title: std::cell::RefCell<Vec<u8>>,
    card: Vec<u8>,
}

fn world() -> World {
    let lanes = Lanes::new();
    assert!(lanes.fill((0, END), None, &Mutex::new(Checks::new()), &Io::new(&fill, 1), || {}));
    drop(lanes.take(u64::MAX));
    let resent = Resent::new();
    resent.set(REGION.0, REGION.1);
    World { lanes, resent, title: vec![0; END].into(), card: vec![0xEE; END] }
}

impl World {
    fn announce(&self, (from, to): (usize, usize), event: Event) {
        let read = |src: usize, dst: *mut u8, len: usize| {
            // SAFETY: memory of `len` bytes, cut for this read.
            unsafe { std::ptr::copy_nonoverlapping(self.title.borrow()[src..src + len].as_ptr(), dst, len) };
            true
        };
        self.resent.announce(&self.lanes, 0, from, to - from, event, None, &mut (), &Io::new(&read, 100));
    }

    fn store(&self, at: usize, bytes: &[u8]) {
        self.title.borrow_mut()[at..at + bytes.len()].copy_from_slice(bytes);
    }

    /// The copies go to the card; what each was.
    fn submit(&mut self) -> Vec<(usize, usize)> {
        self.lanes.take(u64::MAX).iter().map(|q| {
            self.card[q.at as usize..][..q.len as usize].copy_from_slice(sent(q));
            (q.at as usize, q.len as usize)
        }).collect()
    }

    fn same(&self, (from, to): (usize, usize)) -> bool {
        self.card[from..to] == self.title.borrow()[from..to]
    }
}

#[test]
fn only_what_changed_goes_up_again() {
    let mut w = world();
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.submit().iter().map(|c| c.1).sum::<usize>(), REGION.1 - REGION.0, "whole the first time");
    assert!(w.same(REGION));
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.submit(), []);
    w.store(REGION.0 + 100, &[1; 8]);
    w.store(REGION.0 + 300, &[2; 8]);
    w.store(REGION.0 + 5000, &[3; 1]);
    w.store(REGION.0 + 8192, &[6; 130]);
    w.store(2 * PART - 4, &[4; 8]);
    w.store(REGION.1 - 1, &[5]);
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.submit(), [(REGION.0 + 64, 64), (REGION.0 + 256, 64), (REGION.0 + 4992, 64), (REGION.0 + 8192, 192), (2 * PART - 64, 64), (2 * PART, 64), (REGION.1 - 64, 64)], "by lines, and none between them");
    assert!(w.same(REGION));
    let [compared, changed, ns] = w.resent.counts();
    assert_eq!([compared, changed], [2 * (REGION.1 - REGION.0) as u64, 576]);
    assert!(ns > 0);
}

/// The title puts bytes back that went up before, after another event sent others there.
#[test]
fn what_another_event_sent_is_what_went_up_last() {
    let mut w = world();
    w.announce(REGION, Event::WriteBack);
    w.store(REGION.0 + 640, &[9; 48]);
    w.announce((REGION.0 + 640, REGION.0 + 688), Event::RecordPool);
    w.submit();
    assert!(w.same(REGION));
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.submit(), [], "the record is on the card");
    w.store(REGION.0 + 640, &[0; 48]);
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.submit(), [(REGION.0 + 640, 64)]);
    assert!(w.same(REGION));
}

#[test]
fn a_range_past_the_region_goes_up_as_before() {
    let mut w = world();
    let around = (REGION.0 - 128, REGION.1 + 128);
    for _ in 0..2 {
        w.announce(around, Event::WriteBack);
    }
    assert_eq!(w.submit().iter().map(|c| c.1).sum::<usize>(), REGION.1 - REGION.0 + 4 * 128);
    assert!(w.same(around));
    w.announce((5 * PART, 5 * PART + 32), Event::Material);
    assert_eq!(w.submit(), [(5 * PART, 32)]);
}

/// A part of which nothing whole went up yet, and one whose copy found no upload memory, are not known.
#[test]
fn a_part_is_known_only_once_it_went_up_whole() {
    let mut w = world();
    w.announce((REGION.0, REGION.0 + 64), Event::WriteBack);
    w.announce((REGION.0, REGION.0 + 64), Event::WriteBack);
    assert_eq!(w.submit(), [(REGION.0, 64), (REGION.0, 64)]);
    w.announce(REGION, Event::WriteBack);
    w.submit();
    w.store(REGION.0, &[7; 64]);
    // Every arena waits for a submission that never ends, and no other can be made.
    let read = |_: usize, dst: *mut u8, len: usize| {
        // SAFETY: as in `announce`.
        unsafe { std::ptr::write_bytes(dst, 7, len) };
        true
    };
    let io = Io::new(&read, 0);
    w.resent.announce(&w.lanes, 1, REGION.0, PART, Event::WriteBack, None, &mut (), &io);
    assert!(w.submit().is_empty());
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.submit().iter().map(|c| c.1).sum::<usize>(), PART, "all of the part, and nothing of the others");
    assert!(w.same(REGION));
}

#[test]
fn a_program_that_may_write_the_region_is_counted_by_where_it_begins() {
    let w = world();
    let count = |name: &str| vesuvite_core::faults::snapshot().iter().find(|f| f.name == name).map_or(0, |f| f.count);
    let counts = || (count("whole_region_card_writes"), count("whole_region_card_writes_from_before"));
    let before = counts();
    let by = std::panic::Location::caller();
    for (address, len) in [(REGION.0 - 64, 64), (REGION.1, usize::MAX), (REGION.0, 4), (REGION.1 - 4, 64), (REGION.0 - 64, usize::MAX)] {
        w.resent.card_writes(address, len, by);
    }
    assert_eq!(counts(), (before.0 + 2, before.1 + 1));
}

/// What the probe may ask of the card: the bytes of the last copies, but for those still queued.
#[test]
fn what_is_queued_is_not_asked_of_the_card_yet() {
    let mut w = world();
    assert!(w.resent.sent_by_now(&w.lanes).is_empty(), "nothing went up");
    w.announce(REGION, Event::WriteBack);
    w.submit();
    w.store(REGION.0 + 128, &[9; 4]);
    w.announce(REGION, Event::WriteBack);
    let asked: Vec<(usize, usize)> = w.resent.sent_by_now(&w.lanes).iter().map(|r| (r.0, r.1.len())).collect();
    assert_eq!(asked[..3], [(REGION.0, 128), (REGION.0 + 192, PART - 192), (2 * PART, PART)]);
    assert!(w.resent.sent_by_now(&w.lanes).iter().all(|(at, bytes)| w.card[*at..at + bytes.len()] == bytes[..]));
    w.submit();
    assert_eq!(w.resent.sent_by_now(&w.lanes)[0].1.len(), PART);
}

#[test]
fn after_lost_copies_all_of_it_goes_up_again() {
    let mut w = world();
    w.announce(REGION, Event::WriteBack);
    w.submit();
    w.store(REGION.0, &[8; 64]);
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.lanes.take(u64::MAX).len(), 1, "to a submission that never ran");
    w.resent.forget();
    w.announce(REGION, Event::WriteBack);
    assert_eq!(w.submit().iter().map(|c| c.1).sum::<usize>(), REGION.1 - REGION.0);
    assert!(w.same(REGION));
}

/// Threads that write apart in the region while its whole is written back again and again: at the end the card has the title's bytes.
#[test]
fn the_card_has_the_titles_bytes_whoever_announces() {
    let w = world();
    // One byte a cell, so that threads may write beside each other.
    let title: Vec<std::sync::atomic::AtomicU8> = (0..END).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
    let read = |src: usize, dst: *mut u8, len: usize| {
        for i in 0..len {
            // SAFETY: memory of `len` bytes, cut for this read.
            unsafe { dst.add(i).write(title[src + i].load(Ordering::Relaxed)) };
        }
        true
    };
    let (lanes, resent) = (&w.lanes, &w.resent);
    std::thread::scope(|threads| {
        for thread in 0..4usize {
            let (title, read) = (&title, &read);
            threads.spawn(move || {
                for round in 0..200usize {
                    let at = REGION.0 + thread * 48 + (round * 7919 % 1000) * 192;
                    for b in &title[at..at + 48] {
                        b.store((round + thread) as u8, Ordering::Relaxed);
                    }
                    resent.announce(lanes, thread, at, 48, Event::RecordPool, None, &mut (), &Io::new(read, 100));
                }
            });
        }
        threads.spawn(|| {
            for _ in 0..12 {
                resent.announce(lanes, 5, REGION.0, REGION.1 - REGION.0, Event::WriteBack, None, &mut (), &Io::new(&read, 100));
            }
        });
    });
    resent.announce(lanes, 5, REGION.0, REGION.1 - REGION.0, Event::WriteBack, None, &mut (), &Io::new(&read, 100));
    let mut card = vec![0; END];
    for q in lanes.take(u64::MAX) {
        card[q.at as usize..][..q.len as usize].copy_from_slice(sent(&q));
    }
    assert!((REGION.0..REGION.1).all(|at| card[at] == title[at].load(Ordering::Relaxed)));
}
