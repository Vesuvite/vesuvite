//! Direct writes against the title's order, over memory of the test's: a heap of 1 MiB, its card memory another.

use std::cell::Cell;
use std::sync::atomic::AtomicBool;

use super::lanes_tests::{Io, fill, spans};
use super::*;

const LINE: usize = 64 << 10;
const END: usize = 16 * LINE;
/// A frame heap of two buffers, and two transient pages.
pub(super) const A: (usize, usize) = (2 * LINE, 4 * LINE);
pub(super) const B: (usize, usize) = (4 * LINE, 6 * LINE);
const PAGE: (usize, usize) = (8 * LINE, 10 * LINE);

pub(super) struct Heap {
    pub(super) lanes: Lanes,
    pub(super) card: Vec<AtomicU8>,
}

use std::sync::atomic::AtomicU8;

/// The heap with its first fill made: submission 1.
pub(super) fn heap() -> Heap {
    let card: Vec<AtomicU8> = (0..END).map(|_| AtomicU8::new(0)).collect();
    let lanes = Lanes::new();
    let io = Io::new(&fill, 1);
    io.begun.set((1, 0));
    assert!(lanes.fill((0, END), Some(card.as_ptr() as usize), &Mutex::new(Checks::new()), &io, || {}));
    assert_eq!(spans(&lanes.take(1)), [(0, END as u64)]);
    Heap { lanes, card }
}

/// The title's bytes are all `with`.
fn title(with: u8) -> impl Fn(usize, *mut u8, usize) -> bool {
    move |_, dst, len| {
        // SAFETY: upload memory, or the heap's on the card, of `len` bytes.
        unsafe { std::ptr::write_bytes(dst, with, len) };
        true
    }
}

impl Heap {
    /// The title announces its bytes `[from, to)`, all `with`; `begun` and `left` as in [`Io`].
    fn write(&self, (from, to): (usize, usize), event: Event, with: u8, begun: (u64, u64), left: (u64, u64)) {
        let read = title(with);
        let io = Io::new(&read, 1);
        (io.begun.set(begun), io.left.set(left));
        self.lanes.announce(0, from, to - from, event, None, &mut (), &io);
    }

    /// The flip, with the lists of `begun` recorded and submitted by then: the title fills `filled` of the two buffers from here on.
    pub(super) fn flip(&self, filled: (usize, usize), begun: (u64, u64)) {
        let buffers = [A, B].map(|(from, to)| FrameBuffer { heap: 1, from, to, filled: (from, to) == filled });
        self.lanes.direct.turned(&buffers, Readers { recording: begun.0, submission: begun.1 });
    }

    /// The card has only `with` in `[from, to)`.
    fn has(&self, (from, to): (usize, usize), with: u8) -> bool {
        self.card[from..to].iter().all(|b| b.load(Ordering::Relaxed) == with)
    }

    fn direct(&self) -> Counts {
        self.lanes.counts().0
    }
}

use super::direct::Readers;
use super::lanes::Counts;

const PART: (usize, usize) = (A.0 + 100, A.0 + 3000);

#[test]
fn a_write_back_into_the_buffer_the_title_fills_is_on_the_card_when_it_returns() {
    let heap = heap();
    heap.flip(A, (5, 1));
    heap.write(PART, Event::WriteBack, 7, (5, 1), (5, 1));
    assert!(heap.has(PART, 7) && heap.has((A.0, PART.0), 0) && heap.has((PART.1, A.1), 0));
    assert!(!heap.lanes.has_queued(), "no copy of it");
    heap.write((B.0, B.0 + 64), Event::WriteBack, 8, (5, 1), (5, 1));
    heap.write((LINE, LINE + 64), Event::WriteBack, 8, (5, 1), (5, 1));
    heap.write((A.0, A.0 + 64), Event::Layer, 8, (5, 1), (5, 1));
    heap.write((A.1 - 32, A.1 + 32), Event::WriteBack, 8, (5, 1), (5, 1));
    assert_eq!(heap.lanes.take(2).len(), 4, "the buffer it does not fill, other memory, our own write, and a range out of the buffer are copies");
    let counts = heap.direct();
    assert_eq!((counts.direct[Event::WriteBack as usize], counts.in_use, counts.behind), ([1, 2900], 0, 0));
}

/// The card is late: a list of the buffer's last use still runs as the title fills it again.
#[test]
fn a_buffer_whose_lists_are_on_the_card_takes_copies_until_its_next_turn() {
    let heap = heap();
    heap.flip(A, (5, 1));
    // Recorded before the flip: 5. Submitted before it: 1. The card has done 4.
    heap.write(PART, Event::WriteBack, 7, (6, 1), (4, 1));
    assert!(heap.has(PART, 0), "what the list reads stays as it is");
    let copies = heap.lanes.take(2);
    assert_eq!(spans(&copies), [(PART.0 as u64, 2900)]);
    // The list ends: this turn's writes stay in one order.
    heap.write(PART, Event::WriteBack, 8, (6, 2), (6, 2));
    assert!(heap.has(PART, 0));
    assert_eq!((heap.lanes.take(3).len(), heap.direct().in_use), (1, 2));
    heap.flip(B, (7, 3));
    heap.flip(A, (9, 3));
    heap.write(PART, Event::WriteBack, 9, (9, 3), (9, 3));
    assert!(heap.has(PART, 9), "and its next turn is asked anew");
}

#[test]
fn a_submission_that_has_not_ended_holds_a_buffer_as_a_list_does() {
    let heap = heap();
    heap.flip(A, (5, 4));
    heap.write(PART, Event::WriteBack, 7, (5, 4), (5, 3));
    assert!(heap.has(PART, 0) && heap.lanes.has_queued());
}

/// The frame just recorded may be on the card still: it reads the buffer that was filled until now.
#[test]
fn a_buffer_waits_for_the_lists_before_the_last_flip_and_not_for_those_since() {
    for (left, direct) in [((7, 2), true), ((6, 2), false), ((7, 1), false)] {
        let heap = heap();
        heap.flip(A, (5, 1));
        heap.flip(B, (7, 2));
        heap.flip(A, (9, 3));
        heap.write((LINE, LINE + 16), Event::WriteBack, 1, (9, 3), (0, 0));
        heap.write(PART, Event::WriteBack, 7, (9, 3), left);
        assert_eq!(heap.has(PART, 7), direct, "{left:?}, asked at the first write into it");
    }
}

/// Of a ring of two, the buffer filled before this turn is the one a list may not read any more.
#[test]
fn a_view_into_the_buffer_filled_last_frame_is_late_in_a_ring_of_two_alone() {
    let heap = heap();
    let late = |at| heap.lanes.direct.is_late(at);
    heap.flip(A, (5, 1));
    assert_eq!([A.0 - 1, A.0, B.0, B.1 - 1, B.1].map(late), [false, false, true, true, false]);
    heap.flip(B, (6, 1));
    assert_eq!([A.0, A.1 - 1, B.0].map(late), [true, true, false]);
    let three = [A, B, PAGE].map(|(from, to)| FrameBuffer { heap: 2, from, to, filled: from == A.0 });
    heap.lanes.direct.turned(&three, Readers { recording: 7, submission: 1 });
    assert!(![A.0, B.0, PAGE.0, 0].into_iter().any(late), "a ring of three has room for it");
}

#[test]
fn a_heap_of_one_buffer_has_no_wait_behind_it() {
    let heap = heap();
    heap.flip(A, (5, 1));
    heap.flip(A, (6, 1));
    heap.write(PART, Event::WriteBack, 7, (6, 1), (6, 1));
    assert!(heap.has(PART, 0) && heap.lanes.has_queued());
}

/// A copy made after a direct write would put its older bytes back.
#[test]
fn a_direct_write_never_overtakes_a_copy_into_the_same_memory() {
    let heap = heap();
    heap.flip(A, (5, 1));
    heap.write(PART, Event::Layer, 3, (5, 1), (5, 1));
    heap.write(PART, Event::WriteBack, 7, (5, 1), (5, 1));
    heap.write((A.0 + LINE, A.1), Event::WriteBack, 7, (5, 1), (5, 1));
    assert!(heap.has(PART, 0) && heap.has((A.0 + LINE, A.1), 7), "by 64 KiB");
    let copies = heap.lanes.take(2);
    assert_eq!(copies.iter().map(|q| super::lanes_tests::sent(q)[0]).collect::<Vec<_>>(), [3, 7], "in their order");
    heap.write(PART, Event::WriteBack, 8, (5, 2), (5, 1));
    assert!(heap.has(PART, 0), "sent, and not made yet");
    assert_eq!((heap.lanes.take(3).len(), heap.direct().behind), (1, 2));
    heap.write(PART, Event::WriteBack, 9, (5, 3), (5, 3));
    assert!(heap.has(PART, 9));
}

/// The write-back job read the bytes, another thread stores newer ones and writes them back itself, and only then the job's store reaches the card.
#[test]
fn bytes_that_change_under_a_write_back_are_stored_again() {
    let heap = heap();
    heap.flip(A, (5, 1));
    let looks = Cell::new(0);
    let read = |_: usize, dst: *mut u8, len: usize| {
        looks.set(looks.get() + 1);
        // The job's first look finds 7. Before its second one the other thread is done with 8, and the job's store has come after it.
        if looks.get() == 2 {
            heap.write(PART, Event::WriteBack, 8, (5, 1), (5, 1));
            heap.card[PART.0..PART.1].iter().for_each(|b| b.store(7, Ordering::Relaxed));
        }
        let with = if looks.get() == 1 { 7 } else { 8 };
        // SAFETY: memory of `len` bytes, cut for this read.
        unsafe { std::ptr::write_bytes(dst, with, len) };
        true
    };
    let io = Io::new(&read, 1);
    (io.begun.set((5, 1)), io.left.set((5, 1)));
    heap.lanes.announce(0, PART.0, PART.1 - PART.0, Event::WriteBack, None, &mut (), &io);
    assert!(heap.has(PART, 8), "the newer bytes stay");
}

#[test]
fn bytes_that_never_settle_go_up_as_a_copy() {
    let heap = heap();
    heap.flip(A, (5, 1));
    let looks = Cell::new(0u8);
    let read = |_: usize, dst: *mut u8, len: usize| {
        looks.set(looks.get() + 1);
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(dst, looks.get(), len) };
        true
    };
    let io = Io::new(&read, 1);
    (io.begun.set((5, 1)), io.left.set((5, 1)));
    heap.lanes.announce(0, PART.0, PART.1 - PART.0, Event::WriteBack, None, &mut (), &io);
    let copies = heap.lanes.take(2);
    assert_eq!((copies.len(), super::lanes_tests::sent(&copies[0])[0]), (1, looks.get()), "with the last bytes read");
    assert_eq!(heap.direct().changing, 1, "and counted");
}

/// Two threads store into the same line and write it back, as fast as they can: whoever is last on the card, it has the title's last bytes.
#[test]
fn the_last_value_of_a_line_two_threads_write_is_the_cards() {
    let heap = heap();
    heap.flip(A, (5, 1));
    let title: Vec<AtomicU8> = (0..64).map(|_| AtomicU8::new(0)).collect();
    let line = (A.0 + 4096, A.0 + 4096 + 64);
    let round = std::sync::Barrier::new(2);
    let wrong = AtomicU64::new(0);
    std::thread::scope(|threads| {
        for thread in 0..2usize {
            let (heap, title, round, wrong) = (&heap, &title, &round, &wrong);
            threads.spawn(move || {
                let waits = Cell::new(1 + thread * 500);
                let read = |src: usize, dst: *mut u8, len: usize| {
                    for i in 0..len {
                        // SAFETY: memory of `len` bytes, cut for this read.
                        unsafe { dst.add(i).write(title[src - line.0 + i].load(Ordering::Relaxed)) };
                    }
                    // Room for the other thread between a read and the store of what it read.
                    waits.set(waits.get() * 7 % 1021);
                    (0..waits.get()).for_each(|_| std::hint::spin_loop());
                    true
                };
                let io = Io::new(&read, 100);
                (io.begun.set((5, 1)), io.left.set((5, 1)));
                for n in 0..3_000usize {
                    round.wait();
                    let part = &title[thread * 16..thread * 16 + 32];
                    part.iter().for_each(|b| b.store((n * 2 + thread) as u8, Ordering::Relaxed));
                    heap.lanes.announce(thread, line.0, 64, Event::WriteBack, None, &mut (), &io);
                    if round.wait().is_leader() {
                        // What never settled went up as a copy, in the lanes' order.
                        for q in heap.lanes.take(1) {
                            heap.card[q.at as usize..].iter().zip(super::lanes_tests::sent(&q)).for_each(|(to, from)| to.store(*from, Ordering::Relaxed));
                        }
                        let same = title.iter().zip(&heap.card[line.0..line.1]).all(|(t, c)| t.load(Ordering::Relaxed) == c.load(Ordering::Relaxed));
                        wrong.fetch_add(u64::from(!same), Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert_eq!(wrong.load(Ordering::Relaxed), 0, "rounds that ended with older bytes on the card");
}

/// A copy is on its way from the moment it reads: a write that comes then may not go straight, or the copy would put older bytes over it.
#[test]
fn a_copy_that_is_reading_holds_direct_writes_back() {
    let heap = heap();
    heap.flip(A, (5, 1));
    let read = |_: usize, dst: *mut u8, len: usize| {
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(dst, 3, len) };
        // Another lane's thread, while this one reads.
        let read = title(8);
        let io = Io::new(&read, 1);
        (io.begun.set((5, 1)), io.left.set((5, 1)));
        heap.lanes.announce(1, PART.0, PART.1 - PART.0, Event::WriteBack, None, &mut (), &io);
        true
    };
    let io = Io::new(&read, 1);
    (io.begun.set((5, 1)), io.left.set((5, 1)));
    heap.lanes.announce(0, PART.0, PART.1 - PART.0, Event::Layer, None, &mut (), &io);
    assert!(heap.has(PART, 0), "nothing went straight");
    let copies = heap.lanes.take(2);
    assert_eq!(copies.iter().map(|q| super::lanes_tests::sent(q)[0]).collect::<Vec<_>>(), [3, 8], "in the order of their reads");
    // One that could not be read is no copy: the next write goes straight again.
    let never = |_: usize, _: *mut u8, _: usize| false;
    let io = Io::new(&never, 1);
    heap.lanes.announce(0, PART.0, 64, Event::Layer, None, &mut (), &io);
    heap.write(PART, Event::WriteBack, 9, (5, 2), (5, 2));
    assert!(heap.has(PART, 9));
}

#[test]
fn nothing_is_written_before_the_first_fill_is_made() {
    let heap = heap();
    heap.flip(A, (1, 0));
    heap.write(PART, Event::WriteBack, 7, (1, 0), (1, 0));
    assert!(heap.has(PART, 0) && heap.direct().behind == 1);
}

#[test]
fn a_transient_page_is_written_as_it_is_released_once_the_lists_of_its_last_use_are_done() {
    let heap = heap();
    heap.write(PAGE, Event::TransientRelease, 1, (5, 1), (1, 1));
    assert!(heap.has(PAGE, 1), "no use before this one but the fill's");
    heap.write(PAGE, Event::TransientRelease, 2, (8, 1), (4, 1));
    assert!(heap.has(PAGE, 1), "list 5 may be reading it");
    assert_eq!((heap.lanes.take(2).len(), heap.direct().in_use), (1, 1));
    heap.write((PAGE.0, PAGE.0 + 64), Event::TransientRelease, 3, (9, 2), (8, 2));
    assert!(heap.has((PAGE.0, PAGE.0 + 64), 3) && heap.has((PAGE.0 + 64, PAGE.1), 1));
}

/// Part of the page went to lists that run while its context goes on filling it.
#[test]
fn a_page_announced_before_its_release_goes_up_in_the_order_of_the_lists() {
    let heap = heap();
    heap.write((PAGE.0, PAGE.0 + 64), Event::TransientKick, 1, (5, 1), (4, 1));
    heap.write(PAGE, Event::TransientRelease, 2, (6, 1), (6, 1));
    assert!(heap.has(PAGE, 0));
    let counts = heap.direct();
    assert_eq!((heap.lanes.take(2).len(), counts.in_use), (2, 0), "and that is no fault");
    heap.write(PAGE, Event::TransientRelease, 3, (7, 2), (6, 2));
    assert!(heap.has(PAGE, 3), "its next use");
}

#[test]
fn with_the_check_a_direct_write_is_in_the_model_and_on_the_card() {
    let heap = heap();
    heap.flip(A, (5, 1));
    let read = title(7);
    let io = Io::new(&read, 1);
    (io.begun.set((5, 1)), io.left.set((5, 1)));
    let mut checks = Checks::new();
    checks.model = Some(vec![0; END]);
    heap.lanes.announce(0, PART.0, PART.1 - PART.0, Event::WriteBack, Some(Checked { checks: &mut checks, record: false }), &mut (), &io);
    let model = checks.model.unwrap();
    assert!(model[PART.0..PART.1].iter().all(|&b| b == 7) && model[PART.1] == 0);
    assert!(heap.has(PART, 7));
}

/// A card that reads a buffer for as long as it can, and a title that waits for it or, in the second half, does not: no read meets bytes of two frames.
#[test]
fn a_list_never_reads_bytes_of_two_frames() {
    let heap = heap();
    // The last list the card has finished, and the last one that was recorded.
    let (left, recorded, stop) = (AtomicU64::new(1), AtomicU64::new(1), AtomicBool::new(false));
    let (mut written, mut copied) = (0, 0);
    std::thread::scope(|threads| {
        threads.spawn(|| {
            while !stop.load(Ordering::Acquire) {
                let list = left.load(Ordering::Acquire) + 1;
                if recorded.load(Ordering::Acquire) < list {
                    std::hint::spin_loop();
                    continue;
                }
                // Odd lists read A, even ones B.
                let (from, to) = if list % 2 == 1 { A } else { B };
                let first = heap.card[from].load(Ordering::Relaxed);
                for _ in 0..2 {
                    let torn = heap.card[from..to].iter().any(|b| b.load(Ordering::Relaxed) != first);
                    if torn {
                        stop.store(true, Ordering::Release);
                        panic!("list {list} read bytes of two frames");
                    }
                }
                left.store(list, Ordering::Release);
            }
        });
        for frame in 2..402u64 {
            let buffer = if frame % 2 == 1 { A } else { B };
            // Lists up to the frame before are recorded; the one that read this buffer last is `frame - 2`.
            heap.flip(buffer, (frame - 1, 1));
            while frame < 202 && left.load(Ordering::Acquire) + 2 < frame && !stop.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            for at in (buffer.0..buffer.1).step_by(4096) {
                heap.write((at, at + 4096), Event::WriteBack, frame as u8, (frame, 1), (left.load(Ordering::Acquire), 1));
            }
            let counts = heap.direct();
            written += counts.direct[Event::WriteBack as usize][0];
            copied += counts.in_use;
            if counts.in_use != 0 {
                // A copy runs behind the lists: the card is waited for, and its bytes go in.
                while left.load(Ordering::Acquire) + 2 < frame && !stop.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                for q in heap.lanes.take(1) {
                    for (to, from) in heap.card[q.at as usize..].iter().zip(super::lanes_tests::sent(&q)) {
                        to.store(*from, Ordering::Relaxed);
                    }
                }
            }
            recorded.store(frame, Ordering::Release);
        }
        while left.load(Ordering::Acquire) < 401 && !stop.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        assert!(!stop.swap(true, Ordering::AcqRel), "a list read bytes of two frames");
    });
    assert!(written >= 200 * 32 && copied > 0, "the title that waits has its writes on the card, the other does not: {written}, copies {copied}");
}
