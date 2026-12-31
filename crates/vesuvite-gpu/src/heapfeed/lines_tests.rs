//! What a write-back sends and what it leaves to the card, over the heap of the direct writes' tests.

use std::cell::RefCell;
use std::sync::atomic::Ordering::Relaxed;

use super::direct_tests::{A, B, Heap, heap};
use super::lanes_tests::{Io, sent};
use super::*;
use crate::reclaim::Live;

/// The title's memory, all of the heap's.
struct Title(RefCell<Vec<u8>>);

impl Title {
    fn new() -> Self {
        Self(RefCell::new(vec![0; 16 << 16]))
    }

    fn stores(&self, (from, to): (usize, usize), with: u8) {
        self.0.borrow_mut()[from..to].fill(with);
    }

    /// The title writes `[from, to)` back.
    fn back(&self, heap: &Heap, (from, to): (usize, usize), event: Event) {
        let read = |src: usize, dst: *mut u8, len: usize| {
            // SAFETY: memory of `len` bytes, cut for this read.
            unsafe { std::ptr::copy_nonoverlapping(self.0.borrow()[src..src + len].as_ptr(), dst, len) };
            true
        };
        let io = Io::new(&read, 100);
        (io.begun.set((5, 1)), io.left.set((5, 1)));
        heap.lanes.announce(0, from, to - from, event, None, &mut (), &io);
    }
}

/// A list writes `[from, to)` on the card.
fn card_stores(heap: &Heap, (from, to): (usize, usize), with: u8) {
    heap.card[from..to].iter().for_each(|b| b.store(with, Relaxed));
}

/// A list that was declared to write `[from, to)` is sent.
fn sent_off(heap: &Heap, (from, to): (usize, usize)) {
    let lines = heap.lanes.direct.lines().unwrap();
    assert!(lines.takes(from, to, 0));
    lines.stamp(&[(from, to)]);
}

fn all(heap: &Heap, (from, to): (usize, usize), with: u8) -> bool {
    heap.card[from..to].iter().all(|b| b.load(Relaxed) == with)
}

fn line(heap: &Heap) -> String {
    heap.lanes.direct.lines().unwrap().line(1.0)
}

/// Offsets in A as the title laid them out: what it fills, and a block it leaves to the card, on no line's border.
const FILLED: (usize, usize) = (A.0, A.0 + 0x1d20);
const GRID: (usize, usize) = (A.0 + 0x1d20, A.0 + 0x9d20);
const USED: (usize, usize) = (A.0, A.0 + 0xa000);

#[test]
fn the_job_leaves_a_block_the_card_writes_and_sends_what_the_title_filled() {
    let (heap, title) = (heap(), Title::new());
    // An earlier turn filled all of it, the block's place too.
    heap.flip(A, (5, 1));
    title.stores(USED, 3);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, USED, 3));
    heap.flip(B, (5, 1));
    heap.flip(A, (5, 1));

    // Now a list writes the block, and runs before the job does.
    title.stores(FILLED, 4);
    sent_off(&heap, GRID);
    card_stores(&heap, GRID, 7);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(GRID.0 % 64 != 0 && GRID.1 % 64 != 0);
    assert!(all(&heap, FILLED, 4) && all(&heap, GRID, 7) && all(&heap, (GRID.1, USED.1), 3), "to the word, at both ends");
    let said = line(&heap);
    assert!(said.contains("left_to_card_mb=0.033") && said.contains("over_card_kb=0.0"), "{said}");

    // The turn after, the title fills the same place again with the bytes it had: they go up over what the card left.
    heap.flip(B, (5, 1));
    heap.flip(A, (5, 1));
    title.stores(GRID, 3);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, GRID, 3), "written again with the same bytes is written");
}

/// A program adds to the counters the title sets each turn, to the same values. The list that does it is recorded, and the job comes before it is sent.
#[test]
fn counters_set_again_go_up_until_the_list_that_counts_is_sent() {
    let (heap, title) = (heap(), Title::new());
    let counters = (A.0 + 0x400, A.0 + 0x4a8);
    let mut said = String::new();
    for (turn, sent_first) in [(1, false), (2, false), (3, true)] {
        heap.flip(A, (5, 1));
        title.stores(counters, 5);
        if sent_first {
            // The title fills ahead of the list, and says so by a write-back of its own.
            title.back(&heap, counters, Event::WriteBack);
            sent_off(&heap, counters);
            card_stores(&heap, counters, 6);
        }
        title.back(&heap, USED, Event::WriteBackAll);
        assert!(all(&heap, counters, if sent_first { 6 } else { 5 }), "turn {turn}: what the list finds, or left there");
        if !sent_first {
            sent_off(&heap, counters);
            card_stores(&heap, counters, 6);
        }
        said = line(&heap);
        heap.flip(B, (5, 1));
    }
    assert!(said.contains("over_card_kb=0.0"), "{said}");
}

/// The job is at work while the list goes and runs: whatever it had in hand is on the card before the list.
#[test]
fn a_list_that_goes_while_the_job_writes_has_the_last_word() {
    let heap = heap();
    let title = Title::new();
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    let (mut before, mut after) = (0, 0);
    for round in 0..400u32 {
        heap.flip(B, (5, 1));
        heap.flip(A, (5, 1));
        let go = std::sync::Barrier::new(2);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                let read = |_: usize, dst: *mut u8, len: usize| {
                    // SAFETY: memory of `len` bytes, cut for this read.
                    unsafe { std::ptr::write_bytes(dst, 0, len) };
                    (0..500).for_each(|_| std::hint::spin_loop());
                    true
                };
                let io = Io::new(&read, 100);
                (io.begun.set((5, 1)), io.left.set((5, 1)));
                go.wait();
                // Every other round the list has a start.
                (0..round % 2 * 20_000).for_each(|_| std::hint::spin_loop());
                heap.lanes.announce(0, USED.0, USED.1 - USED.0, Event::WriteBackAll, None, &mut (), &io);
            });
            go.wait();
            (0..(1 - round % 2) * round * 40).for_each(|_| std::hint::spin_loop());
            sent_off(&heap, GRID);
            card_stores(&heap, GRID, 7);
        });
        assert!(all(&heap, GRID, 7), "round {round}");
        let left = !line(&heap).contains("left_to_card_mb=0.000");
        (before, after) = (before + u32::from(!left), after + u32::from(left));
        card_stores(&heap, GRID, 0);
    }
    assert!(before > 0 && after > 0, "the list went before the job {after} times, behind it {before} times");
}

/// The same, held still: the job has looked at a piece and has its bytes in hand, and a submission wants to say what is the card's.
#[test]
fn a_submission_waits_for_the_bytes_the_job_has_in_hand() {
    use std::sync::atomic::AtomicBool;
    let heap = heap();
    heap.flip(A, (5, 1));
    let (reading, stamped) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|threads| {
        threads.spawn(|| {
            while !reading.load(Relaxed) {
                std::hint::spin_loop();
            }
            sent_off(&heap, GRID);
            stamped.store(true, Relaxed);
        });
        let read = |_: usize, dst: *mut u8, len: usize| {
            // SAFETY: memory of `len` bytes, cut for this read.
            unsafe { std::ptr::write_bytes(dst, 1, len) };
            if !reading.swap(true, Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            assert!(!stamped.load(Relaxed), "between a look of the job and its last byte");
            true
        };
        let io = Io::new(&read, 100);
        (io.begun.set((5, 1)), io.left.set((5, 1)));
        heap.lanes.announce(0, USED.0, USED.1 - USED.0, Event::WriteBackAll, None, &mut (), &io);
    });
    assert!(stamped.load(Relaxed) && all(&heap, USED, 1));
    let said = line(&heap);
    assert!(!said.contains("submit_wait_us=0.0"), "{said}");
}

/// The card still has lists of the buffer's last use, so the turn's write-backs go up as copies: they leave the card its own as well, and the next turn knows what they sent.
#[test]
fn the_jobs_copies_leave_the_cards_words_too() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    heap.flip(B, (6, 1));
    heap.flip(A, (7, 1));
    title.stores(FILLED, 4);
    title.stores((GRID.1, USED.1), 4);
    sent_off(&heap, GRID);
    card_stores(&heap, GRID, 7);
    let copies = |event, (from, to): (usize, usize), number| {
        let read = |src: usize, dst: *mut u8, len: usize| {
            // SAFETY: memory of `len` bytes, cut for this read.
            unsafe { std::ptr::copy_nonoverlapping(title.0.borrow()[src..src + len].as_ptr(), dst, len) };
            true
        };
        let io = Io::new(&read, 100);
        (io.begun.set((7, 1)), io.left.set((4, 1)));
        heap.lanes.announce(0, from, to - from, event, None, &mut (), &io);
        let copies = heap.lanes.take(number);
        copies.iter().for_each(|q| heap.card[q.at as usize..].iter().zip(sent(q)).for_each(|(to, from)| to.store(*from, Relaxed)));
        copies.iter().map(|q| (q.at as usize, (q.at + q.len) as usize)).collect::<Vec<_>>()
    };
    assert_eq!(copies(Event::WriteBackAll, USED, 1), [(FILLED.0, GRID.0), (GRID.1, USED.1)]);
    assert!(all(&heap, FILLED, 4) && all(&heap, GRID, 7) && all(&heap, (GRID.1, USED.1), 4));
    let said = line(&heap);
    assert!(said.contains("left_to_card_mb=0.033 changed_of_card_kb=0.0 not_known_kb=0.0"), "{said}");
    // A write-back of a part, of no whole line, goes up as it is and is known too.
    let part = (FILLED.0 + 100, FILLED.0 + 200);
    title.stores(part, 5);
    assert_eq!(copies(Event::WriteBack, part, 1), [part]);

    // The buffer's next turn, written straight, with the filled part a list's by then.
    heap.flip(B, (5, 1));
    heap.flip(A, (5, 1));
    sent_off(&heap, (FILLED.0, GRID.1));
    card_stores(&heap, (FILLED.0, GRID.1), 8);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, (FILLED.0, GRID.1), 8) && heap.lanes.take(1).is_empty());
    let said = line(&heap);
    assert!(said.contains("changed_of_card_kb=0.0 not_known_kb=0.0"), "{said}");
}

/// The job's piece goes up as a copy, and title memory can be read at the look and not behind it any more.
#[test]
fn a_piece_that_was_read_in_part_leaves_no_line_known() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    heap.flip(B, (6, 1));
    heap.flip(A, (7, 1));
    // Upload memory is there, so the job looks once.
    title.back(&heap, (B.0, B.0 + 64), Event::Layer);
    assert_eq!(heap.lanes.take(1).len(), 1);
    let reads = std::cell::Cell::new(0);
    let chunks = (USED.1 - USED.0).div_ceil(4096);
    let read = |_: usize, dst: *mut u8, len: usize| {
        reads.set(reads.get() + 1);
        // SAFETY: memory of `len` bytes, cut for this read.
        unsafe { std::ptr::write_bytes(dst, 3, len) };
        reads.get() <= chunks + 2
    };
    let io = Io::new(&read, 100);
    (io.begun.set((7, 1)), io.left.set((4, 1)));
    heap.lanes.announce(0, USED.0, USED.1 - USED.0, Event::WriteBackAll, None, &mut (), &io);
    assert_eq!((heap.lanes.take(1).len(), reads.get()), (0, chunks + 3));
    // The title has those bytes, and the card does not: they are not taken for what went up last.
    heap.flip(B, (5, 1));
    heap.flip(A, (5, 1));
    title.stores(USED, 3);
    sent_off(&heap, FILLED);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, USED, 3) && heap.lanes.take(1).is_empty(), "{}", line(&heap));
}

#[test]
fn after_copies_that_never_reached_the_card_no_line_is_known() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    sent_off(&heap, GRID);
    card_stores(&heap, GRID, 7);
    heap.lanes.direct.lines().unwrap().forget();
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, USED, 0));
    assert!(line(&heap).contains("left_to_card_mb=0.000 changed_of_card_kb=0.0 not_known_kb=32.8"));
}

/// A word of the card's reads as changed at the job's first look, goes up, and is what it was at the second one.
#[test]
fn a_word_that_flips_back_while_the_job_writes_goes_up_again() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    sent_off(&heap, GRID);
    card_stores(&heap, GRID, 7);
    let looks = std::cell::Cell::new(0);
    let word = GRID.0 + 0x100;
    let read = |src: usize, dst: *mut u8, len: usize| {
        // SAFETY: memory of `len` bytes, cut for this read.
        let bytes = unsafe {
            std::ptr::write_bytes(dst, 0, len);
            std::slice::from_raw_parts_mut(dst, len)
        };
        if (src..src + len).contains(&word) {
            looks.set(looks.get() + 1);
            if looks.get() == 1 {
                bytes[word - src..word - src + 4].fill(9);
            }
        }
        true
    };
    let io = Io::new(&read, 100);
    (io.begun.set((5, 1)), io.left.set((5, 1)));
    heap.lanes.announce(0, USED.0, USED.1 - USED.0, Event::WriteBackAll, None, &mut (), &io);
    assert!(all(&heap, (word, word + 4), 0), "what the title has there, not what it had for a moment");
    assert!(all(&heap, (GRID.0, word), 7) && all(&heap, (word + 4, GRID.1), 7));
}

#[test]
fn where_the_lists_never_ran_all_goes_up() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    sent_off(&heap, GRID);
    card_stores(&heap, GRID, 7);
    heap.lanes.direct.lines().unwrap().never_ran();
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, USED, 0));
}

#[test]
fn what_the_title_changed_in_a_block_of_the_cards_goes_up_and_is_counted() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    heap.flip(B, (5, 1));
    heap.flip(A, (5, 1));
    sent_off(&heap, GRID);
    card_stores(&heap, GRID, 7);
    let (from, to) = (GRID.0 + 8, GRID.0 + 136);
    title.stores((from, to), 9);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, (from, to), 9) && all(&heap, (GRID.0, from), 7) && all(&heap, (to, GRID.1), 7));
    assert!(line(&heap).contains("changed_of_card_kb=0.1 not_known_kb=0.0 over_card_kb=0.0"));
}

#[test]
fn a_part_written_back_where_the_job_writes_too_is_kept_and_over_a_declared_line_it_is_a_fault() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.back(&heap, USED, Event::WriteBackAll);
    // The title fills a block and writes it back, the card fills a count in it, and the job comes round.
    let block = (A.0 + 640, A.0 + 640 + 1024);
    title.stores(block, 1);
    title.back(&heap, block, Event::WriteBack);
    let count = (block.0 + 128, block.0 + 192);
    sent_off(&heap, count);
    card_stores(&heap, count, 46);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, count, 46), "what the block's own write-back sent is known");
    assert!(all(&heap, (count.1, block.1), 1));
    let said = line(&heap);
    assert!(said.contains("over_card_kb=0.0"), "{said}");
    // Its own write-back again: the title has just stored it, says the call, so all of it goes up; here that is over the card's.
    let before = over_card_hits();
    title.back(&heap, block, Event::WriteBack);
    assert!(all(&heap, count, 1) && over_card_hits() > before);
    assert!(line(&heap).contains("over_card_kb=0.1"));
}

fn over_card_hits() -> u64 {
    vesuvite_core::faults::snapshot().iter().filter(|r| (r.subsystem, r.name) == ("gpu.heapfeed", "write_back_over_card")).map(|r| r.count).sum()
}

#[test]
fn a_part_of_a_line_that_went_up_does_not_stand_for_the_rest() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    card_stores(&heap, (A.0, A.0 + 64), 8);
    title.back(&heap, (A.0, A.0 + 32), Event::WriteBack);
    assert!(all(&heap, (A.0, A.0 + 32), 0) && all(&heap, (A.0 + 32, A.0 + 64), 8));
    title.back(&heap, (A.0, A.0 + 64), Event::WriteBackAll);
    assert!(all(&heap, (A.0, A.0 + 64), 0));
}

#[test]
fn after_a_copy_a_line_is_not_known_and_goes_up_again() {
    let (heap, title) = (heap(), Title::new());
    heap.flip(A, (5, 1));
    title.stores(USED, 1);
    title.back(&heap, USED, Event::WriteBackAll);
    // A copy with the bytes of now, which lands after the title's next store went straight in another order.
    let part = (A.0, A.0 + 256);
    title.back(&heap, part, Event::Layer);
    let copies = heap.lanes.take(1);
    assert_eq!((copies.len(), sent(&copies[0])[0]), (1, 1));
    sent_off(&heap, USED);
    card_stores(&heap, USED, 5);
    title.back(&heap, USED, Event::WriteBackAll);
    assert!(all(&heap, part, 1) && all(&heap, (part.1, USED.1), 5), "unchanged bytes, and there alone they go up");
    assert!(line(&heap).contains("changed_of_card_kb=0.0 not_known_kb=0.3"));
}

#[test]
fn a_declared_write_with_no_size_is_counted_and_leaves_nothing() {
    let heap = heap();
    let lines = heap.lanes.direct.lines().unwrap();
    assert!(!lines.takes(A.0, A.0 + (17 << 20), 0) && !lines.takes(0, 0, 0) && !lines.takes(A.0, usize::MAX, 0));
    heap.flip(A, (5, 1));
    assert!(!lines.was_the_cards(A.0 + 64) && line(&heap).contains("unsized_card_writes=2.0"));
    assert!(!lines.was_the_cards(A.0 + 4));
    lines.stamp(&[(A.0 + 4, A.0 + 128)]);
    heap.flip(B, (5, 1));
    assert!(!lines.was_the_cards(A.0 + 3) && lines.was_the_cards(A.0 + 4) && lines.was_the_cards(A.0 + 127) && !lines.was_the_cards(A.0 + 128) && !lines.was_the_cards(usize::MAX));
}

/// The stamp has the turn below and the line's words above.
#[test]
fn a_line_is_the_cards_in_the_turn_of_its_stamp_whatever_words_it_has() {
    let heap = heap();
    let lines = heap.lanes.direct.lines().unwrap();
    heap.flip(A, (5, 1));
    lines.stamp(&[(A.0 + 4, A.0 + 128)]);
    assert!(lines.any_is_the_cards(A.0 + 64, A.0 + 65, 0) && lines.any_is_the_cards(A.0 + 100, A.0 + 400, 0));
    assert!(!lines.any_is_the_cards(A.0, A.0 + 4, 0), "a word of the line that is the title's");
    assert!(!lines.any_is_the_cards(A.0 + 128, A.0 + 400, 0) && !lines.any_is_the_cards(A.0 + 64, A.0 + 64, 0));
    heap.flip(B, (5, 1));
    assert!(!lines.any_is_the_cards(A.0, A.0 + 128, 0));
}

/// Whoever records a list is told of what was declared before it, sent or not.
#[test]
fn a_declared_write_is_known_from_its_recording_by_every_word_it_touches() {
    let heap = heap();
    let lines = heap.lanes.direct.lines().unwrap();
    let declared = |from, to| lines.declared(from, to, 0);
    assert!(!declared(0, usize::MAX), "nothing yet, in the first turn too");
    heap.flip(A, (5, 1));
    // Of its first and its last word it writes two bytes, and of the line they lie in it has no whole word more.
    let block = (A.0 + 0x1002, A.0 + 0x100a);
    lines.declares(block.0, block.1, 0);
    assert!([(0x1000, 0x1001), (0x1004, 0x1005), (0x100b, 0x100c), (0, 0x2000)].iter().all(|&(a, b)| declared(A.0 + a, A.0 + b)));
    assert!(![(0xffc, 0x1000), (0x100c, 0x1040), (0x1004, 0x1004)].iter().any(|&(a, b)| declared(A.0 + a, A.0 + b)), "beside it the title writes");
    assert!(lines.any_is_the_cards(block.0, block.1, 0) && !lines.was_the_cards(A.0 + 0x1004), "the lines' own stamps come with the submission");
    // Whole chunks, and a part at each end.
    lines.declares(A.0 + 0x2f00, A.0 + 0x5010, 0);
    assert!([0x2f00, 0x3000, 0x4ffc, 0x500c].iter().all(|&a| declared(A.0 + a, A.0 + a + 4)));
    assert!(!declared(A.0 + 0x2efc, A.0 + 0x2f00) && !declared(A.0 + 0x5010, A.0 + 0x6000));

    // Lists that never ran say nothing of the others.
    lines.never_ran();
    lines.never_ran();
    heap.flip(B, (5, 1));
    assert!(declared(block.0, block.1) && declared(A.0 + 0x3000, A.0 + 0x3004), "lists of the last turn may be recorded and sent after the flip");
    heap.flip(A, (5, 1));
    assert!(!declared(0, usize::MAX), "the title fills it anew");
}

/// Runs test `name` of this module in a process of its own, where the lists it holds open keep nothing of another test's from ending; true in that process.
fn alone(name: &str) -> bool {
    let module = module_path!().split_once("::").expect("a module of the crate").1;
    crate::test_child::run_in_isolated_child_with("VSV_TEST_HEAP_LINES", &format!("{module}::{name}"), |_| ())
}

/// A list that began now, by its serial; it ends when it is dropped, in a test that fails too.
fn begun() -> (Live, u64) {
    let mut list = Live::default();
    let serial = list.begin();
    (list, serial)
}

#[test]
fn threads_that_declare_words_of_one_line_lose_none() {
    if !alone("threads_that_declare_words_of_one_line_lose_none") {
        return;
    }
    let heap = heap();
    let lines = heap.lanes.direct.lines().unwrap();
    let lists: [(Live, u64); 4] = std::array::from_fn(|_| begun());
    let writers = lists.each_ref().map(|list| list.1);
    for round in 0..200 {
        heap.flip(if round % 2 == 0 { A } else { B }, (5, 1));
        let line = A.0 + 64 * round;
        let go = std::sync::Barrier::new(4);
        std::thread::scope(|threads| {
            for thread in 0..4 {
                let (go, writers) = (&go, &writers);
                threads.spawn(move || {
                    go.wait();
                    (0..4).for_each(|word| lines.declares(line + 4 * (4 * word + thread), line + 4 * (4 * word + thread) + 4, writers[thread]));
                });
            }
        });
        assert!((0..16).all(|word| lines.declared(line + 4 * word, line + 4 * word + 4, 0)), "round {round}");
    }
}

/// However often the title flips: a list may run, on a worker or at its submission, long after its calls.
#[test]
fn a_declared_write_stands_as_long_as_its_list_lives_and_for_who_reads_its_turn() {
    if !alone("a_declared_write_stands_as_long_as_its_list_lives_and_for_who_reads_its_turn") {
        return;
    }
    let heap = heap();
    let lines = heap.lanes.direct.lines().unwrap();
    let flips = |n: usize| (0..n).for_each(|n| heap.flip(if n % 2 == 0 { A } else { B }, (5, 1)));
    let (part, whole) = ((A.0 + 0x1000, A.0 + 0x1010), (A.0 + 0x4000, A.0 + 0x6000));
    let stand = |reader: u64| [part, whole].map(|(from, to)| lines.declared(from, to, reader));

    let (writer_list, writer) = begun();
    [part, whole].into_iter().for_each(|(from, to)| lines.declares(from, to, writer));
    let (reader_list, reader) = begun();
    flips(3);
    let (later_list, later) = begun();
    assert_eq!([0, reader, later].map(stand), [[true; 2]; 3], "it is not through");
    // Another list writes the word beside it: the line has both.
    lines.declares(part.1, part.1 + 4, later);
    assert_eq!(stand(later), [true; 2]);
    drop(writer_list);
    let next = (B.0 + 0x1000, B.0 + 0x1010);
    lines.declares(next.0, next.1, 0);
    assert_eq!([0, later].map(|list| lines.declared(whole.0, whole.1, list)), [false; 2], "the title gives its memory out again");
    assert!(lines.declared(whole.0, whole.1, reader), "but the list that began in its turn has not run");
    drop(later_list);
    flips(2);
    assert_eq!([0, reader].map(|list| lines.declared(next.0, next.1, list)), [false, true], "nor has it for what came after");

    // Longer than turns are told apart.
    flips(100);
    assert_eq!([0, reader].map(stand), [[false; 2], [true; 2]]);
    let (old_list, old) = begun();
    lines.declares(next.0, next.1, old);
    flips(100);
    assert!(lines.declared(next.0, next.1, 0), "its list lives");
    assert_eq!(stand(0), [true; 2], "the oldest turns are one by now, so its life holds their writes too: towards the fault, never towards old bytes");
    drop(old_list);
    assert!(!lines.declared(next.0, next.1, 0));
    assert_eq!([0, reader].map(stand), [[false; 2], [true; 2]]);
    let (young_list, young) = begun();
    assert_eq!(stand(young), [false; 2]);
    drop([reader_list, young_list]);

    // The same of the lists that went.
    let [(writer_list, writer), (_reader_list, reader)] = [(); 2].map(|()| begun());
    lines.goes(part.0, part.1, writer);
    assert!(!lines.declared(part.0, part.1, 0) && lines.went(part.0, part.1, 0));
    flips(3);
    assert!(lines.went(part.0, part.1, 0), "the card has it");
    drop(writer_list);
    assert_eq!([0, reader].map(|list| lines.went(part.0, part.1, list)), [false, true]);
}

/// What the title's small write-backs cost, over blocks taken side by side from one end of a buffer, by one thread and by eight. `--ignored --nocapture`, in an optimized build.
#[test]
#[ignore = "a measurement"]
fn small_write_backs_side_by_side() {
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    let heap = heap();
    heap.flip(A, (5, 1));
    for threads in [1, 8] {
        const WRITES: usize = 400_000;
        let (next, ns, start) = (AtomicUsize::new(0), AtomicU64::new(0), std::sync::Barrier::new(threads));
        std::thread::scope(|scope| {
            for thread in 0..threads {
                let (heap, next, ns, start) = (&heap, &next, &ns, &start);
                scope.spawn(move || {
                    let with = std::cell::Cell::new(0);
                    let read = |_: usize, dst: *mut u8, len: usize| {
                        // SAFETY: memory of `len` bytes, cut for this read.
                        unsafe { std::ptr::write_bytes(dst, with.get(), len) };
                        true
                    };
                    let io = Io::new(&read, 100);
                    (io.begun.set((5, 1)), io.left.set((5, 1)));
                    start.wait();
                    let began = Instant::now();
                    loop {
                        let n = next.fetch_add(1, Relaxed);
                        if n >= WRITES {
                            break;
                        }
                        with.set((n / 700) as u8);
                        heap.lanes.announce(thread, A.0 + n % 700 * 180, 177, Event::WriteBack, None, &mut (), &io);
                    }
                    ns.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                });
            }
        });
        println!("{threads} threads: {} ns a write, of a thread's time", ns.load(Relaxed) / WRITES as u64);
    }
}
