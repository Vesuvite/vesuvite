use std::cell::{Cell, RefCell, UnsafeCell};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::sync::mpsc;

use vesuvite_gpu_abi::view_record::{self, Content, VIEW_WORDS, WORD_SLOT};

use super::*;

/// Aligned title memory for records, shared by threads as the title's heap is.
#[repr(align(64))]
struct Line(UnsafeCell<[Words; 2]>);

struct Memory(Box<[Line]>);

// SAFETY: the tests write a record only with its place taken, or word 4 alone and atomically.
unsafe impl Sync for Memory {}

impl Memory {
    fn new(places: u32) -> Self {
        Self((0..places.div_ceil(2)).map(|_| Line(UnsafeCell::new([[0; VIEW_WORDS]; 2]))).collect())
    }

    fn at(&self, place: u32) -> *mut Words {
        self.0[place as usize / 2].0.get().cast::<Words>().wrapping_add(place as usize % 2)
    }

    fn store(&self, place: u32, words: Words) {
        // SAFETY: inside the memory; the caller has the place.
        unsafe { self.at(place).write_volatile(words) }
    }

    fn load(&self, place: u32) -> Words {
        // SAFETY: as above.
        unsafe { self.at(place).read_volatile() }
    }

    fn store_slot(&self, place: u32, slot: u32) {
        // SAFETY: as above; word 4 is stored alone, as lock C's holder stores it.
        unsafe { AtomicU32::from_ptr(self.at(place).cast::<u32>().add(WORD_SLOT)) }.store(slot, SeqCst);
    }
}

fn buffer(slot: u32, key: u64) -> Words {
    let small = key % 4096;
    view_record::pack(Content::Memory { address: 0x2100_0000 + 16 * small, size: 64 + small, stride: 4, slot }, key).unwrap()
}

fn image(number: u32, slot: u32, key: u64) -> Words {
    view_record::pack(Content::Numbered { number, slot }, key).unwrap()
}

fn all(_: &Words) -> bool {
    true
}

const PLACES: u32 = 200;
const SENT: u32 = 160;

/// The callers of later slices in small: they count, and store the records.
struct Rig {
    memory: Memory,
    places: Places,
    slots: RefCell<BTreeMap<u32, i64>>,
    numbers: RefCell<BTreeMap<u32, i64>>,
    /// The card's copy of the sent places.
    card: RefCell<BTreeMap<u32, Words>>,
    keys: Cell<u64>,
}

/// The slot number `n` shows in a [`Rig`].
fn slot_of(number: u32) -> u32 {
    1000 + number
}

impl Rig {
    fn new() -> Self {
        let memory = Memory::new(PLACES);
        // SAFETY: the rig keeps the memory as long as the places.
        let places = unsafe { Places::new(memory.at(0) as u64, PLACES, SENT) };
        Self { memory, places, slots: RefCell::default(), numbers: RefCell::default(), card: RefCell::default(), keys: Cell::new(1) }
    }

    fn count(&self, what: Holds, by: i64) {
        match what {
            // Slot 0 is null for ever: nobody counts it.
            Holds::Empty | Holds::Buffer(0) | Holds::Held(0) => {}
            Holds::Buffer(slot) | Holds::Held(slot) => *self.slots.borrow_mut().entry(slot).or_default() += by,
            Holds::Number(number) => *self.numbers.borrow_mut().entry(number).or_default() += by,
        }
    }

    fn write(&self, place: u32, now: Written) -> Words {
        let key = self.keys.replace(self.keys.get() + 1);
        let record = match now {
            Written::Empty => [0; VIEW_WORDS],
            Written::Buffer(slot) => buffer(slot, key),
            Written::Number(number) => image(number, slot_of(number), key),
        };
        let busy = self.places.take(place);
        self.count(now.into(), 1);
        self.memory.store(place, record);
        self.count(busy.write(now), -1);
        record
    }

    /// As `copy_simple` does it: from the last place back where the target overlaps the source past its start.
    fn copy(&self, from: u32, to: u32, count: u32) {
        let back = to > from && to < from + count;
        for k in 0..count {
            let k = if back { count - 1 - k } else { k };
            let Some((source, target)) = self.places.take_two(from + k, to + k) else { continue };
            let now = source.was().copied();
            self.count(now.into(), 1);
            self.memory.store(to + k, self.memory.load(from + k));
            self.count(target.write(now), -1);
        }
    }

    fn free(&self, place: u32) {
        let held = self.places.take(place).hold(|number| {
            self.count(Holds::Number(number), -1);
            self.count(Holds::Held(slot_of(number)), 1);
            slot_of(number)
        });
        self.memory.store(place, [0xdead_beef; VIEW_WORDS]);
        drop(held);
    }

    fn give_back(&self, place: u32) {
        let slot = self.places.take(place).give_back().expect("the place was held");
        self.count(Holds::Held(slot), -1);
    }

    fn collect(&self) -> Vec<u32> {
        let mut sent = Vec::new();
        self.places.collect(all, |place, record| {
            sent.push(place);
            self.card.borrow_mut().insert(place, record);
        });
        sent
    }

    fn on_card(&self, place: u32) -> Option<Words> {
        self.card.borrow().get(&place).copied()
    }

    /// What is in use, without what is not.
    fn in_use(&self) -> (Vec<(u32, i64)>, Vec<(u32, i64)>) {
        let used = |counts: &RefCell<BTreeMap<u32, i64>>| counts.borrow().iter().map(|(&k, &n)| (k, n)).filter(|&(_, n)| n != 0).collect();
        (used(&self.slots), used(&self.numbers))
    }

    fn empty_all(&self) {
        for place in 0..PLACES {
            self.free(place);
            self.give_back(place);
        }
    }
}

#[test]
fn overwrites_copies_and_frees_hand_back_all_they_took() {
    let rig = Rig::new();
    rig.write(0, Written::Buffer(5));
    rig.write(1, Written::Number(7));
    rig.write(1, Written::Buffer(5));
    rig.write(2, Written::Number(7));
    rig.write(2, Written::Number(7));
    assert_eq!(rig.in_use(), (vec![(5, 2)], vec![(7, 1)]));
    rig.copy(0, 170, 3);
    rig.copy(2, 0, 1);
    rig.copy(2, 2, 1);
    assert_eq!(rig.in_use(), (vec![(5, 3)], vec![(7, 3)]), "into a persistent table, over another, onto itself");

    rig.free(1);
    rig.free(2);
    assert_eq!(rig.in_use(), (vec![(5, 3), (slot_of(7), 1)], vec![(7, 2)]), "a freed place holds its slot, not its number");
    rig.copy(1, 0, 2);
    assert_eq!(rig.in_use(), (vec![(5, 2), (slot_of(7), 1)], vec![(7, 1)]), "a freed place has no view to copy: 0 is empty, and 1 is used again as empty");
    rig.give_back(2);
    rig.write(2, Written::Number(8));
    assert_eq!(rig.in_use(), (vec![(5, 2)], vec![(7, 1), (8, 1)]));

    rig.empty_all();
    assert_eq!(rig.in_use(), (vec![], vec![]));
}

#[test]
fn an_overlapping_copy_moves_every_view_once_in_both_directions() {
    for (from, to) in [(10, 13), (13, 10)] {
        let rig = Rig::new();
        let written: Vec<Words> =
            (0..8).map(|k| rig.write(from + k, if k % 2 == 0 { Written::Buffer(20 + k) } else { Written::Number(20 + k) })).collect();
        rig.collect();
        rig.copy(from, to, 8);
        assert_eq!(rig.collect(), (to..to + 8).collect::<Vec<_>>());
        for (k, record) in written.iter().enumerate() {
            assert_eq!(rig.on_card(to + k as u32), Some(*record), "{from} to {to}, view {k}");
        }
        rig.empty_all();
        assert_eq!(rig.in_use(), (vec![], vec![]));
    }
}

#[test]
fn a_place_goes_up_once_after_each_write_and_a_persistent_table_never() {
    let rig = Rig::new();
    let first = rig.write(63, Written::Buffer(2));
    let second = rig.write(64, Written::Number(3));
    rig.write(SENT - 1, Written::Buffer(0));
    rig.write(SENT, Written::Buffer(4));
    assert_eq!(rig.collect(), vec![63, 64, SENT - 1]);
    assert_eq!((rig.on_card(63), rig.on_card(64)), (Some(first), Some(second)));
    assert_eq!(rig.collect(), Vec::<u32>::new());
    let third = rig.write(63, Written::Buffer(2));
    assert_eq!(rig.collect(), vec![63]);
    assert_eq!(rig.on_card(63), Some(third));
    rig.write(63, Written::Empty);
    assert_eq!(rig.collect(), vec![63]);
    assert_eq!(rig.on_card(63), Some(view_record::null(0)));
}

#[test]
fn a_place_written_while_it_is_collected_is_collected_again() {
    let rig = Rig::new();
    rig.write(9, Written::Number(1));
    let moved = Cell::new(false);
    rig.places.collect(
        |_| {
            // The slot moves right after the record was read.
            if !moved.replace(true) {
                rig.memory.store_slot(9, 77);
                rig.places.moved(9);
            }
            true
        },
        |_, record| assert_eq!(record[WORD_SLOT], slot_of(1)),
    );
    assert_eq!(rig.collect(), vec![9]);
    assert_eq!(rig.on_card(9).unwrap()[WORD_SLOT], 77);

    rig.write(9, Written::Buffer(3));
    let again = Cell::new(None);
    rig.places.collect(all, |place, _| {
        if again.get().is_none() {
            again.set(Some(rig.write(place, Written::Buffer(4))));
        }
    });
    assert_eq!(rig.collect(), vec![9]);
    assert_eq!(rig.on_card(9), again.get());
}

#[test]
fn a_busy_place_is_neither_collected_nor_lost() {
    let rig = Rig::new();
    let old = rig.write(9, Written::Number(1));
    let next = rig.write(10, Written::Buffer(3));
    let busy = rig.places.take(9);
    assert!(rig.places.try_take(9).is_none());
    assert_eq!(rig.places.beside(9, all), None);
    assert_eq!(rig.collect(), vec![10]);
    assert_eq!(rig.on_card(10), Some(next));
    drop(busy);
    assert_eq!(rig.collect(), vec![9], "let go unwritten, it still has its unsent write");
    assert_eq!(rig.on_card(9), Some(old));

    let busy = rig.places.take(9);
    rig.memory.store_slot(9, 78);
    rig.places.moved(9);
    assert_eq!(rig.collect(), Vec::<u32>::new());
    drop(busy);
    assert_eq!(rig.collect(), vec![9], "its slot moved while a writer waited for lock C");
    assert_eq!(rig.on_card(9).unwrap()[WORD_SLOT], 78);
}

#[test]
fn a_refused_record_waits_with_its_mark_in_ram_and_in_a_held_place() {
    let rig = Rig::new();
    let waits = rig.write(5, Written::Number(1));
    rig.write(6, Written::Number(2));
    let held = rig.write(7, Written::Number(1));
    rig.free(7);
    let filled = |record: &Words| record[WORD_SLOT] != slot_of(1);
    let mut sent = Vec::new();
    rig.places.collect(filled, |place, _| sent.push(place));
    assert_eq!(sent, vec![6]);
    assert_eq!(rig.places.beside(5, filled), None, "nor does it go up to fill a gap");
    assert_eq!(rig.collect(), vec![5, 7]);
    assert_eq!((rig.on_card(5), rig.on_card(7)), (Some(waits), Some(held)));
}

#[test]
fn a_held_place_sends_its_unsent_write_once_and_null_once_when_given_back() {
    let rig = Rig::new();
    let sent = rig.write(4, Written::Number(1));
    rig.collect();
    let unsent = rig.write(5, Written::Number(2));
    rig.free(4);
    rig.free(5);
    rig.free(5);
    assert_eq!(rig.collect(), vec![5]);
    assert_eq!(rig.collect(), Vec::<u32>::new());
    assert_eq!((rig.on_card(4), rig.on_card(5)), (Some(sent), Some(unsent)), "the card keeps both");
    assert_eq!(rig.places.beside(4, all), None, "RAM no longer has what the card shows");

    rig.give_back(4);
    rig.give_back(5);
    assert_eq!(rig.collect(), vec![4, 5]);
    assert_eq!((rig.on_card(4), rig.on_card(5)), (Some(view_record::null(0)), Some(view_record::null(0))));
    assert_eq!(rig.collect(), Vec::<u32>::new());
}

#[test]
fn a_held_place_used_again_sends_the_new_view_and_is_not_given_back() {
    let rig = Rig::new();
    rig.write(5, Written::Number(2));
    rig.free(5);
    let new = rig.write(5, Written::Buffer(9));
    assert_eq!(rig.in_use(), (vec![(9, 1)], vec![]));
    assert_eq!(rig.places.take(5).give_back(), None);
    assert_eq!(rig.collect(), vec![5]);
    assert_eq!(rig.on_card(5), Some(new));
    rig.free(5);
    assert_eq!(rig.collect(), Vec::<u32>::new(), "the first free's record is not found again");
}

#[test]
fn a_refused_submission_sends_its_places_again_also_when_they_were_freed_since() {
    let rig = Rig::new();
    rig.write(3, Written::Buffer(2));
    rig.write(4, Written::Number(1));
    rig.write(5, Written::Number(1));
    let mut batch = vec![];
    rig.places.collect(all, |place, record| batch.push((place, record)));
    let newest = image(1, 99, 4);
    batch.push((4, newest));
    let written = rig.write(3, Written::Buffer(6));
    for place in [4, 5] {
        rig.free(place);
    }
    rig.give_back(5);
    for (place, record) in batch.into_iter().rev() {
        rig.places.not_sent(place, record);
    }
    assert_eq!(rig.collect(), vec![3, 4, 5]);
    assert_eq!((rig.on_card(3), rig.on_card(4), rig.on_card(5)), (Some(written), Some(newest), Some(view_record::null(0))));
}

#[test]
fn only_a_place_of_this_memory_is_found() {
    let rig = Rig::new();
    let start = rig.memory.at(0) as u64;
    assert_eq!(rig.places.find(start), Some(0));
    assert_eq!(rig.places.find(start + 32 * u64::from(PLACES - 1)), Some(PLACES - 1));
    for outside in [0, start - 32, start + 16, start + 32 * u64::from(PLACES), u64::MAX - 31] {
        assert_eq!(rig.places.find(outside), None, "{outside:#x}");
    }
}

/// Runs `work` on threads of its own and fails if one is not done in time.
fn all_end(work: Vec<Box<dyn FnOnce() + Send>>) {
    let (done, wait) = mpsc::channel();
    let count = work.len();
    for one in work {
        let done = done.clone();
        std::thread::spawn(move || {
            let _ = done.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(one)).is_ok());
        });
    }
    drop(done);
    for n in 0..count {
        let ended = crate::test_child::within_waits(60, |one| match wait.recv_timeout(one) {
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            ended => Some(ended),
        });
        let well = ended.and_then(Result::ok).unwrap_or_else(|| panic!("{n} of {count} threads ended"));
        assert!(well, "a thread panicked");
    }
}

fn shared(count: u32) -> &'static (Memory, Places) {
    let memory = Memory::new(count);
    // SAFETY: the memory is leaked with its places.
    let places = unsafe { Places::new(memory.at(0) as u64, count, count) };
    Box::leak(Box::new((memory, places)))
}

#[test]
fn two_threads_copying_crosswise_end() {
    let (memory, places) = shared(2);
    for place in 0..2 {
        memory.store(place, buffer(10 + place, u64::from(place)));
        let _ = places.take(place).write(Written::Buffer(10 + place));
    }
    let copies = |from: u32, to: u32| -> Box<dyn FnOnce() + Send> {
        Box::new(move || {
            for _ in 0..100_000 {
                let (source, target) = places.take_two(from, to).unwrap();
                memory.store(to, memory.load(from));
                let _ = target.write(source.was().copied());
            }
        })
    };
    all_end(vec![copies(0, 1), copies(1, 0)]);
    assert_eq!(places.take(0).was(), places.take(1).was());
    assert_eq!(memory.load(0), memory.load(1));
}

/// Ends the collecting thread with the last writer, also one that panics.
struct StopAfterLast {
    left: &'static AtomicU32,
    stop: &'static AtomicBool,
}

impl Drop for StopAfterLast {
    fn drop(&mut self) {
        if self.left.fetch_sub(1, SeqCst) == 1 {
            self.stop.store(true, SeqCst);
        }
    }
}

#[test]
fn whatever_threads_do_the_card_ends_with_what_each_place_holds() {
    const COUNT: u32 = 70;
    const WRITERS: u32 = 4;
    let (memory, places) = shared(COUNT);
    let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    let (card_out, card_in) = mpsc::channel();
    let (held_out, held_in) = mpsc::channel();
    let mut work: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
    let left: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(WRITERS)));
    for writer in 0..WRITERS {
        let held_out = held_out.clone();
        work.push(Box::new(move || {
            let _last = StopAfterLast { left, stop };
            // The last record of each place this thread freed, and only its own places are freed.
            let mut held: BTreeMap<u32, Words> = BTreeMap::new();
            let mut random = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(u64::from(writer) + 1);
            for step in 0..60_000u64 {
                random = random.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                let place = (random >> 40) as u32 % COUNT;
                let own = place / WRITERS * WRITERS + writer;
                if own < COUNT && random >> 60 == 0 {
                    if held.remove(&own).is_some() {
                        assert!(places.take(own).give_back().is_some(), "nobody else used the freed place {own}");
                    } else {
                        let busy = places.take(own);
                        let last = match busy.was() {
                            Holds::Empty => view_record::null(0),
                            _ => memory.load(own),
                        };
                        let freed = busy.hold(|_| 1);
                        memory.store(own, [0xdead_beef; VIEW_WORDS]);
                        drop(freed);
                        held.insert(own, last);
                    }
                    continue;
                }
                let busy = places.take(place);
                if matches!(busy.was(), Holds::Held(_)) {
                    continue;
                }
                memory.store(place, buffer(1, u64::from(writer) << 32 | step));
                let _ = busy.write(Written::Buffer(1));
            }
            held_out.send(held).unwrap();
        }));
    }
    drop(held_out);
    work.push(Box::new(move || {
        let mut card: BTreeMap<u32, Words> = BTreeMap::new();
        loop {
            let last = stop.load(SeqCst);
            places.collect(all, |place, record| {
                view_record::unpack(record).unwrap_or_else(|e| panic!("place {place} went up as {record:x?}: {e:?}"));
                card.insert(place, record);
            });
            if last {
                break;
            }
        }
        card_out.send(card).unwrap();
    }));
    all_end(work);
    let card = card_in.recv().unwrap();
    let held: BTreeMap<u32, Words> = held_in.iter().flatten().collect();
    assert!(!held.is_empty(), "some places end held");
    for place in 0..COUNT {
        let now = match places.take(place).was() {
            Holds::Empty => view_record::null(0),
            Holds::Held(_) => held[&place],
            _ => memory.load(place),
        };
        assert_eq!(card.get(&place), Some(&now), "place {place}");
    }
}

#[test]
fn who_waits_long_says_what_the_place_was_taken_for() {
    let start = Box::leak(vec![[0u128; 2]; 9].into_boxed_slice()).as_ptr() as u64;
    // SAFETY: memory of the test's own, for the whole run.
    let places = unsafe { Places::new(start.next_multiple_of(32), 8, 8) };
    let had = places.take_for(3, For::Moved);
    assert!(places.try_take_for(3, For::Collect).is_none());
    assert_eq!(places.entries[3].load(SeqCst) & VALUE, For::Moved as u32, "a try says nothing of itself");
    std::thread::scope(|scope| {
        let waits = scope.spawn(|| drop(places.take_for(3, For::View)));
        while !waits_line().contains("moved=") {
            std::thread::yield_now();
        }
        drop(had);
        waits.join().unwrap();
    });
    assert_eq!(places.take(3).was(), Holds::Empty);
}
