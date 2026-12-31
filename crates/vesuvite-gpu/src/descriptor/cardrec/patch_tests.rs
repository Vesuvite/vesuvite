//! Submissions in small: a card that runs the steps on memory of its own, and the title's view heap beside it.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

use vesuvite_gpu_abi::graphics_heap::CARD;
use vesuvite_gpu_abi::view_record::Content;

use super::super::places::Written;
use super::super::slots::Slots;
use super::*;

#[path = "patch_links_tests.rs"]
mod with_links;

const FRONT: BufferId = BufferId::from_parts(0x9a01, 1);
const BEHIND: BufferId = BufferId::from_parts(0x9a02, 1);
const NULL: Words = view_record::null(0);

/// Upload memory made so far, by its buffer's index: where, for the card to read.
static UPLOADS: Mutex<BTreeMap<u32, usize>> = Mutex::new(BTreeMap::new());

pub(crate) fn make(want: Want) -> Option<Made> {
    static NEXT: AtomicU32 = AtomicU32::new(0x9b00_0000);
    let id = NEXT.fetch_add(1, SeqCst);
    let data = Vec::leak(vec![0u8; crate::staging::TEST_ARENA as usize]).as_mut_ptr();
    UPLOADS.lock().unwrap().insert(id, data as usize);
    Some(want.made_for_test(id, data))
}

pub(crate) fn make_back(bytes: u64) -> Option<Back> {
    static NEXT: AtomicU32 = AtomicU32::new(0x9b80_0000);
    let id = NEXT.fetch_add(1, SeqCst);
    let data = Vec::leak(vec![0u8; bytes as usize]).as_mut_ptr();
    UPLOADS.lock().unwrap().insert(id, data as usize);
    Some((HostBuffer::new(BufferId::from_parts(id, 1)), data))
}

fn room(at: u64) -> Option<(BufferId, u64)> {
    if HELD.holds(at, 1) { Some((FRONT, at - HELD.at)) } else { CARD.holds(at, 1).then(|| (BEHIND, at - CARD.at)) }
}

/// The room behind the heap, as the card's simulated buffer of it starts.
const BEHIND_FROM: u64 = spare::TAIL.at - CARD.at;

/// The card's two buffers, with the bytes nobody has written yet.
struct Card {
    front: Vec<u8>,
    behind: Vec<u8>,
    /// Zeroes both ahead of the first submission it takes, as the backend does with new buffers.
    zeroes_first: bool,
}

impl Card {
    fn new(zeroes_first: bool) -> Self {
        Self { front: vec![0xee; HELD.len as usize], behind: vec![0xee; (CARD.end() - spare::TAIL.at) as usize], zeroes_first }
    }

    fn run(&mut self, steps: &[Step]) {
        if std::mem::take(&mut self.zeroes_first) {
            self.front.fill(0);
            self.behind.fill(0);
        }
        let mut written: Vec<(BufferId, u64, u64)> = Vec::new();
        for step in steps {
            let (dst, src, regions) = match step {
                Step::Copy { dst, src, regions } => (dst, src, regions),
                Step::Wait => {
                    written.clear();
                    continue;
                }
                Step::ReadBack { dst, src: FRONT, region } => {
                    let to = UPLOADS.lock().unwrap()[&dst.index()] + region.dst_offset as usize;
                    let bytes = &self.front[region.src_offset as usize..][..region.size as usize];
                    // SAFETY: leaked read back memory of all shots.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, bytes.len()) };
                    continue;
                }
                other => panic!("{other:?}"),
            };
            let from = UPLOADS.lock().unwrap()[&src.index()];
            for region in regions {
                let (at, end) = (region.dst_offset, region.dst_offset + region.size);
                assert!(region.size > 0 && written.iter().all(|&(buffer, a, b)| buffer != *dst || end <= a || b <= at), "bytes written twice with no wait between");
                written.push((*dst, at, end));
                let (memory, at) = if *dst == FRONT { (&mut self.front, at) } else { (&mut self.behind, at - BEHIND_FROM) };
                // SAFETY: leaked upload memory, at least as long as any piece of it.
                let bytes = unsafe { std::slice::from_raw_parts((from + region.src_offset as usize) as *const u8, region.size as usize) };
                memory[at as usize..][..bytes.len()].copy_from_slice(bytes);
            }
        }
    }

    fn records(&self, range: TitleRange) -> Vec<Words> {
        let (memory, from) = if range == HELD { (&self.front, 0) } else { (&self.behind, (range.at - spare::TAIL.at) as usize) };
        memory[from..][..range.len as usize].as_chunks::<32>().0.iter().map(record_of).collect()
    }

    fn at(&self, place: u32) -> Words {
        record_of(self.front[32 * place as usize..].first_chunk().unwrap())
    }

    /// As the check reads it back.
    fn read_back(&self) -> Vec<Words> {
        CHECKED.into_iter().flat_map(|range| self.records(range)).collect()
    }
}

struct Rig {
    memory: *mut Words,
    places: Places,
    versions: Versions,
    copy: &'static CardCopy,
    card: RefCell<Card>,
    number: Cell<u64>,
    keys: Cell<u64>,
}

fn buffer(slot: u32, key: u64) -> Words {
    view_record::pack(Content::Memory { address: 0x2100_0000 + 16 * (key % 4096), size: 64, stride: 4, slot }, key).unwrap()
}

fn image(slot: u32, key: u64) -> Words {
    view_record::pack(Content::Numbered { number: 7, slot }, key).unwrap()
}

impl Rig {
    fn new() -> Self {
        Self::with(true, make)
    }

    fn with(zeroes_first: bool, make: fn(Want) -> Option<Made>) -> Self {
        let memory = Vec::leak(vec![[0u128; 2]; spare::VIEW_PLACES as usize + 1]).as_mut_ptr();
        let start = (memory as u64).next_multiple_of(32);
        // SAFETY: leaked.
        let places = unsafe { Places::new(start, spare::VIEW_PLACES, spare::VIEW_PLACES) };
        let copy = Box::leak(Box::new(CardCopy::new(make, make_back)));
        let versions = Versions::new(Box::leak(Box::new(Slots::new(64))));
        Self { memory: start as *mut Words, places, versions, copy, card: RefCell::new(Card::new(zeroes_first)), number: Cell::new(0), keys: Cell::new(1) }
    }

    fn put(&self, place: u32, record: Words, now: Written) {
        let busy = self.places.take(place);
        // SAFETY: inside the leaked memory, with the place taken.
        unsafe { self.memory.add(place as usize).write_volatile(record) };
        let _ = busy.write(now);
    }

    fn key(&self) -> u64 {
        self.keys.replace(self.keys.get() + 1)
    }

    fn write(&self, place: u32) -> Words {
        let record = buffer(5, self.key());
        self.put(place, record, Written::Buffer(5));
        record
    }

    fn write_image(&self, place: u32, slot: u32) -> Words {
        let record = image(slot, self.key());
        self.put(place, record, Written::Number(7));
        record
    }

    fn free(&self, place: u32) {
        let _held = self.places.take(place).hold(|_| 9);
        // SAFETY: as in `put`.
        unsafe { self.memory.add(place as usize).write_volatile([0; VIEW_WORDS]) };
    }

    fn collect(&self) -> Patches {
        self.number.set(self.number.get() + 1);
        self.copy.collect(&self.places, self.number.get(), &room)
    }

    /// The rest of a submission the queue takes.
    fn send(&self, mut patches: Patches) {
        patches.before_lists(&self.places, &self.versions, |_| false);
        self.run(patches);
    }

    fn run(&self, mut patches: Patches) {
        self.card.borrow_mut().run(patches.steps());
        let _ = patches.sent();
    }

    fn submit(&self) {
        self.send(self.collect());
    }

    fn on_card(&self, place: u32) -> Words {
        self.card.borrow().at(place)
    }

    fn compare(&self) -> Compared {
        compare(self.copy, &self.places, &self.card.borrow().read_back())
    }

    /// Nothing waits and nothing differs.
    fn assert_equal(&self, held: u32) {
        let compared = spare::VIEW_PLACES - held;
        assert_eq!(self.compare(), Compared { compared, held, ..Compared::default() });
    }
}

/// The regions of the last copy: first place and count.
fn regions(patches: &Patches) -> Vec<(u32, u32)> {
    let copies = patches.steps().iter().rev().find(|step| !matches!(step, Step::ReadBack { .. }));
    let Some(Step::Copy { dst: FRONT, regions, .. }) = copies else { panic!("no records: {:?}", patches.steps()) };
    regions.iter().map(|r| ((r.dst_offset / RECORD) as u32, (r.size / RECORD) as u32)).collect()
}

#[test]
fn the_first_submission_fills_all_that_is_never_marked_behind_the_cards_own_zeroing() {
    for zeroes_first in [true, false] {
        let rig = Rig::with(zeroes_first, make);
        let record = rig.write(100_000);
        rig.submit();
        assert_eq!(rig.on_card(100_000), record, "behind the null records, not under them");
        let card = rig.card.borrow();
        for place in [0, 99_999, 100_001, spare::VIEW_PLACES - 1] {
            assert_eq!(card.at(place), NULL, "place {place}");
        }
        assert_eq!(card.records(spare::NULL_TABLE), vec![NULL; 1024]);
        for range in [spare::TAIL, spare::ZEROS, spare::SINK] {
            assert!(card.records(range).iter().all(|&record| record == [0; VIEW_WORDS]), "{range:?}");
        }
        drop(card);
        rig.assert_equal(0);
        // It goes once: a later submission would put null records over the marked ones.
        rig.submit();
        assert_eq!(rig.on_card(100_000), record);
    }
}

#[test]
fn a_refused_first_submission_is_filled_by_the_next() {
    let rig = Rig::new();
    let record = rig.write(4);
    let mut refused = rig.collect();
    refused.before_lists(&rig.places, &rig.versions, |_| false);
    drop(refused);
    rig.submit();
    assert_eq!(rig.on_card(4), record);
    rig.assert_equal(0);
}

#[test]
fn a_refused_submission_sends_its_places_again_also_one_freed_since() {
    let rig = Rig::new();
    rig.submit();
    let (kept, freed, again, given_back) = (rig.write(10), rig.write(20), rig.write(30), rig.write(40));
    // Refused at every point: before its second collect, and after it.
    let early = rig.collect();
    drop(early);
    let mut late = rig.collect();
    late.before_lists(&rig.places, &rig.versions, |_| false);
    drop(late);
    rig.free(20);
    rig.free(40);
    assert_eq!(rig.places.take(40).give_back(), Some(5));
    let newer = rig.write(30);
    assert_ne!(again, newer);
    rig.submit();
    assert_eq!([10, 20, 30, 40].map(|place| rig.on_card(place)), [kept, freed, newer, NULL], "{given_back:x?} was given back");
    rig.assert_equal(1);
}

#[test]
fn of_two_refused_submissions_a_place_freed_since_shows_the_newer_record() {
    let rig = Rig::new();
    rig.submit();
    rig.write(7);
    let first = rig.collect();
    let newer = rig.write(7);
    let second = rig.collect();
    rig.free(7);
    // Whatever the order they are dropped in.
    drop(second);
    drop(first);
    rig.submit();
    assert_eq!(rig.on_card(7), newer);
}

#[test]
fn an_objects_place_marked_after_point_1_waits_for_the_next_submission() {
    let rig = Rig::new();
    rig.submit();
    let early = rig.write_image(1, 50);
    let mut patches = rig.collect();
    let (object, streamed, raw) = (rig.write_image(2, 60), rig.write_image(3, 70), rig.write(4));
    let same = rig.write_image(1, 60);
    // Slot 60's fill came behind the objects' uploads of this submission.
    patches.before_lists(&rig.places, &rig.versions, |slot| slot == 60);
    assert_eq!(regions(&patches), [(1, 1), (3, 2)], "the gap is an object's place: not filled either");
    rig.run(patches);
    assert_eq!([1, 2, 3, 4].map(|place| rig.on_card(place)), [early, NULL, streamed, raw]);
    rig.submit();
    assert_eq!([1, 2].map(|place| rig.on_card(place)), [same, object], "its fill was taken ahead of this one");
    rig.assert_equal(0);
}

#[test]
fn a_place_written_while_it_is_collected_goes_again() {
    let rig = Rig::new();
    rig.submit();
    let mut patches = rig.collect();
    let (old, _) = (rig.write_image(1, 50), rig.write_image(300, 50));
    let new = Cell::new(None);
    patches.before_lists(&rig.places, &rig.versions, |_| {
        // Place 1 is through by the time the question for place 300 is asked: the writer comes behind the collected record.
        if new.get().is_none() && rig.places.try_take(300).is_none() && rig.places.try_take(1).is_some() {
            new.set(Some(rig.write(1)));
        }
        false
    });
    rig.run(patches);
    assert_eq!(rig.on_card(1), old);
    rig.submit();
    assert_eq!(rig.on_card(1), new.get().expect("the writer came in between"));
    rig.assert_equal(0);
}

#[test]
fn near_places_travel_as_one_region_and_a_freed_one_between_them_splits_it() {
    let rig = Rig::new();
    let beside = rig.write(12);
    rig.write(1002);
    rig.submit();
    rig.free(1002);
    let (a, b) = (rig.write(10), rig.write(10 + 1 + JOIN_PLACES));
    rig.write(100);
    rig.write(100 + 2 + JOIN_PLACES);
    rig.write(1000);
    rig.write(1003);
    let mut patches = rig.collect();
    patches.before_lists(&rig.places, &rig.versions, |_| false);
    assert_eq!(regions(&patches), [(10, JOIN_PLACES + 2), (100, 1), (102 + JOIN_PLACES, 1), (1000, 1), (1003, 1)]);
    let shown = rig.on_card(1002);
    rig.run(patches);
    assert_eq!([10, 11, 12, 11 + JOIN_PLACES].map(|place| rig.on_card(place)), [a, NULL, beside, b]);
    assert_eq!(rig.on_card(1002), shown, "lists still show it");
    rig.assert_equal(1);
}

#[test]
fn records_with_no_upload_memory_go_with_a_later_submission() {
    static NONE_LEFT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    let rig = Rig::with(true, |want| if NONE_LEFT.load(SeqCst) { None } else { make(want) });
    let record = rig.write(77);
    let before = NO_UPLOAD_MEMORY.get();
    let mut patches = rig.collect();
    patches.before_lists(&rig.places, &rig.versions, |_| false);
    assert!(patches.steps().is_empty() && NO_UPLOAD_MEMORY.get() > before);
    assert!(patches.lacks_memory(), "so nothing may go");
    drop(patches);
    NONE_LEFT.store(false, SeqCst);
    rig.submit();
    assert_eq!(rig.on_card(77), record);
    rig.assert_equal(0);
}

#[test]
fn with_no_card_memory_the_marks_stay_and_it_is_counted() {
    let rig = Rig::new();
    let record = rig.write(3);
    for missing in [HELD.at, spare::ZEROS.at] {
        let before = NO_CARD_COPY.get();
        let patches = rig.copy.collect(&rig.places, 1, &|at| room(at).filter(|_| !(missing..missing + 4096).contains(&at)));
        assert!(NO_CARD_COPY.get() > before && patches.of.is_none());
    }
    rig.submit();
    assert_eq!(rig.on_card(3), record);
}

#[test]
fn the_check_finds_each_kind_of_wrong_byte_and_no_place_that_waits() {
    let rig = Rig::new();
    let record = rig.write(8);
    rig.write(9);
    rig.submit();
    rig.write(9);
    let waiting = Compared { compared: spare::VIEW_PLACES - 1, waiting: 1, ..Compared::default() };
    assert_eq!(rig.compare(), waiting);
    assert_eq!(rig.compare(), waiting, "the check leaves the mark");
    {
        let mut card = rig.card.borrow_mut();
        card.front[8 * 32 + 16] ^= 1;
        card.front[4000 * 32] ^= 1;
        card.behind[(spare::NULL_TABLE.at - spare::TAIL.at) as usize + 32 * 1023] ^= 1;
        card.behind[(spare::ZEROS.end() - spare::TAIL.at) as usize - 1] = 1;
    }
    let mut wrong = record;
    wrong[4] ^= 1;
    assert_eq!(rig.compare(), Compared { differs: 2, null_table: 1, zeros: 1, first: Some((8, record, wrong)), ..waiting });
}

#[test]
fn writers_beside_submissions_some_refused_leave_the_card_as_ram_is() {
    struct Shared(Rig);
    // SAFETY: the threads touch only the places, the records under their places, and no cell of the rig.
    unsafe impl Sync for Shared {}
    let shared = Shared(Rig::new());
    std::thread::scope(|scope| {
        for writer in 0..4u32 {
            let shared = &shared;
            scope.spawn(move || {
                let Shared(rig) = shared;
                let mut seed = 0x9e37_79b9u32.wrapping_mul(writer + 1);
                for n in 0..20_000u64 {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let place = seed % 700;
                    match seed >> 28 {
                        0..=1 => drop(rig.places.take(place).hold(|_| 9)),
                        2..=3 => _ = rig.places.take(place).give_back(),
                        _ => rig.put(place, buffer(5, n << 8 | u64::from(writer)), Written::Buffer(5)),
                    }
                }
            });
        }
        let Shared(rig) = &shared;
        for n in 0..300 {
            let mut patches = rig.collect();
            patches.before_lists(&rig.places, &rig.versions, |_| false);
            if n % 3 != 1 {
                rig.run(patches);
            }
        }
    });
    let Shared(rig) = &shared;
    rig.submit();
    let found = rig.compare();
    assert_eq!((found.differs, found.waiting, found.compared + found.held), (0, 0, spare::VIEW_PLACES), "{found:x?}");
}

#[test]
fn the_line_names_each_count() {
    let said = line([20, 2000, 2500, 300, 40, 1, 3_000_000], 10);
    assert_eq!(said, "card_records[patches: submissions=2.0 a frame, each places=100 regions=15 bytes=4000; waiting=4.0 a frame; unsent=1; serial_us=300 a frame]");
}

/// What the submit thread pays a frame, with the records written by another thread. `-- --ignored --nocapture`.
#[test]
#[ignore = "a time, for a quiet machine"]
fn what_a_frame_costs() {
    // Places a submission writes, submissions, the first place, places from one to the next.
    let cases = [("nothing written", 0, 0, 1), ("the tour's 14,000, spread", 1750, 0, 7), ("the still street's 3,824 copies into persistent tables", 425, 327_680, 1)];
    for (name, count, first, apart) in cases {
        let rig = Rig::new();
        rig.submit();
        let mut best = std::time::Duration::MAX;
        for round in 0..20u32 {
            let mut took = std::time::Duration::ZERO;
            for part in 0..if count == 425 { 9 } else { 8 } {
                struct Shared<'a>(&'a Rig);
                // SAFETY: this thread only waits while the other one writes.
                unsafe impl Send for Shared<'_> {}
                let shared = Shared(&rig);
                std::thread::scope(|scope| {
                    scope.spawn(move || {
                        let Shared(rig) = { shared };
                        for n in 0..count {
                            rig.write(first + (n * apart + part * count * apart + round) % (spare::VIEW_PLACES - first));
                        }
                    });
                });
                let started = Instant::now();
                let mut patches = rig.collect();
                patches.before_lists(&rig.places, &rig.versions, |_| false);
                took += started.elapsed();
                rig.run(patches);
            }
            best = best.min(took);
        }
        println!("{name}: {:.1} us a frame", best.as_nanos() as f64 / 1000.0);
    }
}
