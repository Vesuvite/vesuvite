//! Memory of the title's that the card lets go while view records say where it is: whatever a list can still find of them, the card has something there.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::Mutex;

use vesuvite_gpu_abi::view_record::{self, UNMADE_SLOT, WORD_SLOT, ZEROS};

use super::tables::memory;
use super::threads::{loaded_whole, random};
use super::versions::{bind, copy, tables};
use super::*;
use crate::descriptor::cardrec::memory_moved;
use crate::descriptor::cardrec::places::Words;
use crate::descriptor::cardrec::slots::slots_tests::Defer;
use crate::descriptor::cardrec::test_rig::{BLOCK, PLACES};
use crate::descriptor::cardrec::write::GONE_BEHIND;
use crate::descriptor::key_for;
use crate::reclaim::HOST;
use crate::shadow::{leave_memory, leaving_bytes, leaving_now};

/// Blocks of a buffer of pieces, whose lists are done when it goes; from [`COPIES`] on, of named copies, which are released with lists open.
const PIECES: u64 = vesuvite_gpu_abi::address_map::PIECES.at;
const COHERENT: u64 = 0x5_E000_0000;
const BLOCKS: u64 = 12;
const COPIES: u64 = 6;
/// Whether the driver has given each block's addresses out: a read anywhere else ends the device.
static MAPPED: [AtomicBool; BLOCKS as usize] = [const { AtomicBool::new(true) }; BLOCKS as usize];
/// Blocks that went.
static WENT: AtomicU32 = AtomicU32::new(0);

struct Goes(u64);

impl Drop for Goes {
    fn drop(&mut self) {
        assert!(MAPPED[self.0 as usize].swap(false, SeqCst), "once");
        WENT.fetch_add(1, SeqCst);
    }
}

fn start(block: u64) -> u64 {
    if block < COPIES { PIECES + block * BLOCK } else { COHERENT + block * BLOCK }
}

/// As a buffer of pieces goes: no answer, then the notice, then the memory.
fn let_go(rig: &Rig, block: u64) {
    rig.card.away.lock().unwrap().insert(start(block) / BLOCK);
    memory_moved(start(block), start(block) + BLOCK);
    leave_memory(BLOCK, Goes(block));
}

/// New memory at the addresses of a block that went.
fn made(rig: &Rig, block: u64) {
    assert!(!MAPPED[block as usize].swap(true, SeqCst), "the driver has the addresses again");
    rig.card.away.lock().unwrap().remove(&(start(block) / BLOCK));
    memory_moved(start(block), start(block) + BLOCK);
}

fn buffer(at: u64, [format, count, stride, flags]: [u32; 4]) -> View {
    let mut resource = [0; 14];
    (resource[0], resource[4]) = (1, 0x1000);
    let mut desc = [0; 16];
    desc[..10].copy_from_slice(&[format, 1, 0x1688, 0, 0, 0, count, stride, flags, 0]);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(false, resource, desc)
}

/// Constants, raw bytes, structures or texels of `block`, by `kind`.
fn view(block: u64, kind: u32) -> View {
    let at = start(block) + 256 * u64::from(kind);
    match kind % 4 {
        0 => View::Constant(at, 256),
        1 => buffer(at, [39, 16, 0, 1]),
        2 => buffer(at, [0, 4, 32, 0]),
        _ => buffer(at, [10, 16, 0, 0]),
    }
}

fn address(record: &Words) -> u64 {
    u64::from(record[1]) << 32 | u64::from(record[0])
}

fn mapped(at: u64) -> bool {
    ZEROS.holds(at, 1) || (0..BLOCKS).any(|block| at.wrapping_sub(start(block)) < BLOCK && MAPPED[block as usize].load(SeqCst))
}

/// A shader follows `record`: by its address with no look at the rest, as constants are, and through its slot.
#[track_caller]
fn read(rig: &Rig, record: &Words) {
    if record[5] == 0 {
        return;
    }
    assert!(mapped(address(record)), "the device is lost: nothing at {:#x}", address(record));
    let slot = record[WORD_SLOT] & SLOT_MASK;
    if slot != NULL_SLOT && slot != UNMADE_SLOT {
        let shown = rig.card.at(slot).expect("a slot a list may name shows something");
        if let InSlot::Buffer(at, _) = shown {
            assert!(mapped(at), "the device is lost: slot {slot} shows nothing at {at:#x}");
        }
    }
}

/// A title's list from its `Reset` to its end, in both clocks.
struct List<'a>(&'a Rig, u64, u64);

impl<'a> List<'a> {
    fn begin(rig: &'a Rig) -> Self {
        Self(rig, HOST.begin(), rig.lists.begin())
    }

    fn done(self) {
        crate::reclaim::release(HOST.end(self.1).ready);
        let _ = self.0.lists.end(self.2);
        crate::frame::reap();
    }
}

/// Submissions that the card's copy of the records keeps up with.
fn submissions(rig: &Rig, many: u32) {
    for _ in 0..many {
        rig.submit();
        collected(rig);
        crate::frame::reap();
    }
}

alone!(what_a_list_has_in_its_push_data_is_there_until_it_is_done, |rig| {
    let views = [0, 1, 2, 3].map(|kind| view(0, kind));
    (0..4).zip(&views).for_each(|(place, view)| rig.write(place, view));
    rig.write(4, &view(1, 1));
    let early = List::begin(rig);
    let pushed = [0, 1, 2, 3].map(|place| rig.words(place));
    let_go(rig, 0);
    // It begins behind the release, and no submission has written the records anew.
    let late = List::begin(rig);
    let filled = [0, 1, 2, 3].map(|place| rig.words(place));
    assert_eq!(filled, pushed);
    submissions(rig, 5);
    // Both are closed and sent only now.
    pushed.iter().chain(&filled).for_each(|record| read(rig, record));
    for (place, view) in (0..4).zip(&views) {
        let record = rig.words(place);
        assert_eq!((address(&record), record[WORD_SLOT], rig.homeless(place)), (ZEROS.at, NULL_SLOT, true));
        assert_eq!(crate::descriptor::view_with_key(rig.handle(place), false), (key_for(view), Some(view.clone())), "today's readers");
    }
    assert_eq!(address(&rig.words(4)), start(1) + 256, "its neighbour stays");
    assert_eq!((GONE_BEHIND.get(), leaving_now(), leaving_bytes()), (4, 0, [BLOCK; 2]), "it has its ticket");
    early.done();
    assert!(MAPPED[0].load(SeqCst), "the second list may read it");
    late.done();
    assert!(!MAPPED[0].load(SeqCst));
    assert_eq!(leaving_bytes(), [0, BLOCK]);
    let after = List::begin(rig);
    (0..5).for_each(|place| read(rig, &rig.words(place)));
    after.done();
    rig.settle();
    rig.all_given_back();
});

alone!(memory_waits_until_the_cards_own_copy_has_caught_up, |rig| {
    rig.write(0, &view(0, 1));
    let_go(rig, 0);
    rig.submit();
    for _ in 0..4 {
        // A place was busy, or the submission did not go.
        rig.submit_behind(false);
        crate::frame::reap();
        assert!(MAPPED[0].load(SeqCst), "an index may still lead to the old record");
    }
    rig.submit();
    crate::frame::reap();
    assert!(!MAPPED[0].load(SeqCst));
    rig.all_given_back();
});

alone!(a_view_written_meanwhile_stays_and_memory_that_comes_back_is_found, |rig| {
    rig.write(0, &view(0, 1));
    rig.write(1, &view(0, 1));
    let_go(rig, 0);
    rig.write(1, &view(1, 2));
    let kept = rig.words(1);
    // And one of the memory that goes: it is not there for a new record.
    rig.write(2, &view(0, 1));
    assert!(rig.homeless(2));
    submissions(rig, 3);
    assert_eq!((rig.words(1), GONE_BEHIND.get()), (kept, 1), "nothing is made null that was written since");
    made(rig, 0);
    submissions(rig, 1);
    for place in [0, 2] {
        rig.slot(place, &view(0, 1), start(0) + 256);
    }
    rig.all_given_back();
});

#[test]
fn a_version_made_before_is_not_bound_once_its_memory_went() {
    if !alone(module_path!(), "a_version_made_before_is_not_bound_once_its_memory_went") {
        return;
    }
    let rig = &Rig::over(memory(4096), 4096, 1 << 13).installed();
    let table = tables(rig, &[(2, [&[1], &[], &[0]])])[0];
    rig.write(0, &view(0, 0));
    rig.write(1, &view(0, 1));
    (0..2).for_each(|n| copy(rig, n, table + n));
    let list = List::begin(rig);
    let before = bind(rig, table);
    let_go(rig, 0);
    let same = bind(rig, table);
    assert!(Arc::ptr_eq(&before, &same), "no submission has looked yet, and the list is open");
    submissions(rig, 4);
    let after = bind(rig, table);
    assert_ne!((before.card(), before.records()), (after.card(), after.records()));
    before.records().iter().for_each(|record| read(rig, record));
    list.done();
    assert!(!MAPPED[0].load(SeqCst));
    after.records().iter().for_each(|record| read(rig, record));
    assert_eq!(address(&after.records()[0]), ZEROS.at, "constants are loaded before any look at their size");
}

/// The usual order for views of the title's resource objects: they end with the buffer, and the memory it lay in goes later.
#[test]
fn a_record_whose_view_has_ended_names_nothing_once_its_memory_goes() {
    if !alone(module_path!(), "a_record_whose_view_has_ended_names_nothing_once_its_memory_goes") {
        return;
    }
    let rig = &Rig::over(memory(4096), 4096, 1 << 13).installed();
    let tables = tables(rig, &[(2, [&[0, 1][..], &[], &[]]); 3]);
    // Released with a submission before the memory goes, with none, and a named copy that lists may pick.
    for (n, block) in (0..).zip([0, 1, COPIES]) {
        let table = tables[n as usize];
        let object = crate::resource::test_buffer_at(start(block), 4096);
        let words = |format: u32, count: u32, stride: u32| Some([format, 1, 0x1688, 0, 0, 0, count, stride, 0, 0]);
        // Structures and texels: both are read through their slot.
        let views = [words(0, 4, 32), words(10, 16, 0)].map(|words| View::Shader(object as usize, words));
        let first = 4 * n;
        for (n, view) in (0..).zip(&views) {
            rig.write(first + n, view);
            copy(rig, first + n, table + n);
        }
        let list = List::begin(rig);
        let before = bind(rig, table);
        assert_eq!(before.records().iter().map(address).collect::<Vec<_>>(), [start(block); 2]);
        let key = u64::from(rig.words(first)[7]) << 32 | u64::from(rig.words(first)[6]);
        assert!(crate::descriptor::view_of_key(key).is_some());
        test_release(object);
        assert!(crate::descriptor::view_of_key(key).is_none(), "it ended with the buffer");
        if block == 0 {
            submissions(rig, 2);
        }
        let_go(rig, block);
        submissions(rig, 4);
        before.records().iter().for_each(|record| read(rig, record));
        list.done();
        submissions(rig, 3);
        assert!(!MAPPED[block as usize].load(SeqCst));
        let after = bind(rig, table);
        for record in [0, 1].map(|n| rig.words(first + n)).iter().chain(after.records()) {
            read(rig, record);
            assert_eq!((address(record), record[2], record[WORD_SLOT]), (ZEROS.at, 0, NULL_SLOT), "null, and no slot of its shows what is gone");
        }
    }
    rig.settle();
    assert_eq!((rig.all.slots.fill().away, GONE_BEHIND.get()), (0, 0));
}

alone!(only_places_without_a_final_address_are_looked_through_at_a_submission, |rig| {
    (0..20).for_each(|place| rig.write(place, &view(u64::from(place % 5), place)));
    assert_eq!((rig.all.homeless().len(), rig.all.unmoved.all_nowhere().len()), (0, 0));
    let_go(rig, 0);
    submissions(rig, 1);
    assert_eq!((rig.all.homeless().len(), rig.all.unmoved.all_nowhere().len()), (4, 4));
    rig.write(0, &view(1, 0));
    rig.write(5, &View::Shader(0, None));
    assert_eq!((rig.all.homeless().len(), rig.all.unmoved.all_nowhere().len()), (2, 2), "what has a place by now is taken out");
    submissions(rig, 3);
    made(rig, 0);
    submissions(rig, 1);
    assert_eq!((rig.all.homeless().len(), rig.all.unmoved.all_nowhere().len()), (0, 0));
    rig.all_given_back();
});

/// The card's copy of the view heap: what a list that runs finds by an index.
struct Front(Vec<Words>);

impl Front {
    fn new(rig: &Rig) -> Self {
        let mut front = Self(vec![view_record::null(0); PLACES as usize]);
        front.submission(rig);
        front
    }

    /// A submission whose lists run now: whether every record that had changed is on the card.
    fn submission(&mut self, rig: &Rig) -> bool {
        rig.submit();
        let all = rig.all.places.collect(|_| true, |place, record| self.0[place as usize] = record);
        crate::frame::reap();
        all
    }

    fn address(&self, place: u32) -> u64 {
        address(&self.0[place as usize])
    }
}

alone!(a_pick_of_a_released_copy_finds_the_old_bytes_until_the_lists_of_then_are_done, |rig| {
    const COPY: u64 = COPIES;
    let views = [1, 2, 3].map(|kind| view(COPY, kind));
    (0..3).zip(&views).for_each(|(place, view)| rig.write(place, view));
    let front = &mut Front::new(rig);
    let old: Vec<Words> = front.0[..3].to_vec();
    // It has the index; the release comes, then submissions of others, and it is sent.
    let early = List::begin(rig);
    let_go(rig, COPY);
    let late = List::begin(rig);
    for _ in 0..4 {
        front.submission(rig);
        assert_eq!(front.0[..3], old[..]);
        front.0[..3].iter().for_each(|record| read(rig, record));
        (0..3).for_each(|place| assert_eq!((address(&rig.words(place)), rig.words(place)[2]), (ZEROS.at, 0), "a table filled now gets null"));
    }
    early.done();
    front.submission(rig);
    assert_eq!(front.0[..3], old[..], "the second one was recorded before any submission saw the release");
    late.done();
    front.submission(rig);
    assert!((0..3).all(|place| front.address(place) == ZEROS.at), "null for every list from here on");
    assert!(MAPPED[COPY as usize].load(SeqCst), "the card has these only with this submission");
    front.submission(rig);
    assert!(!MAPPED[COPY as usize].load(SeqCst));
    assert_eq!((leaving_now(), rig.all.homeless().len()), (0, 3), "and each waits for its memory again");
    made(rig, COPY);
    front.submission(rig);
    (0..3).zip(&views).for_each(|(place, view)| {
        rig.slot(place, view, start(COPY) + 256 * (u64::from(place) + 1));
    });
    rig.all_given_back();
});

alone!(a_place_the_title_writes_or_frees_meanwhile_is_its_own, |rig| {
    const COPY: u64 = COPIES;
    (0..3).for_each(|place| rig.write(place, &view(COPY, 1)));
    let front = &mut Front::new(rig);
    let old: Vec<Words> = front.0[..3].to_vec();
    // The last one has not gone up yet when its memory is released.
    rig.write(3, &view(COPY, 2));
    let list = List::begin(rig);
    let_go(rig, COPY);
    front.submission(rig);
    assert_eq!(front.address(3), start(COPY) + 512);
    rig.write(0, &view(0, 1));
    rig.free(1);
    rig.copy(2, 4);
    assert!(rig.homeless(4), "a copy asks for itself");
    front.submission(rig);
    assert_eq!((front.address(0), front.0[1], front.0[2]), (start(0) + 256, old[1], old[2]));
    list.done();
    (0..2).for_each(|_| assert!(front.submission(rig)));
    assert_eq!((front.address(0), front.address(2), front.address(3)), (start(0) + 256, ZEROS.at, ZEROS.at));
    // The title's free is over only when its pool gets the place back; no list since may name it.
    assert_eq!(front.0[1], old[1]);
    rig.give_back(1);
    front.submission(rig);
    assert_eq!(front.0[1], view_record::null(0));
    rig.all_given_back();
});

alone!(a_place_kept_twice_waits_for_the_lists_of_the_second_time, |rig| {
    const COPY: u64 = COPIES;
    rig.write(0, &view(COPY, 1));
    let front = &mut Front::new(rig);
    let first = List::begin(rig);
    let_go(rig, COPY);
    front.submission(rig);
    // The title writes it again, of memory that is there, and that goes too; then the first memory's view once more.
    rig.write(0, &view(COPY + 1, 1));
    front.submission(rig);
    let second = List::begin(rig);
    let_go(rig, COPY + 1);
    front.submission(rig);
    first.done();
    for _ in 0..3 {
        front.submission(rig);
        assert_eq!(front.address(0), start(COPY + 1) + 256);
        read(rig, &front.0[0]);
    }
    second.done();
    (0..2).for_each(|_| {
        front.submission(rig);
    });
    assert_eq!(front.address(0), ZEROS.at);
    rig.all_given_back();
});

// The range is told in one submission, the memory let go in a later one, as another thread may have it.
alone!(memory_let_go_long_after_its_range_was_told_still_waits_for_the_picks, |rig| {
    const COPY: u64 = COPIES;
    rig.write(0, &view(COPY, 1));
    let front = &mut Front::new(rig);
    let list = List::begin(rig);
    rig.card.away.lock().unwrap().insert(start(COPY) / BLOCK);
    memory_moved(start(COPY), start(COPY) + BLOCK);
    front.submission(rig);
    leave_memory(BLOCK, Goes(COPY));
    (0..3).for_each(|_| {
        front.submission(rig);
    });
    let last = List::begin(rig);
    list.done();
    read(rig, &front.0[0]);
    front.submission(rig);
    front.submission(rig);
    assert_eq!(front.address(0), ZEROS.at);
    last.done();
    (0..3).for_each(|_| {
        front.submission(rig);
    });
    assert!(!MAPPED[COPY as usize].load(SeqCst));
    rig.all_given_back();
});

// The writer has asked for the new view's address and not stored its record: title memory still names what goes.
alone!(memory_stays_while_a_writer_is_about_to_replace_the_record_that_names_it, |rig| {
    for (place, block) in [(0, 0), (1, COPIES)] {
        rig.write(place, &view(block, 1));
        submissions(rig, 2);
        let (gate, next) = (&TestGate::new(), &view(block + 1, 1));
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let shown = crate::descriptor::cardrec::record::shows(next);
                rig.all.view(rig.handle(place), next, shown, key_for(next), |store| {
                    gate.pause();
                    store();
                });
            });
            gate.wait_paused();
            let_go(rig, block);
            let sending = scope.spawn(|| submissions(rig, 5));
            // Time for five submissions, if none of them looks at the place.
            std::thread::sleep(std::time::Duration::from_millis(300));
            let list = List::begin(rig);
            let stood = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(rig, &rig.words(place))));
            gate.resume();
            sending.join().unwrap();
            list.done();
            assert!(stood.is_ok(), "a list that begins now reads the old record");
        });
        submissions(rig, 3);
        assert!(!MAPPED[block as usize].load(SeqCst));
        rig.slot(place, next, start(block + 1) + 256);
    }
    rig.all_given_back();
});

// Two more writers of the place wait for the one that stands still, and the memory of every record before the last goes.
alone!(writers_behind_one_that_stands_still_lose_no_address, |rig| {
    rig.write(0, &view(0, 1));
    submissions(rig, 2);
    let (gate, next) = (&TestGate::new(), &view(1, 1));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let shown = crate::descriptor::cardrec::record::shows(next);
            rig.all.view(rig.handle(0), next, shown, key_for(next), |store| {
                gate.pause();
                store();
            });
        });
        gate.wait_paused();
        let behind = [2, 3].map(|block| scope.spawn(move || rig.write(0, &view(block, 1))));
        let_go(rig, 0);
        let sending = scope.spawn(|| submissions(rig, 5));
        std::thread::sleep(std::time::Duration::from_millis(300));
        let list = List::begin(rig);
        let stood = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(rig, &rig.words(0))));
        gate.resume();
        behind.into_iter().chain([sending]).for_each(|thread| thread.join().unwrap());
        list.done();
        assert!(stood.is_ok(), "a list that begins now reads the first record");
    });
    submissions(rig, 3);
    let record = rig.words(0);
    let last = (address(&record) - start(0)) / BLOCK;
    assert!([2, 3].contains(&last) && !MAPPED[0].load(SeqCst));
    for block in [1, 5 - last] {
        let_go(rig, block);
        submissions(rig, 3);
        assert!(!MAPPED[block as usize].load(SeqCst));
        assert_eq!(rig.words(0), record, "the last one stays as it is");
    }
    let_go(rig, last);
    submissions(rig, 3);
    assert_eq!((address(&rig.words(0)), MAPPED[last as usize].load(SeqCst)), (ZEROS.at, false));
    rig.all_given_back();
});

// The place keeps the address of its last record but one, and nobody writes it again.
alone!(an_address_a_place_left_behind_holds_no_memory, |rig| {
    [0, 1].into_iter().for_each(|block| rig.write(0, &view(block, 1)));
    let record = rig.words(0);
    for _ in 0..3 {
        let_go(rig, 0);
        submissions(rig, 3);
        assert!(!MAPPED[0].load(SeqCst));
        assert_eq!((rig.words(0), GONE_BEHIND.get()), (record, 0), "only looked at");
        made(rig, 0);
    }
    rig.all_given_back();
});

#[test]
fn lists_and_releases_at_once_never_meet_memory_that_is_gone() {
    if !alone(module_path!(), "lists_and_releases_at_once_never_meet_memory_that_is_gone") {
        return;
    }
    const LISTS: u32 = 3;
    const ENTRIES: u32 = 8;
    // How many records a release must have made null behind their writer: each is a meeting of two threads, so the lists go on until that many came.
    const MET: u64 = 50;
    const ROUNDS: std::ops::Range<u32> = 3_000..300_000;
    let rig = &Rig::over(memory(4096), 4096, 1 << 14).installed();
    let table = tables(rig, &[(ENTRIES as u16, [&[], &[], &[0, 1, 2, 3, 4, 5, 6, 7]])])[0];
    // The card's copy of the view heap.
    let front: &Mutex<Vec<Words>> = &Mutex::new(vec![[0; 8]; PLACES as usize]);
    let (running, reads) = (&AtomicU32::new(LISTS), &AtomicU64::new(0));
    let recorder = move |seed: u32| {
        let mut below = random(seed);
        for _ in (0..ROUNDS.end).take_while(|&round| round < ROUNDS.start || GONE_BEHIND.get() <= MET) {
            let (place, block) = (below(PLACES), u64::from(below(BLOCKS as u32)));
            match below(6) {
                0..=2 => rig.write(place, &view(block, below(4))),
                3 => rig.copy(place, below(PLACES)),
                _ => {
                    let list = List::begin(rig);
                    // Push data and a table of its own; the persistent table is one thread's to write.
                    let mut found: Vec<Words> = (0..4).map(|_| loaded_whole(rig.handle(below(PLACES)))).collect();
                    if seed == 0 {
                        rig.write(PLACES, &view(block, 0));
                        copy(rig, PLACES, table + below(ENTRIES));
                        found.extend(bind(rig, table).records());
                    }
                    for _ in 0..below(4) {
                        std::thread::yield_now();
                        // It runs: what an index leads to is what the card has then.
                        found.push(front.lock().unwrap()[below(PLACES) as usize]);
                        found.iter().for_each(|record| read(rig, record));
                        reads.fetch_add(found.len() as u64, SeqCst);
                    }
                    list.done();
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for seed in 0..LISTS {
            scope.spawn(move || {
                let _done = Defer(|| {
                    running.fetch_sub(1, SeqCst);
                });
                recorder(seed);
            });
        }
        scope.spawn(move || {
            let mut below = random(100);
            while running.load(SeqCst) != 0 {
                let block = u64::from(below(BLOCKS as u32));
                let away = rig.card.away.lock().unwrap().contains(&(start(block) / BLOCK));
                match (away, MAPPED[block as usize].load(SeqCst)) {
                    (false, _) => let_go(rig, block),
                    (true, false) => made(rig, block),
                    (true, true) => std::thread::yield_now(),
                }
            }
        });
        let (mut below, mut caught_up) = (random(200), true);
        while running.load(SeqCst) != 0 {
            crate::frame::begin_for_test();
            rig.submit_behind(caught_up);
            // Now and then a submission that did not go.
            caught_up = below(8) != 0 && {
                let mut front = front.lock().unwrap();
                rig.all.places.collect(|_| true, |place, record| if place < PLACES { front[place as usize] = record })
            };
            rig.all.point_2();
            drop(rig.all.versions.take_unsent());
            crate::frame::reap();
        }
    });
    let (went, reads) = (WENT.load(SeqCst), reads.load(SeqCst));
    println!("{went} blocks went, {reads} records read, {} made null behind", GONE_BEHIND.get());
    assert!(went > 50 && reads > 10_000 && GONE_BEHIND.get() > MET, "{went} {reads} {}", GONE_BEHIND.get());
    submissions(rig, 3);
    assert_eq!((leaving_now(), leaving_bytes()[0]), (0, 0));
}
