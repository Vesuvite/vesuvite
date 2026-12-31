//! Buffers of the title's that end while a list is open that bound a table with a view of them.

use super::*;
use crate::descriptor::view_of_key;
use crate::resource::{test_buffer_at, test_ends};

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_ENDED", &format!("draw::linux::records::live_tests::ended::{name}"), |_| ())
}

const BYTES: u32 = 1 << 16;

/// Title memory with a buffer of the title's, and a view of its first 16 words; it stays when the buffer ends.
fn buffer() -> (u64, This, View) {
    let memory = Box::leak(vec![0x3cu8; 2 * BYTES as usize].into_boxed_slice());
    let at = (memory.as_ptr() as u64).next_multiple_of(BYTES.into());
    let buffer = test_buffer_at(at, BYTES.into());
    (at, buffer, View::Shader(buffer as usize, Some([42, 1, 0, 0, 0, 0, 16, 0, 0, 0])))
}

fn faults() -> [u64; 3] {
    [F::ViewEnded, F::Nowhere, F::NoSlot].map(faulted)
}

/// A release waits for an open list for a second at most, and its next draws read the table all the same.
#[test]
fn a_buffer_that_ended_while_its_list_was_open_is_read_where_it_was() {
    if !alone("a_buffer_that_ended_while_its_list_was_open_is_read_where_it_was") {
        return;
    }
    let mut b = Bench::new();
    let (at, buffer, view) = buffer();
    let record = b.record(&view);
    let key = super::super::late::key(&record).expect("a view's");
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 0, What::CardAddress)], None);
    let [slot, address] = [Kind::Slot, Kind::CardAddress].map(|kind| place(&p, TABLE, 0, kind));
    let list = b.list();
    list.recording();
    b.set(TABLE, &[record]);
    test_ends(buffer);
    assert_eq!(view_of_key(key), None);

    let push = b.pushed(&list, &p);
    assert_ne!(push[slot], 0, "not null");
    // The same view as one of placed memory, which names no object.
    let (mut resource, mut desc) = ([0; 14], [0; 16]);
    (resource[0], resource[4]) = (1, BYTES);
    (desc[0], desc[1], desc[6]) = (42, 1, 16);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    assert_eq!(b.rig.card.at(push[slot] & vesuvite_gpu_abi::view_record::SLOT_MASK), Some(InSlot::Typed(View::Placed(false, resource, desc))));
    assert_eq!(address_at(&push, address), crate::shadow::find(at, 64).expect("a copy").gpu(at));
    assert!(counted(N::EndedViews) > 0 && faults() == [0; 3]);

    // A list that began after: the title names a buffer that it released before.
    drop(list);
    let list = b.list();
    list.recording();
    b.set(TABLE, &[record]);
    assert_eq!(b.pushed(&list, &p)[slot], 0);
    let [ended, others @ ..] = faults();
    assert!(ended > 0 && others == [0; 2], "null, and it is said");
}

/// Its bytes are the copy's that the record names, which stays for the list; nothing of today's refresh follows the title's object.
#[test]
fn a_record_that_names_a_copy_of_an_ended_buffer_is_left_as_it_is() {
    if !alone("a_record_that_names_a_copy_of_an_ended_buffer_is_left_as_it_is") {
        return;
    }
    let mut b = Bench::new();
    let (at, buffer, view) = buffer();
    let own = crate::shadow::find(at, 64).expect("a copy").gpu(at);
    let mut record = b.record(&view);
    (record[0], record[1], record[WORD_SLOT]) = (own as u32, (own >> 32) as u32, 7);
    let p = pipeline(1, vec![want(TABLE, 0, What::CardAddress), want(TABLE, 0, What::Constant { end: 64 })], None);
    let list = b.list();
    list.recording();
    b.set(TABLE, &[record]);
    test_ends(buffer);
    let push = b.pushed(&list, &p);
    assert_eq!(address_at(&push, place(&p, TABLE, 0, Kind::CardAddress)), own);
    assert_eq!((faults(), faulted(F::OldCopy)), ([0; 3], 0));
    assert!(counted(N::EndedViews) > 0, "it was asked");
}

/// The bytes each view below names, and its shader reads.
const SEEN: usize = 64;

/// How a view of placed memory, which names no object, is read.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Read {
    Shader,
    Unordered,
    /// By address: a shader on records asks for no slot of constants it reads this way.
    Constants,
}

impl Read {
    fn view(self, at: u64) -> View {
        let words: [u32; 10] = match self {
            Self::Constants => return View::Constant(at, SEEN as u32),
            Self::Shader => [39, 1, 0x1688, 0, 0, 0, SEEN as u32 / 4, 0, 1, 0],
            Self::Unordered => [39, 1, 0, 0, SEEN as u32 / 4, 0, 0, 0, 1, 0],
        };
        let (mut resource, mut desc) = ([0; 14], [0; 16]);
        (resource[0], resource[4]) = (1, BYTES);
        desc[..10].copy_from_slice(&words);
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        View::Placed(self == Self::Unordered, resource, desc)
    }

    /// A pipeline that reads the table's one entry so, and stores to it if it is unordered.
    fn pipeline(self) -> HostPipeline {
        if self == Self::Constants {
            return pipeline(1, vec![want(TABLE, 0, What::Constant { end: SEEN as u32 })], None);
        }
        let stores = self == Self::Unordered;
        let p = pipeline(2 + u32::from(stores), vec![want(TABLE, 0, What::Slot), want(TABLE, 0, What::CardAddress)], None);
        facts::known_for_test(&p, facts::Facts { stores: [stores, false], ..facts::make(&p, p.layout.plan()) });
        p
    }

    /// Binds `record` on `list`; where the card finds its bytes, by the address and by the slot.
    fn bound(self, b: &mut Bench, list: &HostList, p: &HostPipeline, record: Words) -> u64 {
        b.set(TABLE, &[record]);
        let push = b.pushed(list, p);
        if self == Self::Constants {
            return address_at(&push, place(p, TABLE, 0, Kind::Constant));
        }
        let card = address_at(&push, place(p, TABLE, 0, Kind::CardAddress));
        let slot = push[place(p, TABLE, 0, Kind::Slot)] & vesuvite_gpu_abi::view_record::SLOT_MASK;
        assert_eq!(b.rig.card.at(slot), Some(InSlot::Buffer(card, SEEN as u64)), "{self:?}");
        card
    }
}

fn fill(at: u64, byte: u8) {
    // SAFETY: the test's own memory, which only it writes.
    unsafe { std::ptr::write_bytes(at as *mut u8, byte, BYTES as usize) };
}

/// The title's view of placed memory stands when its buffer goes: a list bound before and one bound after find what title memory has as they are sent, whether another buffer was made there or none.
#[test]
fn a_placed_view_that_outlives_its_buffer_shows_the_present_bytes() {
    if !alone("a_placed_view_that_outlives_its_buffer_shows_the_present_bytes") {
        return;
    }
    let mut b = Bench::new();
    let send = |b: &Bench, lists: &[&HostList]| {
        crate::host::host().expect("a host").execute(lists);
        assert!(lists.iter().all(|list| b.backend.was_submitted(list.unnamed())));
    };
    for read in [Read::Shader, Read::Unordered, Read::Constants] {
        for made_again in [true, false] {
            let what = format!("{read:?}, another buffer: {made_again}");
            let (at, buffer, _) = buffer();
            fill(at, 1);
            let (record, p) = (b.record(&read.view(at)), read.pipeline());
            let early = b.list();
            let card = read.bound(&mut b, &early, &p, record);
            send(&b, &[&early]);
            assert_eq!(b.backend.read_va(card, SEEN), [1; SEEN], "{what}: ahead of the release");

            let before = b.list();
            let old = read.bound(&mut b, &before, &p, record);
            test_ends(buffer);
            assert!(crate::shadow::extent(at).is_none(), "the title's memory is in no buffer");
            fill(at, 2);
            if made_again {
                test_buffer_at(at, BYTES.into());
                assert_eq!(crate::shadow::extent(at), Some((at, BYTES.into())));
            }
            let after = b.list();
            let new = read.bound(&mut b, &after, &p, record);
            send(&b, &[&before, &after]);
            assert_eq!([old, new].map(|card| b.backend.read_va(card, SEEN)), [[2; SEEN]; 2], "{what}: bound before and after");

            fill(at, 3);
            let later = b.list();
            let card = read.bound(&mut b, &later, &p, record);
            send(&b, &[&later]);
            assert_eq!(b.backend.read_va(card, SEEN), [3; SEEN], "{what}: a later list");
            assert_eq!((faults(), faulted(F::OldCopy)), ([0; 3], 0), "{what}");
        }
    }
}
