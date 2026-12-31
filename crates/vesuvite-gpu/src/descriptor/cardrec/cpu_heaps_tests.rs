//! A recording context's heap as the title uses it: views written over each other with no word of their end, records copied into transient tables past every device call, and lists that read those tables later.

use vesuvite_gpu_abi::view_record::{ADDRESS_END, Content, UNMADE_SLOT, VIEW_WORDS, unpack};

use crate::descriptor::cardrec::cpu_heaps::{BLOCK, BLOCKS, FULL};
use crate::descriptor::cardrec::places::PLACE_BYTES;
use super::*;
use crate::frame::Reached;

/// Views in a context of the title's.
const VIEWS: u32 = 3128;

/// Title memory for `count` records, which stays.
fn memory(count: u32) -> u64 {
    #[repr(align(64))]
    #[derive(Clone, Copy)]
    struct Line(#[allow(dead_code)] [Words; 2]);
    Box::leak(vec![Line([[0; VIEW_WORDS]; 2]); count.div_ceil(2) as usize].into_boxed_slice()).as_ptr() as u64
}

/// The memory of the views at [`AT`] is where the title says from now on.
fn moved(rig: &Rig) {
    *rig.card.odd.lock().unwrap() = None;
    rig.all.unmoved.tell(AT, AT + 0x1000);
    rig.submit();
    rig.submit();
}

fn record(start: u64, n: u32) -> u64 {
    start + PLACE_BYTES * u64::from(n)
}

fn write(rig: &Rig, handle: u64, view: &View) {
    rig.all.view(handle, view, shows(view), key_for(view), |store| store());
}

/// The title's fill copies the 32 bytes and tells nobody.
fn fill(from: u64, to: u64) {
    store_view(to, read_words::<VIEW_WORDS>(from));
}

/// The slot the record at `handle` names, after a look that it shows `view`, whose memory is at `at`; [`UNMADE_SLOT`] for constants no shader finds by itself.
fn slot_at(rig: &Rig, handle: u64, view: &View, at: u64) -> u32 {
    assert_eq!(view_with_key(handle, false), (key_for(view), Some(view.clone())), "today's readers");
    let (content, _) = unpack(read_words::<VIEW_WORDS>(handle)).expect("a record");
    let Content::Memory { address, size, slot, .. } = content else { panic!("{view:?} gave {content:?}") };
    assert_ne!(slot, NULL_SLOT, "{view:?}");
    assert_eq!(address, at);
    let shown = rig.card.at(slot);
    if slot == UNMADE_SLOT {
        assert_eq!((Kind::of(view), shown, u32::try_from(size).ok()), (Kind::Constants, None, rounded(view)));
        return slot;
    }
    match Kind::of(view) {
        Kind::Typed => {
            assert_eq!(shown, Some(InSlot::Typed(view.clone())));
            assert_eq!(rig.card.at(slot + 1), Some(InSlot::Twin(view.clone())));
        }
        _ => assert_eq!(shown, Some(InSlot::Buffer(address, size))),
    }
    slot
}

/// The bytes a record of the constants `view` says.
fn rounded(view: &View) -> Option<u32> {
    if let View::Constant(_, size) = view { Some(size.next_multiple_of(16)) } else { None }
}

/// Every kind of buffer view at `at`, with the address its record has.
fn kinds(at: u64) -> [(View, u64); 6] {
    [
        (View::Constant(at + 256, 256), at + 256),
        (raw(at), at),
        (placed(true, at, [39, 4, 16, 0, 1]), at + 16),
        (placed(false, at, [0, 3, 10, 48, 0]), at + 144),
        (typed(at), at),
        (placed(true, at, [42, 2, 100, 0, 0]), at + 8),
    ]
}

#[test]
fn records_copied_into_tables_keep_their_slot_until_the_lists_that_read_them_are_done() {
    let rig = Rig::new();
    let (context, table) = (memory(VIEWS), memory(64));
    rig.all.cpu_heap_made(context, VIEWS);
    let list = rig.lists.begin();
    // The same places over and over, each time copied, as a list with three draws does.
    let mut copies = Vec::new();
    for draw in 0..3u32 {
        for (n, (view, at)) in (0..).zip(kinds(AT + 0x1_0000 * u64::from(draw))) {
            let (place, entry) = (record(context, 500 * n), record(table, 10 * draw + n));
            write(&rig, place, &view);
            fill(place, entry);
            copies.push((entry, view, at));
        }
        rig.submit();
        rig.submit();
    }
    let slots = |rig: &Rig| copies.iter().map(|(entry, view, at)| slot_at(rig, *entry, view, *at)).collect::<Vec<_>>();
    let mut named = slots(&rig);
    named.sort_unstable();
    named.dedup();
    let constants = copies.len() / 6;
    assert_eq!(named.len(), copies.len() - constants + 1, "a slot each but for the constants, none free while its list is open");
    let _ = rig.lists.end(list);
    rig.submit();
    rig.submit();
    let singles_and_pairs = 3 + 2 * 2;
    assert_eq!(rig.all.slots.fill().away, singles_and_pairs, "only what the places still show");

    // The next list copies what the last one left there.
    let list = rig.lists.begin();
    let (view, at) = &kinds(AT + 0x2_0000)[1];
    fill(record(context, 500), table);
    rig.all.cpu_heap_ended(context, VIEWS);
    rig.submit();
    rig.submit();
    slot_at(&rig, table, view, *at);
    assert_eq!(rig.all.places.cpu_heaps(), (0, 0));
    let _ = rig.lists.end(list);
    rig.all_given_back();
}

#[test]
fn a_context_heap_has_places_of_its_own_wherever_it_lies() {
    const AT: u64 = STAYS;
    let rig = Rig::new();
    let start = memory(BLOCK * 2 + 9);
    let others: Vec<u64> = (0..3).map(|_| memory(VIEWS)).collect();
    let unknown = rig.all.places.find(others[1]);
    assert_eq!(unknown, None);
    others.iter().for_each(|&at| rig.all.cpu_heap_made(at, VIEWS));
    rig.all.cpu_heap_made(start, BLOCK * 2 + 9);
    assert_eq!(rig.all.places.cpu_heaps(), (6, 0));
    let mut seen = std::collections::BTreeSet::new();
    let ends = others.iter().map(|&at| (at, VIEWS)).chain([(start, BLOCK * 2 + 9)]);
    for (at, count) in ends.clone() {
        for n in [0, 1, count / 2, count - 1] {
            let place = rig.all.places.find(record(at, n)).expect("a place");
            assert_eq!(rig.all.places.handle(place), record(at, n));
            assert!(place >= rig.all.places.first_cpu() && seen.insert(place));
        }
        assert_eq!(rig.all.places.find(at + 16), None, "between two records");
        let past = rig.all.places.find(record(at, count));
        assert!(past.is_none_or(|place| seen.contains(&place) || ends.clone().any(|(at, _)| rig.all.places.handle(place) == at)), "past the end: nothing, or the next heap");
    }
    // One ends, and the next one takes its numbers.
    let view = raw(AT);
    write(&rig, record(others[1], 7), &view);
    let place = rig.all.places.find(record(others[1], 7)).unwrap();
    rig.all.cpu_heap_ended(others[1], VIEWS);
    assert_eq!(rig.all.places.find(record(others[1], 7)), None);
    let next = memory(VIEWS);
    rig.all.cpu_heap_made(next, VIEWS);
    assert_eq!(rig.all.places.find(record(next, 7)), Some(place));
    write(&rig, record(next, 7), &view);
    slot_at(&rig, record(next, 7), &view, AT);
    // Written through the view heap's own copy, in both directions.
    rig.all.copy(record(next, 7), record(start, BLOCK * 2 + 8));
    rig.all.copy(record(next, 7), rig.handle(3));
    let slot = slot_at(&rig, rig.handle(3), &view, AT);
    assert_eq!(slot, slot_at(&rig, record(start, BLOCK * 2 + 8), &view, AT), "copies share the slot");
    for (at, count) in [(others[0], VIEWS), (others[2], VIEWS), (next, VIEWS), (start, BLOCK * 2 + 9)] {
        rig.all.cpu_heap_ended(at, count);
    }
    assert_eq!(rig.slot(3, &view, AT), slot);
    rig.all_given_back();
}

#[test]
fn a_heap_past_the_last_block_is_said_and_its_views_have_no_slot() {
    let rig = Rig::new();
    let heaps: Vec<u64> = (0..BLOCKS as u64 + 1).map(|n| 0x7000_0000_0000 + 0x100_0000 * n).collect();
    let before = FULL.get();
    heaps.iter().for_each(|&at| assert_eq!(rig.all.places.find(at), None));
    heaps[..BLOCKS].iter().for_each(|&at| rig.all.cpu_heap_made(at, 1));
    assert_eq!(FULL.get(), before);
    rig.all.cpu_heap_made(heaps[BLOCKS], 1);
    assert_eq!(FULL.get(), before + 1);
    assert!(heaps[..BLOCKS].iter().all(|&at| rig.all.places.find(at).is_some()));
    assert_eq!(rig.all.places.find(heaps[BLOCKS]), None);
}

#[test]
fn a_view_of_moving_memory_in_an_ended_heap_is_left_alone() {
    let rig = Rig::new();
    let context = memory(VIEWS);
    rig.all.cpu_heap_made(context, VIEWS);
    let view = raw(AT);
    *rig.card.odd.lock().unwrap() = Some((AT, CardAt::NotMoved(HeapName::Coherent)));
    write(&rig, record(context, 5), &view);
    assert_eq!(rig.all.homeless().len(), 1);
    rig.all.cpu_heap_ended(context, VIEWS);
    assert_eq!(rig.all.homeless(), []);
    moved(&rig);
    assert_eq!(rig.all.slots.fill().away, 0);
    // Its number is another heap's now, and an equal view there is found.
    *rig.card.odd.lock().unwrap() = Some((AT, CardAt::NotMoved(HeapName::Coherent)));
    let next = memory(VIEWS);
    rig.all.cpu_heap_made(next, VIEWS);
    write(&rig, record(next, 5), &view);
    moved(&rig);
    slot_at(&rig, record(next, 5), &view, AT);
    rig.all.cpu_heap_ended(next, VIEWS);
    rig.all_given_back();
}

/// Slots are made where a shader finds the record by itself: at a place of the view heap, a persistent table's too, and never in a heap no shader sees.
#[test]
fn constants_get_a_slot_when_they_come_into_the_view_heap() {
    let rig = Rig::new();
    let context = memory(VIEWS);
    rig.all.cpu_heap_made(context, VIEWS);
    let (view, other) = (View::Constant(AT + 256, 256), View::Constant(AT + 512, 96));
    write(&rig, record(context, 5), &view);
    write(&rig, record(context, 6), &other);
    rig.all.copy(record(context, 5), record(context, 7));
    for (n, view, at) in [(5, &view, AT + 256), (6, &other, AT + 512), (7, &view, AT + 256)] {
        assert_eq!(slot_at(&rig, record(context, n), view, at), UNMADE_SLOT);
    }
    assert_eq!(rig.all.slots.fill().away, 0);
    assert_eq!(rig.all.homeless(), [], "they are at their final address");

    rig.all.copy(record(context, 5), rig.handle(3));
    rig.all.copy(record(context, 5), rig.handle(4));
    let slots = [3, 4].map(|place| rig.slot(place, &view, AT + 256));
    assert!(slots.iter().all(|&slot| slot > UNMADE_SLOT));
    rig.all.copy(rig.handle(3), record(context, 8));
    assert_eq!(slot_at(&rig, record(context, 8), &view, AT + 256), UNMADE_SLOT, "its memory may go, so the copy is written as a view of its own");
    let stays = View::Constant(STAYS, 256);
    rig.write(11, &stays);
    rig.all.copy(rig.handle(11), record(context, 8));
    assert_eq!(slot_at(&rig, record(context, 8), &stays, STAYS), rig.slot(11, &stays, STAYS), "of memory that stays, the slot that is there is shared");
    write(&rig, record(context, 8), &other);
    assert_eq!(slot_at(&rig, record(context, 8), &other, AT + 512), UNMADE_SLOT);

    // Written over a view with a slot, which lists may still read.
    write(&rig, record(context, 9), &raw(AT));
    let was = slot_at(&rig, record(context, 9), &raw(AT), AT);
    let list = rig.lists.begin();
    write(&rig, record(context, 9), &view);
    rig.submit();
    rig.submit();
    assert_eq!(rig.card.at(was), Some(InSlot::Buffer(AT, 64)));
    let _ = rig.lists.end(list);
    rig.all.cpu_heap_ended(context, VIEWS);
    rig.all_given_back();
}

/// Of memory in a copy of the layer's the bind must know the slot's marks, and of memory that is nowhere yet it must not take the address.
#[test]
fn constants_that_are_not_at_their_own_address_are_told_apart() {
    let rig = Rig::new();
    let context = memory(VIEWS);
    rig.all.cpu_heap_made(context, VIEWS);
    let view = View::Constant(AT, 256);
    *rig.card.odd.lock().unwrap() = Some((AT, CardAt::Copy(COPY)));
    write(&rig, record(context, 1), &view);
    assert!(slot_at(&rig, record(context, 1), &view, COPY) > UNMADE_SLOT);
    *rig.card.odd.lock().unwrap() = Some((AT, CardAt::NotMoved(HeapName::Coherent)));
    write(&rig, record(context, 2), &view);
    assert_eq!(read_words::<VIEW_WORDS>(record(context, 2))[WORD_SLOT], NULL_SLOT, "not final");
    moved(&rig);
    for n in [1, 2] {
        assert_eq!(slot_at(&rig, record(context, n), &view, AT), UNMADE_SLOT);
    }
    // No record can hold that address, so nobody may read by it.
    let far = View::Constant(ADDRESS_END, 256);
    write(&rig, record(context, 3), &far);
    assert_eq!(read_words::<VIEW_WORDS>(record(context, 3))[WORD_SLOT], NULL_SLOT);
    rig.all.cpu_heap_ended(context, VIEWS);
    rig.all_given_back();
}

/// Through the device's own methods, as a context's making, uploads and end call them.
#[test]
fn the_devices_heap_that_no_shader_sees_has_places_until_it_is_released() {
    use crate::descriptor::{HEAP_IIDS, create_cbv, create_heap, create_placed_srv, heap, release};
    let name = format!("{}::the_devices_heap_that_no_shader_sees_has_places_until_it_is_released", module_path!().split_once("::").unwrap().1);
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CPU_HEAPS_DEVICE", &name, |_| ()) {
        return;
    }
    assert_eq!(crate::shader_interface::read_at_start(), Ok(()));
    let rig = Rig::new();
    let all = rig.all;
    crate::descriptor::cardrec::shared::install_for_test(all);
    // Kind, count, flags and nodes of the title's constant at 0x1461ecfb0, and no memory of its own behind them.
    let desc = [0u32, VIEWS, 0, 1, 0, 0, 0, 0];
    let null = std::ptr::null();
    let mut contexts = [null; 2];
    for out in &mut contexts {
        assert_eq!(create_heap(null, desc.as_ptr().cast(), &HEAP_IIDS[0], out), 0);
    }
    assert_eq!(all.places.cpu_heaps(), (2, 0));
    let start = heap(contexts[0]).start;
    create_cbv(null, &[AT as u32, (AT >> 32) as u32, 256, 0], record(start, 88));
    let View::Placed(_, resource, desc) = raw(AT) else { unreachable!() };
    create_placed_srv(null, &resource, &desc, record(start, 408 + 283));
    let slots = [88, 408 + 283].map(|n| {
        let Ok((Content::Memory { slot, address, .. }, _)) = unpack(read_words::<VIEW_WORDS>(record(start, n))) else { panic!("no record at {n}") };
        assert_eq!(address, AT);
        slot
    });
    assert_eq!(slots[0], UNMADE_SLOT, "constants no shader finds by itself");
    assert!(slots[1] > UNMADE_SLOT && rig.card.at(slots[1]).is_some());
    assert_eq!(all.places.cpu_heaps(), (2, 2));
    let submit = |n: u64| {
        all.point_1(true, || rig.lists.ticket([n, 0, 0]), &Reached::of(&rig.lists, [n, 0, 0]));
        all.send_slots();
    };
    release(contexts[0]);
    assert_eq!(all.places.cpu_heaps(), (1, 0));
    assert_eq!(all.slots.fill().away, 1, "lists may still name it");
    submit(1);
    submit(2);
    assert_eq!(all.slots.fill().away, 0);
    release(contexts[1]);
    assert_eq!(all.places.cpu_heaps(), (0, 0));
}

/// Recording threads with a context each, which end and begin again, tables filled from them, one thread that submits, and lists that look at their tables after every submission.
#[test]
fn contexts_that_record_at_once_lose_no_slot_and_no_list_reads_a_strangers() {
    // Alone: its writes would move the stripes other tests look at.
    let name = format!("{}::contexts_that_record_at_once_lose_no_slot_and_no_list_reads_a_strangers", module_path!().split_once("::").unwrap().1);
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CPU_HEAPS_THREADS", &name, |_| ()) {
        return;
    }
    let rounds: u32 = std::env::var("VSV_TEST_ROUNDS").map_or(8, |n| n.parse().expect("a number of rounds"));
    for round in 0..rounds {
        let rig = Rig::with(1 << 16);
        let recorders = AtomicU32::new(6);
        std::thread::scope(|scope| {
            for seed in 0..6u64 {
                let (rig, recorders) = (&rig, &recorders);
                scope.spawn(move || {
                    let _done = Defer(|| {
                        recorders.fetch_sub(1, SeqCst);
                    });
                    record_lists(rig, seed + u64::from(round) * 100);
                });
            }
            while recorders.load(SeqCst) != 0 {
                rig.submit();
            }
        });
        assert_eq!(rig.all.places.cpu_heaps(), (0, 0));
        rig.all_given_back();
    }
    assert_eq!(crate::descriptor::cardrec::slots::full().get(), 0, "a full set would show null, not a stranger");
}

fn record_lists(rig: &Rig, seed: u64) {
    let (mut context, table) = (memory(VIEWS), memory(64));
    rig.all.cpu_heap_made(context, VIEWS);
    // Every address is this thread's own, so a slot that shows another view was given away too early.
    let mut next = AT + 0x1000_0000 * (seed % 100);
    for list in 0..24u32 {
        let live = rig.lists.begin();
        let mut entries = Vec::new();
        for n in 0..60 {
            next += 0x1000;
            let (view, at) = kinds(next)[(n + list as usize) % 6].clone();
            let place = record(context, (n as u32 * 7) % 40);
            write(rig, place, &view);
            fill(place, record(table, n as u32));
            entries.push((record(table, n as u32), view, at));
        }
        if list % 8 == 7 {
            rig.all.cpu_heap_ended(context, VIEWS);
            context = memory(VIEWS);
            rig.all.cpu_heap_made(context, VIEWS);
        }
        for (entry, view, at) in &entries {
            slot_at(rig, *entry, view, *at);
        }
        let _ = rig.lists.end(live);
    }
    rig.all.cpu_heap_ended(context, VIEWS);
}
