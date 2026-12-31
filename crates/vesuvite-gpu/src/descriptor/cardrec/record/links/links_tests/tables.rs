//! Tables the title fills from places, and what its lists find in them.

use vesuvite_gpu_abi::view_record;

use super::*;
use crate::descriptor::cardrec::TableNote;
use crate::descriptor::cardrec::places::Words;
use crate::descriptor::cardrec::record::shows as record_of;
use crate::descriptor::key_for;
use crate::tablefill::{filled, filling};
use crate::tablefill::test_tables::layout;

/// How often fault `name` of the records came in this process.
pub(super) fn faults(name: &str) -> u64 {
    vesuvite_core::faults::snapshot_nonzero().iter().filter(|f| f.subsystem == "gpu.cardrec" && f.name == name).map(|f| f.count).sum()
}

/// Title memory for `count` records, which stays.
pub(super) fn memory(count: u32) -> u64 {
    let memory = Vec::leak(vec![[0u128; 2]; count as usize + 1]);
    (memory.as_ptr() as u64).next_multiple_of(32)
}

/// What the title's fill does: the 32 bytes, and tells nobody.
fn put(table: u64, entry: u32, record: Words) {
    store_view(table + 32 * u64::from(entry), record);
}

fn entry(table: u64, entry: u32) -> Words {
    read_words(table + 32 * u64::from(entry))
}

/// What entry `n` of `table` shows a shader that reads its slot.
fn shown(rig: &Rig, table: u64, n: u32) -> Option<InSlot> {
    Some(entry(table, n)[4]).filter(|&slot| slot != NULL_SLOT).map(|slot| rig.card.at(slot).expect("a slot in use shows something"))
}

const WORDS: Words = [0x1111_1111, 2, 3, 4, 5, 6, 7, 8];

alone!(a_filled_table_names_the_slots_of_the_moment_and_only_its_view_entries_change, |rig| {
    let (texture, view) = TestRefill::unsent(0x5_C100_0000, 0x5_BFF0_0000, id(1));
    let (_steady, steady) = streamed(0x5_C110_0000, 2);
    rig.write(0, &view);
    rig.write(1, &steady);
    rig.write(2, &View::Constant(0x2100_0000, 256));
    rig.write(3, &View::Shader(0, None));
    let table = memory(8);
    let runs = layout(8, [&[5, 0, 6], &[1], &[3, 7]]);
    for (n, place) in [(0, 0), (1, 1), (2, 0), (3, 2), (5, 2), (6, 3)] {
        put(table, n, rig.words(place));
    }
    // Named by no run, and by the one of constants.
    put(table, 4, WORDS);
    put(table, 7, WORDS);
    let before: [Words; 8] = std::array::from_fn(|n| entry(table, n as u32));
    // The upload goes between the title's copy and its return: noted, and nobody has worked it off.
    texture.hosted().set_sent(1);
    assert_ne!(rig.all.notes.waiting(), 0);
    filled(table, runs);
    assert_eq!((shown(rig, table, 0), shown(rig, table, 1)), (shows(1), shows(2)));
    for n in 1..8 {
        assert_eq!(entry(table, n), before[n as usize], "entry {n}");
    }
    assert_eq!(entry(table, 2)[4], NULL_SLOT, "an image no run names keeps what the title copied");
    let moved = entry(table, 0);
    assert_eq!((moved[..4].to_vec(), moved[5..].to_vec()), (before[0][..4].to_vec(), before[0][5..].to_vec()), "word 4 alone");
    assert!(matches!(crate::descriptor::cardrec::note(table), TableNote::Fill(filled) if filled == crate::tablefill::Filled::by(runs)), "for the bind of this thread");
    filled(memory(1) - 32, layout(0, [&[], &[], &[]]));
    assert_eq!((faults("no_record"), faults("table_outside_heap")), (0, 1), "the test's memory is not the title's heap, and a table of no slots lies nowhere");
});

alone!(a_slot_keeps_its_view_for_the_lists_of_then_though_the_titles_texture_ended, |rig| {
    let object = test_texture_at(0x5_C130_0000, &flat(28, UNORDERED));
    test_show(object, image(1));
    let view = View::Unordered(object as usize, 0, None);
    let key = key_for(&view);
    rig.write(0, &view);
    let list = rig.lists.begin();
    let table = memory(1);
    put(table, 0, rig.words(0));
    filled(table, layout(1, [&[], &[0], &[]]));
    let slot = entry(table, 0)[4];
    assert_ne!(slot, NULL_SLOT);
    test_release(object);
    rig.submit();
    assert_eq!(crate::descriptor::view_of_key(key), None);
    let (image, kept) = rig.all.viewed_in(slot).expect("the list's");
    assert_eq!((kept, Some(InSlot::Image(image.id()))), (view, rig.card.at(slot)));
    let _ = rig.lists.end(list);
});

/// Fills until any thread's next look is over.
const LOOKS_WITHIN: u32 = 128;

alone!(an_entry_a_fill_leaves_out_is_counted_and_stays_as_in_a_fill_nobody_looks_at, |rig| {
    let (_steady, image) = streamed(0x5_C120_0000, 1);
    rig.write(0, &image);
    rig.write(1, &View::Constant(0x2100_0000, 256));
    rig.write(2, &View::Constant(0x2100_0100, 256));
    rig.write(3, &View::Shader(0, None));
    let table = memory(6);
    // Place 5 is in no run. Entry 0 is in two.
    let runs = layout(6, [&[0, 3], &[1], &[2, 4, 0]]);
    let places = [(0, 0), (1, 3), (2, 1), (3, 3), (4, 2)];
    // What the title's functions do between the two calls; `left` are the entries they pass over.
    let fill = |left: &[u32]| {
        filling(table, runs);
        places.iter().filter(|(n, _)| !left.contains(n)).for_each(|&(n, place)| put(table, n, rig.words(place)));
        filled(table, runs);
    };
    put(table, 5, WORDS);
    for _ in 0..LOOKS_WITHIN {
        fill(&[]);
    }
    let whole: [Words; 6] = std::array::from_fn(|n| entry(table, n as u32));
    assert_eq!(whole, [rig.words(0), rig.words(3), rig.words(1), rig.words(3), rig.words(2), WORDS]);
    assert_eq!((faults("fill_left_out"), faults("no_record")), (0, 0), "nothing was left out");

    // By class: an image, an unordered view, constants. The page's last use left the same views there.
    let mut counted = 0;
    for left in [0, 1, 4] {
        for _ in 0..LOOKS_WITHIN {
            fill(&[left]);
            assert_eq!(std::array::from_fn(|n| entry(table, n as u32)), whole, "entry {left}: the look changes nothing");
        }
        let now = faults("fill_left_out");
        assert!(now > counted, "entry {left}");
        counted = now;
    }
    assert_eq!(faults("no_record"), 0, "the older record has its tag: no other count sees it");

    // On a page nobody used.
    let fresh = memory(6);
    let mut seen = 0;
    for _ in 0..LOOKS_WITHIN {
        filling(fresh, runs);
        [0, 1, 2, 3].iter().for_each(|&n| put(fresh, n, rig.words(places[n as usize].1)));
        filled(fresh, runs);
        assert_eq!(entry(fresh, 4), [0; 8], "constants without a record are left alone, marked or not");
        seen = faults("fill_left_out");
    }
    assert!(seen > counted);
    rig.all_given_back();
});

alone!(an_entry_with_no_record_is_null_and_counted, |rig| {
    rig.write(0, &View::Constant(0x2100_0000, 256));
    let table = memory(4);
    let mut half = rig.words(0);
    half[3] &= 0xff_ffff;
    put(table, 0, rig.words(0));
    put(table, 1, WORDS);
    put(table, 2, half);
    filled(table, layout(4, [&[0, 1], &[2, 3], &[]]));
    assert_eq!([0, 1, 2, 3].map(|n| entry(table, n)), [rig.words(0), view_record::null(0), view_record::null(0), view_record::null(0)]);
    assert_eq!(faults("no_record"), 3);
});

// A context's place as the title uses it: the next upload writes over it, and nothing tells which lists read the table filled before.
alone!(a_slot_in_a_filled_table_is_the_lists_until_it_is_done_whatever_becomes_of_the_place, |rig| {
    let context = memory(64);
    rig.all.cpu_heap_made(context, 64);
    let place = context + 32 * 9;
    let write = |view: &View| rig.all.view(place, view, record_of(view), key_for(view), |store| store());
    let (moving, first) = streamed(0x5_C200_0000, 1);
    let (_next, next) = streamed(0x5_C210_0000, 2);
    let runs = layout(1, [&[0], &[], &[]]);
    let ends: [(&str, &dyn Fn()); 4] = [
        ("overwritten by an image", &|| write(&next)),
        ("overwritten by constants", &|| write(&View::Constant(0x2100_0000, 256))),
        ("another texture at its address", &|| moving.placed_again(id(3))),
        ("its context ends", &|| rig.all.cpu_heap_ended(context, 64)),
    ];
    for (what, end) in ends {
        // The title resets its list, uploads, fills, binds.
        let list = rig.lists.begin();
        write(&first);
        rig.settle();
        let table = memory(1);
        put(table, 0, read_words(place));
        filled(table, runs);
        let was = shown(rig, table, 0);
        assert!(was.is_some(), "{what}");
        end();
        for submission in 0..4 {
            rig.settle();
            assert_eq!(shown(rig, table, 0), was, "{what}, submission {submission}");
        }
        let slot = entry(table, 0)[4];
        let _ = rig.lists.end(list);
        rig.settle();
        assert_ne!(rig.card.at(slot), was, "{what}: the list is done, and the slot is free");
    }
    rig.all_given_back();
});

// Whoever changed the image is held before it works anything off, or before it says that anything changed.
alone!(a_fill_beside_a_change_shows_the_image_before_or_after_it_and_both_are_there, |rig| {
    let (runs, empty) = (layout(1, [&[0], &[], &[]]), stand::rays());
    for (n, (stop, new)) in (0..).zip([(Stop::BeforeNote, false), (Stop::AfterNote, true), (Stop::WorkOff, true)]) {
        // Not the objects: with no backend here, a fill that asks for an image has it refused.
        for subject in subjects(n, empty).into_iter().filter(|subject| !matches!(subject.key, Key::Object(_))) {
            rig.write(n, &subject.view);
            rig.all.work_off();
            let list = rig.lists.begin();
            let (gate, table) = (TestGate::new(), memory(1));
            std::thread::scope(|scope| {
                let change = scope.spawn(|| {
                    hold_at(stop, (stop != Stop::WorkOff).then_some(subject.key), &gate);
                    (subject.change)();
                    rig.all.work_off();
                });
                gate.wait_paused();
                put(table, 0, rig.words(n));
                filled(table, runs);
                gate.resume();
                change.join().unwrap();
            });
            let want = if new { &subject.after } else { &subject.before };
            assert_eq!(shown(rig, table, 0), *want, "{}, changed up to {stop:?}", subject.what);
            rig.settle();
            assert_eq!(shown(rig, table, 0), *want, "{}: its list is open", subject.what);
            let _ = rig.lists.end(list);
            put(table, 0, rig.words(n));
            filled(table, runs);
            assert_eq!(shown(rig, table, 0), subject.after, "{}: the next fill", subject.what);
        }
    }
    rig.all_given_back();
});

alone!(a_table_bound_in_a_list_that_holds_nothing_back_is_counted, |rig| {
    use crate::host::HostList;
    use vesuvite_gpu_abi::CmdListHandle;
    rig.write(0, &View::Constant(0x2100_0000, 256));
    let (table, runs) = (memory(1), layout(1, [&[0], &[], &[]]));
    put(table, 0, rig.words(0));
    let list = HostList::new(CmdListHandle::from_parts(0x7AB2, 1));
    let bound = |list: &HostList| {
        filled(table, runs);
        assert!(matches!(crate::descriptor::cardrec::bound(table, list.live_serial()), TableNote::Fill(_)));
    };
    list.open_live();
    bound(&list);
    assert_eq!(faults("fill_before_live"), 0);
    bound(&HostList::new(CmdListHandle::from_parts(0x7AB3, 1)));
    assert_eq!(faults("fill_before_live"), 1);
});

/// The tour's mean fill: 64 entries, half of them images. `-- --ignored --nocapture`.
#[test]
#[ignore = "a time, for a quiet machine"]
fn what_a_fill_costs() {
    let rig = Rig::new().installed();
    let textures: Vec<_> = (0..16).map(|n| streamed(0x5_C300_0000 + (u64::from(n) << 20), n + 1)).collect();
    for (place, (_, view)) in (0..).zip(&textures) {
        rig.write(place, view);
        rig.write(16 + place, &View::Constant(0x2100_0000 + 256 * u64::from(place), 256));
    }
    let entries: Vec<u32> = (0..64).collect();
    let (tables, runs) = (memory(64 * 256), layout(64, [&entries, &[], &[]]));
    let mut best = u128::MAX;
    for _ in 0..200 {
        for n in 0..64 * 256 {
            put(tables, n, rig.words(n % 32));
        }
        let started = std::time::Instant::now();
        for table in 0..256u64 {
            // SAFETY: the tables of this test, filled above by this thread.
            unsafe { crate::descriptor::cardrec::fill::slots_in(tables + 64 * 32 * table, runs) };
        }
        best = best.min(started.elapsed().as_nanos());
    }
    println!("a fill of 64 entries, 32 of them images: {:.0} ns, {:.2} ns an entry, {:.2} an image", best as f64 / 256.0, best as f64 / (256.0 * 64.0), best as f64 / (256.0 * 32.0));
}
