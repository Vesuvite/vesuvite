//! Tables filled with textures that show nothing: which are counted, once, and for how long.

use std::hint::black_box;

use super::super::unshown::{LONG, Seen, seen};
use super::tables::memory;
use super::versions::{copy, tables};
use super::*;
use crate::descriptor::cardrec::note;
use crate::tablefill::filled;
use crate::tablefill::test_tables::layout;

fn frames(n: u64) {
    (0..n).for_each(|_| crate::frame::begin_for_test());
}

/// The title fills `table` with the views at `places`, and does not bind it.
fn fills(rig: &Rig, table: u64, runs: u64, places: &[u32]) {
    for (n, &place) in places.iter().enumerate() {
        store_view(table + 32 * n as u64, rig.words(place));
    }
    filled(table, runs);
}

alone!(a_texture_that_tables_name_before_its_upload_is_counted_once_and_for_how_long, |rig| {
    const AT: u64 = 0x5_C300_0000;
    let (texture, view) = TestRefill::unsent(AT, 0x5_BFF0_0000, id(1));
    let (_steady, steady) = streamed(0x5_C310_0000, 2);
    rig.write(0, &view);
    rig.write(1, &steady);
    rig.write(2, &View::Shader(0, None));
    let (table, other, runs) = (memory(3), memory(3), layout(3, [&[0, 1, 2], &[], &[]]));
    fills(rig, other, runs, &[1, 1, 2]);
    assert_eq!(seen(), Seen::default(), "what shows something, and what the title wrote null, is none");

    fills(rig, table, runs, &[0, 1, 0]);
    fills(rig, other, runs, &[0, 1, 2]);
    assert_eq!(seen(), Seen { unsent: 1, tables: 2, entries: [3, 0, 0], ..Seen::default() }, "one texture");
    // Written anew it is another number, and the same texture.
    frames(LONG - 1);
    rig.write(0, &view);
    fills(rig, table, runs, &[0, 1, 2]);
    assert_eq!(seen(), Seen { unsent: 1, tables: 3, longest: LONG - 1, entries: [4, 0, 0], ..Seen::default() });
    frames(1);
    fills(rig, table, runs, &[0, 1, 2]);
    fills(rig, table, runs, &[0, 1, 2]);
    let black = Seen { unsent: 1, long: 1, tables: 5, longest: LONG, entries: [6, 0, 0], ..Seen::default() };
    assert_eq!(seen(), black);

    texture.hosted().set_sent(1);
    frames(LONG);
    fills(rig, table, runs, &[0, 1, 2]);
    assert_eq!(seen(), black, "its upload went: nothing more");
    rig.settle();
});

// Between two such fills far apart nobody saw it: it may have been in the picture, or gone, and another texture lies where it was.
alone!(two_times_far_apart_are_not_one_long_one, |rig| {
    let (_texture, view) = TestRefill::unsent(0x5_C300_0000, 0x5_BFF0_0000, id(1));
    rig.write(0, &view);
    let (table, runs) = (memory(1), layout(1, [&[0], &[], &[]]));
    fills(rig, table, runs, &[0]);
    frames(LONG + 1);
    fills(rig, table, runs, &[0]);
    assert_eq!(seen(), Seen { unsent: 2, tables: 2, entries: [2, 0, 0], ..Seen::default() });
    rig.settle();
});

alone!(a_table_bound_again_long_after_its_fill_is_counted_if_it_named_what_showed_nothing, |rig| {
    let (texture, view) = TestRefill::unsent(0x5_C300_0000, 0x5_BFF0_0000, id(1));
    let (_steady, steady) = streamed(0x5_C310_0000, 2);
    rig.write(0, &view);
    rig.write(1, &steady);
    let (table, right, again, runs) = (memory(1), memory(1), memory(1), layout(1, [&[0], &[], &[]]));
    // The first bind behind each fill takes the fill's note.
    for (table, place) in [(table, 0), (right, 1), (again, 0)] {
        fills(rig, table, runs, &[place]);
        assert!(note(table).filled_for_test());
    }
    texture.hosted().set_sent(1);
    let late = || (seen().bound_late, seen().latest);
    frames(LONG - 1);
    [table, right, again].into_iter().for_each(|table| _ = note(table));
    assert_eq!(late(), (0, LONG - 1));
    frames(1);
    fills(rig, again, runs, &[0]);
    [table, right, again, table].into_iter().for_each(|table| _ = note(table));
    assert_eq!(late(), (1, LONG), "the one filled anew behind the upload shows it, and one is counted once");
    rig.settle();
});

/// A persistent table is set right by its next bind: each version with a null counts, and not each look.
#[test]
fn a_persistent_table_counts_by_its_versions() {
    if !alone(module_path!(), "a_persistent_table_counts_by_its_versions") {
        return;
    }
    let rig = &Rig::over(memory(4096), 4096, 1 << 13).installed();
    let (texture, view) = TestRefill::unsent(0x5_C300_0000, 0x5_BFF0_0000, id(1));
    let places = tables(rig, &[(2, [&[0, 1], &[], &[]])]);
    let (_steady, steady) = streamed(0x5_C310_0000, 2);
    rig.write(0, &view);
    rig.write(1, &steady);
    copy(rig, 0, places[0]);
    copy(rig, 1, places[0] + 1);
    let table = rig.handle(places[0]);
    note(table);
    let once = Seen { unsent: 1, tables: 1, entries: [1, 0, 0], ..Seen::default() };
    assert_eq!(seen(), once);
    // Another image moves: the table is looked at again, and is what it was.
    rig.write(2, &steady);
    note(table);
    assert_eq!(seen(), once);
    texture.hosted().set_sent(1);
    note(table);
    assert_eq!(seen(), once);
    rig.settle();
}

// Why an entry is null is told apart: an object whose image the host cannot make, and one that ended.
alone!(what_has_no_image_and_what_ended_is_told_apart_from_what_waits, |rig| {
    let texture = test_texture_at(0x5_C400_0000, &flat(28, 0));
    rig.write(0, &View::Shader(texture as usize, Some(srv(28))));
    let (table, runs) = (memory(1), layout(1, [&[0], &[], &[]]));
    fills(rig, table, runs, &[0]);
    let no_image = Seen { no_image: 1, tables: 1, entries: [1, 0, 0], ..Seen::default() };
    assert_eq!(seen(), no_image, "no backend makes one here");
    test_release(texture);
    rig.settle();
    fills(rig, table, runs, &[0]);
    assert_eq!(seen(), Seen { entries: [1, 1, 0], ..no_image }, "what ended is nobody's to show");
});

/// What the look costs a fill: `cargo test .. the_look_costs -- --ignored --nocapture`, alone in its process and in optimised code.
#[test]
#[ignore = "a time, not a check"]
fn the_look_costs() {
    let rig = &Rig::new().installed();
    let (_texture, view) = TestRefill::unsent(0x5_C300_0000, 0x5_BFF0_0000, id(1));
    let (_steady, steady) = streamed(0x5_C310_0000, 2);
    rig.write(0, &view);
    rig.write(1, &steady);
    const COUNT: u32 = 16;
    const ROUNDS: u32 = 400_000;
    let table = memory(COUNT);
    for (what, null) in [("each image shows something", 0), ("one shows nothing", 1), ("all show nothing", COUNT), ("each shows something, behind those", 0)] {
        for n in 0..COUNT {
            store_view(table + 32 * u64::from(n), rig.words(u32::from(n >= null)));
        }
        let best = (0..5)
            .map(|_| {
                let began = std::time::Instant::now();
                for _ in 0..ROUNDS {
                    // SAFETY: a table of so many entries, this thread's.
                    let met = unsafe { rig.all.slots_of_now(black_box(table as *mut u32), 0..COUNT) };
                    met.said(table);
                    if met.unshown == 0 {
                        super::super::unshown::refilled(table);
                    }
                }
                began.elapsed()
            })
            .min()
            .unwrap_or_default();
        println!("{what}: {:.1} ns a table of {COUNT} images", best.as_nanos() as f64 / f64::from(ROUNDS));
    }
}
