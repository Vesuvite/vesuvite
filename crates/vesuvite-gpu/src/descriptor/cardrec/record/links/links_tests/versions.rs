//! Persistent tables as the title rewrites and binds them, through the device's own copies and the note its bind takes.

use std::sync::atomic::AtomicU32;

use vesuvite_gpu_abi::view_record;

use super::tables::{faults, memory};
use super::*;
use crate::descriptor::cardrec::places::Words;
use crate::descriptor::cardrec::spare::{NULL_TABLE, VERSIONS};
use crate::descriptor::cardrec::versions::{TableVersion, for_a_bind};
use crate::descriptor::cardrec::{TableNote, note};
use crate::descriptor::copy_simple;
use crate::descriptor::test_gate::install_record_gates;
use crate::packets::Stream;
use crate::tablefill::test_tables::{layout, persistent_tables};

/// The view heap: single views in front, tables behind them.
const PLACES: u32 = 4096;
const FIRST_TABLE: u32 = 1024;
const VIEWS: u32 = 0;

/// The title's tables, each a layout's runs and a count of entries, one behind the other from [`FIRST_TABLE`] on; the first place of each.
pub(super) fn tables(rig: &Rig, tables: &[(u16, [&[u32]; 3])]) -> Vec<u32> {
    let counts = tables.iter().map(|&(count, _)| u32::from(count));
    let places: Vec<u32> = counts
        .scan(FIRST_TABLE, |next, count| {
            *next += count;
            Some(*next - count)
        })
        .collect();
    let made: Vec<_> = tables.iter().zip(&places).map(|(&(count, runs), &place)| (layout(count, runs), rig.handle(place))).collect();
    persistent_tables(&made);
    places
}

macro_rules! alone {
    ($name:ident, |$rig:ident| $body:block) => {
        #[test]
        fn $name() {
            if alone(module_path!(), stringify!($name)) {
                let $rig = &Rig::over(memory(PLACES), PLACES, 1 << 13).installed();
                $body
            }
        }
    };
}

/// The title copies the view at `from` into place `to` of a table.
pub(super) fn copy(rig: &Rig, from: u32, to: u32) {
    copy_simple(std::ptr::null(), 1, rig.handle(to), rig.handle(from), VIEWS);
}

fn constants(n: u32) -> View {
    View::Constant(0x2100_0000 + 256 * u64::from(n), 256)
}

/// The version the title's bind of the table at place `table` gets.
pub(super) fn bind(rig: &Rig, table: u32) -> Arc<TableVersion> {
    match note(rig.handle(table)) {
        TableNote::Version(version) => version,
        _ => panic!("no version of the table at {table}"),
    }
}

/// What entry `n` of `version` shows; `None`: null.
fn shown(rig: &Rig, version: &TableVersion, n: usize) -> Option<InSlot> {
    Some(version.records()[n][4] & SLOT_MASK).filter(|&slot| slot != NULL_SLOT).map(|slot| rig.card.at(slot).expect("a slot in use shows something"))
}

fn constant(n: u32) -> Option<InSlot> {
    Some(InSlot::Buffer(0x2100_0000 + 256 * u64::from(n), 256))
}

alone!(a_bound_version_keeps_its_bytes_and_its_room_whatever_the_title_writes, |rig| {
    let table = tables(rig, &[(4, [&[0], &[], &[1, 2]])])[0];
    let (_texture, view) = streamed(0x5_C400_0000, 1);
    rig.write(0, &view);
    rig.write(1, &constants(1));
    rig.write(2, &constants(2));
    rig.write(3, &View::Shader(0, None));
    (0..3).for_each(|n| copy(rig, n, table + n));
    let list = rig.lists.begin();
    let first = bind(rig, table);
    let bytes: Vec<Words> = first.records().to_vec();
    assert_eq!(bytes[..3], [0, 1, 2].map(|place| rig.words(place)));
    assert_eq!(bytes[3], view_record::null(0), "a place nobody wrote is no garbage for a shader that reads by address");
    assert_eq!(faults("no_record"), 0, "and no fault, as the layout does not name it");
    assert!(Arc::ptr_eq(&first, &bind(rig, table)), "nothing was written: two counts are looked at");

    // The next frame's first use, on another thread's list: the null view, then a view of a fresh copy.
    rig.write(1, &constants(9));
    copy(rig, 3, table + 1);
    copy(rig, 1, table + 1);
    let second = bind(rig, table);
    assert_eq!((shown(rig, &first, 1), shown(rig, &second, 1)), (constant(1), constant(9)));
    assert_ne!(first.card(), second.card());
    assert_eq!((first.records(), first.seq + 2), (&bytes[..], second.seq));
    drop((first, rig.all.versions.take_unsent()));
    let mut rooms = vec![second.card()];
    for n in 0..64 {
        drop(rig.all.versions.take_unsent());
        rig.settle();
        rig.write(1, &constants(10 + n));
        copy(rig, 1, table + 1);
        rooms.push(bind(rig, table).card());
    }
    let old = bytes[1][4];
    assert_eq!(rig.card.at(old), constant(1), "the list that bound the first one is open");
    rooms.sort_unstable();
    rooms.dedup();
    assert_eq!(rooms.len(), 65, "and so is every room since");
    let _ = rig.lists.end(list);
    drop((second, rig.all.versions.take_unsent()));
    rig.settle();
    assert_eq!(rig.all.versions.used().rooms, 1, "the newest");
});

alone!(a_table_with_an_empty_entry_is_said_once_a_version_and_one_with_no_entries_is_null, |rig| {
    let made = tables(rig, &[(2, [&[0], &[], &[1]]), (0, [&[], &[], &[]])]);
    let (texture, view) = streamed(0x5_C440_0000, 1);
    rig.write(0, &view);
    copy(rig, 0, made[0]);
    let first = bind(rig, made[0]);
    assert_eq!((first.records()[1], faults("no_record")), (view_record::null(0), 1));
    // Another look at the same bytes, and then at others.
    copy(rig, 0, made[0]);
    assert_eq!((bind(rig, made[0]).card(), faults("no_record")), (first.card(), 1));
    texture.placed_again(id(2));
    assert_ne!(bind(rig, made[0]).card(), first.card());
    assert_eq!(faults("no_record"), 2);
    drop(rig.all.versions.take_unsent());
    for empty in [bind(rig, made[1]), for_a_bind(Vec::new()).expect("needs no room")] {
        assert_eq!((empty.card(), empty.records().len()), (NULL_TABLE.at as u32, 0));
    }
    assert!(for_a_bind(vec![view_record::null(0), [0; 8]]).is_none());
    assert_eq!((faults("no_record"), rig.all.versions.take_unsent().len()), (3, 0), "nothing of zero bytes goes up");
});

alone!(the_null_view_written_first_is_in_no_version, |rig| {
    let table = tables(rig, &[(2, [&[], &[], &[0, 1]])])[0];
    rig.write(0, &View::Shader(0, None));
    rig.write(1, &constants(1));
    copy(rig, 1, table + 1);
    for frame in 0..50 {
        rig.write(2, &constants(2 + frame));
        copy(rig, 0, table);
        copy(rig, 2, table);
        // The bind that follows on this thread, and one of another list that finds the block written.
        for version in [bind(rig, table), bind(rig, table)] {
            assert_eq!((shown(rig, &version, 0), shown(rig, &version, 1)), (constant(2 + frame), constant(1)));
        }
    }
    assert_eq!(faults("versions_torn"), 0);
});

alone!(equal_bytes_keep_their_room_and_the_last_owner_gives_it_back, |rig| {
    let table = tables(rig, &[(2, [&[0], &[], &[1]])])[0];
    let (_texture, view) = streamed(0x5_C410_0000, 1);
    rig.write(0, &view);
    rig.write(1, &constants(1));
    (0..2).for_each(|n| copy(rig, n, table + n));
    let first = bind(rig, table);
    copy(rig, 0, table);
    let second = bind(rig, table);
    copy(rig, 1, table + 1);
    let mut stream = Stream::new();
    stream.table(false, 1, rig.handle(table), note(rig.handle(table)), None);
    assert!(!Arc::ptr_eq(&first, &second) && second.seq == first.seq + 1);
    assert_eq!((first.card(), first.records()), (second.card(), second.records()));
    assert_eq!(rig.all.versions.take_unsent().len(), 1, "the same bytes go up once");
    let room = first.card();
    // Another version, so the table owns it no more.
    rig.write(2, &constants(2));
    copy(rig, 2, table + 1);
    assert_ne!(bind(rig, table).card(), room);
    drop((first, second, rig.all.versions.take_unsent()));
    rig.settle();
    assert_eq!(rig.all.versions.used().rooms, 2, "a packet still has the note");
    let list = rig.lists.begin();
    drop(stream);
    rig.settle();
    assert_eq!(rig.all.versions.used().rooms, 2, "a list that is open may read it");
    let _ = rig.lists.end(list);
    rig.settle();
    assert_eq!(rig.all.versions.used().rooms, 1);
});

alone!(a_table_that_never_changes_holds_up_no_other_for_a_thousand_frames, |rig| {
    let all: Vec<u32> = (0..200).collect();
    let made = tables(rig, &[(200, [&[], &[], &all]), (200, [&[], &[], &all])]);
    rig.write(0, &constants(0));
    made.iter().for_each(|&table| (0..200).for_each(|n| copy(rig, 0, table + n)));
    let still = bind(rig, made[0]);
    for frame in 0..1000 {
        let list = rig.lists.begin();
        // As many versions of one table as the tour's frame has of all of them.
        for n in 0..92 {
            rig.write(1 + n, &constants(1 + (frame * 92 + n) % 5000));
            copy(rig, 1 + n, made[1] + n);
            assert_ne!(bind(rig, made[1]).card(), NULL_TABLE.at as u32);
        }
        assert!(Arc::ptr_eq(&still, &bind(rig, made[0])));
        let _ = rig.lists.end(list);
        drop(rig.all.versions.take_unsent());
        rig.submit();
    }
    assert_eq!((faults("versions_full"), faults("versions_torn"), faults("room_not_out")), (0, 0, 0));
    let used = rig.all.versions.used();
    assert!(used.most_bytes < VERSIONS.len as u32, "{used:?}");
});

alone!(an_image_that_moves_gives_a_new_version_and_the_old_one_keeps_what_it_showed, |rig| {
    let table = tables(rig, &[(1, [&[0], &[], &[]])])[0];
    let (texture, view) = TestRefill::unsent(0x5_C420_0000, 0x5_BFF0_0000, id(1));
    rig.write(0, &view);
    copy(rig, 0, table);
    let list = rig.lists.begin();
    let waits = bind(rig, table);
    assert_eq!(shown(rig, &waits, 0), None);
    texture.hosted().set_sent(1);
    let sent = bind(rig, table);
    assert_eq!((shown(rig, &waits, 0), shown(rig, &sent, 0)), (None, shows(1)), "the note is worked off by the bind");
    texture.placed_again(id(2));
    let next = bind(rig, table);
    rig.settle();
    assert_eq!((shown(rig, &sent, 0), shown(rig, &next, 0)), (shows(1), shows(2)));
    assert_eq!((waits.seq, sent.seq), (next.seq, next.seq), "nobody wrote into the table");
    assert!(Arc::ptr_eq(&next, &bind(rig, table)));
    let old = sent.records()[0][4];
    let _ = rig.lists.end(list);
    rig.settle();
    assert_eq!(rig.card.at(old), None);
});

// A bind that has worked everything off comes to its counts while a change is under way: whatever it takes for the slot of the moment, it must not serve once the change is through.
alone!(a_version_made_while_an_image_moves_is_not_the_newest_afterwards, |rig| {
    let table = tables(rig, &[(1, [&[0], &[], &[]])])[0];
    let (texture, view) = streamed(0x5_C430_0000, 1);
    rig.write(0, &view);
    copy(rig, 0, table);
    let (bind_gate, move_gate) = (TestGate::new(), TestGate::new());
    std::thread::scope(|scope| {
        let binds = scope.spawn(|| {
            hold_at(Stop::CaughtUp, None, &bind_gate);
            bind(rig, table)
        });
        bind_gate.wait_paused();
        let moves = scope.spawn(|| {
            hold_at(Stop::AskedAgain, None, &move_gate);
            texture.placed_again(id(2));
            rig.all.work_off();
        });
        move_gate.wait_paused();
        bind_gate.resume();
        assert_eq!(shown(rig, &binds.join().unwrap(), 0), shows(1));
        move_gate.resume();
        moves.join().unwrap();
    });
    assert_eq!(shown(rig, &bind(rig, table), 0), shows(2));
});

/// Runs `beside`, which resumes the gate, while another thread stands inside the device's copy into entry 0 of `table`: as it begins to store the record, or as it is about to end.
fn inside_a_write(rig: &Rig, table: u32, enter: bool, beside: impl FnOnce(&TestGate)) {
    let gate = TestGate::new();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let stop = Some(gate.clone());
            let _gates = if enter { install_record_gates(stop, None) } else { install_record_gates(None, stop) };
            copy(rig, 2, table);
        });
        gate.wait_paused();
        beside(&gate);
    });
}

alone!(a_bind_beside_a_write_waits_for_it_and_never_takes_the_version_it_ends, |rig| {
    let table = tables(rig, &[(2, [&[], &[], &[0, 1]])])[0];
    let waits = report::bind_waits_for_test();
    for enter in [true, false] {
        (0..3).for_each(|n| rig.write(n, &constants(1 + n)));
        (0..2).for_each(|n| copy(rig, n, table + n));
        let before = bind(rig, table);
        inside_a_write(rig, table, enter, |gate| {
            let done = AtomicBool::new(false);
            std::thread::scope(|scope| {
                let binds = scope.spawn(|| {
                    let version = bind(rig, table);
                    assert!(done.load(SeqCst), "it waited: the slot the write replaces may have been let go already");
                    version
                });
                // Long enough for the bind to come to the write; one that does not wait fails by its flag.
                std::thread::sleep(std::time::Duration::from_millis(20));
                done.store(true, SeqCst);
                gate.resume();
                assert_eq!(shown(rig, &binds.join().unwrap(), 0), constant(3));
            });
        });
        assert_eq!((shown(rig, &before, 0), bind(rig, table).seq), (constant(1), before.seq + 1));
    }
    let [count, longest_ns] = report::bind_waits_for_test();
    assert_eq!(count, waits[0] + 2);
    assert!(longest_ns > 1_000_000, "{longest_ns}");
});

alone!(a_write_between_the_two_looks_is_read_again_and_a_second_one_is_counted, |rig| {
    let table = tables(rig, &[(2, [&[], &[], &[0, 1]])])[0];
    (0..4).for_each(|n| rig.write(n, &constants(1 + n)));
    (0..2).for_each(|n| copy(rig, n, table + n));
    let writes = AtomicU32::new(2);
    let read = |times: usize| {
        // Else the newest version serves, and nothing is read.
        copy(rig, 0, table);
        let gates: Vec<TestGate> = (0..times).map(|_| TestGate::new()).collect();
        std::thread::scope(|scope| {
            let binds = scope.spawn(|| {
                gates.iter().for_each(|gate| hold_at(Stop::TableRead, None, gate));
                bind(rig, table)
            });
            for gate in &gates {
                gate.wait_paused();
                copy(rig, writes.fetch_xor(1, SeqCst), table);
                gate.resume();
            }
            binds.join().unwrap()
        })
    };
    let once = read(1);
    assert_eq!((shown(rig, &once, 0), faults("versions_torn")), (constant(3), 0));
    let twice = read(2);
    assert_eq!((shown(rig, &twice, 0), faults("versions_torn")), (constant(3), 1));
    assert!(Arc::ptr_eq(&twice, &bind(rig, table)));
});

alone!(a_table_too_long_and_one_with_no_room_are_the_table_of_null_records, |rig| {
    let made = tables(rig, &[(1025, [&[], &[], &[0]]), (1024, [&[], &[], &[0]])]);
    let null = |version: &TableVersion| (version.card(), version.records().len()) == (NULL_TABLE.at as u32, 0);
    assert!(null(&bind(rig, made[0])));
    assert_eq!((faults("versions_long"), faults("versions_full")), (1, 0));
    let rooms = VERSIONS.len / NULL_TABLE.len;
    let mut held = Vec::new();
    for n in 0..=rooms as u32 {
        rig.write(0, &constants(n));
        copy(rig, 0, made[1]);
        held.push(bind(rig, made[1]));
    }
    let last = held.pop().unwrap();
    assert!(null(&last) && held.iter().all(|version| !null(version)));
    assert_eq!((faults("versions_long"), faults("versions_full")), (1, 1));
    // The title's own table is as it was, and the next bind with room gets a version.
    drop((held, rig.all.versions.take_unsent()));
    rig.settle();
    assert_eq!(shown(rig, &bind(rig, made[1]), 0), constant(rooms as u32));
});

alone!(a_version_for_a_bind_is_that_lists_alone_and_goes_with_it, |rig| {
    let table = tables(rig, &[(2, [&[], &[], &[0, 1]])])[0];
    (0..2).for_each(|n| rig.write(n, &constants(1)));
    (0..2).for_each(|n| copy(rig, n, table + n));
    let of_table = bind(rig, table);
    let list = rig.lists.begin();
    let [first, second] = [0, 1].map(|_| for_a_bind(of_table.records().to_vec()).expect("room"));
    assert_eq!(first.records(), of_table.records());
    let mut rooms = [of_table.card(), first.card(), second.card()];
    rooms.sort_unstable();
    assert!(rooms[0] != rooms[1] && rooms[1] != rooms[2], "{rooms:x?}: equal bytes, and a room each");
    assert!(Arc::ptr_eq(&of_table, &bind(rig, table)), "the table's own is the one before");
    assert_eq!(rig.all.versions.take_unsent().len(), 3, "all go up");
    drop((first, second));
    rig.settle();
    assert_eq!(rig.all.versions.used().rooms, 3, "the list is open");
    let _ = rig.lists.end(list);
    rig.settle();
    assert_eq!(rig.all.versions.used().rooms, 1);
    let null = vec![view_record::null(0); 1024];
    let held: Vec<_> = std::iter::from_fn(|| for_a_bind(null.clone())).collect();
    assert_eq!((held.len() as u64, faults("versions_full")), (VERSIONS.len / NULL_TABLE.len - 1, 1));
});

// Two threads bind and one rewrites, as the title does with a block bound while another context rewrites it; submissions free what they can.
alone!(binds_beside_rewrites_and_submissions_read_whole_tables_of_slots_that_are_theirs, |rig| {
    const ENTRIES: u32 = 8;
    let table = tables(rig, &[(ENTRIES as u16, [&[], &[], &[0, 1, 2, 3, 4, 5, 6, 7]])])[0];
    let write = |round: u32| {
        for n in 0..ENTRIES {
            rig.write(n, &constants(round * ENTRIES + n));
        }
        copy_simple(std::ptr::null(), ENTRIES, rig.handle(table), rig.handle(0), VIEWS);
    };
    write(0);
    let running = AtomicBool::new(true);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let mut binds = 0;
                while running.load(SeqCst) || binds < 100 {
                    let list = rig.lists.begin();
                    let version = bind(rig, table);
                    let round = |n: usize| match shown(rig, &version, n) {
                        Some(InSlot::Buffer(at, 256)) => (at - 0x2100_0000) / 256,
                        other => panic!("entry {n} shows {other:?}"),
                    };
                    let first = round(0);
                    for look in 0..3 {
                        assert!((0..ENTRIES as usize).all(|n| round(n) == first + n as u64), "look {look}: a table of one copy, and nobody else's slots");
                        std::thread::yield_now();
                    }
                    drop(version);
                    let _ = rig.lists.end(list);
                    binds += 1;
                }
            });
        }
        scope.spawn(|| {
            for round in 1..=3000 {
                // A submission that has no core for a while must not leave the set full.
                while rig.all.slots.fill().away > 1 << 12 {
                    std::thread::yield_now();
                }
                write(round);
            }
            running.store(false, SeqCst);
        });
        while running.load(SeqCst) {
            drop(rig.all.versions.take_unsent());
            rig.submit();
        }
    });
    // Those bound since the last submission.
    drop(rig.all.versions.take_unsent());
    rig.settle();
    assert_eq!(rig.all.versions.used().rooms, 1);
    assert_eq!((faults("room_not_out"), faults("no_record")), (0, 0));
});
