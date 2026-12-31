//! The check of late packets on draws of records: silent where a late run finds what the title's calls found, and one difference told for each thing that is planted between the two. Each test alone in its process.

use super::*;
use super::super::super::mixed_stage_tests::{ConsoleStage, table_container};
use super::super::super::draw::micro_capture_tests::title_compute_pipeline;
use super::super::closed_elsewhere_tests::{method, rewrite};
use super::super::program_tests::bench;
use crate::packets::Packet;
use crate::packets::check::late::{Late, blind, checking, last_line, no_difference, one_difference};
use crate::packets::check::views::Use;
use crate::packets::check::{began, dispatched_of_records};
use crate::texevents::TestRefill;

fn alone(name: &str) -> bool {
    checking(&format!("draw::linux::records::live_tests::told::{name}"))
}

#[track_caller]
fn counts(wanted: &[&str]) {
    let line = last_line().0;
    for count in wanted {
        assert!(line.split([',', '[', ']']).any(|one| one == *count), "{count} in {line}");
    }
}

/// The record of memory that lies at card address `card`.
fn naming(mut record: Words, card: u64) -> Words {
    (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, 7);
    record
}

/// The title's list of real calls, held until it is sent.
struct Calls {
    list: This,
}

impl Calls {
    fn new(b: &Bench) -> Self {
        let (_allocator, list) = crate::list::test_newer_list();
        let heap = std::ptr::from_ref(b.state.view_heap().expect("the bench's")) as This;
        // SAFETY: the type of the method in this place (`list::tables`), as for all below.
        let heaps: extern "win64" fn(This, u32, *const This) = unsafe { method(list, 32) };
        heaps(list, 1, &raw const heap);
        Self { list }
    }

    fn table(&self, at: u64) {
        let table: extern "win64" fn(This, u32, u64) = unsafe { method(self.list, 35) };
        table(self.list, 0, at);
    }

    fn dispatch(&self, pipeline: This) {
        let set: extern "win64" fn(This, This) = unsafe { method(self.list, 25) };
        let dispatch: extern "win64" fn(This, u32, u32, u32) = unsafe { method(self.list, 14) };
        set(self.list, pipeline);
        dispatch(self.list, 1, 1, 1);
    }

    fn closes(&self) {
        let close: extern "win64" fn(This) -> i32 = unsafe { method(self.list, 9) };
        assert_eq!(close(self.list), 0);
        assert!(crate::list::pending().is_some(), "held");
    }

    fn sends(&self) {
        crate::list::settle(self.list);
        assert!(crate::list::pending().is_none());
    }
}

fn on_records(pipeline: This) -> bool {
    crate::pipeline::host_pipeline(pipeline).is_some()
}

/// A program that reads entry 0 of its table as records.
fn one_on_records() -> (Bench, This) {
    let code = table_container(ConsoleStage::Compute);
    let b = bench();
    let pipeline = title_compute_pipeline(code.leak());
    assert!(on_records(pipeline));
    (b, pipeline)
}

/// A persistent table of one buffer view whose memory the card has in a copy, and the record of another such view.
fn persistent(b: &mut Bench) -> (u64, Words, Words) {
    let [one, other] = [1, 2].map(|fill| {
        let at = b.buffer(4096, fill);
        let copy = crate::shadow::find(at, 4096).expect("a copy");
        naming(b.record(&typed(at, 64)), copy.gpu(at))
    });
    let table = b.table(&[one]);
    persistent_table(layout(1, [&[0], &[], &[]]), table);
    (table, one, other)
}

#[test]
fn a_persistent_table_the_title_wrote_since_the_call_is_none_of_a_records_draws() {
    if !alone("a_persistent_table_the_title_wrote_since_the_call_is_none_of_a_records_draws") {
        return;
    }
    let (mut b, records) = one_on_records();
    let (table, _, other) = persistent(&mut b);
    let calls = Calls::new(&b);
    calls.table(table);
    calls.dispatch(records);
    calls.dispatch(records);
    calls.closes();
    rewrite(table, other);
    calls.sends();
    assert_eq!(b.backend.take_records_binds().len(), 1);
    no_difference();
    counts(&["draws=2", "draws_of_records=2", "versions_of_records=2", "versions_bound_of_records=1", "resolved_entries_of_records=2"]);
    assert_eq!(blind(), [""; 0]);
}

/// One dispatch of `p` that reads `tables`, called now and run behind `between`. `run`: the bind as the run finds it.
fn late(b: &mut Bench, p: &HostPipeline, tables: &[(u8, u64)], note: impl Fn(u8, bool) -> TableNote, between: impl FnOnce(&mut Bench)) -> Late {
    run_late(Late::call(), b, p, tables, note, between)
}

/// [`late`], of the call `late`.
fn run_late(late: Late, b: &mut Bench, p: &HostPipeline, tables: &[(u8, u64)], note: impl Fn(u8, bool) -> TableNote, between: impl FnOnce(&mut Bench)) -> Late {
    for &(slot, at) in tables {
        late.sheet.table(true, slot.into(), at, &note(slot, false));
    }
    between(b);
    let list = b.list();
    late.run(|| {
        for &(slot, at) in tables {
            began(&Packet::Table { compute: true, slot: slot.into(), handle: at, note: note(slot, true), writes: None }, 0);
            b.state.set_table(true, slot.into(), at, note(slot, true));
        }
        assert!(b.state.bind(&list, p, true));
        dispatched_of_records(&b.state.tables_of_records(p, p.layout.plan()));
    });
    late
}

/// The title just filled a table, of `views` shader views and `constants` behind them.
fn fills(views: &'static [u32], constants: &'static [u32]) -> impl Fn(u8, bool) -> TableNote {
    let layout = layout((views.len() + constants.len()) as u16, [views, &[], constants]);
    move |_, _| TableNote::Fill(crate::tablefill::Filled::by(layout))
}

#[test]
fn a_run_that_reads_another_version_than_its_call_named_is_told() {
    if !alone("a_run_that_reads_another_version_than_its_call_named_is_told") {
        return;
    }
    let mut b = Bench::new();
    let mut p = pipeline(1, vec![], Some(PERSISTENT));
    in_memory(&mut p, 1);
    let (table, one, _) = persistent(&mut b);
    // The same bytes in another room are another version as well: nobody holds that room for the list.
    let versions = [one, one].map(|record| versions::for_a_bind(vec![record]).expect("room"));
    late(&mut b, &p, &[(PERSISTENT, table)], |_, _| TableNote::Version(Arc::clone(&versions[0])), |_| ());
    no_difference();
    counts(&["versions_of_records=1", "resolved_entries_of_records=1"]);
    late(&mut b, &p, &[(PERSISTENT, table)], |_, run| TableNote::Version(Arc::clone(&versions[usize::from(run)])), |_| ());
    let room = |k: usize| format!("in room {:#x}", versions[k].card());
    one_difference("persistent_table_of_another_version", &[&room(0), &room(1)]);
}

/// The copy that the record names gets no bytes any more: the bind pushes its address all the same.
#[test]
fn a_record_whose_copy_was_replaced_since_the_call_is_told() {
    if !alone("a_record_whose_copy_was_replaced_since_the_call_is_told") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 256 }), want(TABLE, 1, What::Slot)], None);
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let records = [View::Constant(at, 256), typed(at, 64)].map(|view| naming(b.record(&view), copy.gpu(at)));
    let note = fills(&[1], &[0]);
    let table = b.table(&records);
    late(&mut b, &p, &[(TABLE, table)], &note, |_| ());
    no_difference();
    counts(&["resolved_entries=2", "of_them_constant_views=1", "resolved_entries_of_records=2"]);
    late(&mut b, &p, &[(TABLE, table)], &note, |_| {
        crate::shadow::unregister(at as usize, at);
        crate::shadow::register(at as usize, at, 4096);
    });
    let (was, card) = (copy.id(), copy.gpu(at));
    // Both entries, of one table: told once.
    one_difference("entry_resolves_to_other_bytes", &["what entry ", &format!("of copy {was} at 0x0"), &format!("at the run card address {card:#x}")]);
}

#[test]
fn memory_the_bind_finds_itself_is_the_calls_copy() {
    if !alone("memory_the_bind_finds_itself_is_the_calls_copy") {
        return;
    }
    let mut b = Bench::new();
    let mut p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 1, What::Constant { end: 256 })], Some(PERSISTENT));
    in_memory(&mut p, 1);
    let at = b.buffer(4096, 0x3c);
    let records = [b.record(&typed(at, 64)), b.record(&View::Constant(at + 256, 256))];
    assert!(records.iter().all(|record| record[WORD_SLOT] & 0xf_ffff == 0));
    let own = b.table(&records[..1]);
    let table = b.table(&records);
    let note = |slot, _| TableNote::Fill(crate::tablefill::Filled::by(if slot == TABLE { layout(2, [&[0], &[], &[1]]) } else { layout(1, [&[0], &[], &[]]) }));
    let tables = [(TABLE, table), (PERSISTENT, own)];
    late(&mut b, &p, &tables, note, |_| ());
    no_difference();
    // The bind made the copy.
    counts(&["resolved_entry_whose_buffer_had_no_copy_at_its_call=3", "resolved_entries=0"]);
    late(&mut b, &p, &tables, note, |_| ());
    no_difference();
    counts(&["resolved_entries=3", "resolved_entries_of_records=3"]);
    assert!(counted(N::OwnTables) == 2, "the shader reads the second table in memory");
    late(&mut b, &p, &tables, note, |b| b.backend.refuse_buffers.store(true, Relaxed));
    no_difference();
    late(&mut b, &p, &tables[..1], note, |_| {
        crate::shadow::unregister(at as usize, at);
        crate::shadow::register(at as usize, at, 4096);
    });
    one_difference("entry_resolves_to_null", &["what entry ", "at the run null"]);
}

fn image(at: u64, n: u32) -> View {
    let (refill, view) = TestRefill::unsent(at, 0x5_BFF0_0000, vesuvite_gpu_abi::ImageId::from_parts(n, 1));
    refill.hosted().set_sent(1);
    std::mem::forget(refill);
    view
}

#[test]
fn a_slot_that_shows_another_image_since_the_call_is_told() {
    if !alone("a_slot_that_shows_another_image_since_the_call_is_told") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let first = b.record(&image(0x5_C100_0000, 1));
    let slot = first[WORD_SLOT];
    assert_ne!(slot, 0);
    let table = b.table(&[first]);
    let note = fills(&[0], &[]);
    late(&mut b, &p, &[(TABLE, table)], &note, |_| ());
    no_difference();
    counts(&["resolved_entries_of_records=1"]);
    late(&mut b, &p, &[(TABLE, table)], &note, |b| {
        // The clock of the bench knows nothing of the title's list, so the slot goes to the next that asks.
        b.rig.free(0);
        b.rig.give_back(0);
        b.rig.settle();
        let taken = (2..900).any(|n| b.record(&image(0x5_C100_0000 + (u64::from(n) << 20), n))[WORD_SLOT] == slot);
        assert!(taken, "slot {slot} is given away");
    });
    let id = |n| format!("{:?}", vesuvite_gpu_abi::ImageId::from_parts(n, 1));
    one_difference("entry_resolves_to_another_image", &["what entry 0", &format!("at the call {}", id(1))]);
}

/// Called with a view of 20 bytes, whose record says 32: the console's program reads zeros behind it.
#[test]
fn short_constants_are_held_against_the_bytes_of_their_call() {
    if !alone("short_constants_are_held_against_the_bytes_of_their_call") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let record = naming(b.record(&View::Constant(at, 20)), copy.gpu(at));
    let table = b.table(&[record]);
    let note = fills(&[], &[0]);
    let write = |at: u64| unsafe { (at as *mut u8).write(1) };
    let run = late(&mut b, &p, &[(TABLE, table)], &note, |_| write(at + 20));
    run.sheet.submitted();
    no_difference();
    counts(&["constants_copied=1", "constants=1", "constants_at_submission=1", "resolved_entry_of_short_constants_copied=1", "constants_of_no_bind=0"]);
    assert_eq!(counted(N::Short), 1);
    late(&mut b, &p, &[(TABLE, table)], &note, |_| write(at + 19));
    one_difference("constants_call_to_copy", &["hash of the 20 bytes", &format!("address {at:#x}")]);
}

/// The CPU has not what a shader writes: the card copies it, and nothing can be held against it. It is said how many those are.
#[test]
fn short_constants_the_card_copies_are_counted_as_not_compared() {
    if !alone("short_constants_the_card_copies_are_counted_as_not_compared") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let record = naming(b.record(&View::Constant(at, 32)), copy.gpu(at));
    let table = b.table(&[record]);
    let writes = b.list();
    copy.gpu_writes(&writes, at, 32);
    late(&mut b, &p, &[(TABLE, table)], fills(&[], &[0]), |_| ());
    no_difference();
    counts(&["resolved_entry_of_short_constants_the_card_copied=1", "constants_copied=0", "resolved_entries_of_records=0"]);
    assert_eq!((counted(N::CopiedOnCard), faulted(F::ShortUncopied)), (1, 0));
}

/// A release waits a second at most for an open list. Its draws read the record all the same: explained, and counted.
#[test]
fn a_view_that_ended_since_the_call_is_read_as_it_was() {
    if !alone("a_view_that_ended_since_the_call_is_read_as_it_was") {
        return;
    }
    const BYTES: u64 = 1 << 16;
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 0, What::CardAddress)], None);
    let open = b.list();
    open.recording();
    let memory = Box::leak(vec![0x3cu8; 2 * BYTES as usize].into_boxed_slice());
    let at = (memory.as_ptr() as u64).next_multiple_of(BYTES);
    let buffer = crate::resource::test_buffer_at(at, BYTES);
    let copy = crate::shadow::find(at, 64).expect("a copy");
    let record = naming(b.record(&View::Shader(buffer as usize, Some([42, 1, 0, 0, 0, 0, 16, 0, 0, 0]))), copy.gpu(at));
    let table = b.table(&[record]);
    late(&mut b, &p, &[(TABLE, table)], fills(&[0], &[]), |_| crate::resource::test_ends(buffer));
    no_difference();
    let explained = |line: &str| line.split_once("view_ended_since_its_call_and_read_as_it_was=").and_then(|(_, rest)| rest.split([',', ']']).next()?.parse::<u32>().ok());
    assert!(explained(&last_line().0).is_some_and(|count| count > 0), "{}", last_line().0);
    counts(&["resolved_entries_of_records=1"]);
    assert_eq!(faulted(F::ViewEnded), 0);
}

/// As above, but no list lived when the buffer ended, not even the one of the call, so nothing kept the view: what the check says if the keeping fails (that a call's own list keeps it: judged by t3/judge-base3 96d73f42).
#[test]
fn a_view_that_ended_and_that_no_list_kept_is_told() {
    if !alone("a_view_that_ended_and_that_no_list_kept_is_told") {
        return;
    }
    const BYTES: u64 = 1 << 16;
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 0, What::CardAddress)], None);
    let memory = Box::leak(vec![0x3cu8; 2 * BYTES as usize].into_boxed_slice());
    let at = (memory.as_ptr() as u64).next_multiple_of(BYTES);
    let buffer = crate::resource::test_buffer_at(at, BYTES);
    let copy = crate::shadow::find(at, 64).expect("a copy");
    let record = naming(b.record(&View::Shader(buffer as usize, Some([42, 1, 0, 0, 0, 0, 16, 0, 0, 0]))), copy.gpu(at));
    let table = b.table(&[record]);
    run_late(Late::call_of_no_list(), &mut b, &p, &[(TABLE, table)], fills(&[0], &[]), |_| crate::resource::test_ends(buffer));
    one_difference("view_ended", &["entry 0: at the call view ", "which has ended"]);
}

/// Nothing but the count tells the two views in the slot apart.
#[test]
fn a_slot_handed_out_again_between_call_and_run_is_a_fault_of_the_record_check() {
    use crate::descriptor::cardrec::named::{asked_line, faults, handed_out};
    let name = "draw::linux::records::live_tests::told::a_slot_handed_out_again_between_call_and_run_is_a_fault_of_the_record_check";
    let child = |command: &mut std::process::Command| {
        command.env("VSV_PACKET_CHECK", "1").env("VSV_RECORD_CHECK", "1");
    };
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PACKET_CHECK", name, child) {
        return;
    }
    let mut b = Bench::new();
    let mut p = pipeline(1, vec![want(TABLE, 0, What::Slot)], Some(PERSISTENT));
    in_memory(&mut p, 1);
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let record = |slot: u32, b: &mut Bench| {
        let mut record = naming(b.record(&typed(at, 64)), copy.gpu(at));
        record[WORD_SLOT] = slot;
        record
    };
    let [filled, versioned] = [70, 71].map(|slot| record(slot, &mut b));
    let tables = [(TABLE, b.table(&[filled])), (PERSISTENT, b.table(&[versioned]))];
    [70, 71].into_iter().for_each(handed_out);
    let version = versions::for_a_bind(vec![versioned]).expect("room");
    let note = |slot, _| if slot == TABLE { TableNote::Fill(crate::tablefill::Filled::by(layout(1, [&[0], &[], &[]]))) } else { TableNote::Version(Arc::clone(&version)) };
    persistent_table(layout(1, [&[0], &[], &[]]), tables[1].1);
    late(&mut b, &p, &tables, note, |_| ());
    assert_eq!(faults().map(|fault| fault.get()), [0; 5]);
    assert!(asked_line().contains(" slots=2 slots_from_call=2 "), "{}", asked_line());
    late(&mut b, &p, &tables, note, |_| [70, 71].into_iter().for_each(handed_out));
    assert_eq!(faults()[0].get(), 2, "{}", asked_line());
    // The packet check itself has nothing to say: address and record are the same.
    no_difference();
}

#[test]
fn a_root_view_at_the_titles_own_address_is_held_against_its_call() {
    if !alone("a_root_view_at_the_titles_own_address_is_held_against_its_call") {
        return;
    }
    let mut b = Bench::new();
    let (_fed, at) = b.fed();
    let p = on(1, StagePlan::seal(Side::Compute, place_roots([(0, RootKind::View)]).unwrap(), vec![], None, 0).unwrap());
    let mut round = |at: u64, between: &dyn Fn()| {
        let late = Late::call();
        late.sheet.views(Use::Root, [(at, 1)]);
        between();
        let list = b.list();
        late.run(|| {
            began(&Packet::RootView(&crate::packets::kinds::RootView { compute: true, slot: 0, address: at, size: 0 }), 0);
            b.state.set_view(true, 0, at, 0);
            assert_eq!(address_at(&b.pushed(&list, &p), 4), at, "the title's own address");
        });
    };
    round(at, &|| ());
    no_difference();
    counts(&["of_them_root_views=1", "root_views_of_records_in_place=1", "resolved_view_of_no_packet=0"]);
    // Memory that comes to the title's address between call and run: another place than the call's.
    let late_there = vesuvite_gpu_abi::address_map::BUFFER_HEAP.at;
    crate::test_pages::map(late_there, 1 << 16, crate::test_pages::Access::Write);
    crate::shadow::register(late_there as usize, late_there, 1 << 16);
    let copy = crate::shadow::find(late_there, 1).expect("a copy");
    round(late_there, &|| crate::fixed::insert_for_test(vesuvite_gpu_abi::BufferId::from_parts(0xf1, 1), late_there, late_there, 1 << 16));
    one_difference("view_resolves_to_other_bytes", &["(Root)", &format!("at the call copy {}", copy.id()), &format!("address {late_there:#x}")]);
}
