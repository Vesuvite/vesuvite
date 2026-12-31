//! Binds of programs that trace a ray structure: which top level they get, and what the list keeps of it.

use vesuvite_gpu_abi::AccelStructHandle;
use vesuvite_gpu_abi::view_record::SLOT_MASK;

use super::*;
use crate::descriptor::cardrec::now::ShownId;
use crate::draw::linux::records::facts::InMemory;
use crate::host::RecordFault;
use crate::rt::stand;

const TITLE: u64 = 0x5_8500_0000;
const OTHER: u64 = 0x5_8600_0000;
const LOST: u64 = 0x5_8700_0000;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_STRUCTURES", &format!("draw::linux::records::live_tests::structures::{name}"), |_| ())
}

fn view(title: u64) -> View {
    let mut words = [0; 10];
    (words[1], words[4], words[5]) = (11, title as u32, (title >> 32) as u32);
    View::Shader(0, Some(words))
}

/// Traces the structures of `entries` and asks for their addresses.
fn traces(id: u32, entries: u16) -> HostPipeline {
    let wanted = (0..entries).flat_map(|entry| [want(TABLE, entry, What::Slot), want(TABLE, entry, What::TitleAddress)]).collect();
    pipeline(id, wanted, None)
}

/// What the slot in push word `at` shows.
fn shown(b: &Bench, push: &[u32; 64], p: &HostPipeline, entry: u16) -> Option<InSlot> {
    b.rig.card.at(push[place(p, TABLE, entry, Kind::Slot)] & SLOT_MASK)
}

fn is(top: AccelStructHandle) -> Option<InSlot> {
    Some(InSlot::Image(ShownId::Structure(top)))
}

#[test]
fn a_bind_traces_what_stands_when_it_runs_and_holds_it_for_the_list() {
    if !alone("a_bind_traces_what_stands_when_it_runs_and_holds_it_for_the_list") {
        return;
    }
    let mut b = Bench::new();
    let empty = stand::rays();
    let first = stand::build(TITLE, false);
    let records = [b.record(&view(TITLE)), b.record(&view(OTHER))];
    let p = traces(1, 2);
    let list = b.list();
    b.set(TABLE, &records);
    let push = b.pushed(&list, &p);
    assert_eq!([0, 1].map(|entry| shown(&b, &push, &p, entry)), [is(first.handle), is(empty)], "two scenes in one program");
    assert_eq!([0, 1].map(|entry| address_at(&push, place(&p, TABLE, entry, Kind::TitleAddress))), [TITLE, OTHER]);
    assert!(first.held_by() > 1, "the list has it, and the table of what stands");

    let again = stand::build(TITLE, false);
    assert!(b.bind(&list, &p).is_empty(), "built again in place: the same words");
    assert!(first.held_by() > 0 && first.holds_its_bottom(), "the first bind traced that build");
    assert!(again.held_by() > 1, "and the second bind this one");

    // The table was filled before: its record has the slot of the one that moved.
    let moved = stand::build(TITLE, true);
    let push = b.pushed(&list, &p);
    assert_eq!([0, 1].map(|entry| shown(&b, &push, &p, entry)), [is(moved.handle), is(empty)]);
    assert_eq!((counted(N::Walks), counted(N::StructuresMoved), counted(N::Structures)), (1, 1, 6), "asked at every bind, walked once");
    assert_eq!([F::NoStructureSlot, F::StructureInTable, F::Structure, F::Differs].map(faulted), [0; 4]);
    drop(list);
    assert_eq!((first.held_by(), again.held_by(), moved.held_by()), (0, 0, 1), "nothing outlives the list but what stands");
}

#[test]
fn before_the_host_traces_rays_they_miss_and_it_is_counted() {
    if !alone("before_the_host_traces_rays_they_miss_and_it_is_counted") {
        return;
    }
    let mut b = Bench::new();
    let record = b.record(&view(TITLE));
    let p = traces(1, 1);
    let list = b.list();
    b.set(TABLE, &[record]);
    let push = b.pushed(&list, &p);
    assert_eq!((push[place(&p, TABLE, 0, Kind::Slot)], address_at(&push, place(&p, TABLE, 0, Kind::TitleAddress))), (0, TITLE));
    assert_eq!(counted(N::RaysMissed), 1);
    // The table names slot 0 still, and nothing was noted for the view: nothing is built.
    let empty = stand::rays();
    let push = b.pushed(&list, &p);
    assert_eq!(shown(&b, &push, &p, 0), is(empty));
    let first = stand::build(TITLE, false);
    let push = b.pushed(&list, &p);
    assert_eq!(shown(&b, &push, &p, 0), is(first.handle));
    assert_eq!((counted(N::RaysMissed), faulted(F::NoStructureSlot)), (1, 0), "the first bind alone");
}

#[test]
fn a_shader_that_reads_the_table_in_memory_is_refused_once_its_structure_moved() {
    if !alone("a_shader_that_reads_the_table_in_memory_is_refused_once_its_structure_moved") {
        return;
    }
    let mut b = Bench::new();
    stand::rays();
    stand::build(TITLE, false);
    let record = b.record(&view(TITLE));
    let p = pipeline(1, vec![], None);
    let made = facts::make(&p, p.layout.plan());
    let read = InMemory { slot: TABLE, entry: 0, pixel: false };
    facts::known_for_test(&p, facts::Facts { in_memory: vec![read], lens: vec![1].into(), read: vec![(TABLE, 0)], ..made });
    let list = b.list();
    b.set(TABLE, &[record]);
    b.bind(&list, &p);
    assert_eq!((counted(N::Structures), faulted(F::StructureInTable)), (1, 0));
    stand::build(TITLE, true);
    assert!(!b.state.bind(&list, &p, true), "the table names the one before, which the list does not hold");
    assert!(b.backend.take_records_binds().is_empty());
    assert_eq!(faulted(F::StructureInTable), 1);
    // Filled anew it names the one that stands.
    let record = b.rig.words(0);
    b.set(TABLE, &[record]);
    assert!(b.state.bind(&list, &p, true));
}

/// The title wrote another view over the last place of this one, so nobody moves its number any more; the table has it still.
#[test]
fn a_structure_whose_number_is_dropped_gets_a_slot_of_the_bind() {
    if !alone("a_structure_whose_number_is_dropped_gets_a_slot_of_the_bind") {
        return;
    }
    let mut b = Bench::new();
    let empty = stand::rays();
    let first = stand::build(TITLE, false);
    let record = b.record(&view(TITLE));
    let p = traces(1, 1);
    let list = b.list();
    list.recording();
    b.set(TABLE, &[record]);
    let push = b.pushed(&list, &p);
    assert_eq!(shown(&b, &push, &p, 0), is(first.handle));
    b.rig.write(0, &view(OTHER));

    let moved = stand::build(TITLE, true);
    let push = b.pushed(&list, &p);
    let slot = push[place(&p, TABLE, 0, Kind::Slot)];
    assert_eq!(shown(&b, &push, &p, 0), is(moved.handle), "the one the list holds, and not the one before");
    assert!(b.bind(&list, &p).is_empty(), "the same slot at the next bind");
    b.rig.settle_of_the_host();
    assert_eq!(b.rig.card.at(slot & SLOT_MASK), is(moved.handle), "it stays while the list is open");

    stand::end(TITLE);
    let push = b.pushed(&list, &p);
    assert_eq!(shown(&b, &push, &p, 0), is(empty), "it ended: rays miss");
    assert_eq!([F::NoStructureSlot, F::StructureInTable].map(faulted), [0; 2]);
    // No slot left, or none taken by the set: null, never the one before.
    let last = stand::build(TITLE, true);
    b.rig.card.refuses.store(true, Relaxed);
    let push = b.pushed(&list, &p);
    assert_eq!((push[place(&p, TABLE, 0, Kind::Slot)], faulted(F::NoStructureSlot)), (0, 1));
    assert!(last.held_by() > 0);
}

/// A program whose shaders find the slot in the view heap by an index nobody knows here.
fn picks_one(id: u32) -> HostPipeline {
    let p = pipeline(id, vec![], None);
    let made = facts::make(&p, p.layout.plan());
    facts::known_for_test(&p, facts::Facts { picks_structures: true, ..made });
    p
}

/// The title builds a top level on a list of its own that is sent at once.
fn built(b: &mut Bench, title: u64, moved: bool) -> (stand::Stands, HostList) {
    let list = b.list();
    let stands = stand::build_on(Some(&list), title, moved);
    crate::rt::sent(&[&list]);
    (stands, list)
}

/// As a submission of `list` does: its records are written, then it holds.
fn sends(list: &HostList) {
    crate::rt::sent(&[list]);
    crate::descriptor::cardrec::work_off();
    at_bind::hold_picked_structures(&[list]);
}

/// How often a pick may have found the older build of a structure, and how often nothing at all, which the card faults on.
fn found_older_and_nothing() -> [u64; 2] {
    let faults = vesuvite_core::faults::snapshot();
    ["picked_older_build", "picked_before_built"].map(|name| faults.iter().find(|e| (e.subsystem, e.name) == ("gpu.rt", name)).map_or(0, |e| e.count))
}

/// One submission of `lists`, as the game's.
fn run(lists: &[&HostList]) {
    crate::host::host().expect("a host").execute(lists);
}

/// Every one a view shows, as the submission leaves the heap's records: what its shaders find. The bind says nothing of them.
#[test]
fn a_list_that_picks_structures_holds_what_the_heap_shows_as_it_is_sent() {
    if !alone("a_list_that_picks_structures_holds_what_the_heap_shows_as_it_is_sent") {
        return;
    }
    let mut b = Bench::new();
    let p = picks_one(1);
    let list = b.list();
    b.bind(&list, &p);
    assert_eq!(counted(N::RaysMissed), 1, "nobody traces rays yet");
    stand::rays();
    let ((first, on_first), (other, on_other)) = (built(&mut b, TITLE, false), built(&mut b, OTHER, false));
    b.record(&view(TITLE));
    b.record(&view(TITLE));
    b.state.host_compute_lost();
    b.bind(&list, &p);
    assert_eq!(counted(N::RaysMissed), 1);
    drop((on_first, on_other));
    assert_eq!((first.held_by(), other.held_by()), (1, 1), "the table of what stands, and no list");

    // Between the bind and the submission it moves: the record names another slot by then.
    let (moved, on_moved) = built(&mut b, TITLE, true);
    drop(on_moved);
    assert_eq!(moved.held_by(), 1);
    sends(&list);
    let shown = b.rig.words(0)[WORD_SLOT] & SLOT_MASK;
    assert_eq!(b.rig.card.at(shown), is(moved.handle), "what the shaders find");
    assert!(moved.held_by() > 1 && moved.holds_its_bottom(), "is held, with all it names");
    assert_eq!((first.held_by(), other.held_by()), (0, 1), "neither the one of the bind nor one no view ever showed");
    // Its memory stays for the list, too, whatever the title does behind the submission.
    let (again, on_again) = built(&mut b, TITLE, false);
    drop(on_again);
    assert!(moved.holds_its_bottom(), "built anew in place: the list still reads the build it was sent with");
    stand::end(TITLE);
    drop(list);
    assert_eq!((moved.held_by(), again.held_by(), found_older_and_nothing()), (0, 0, [0, 0]), "and not a moment longer than the list");
}

/// A build recorded behind the list's submission, or by a list nobody has sent, is not in the memory yet.
#[test]
fn a_pick_reads_the_last_build_that_was_sent_and_not_one_recorded_since() {
    if !alone("a_pick_reads_the_last_build_that_was_sent_and_not_one_recorded_since") {
        return;
    }
    let mut b = Bench::new();
    stand::rays();
    let (sent, on_sent) = built(&mut b, TITLE, false);
    drop(on_sent);
    b.record(&view(TITLE));
    let p = picks_one(1);
    let (list, waits) = (b.list(), b.list());
    b.bind(&list, &p);
    let next = stand::build_on(Some(&waits), TITLE, false);
    let held = (sent.held_by(), next.held_by());
    sends(&list);
    assert!(sent.held_by() > held.0 && next.held_by() == held.1, "in the same memory, so in the same slot");
    assert_eq!(found_older_and_nothing(), [0, 0]);

    // In memory of its own, which has nothing at all: said, as the list may pick that one.
    let moved = stand::build_on(Some(&waits), TITLE, true);
    let late = b.list();
    b.bind(&late, &p);
    crate::descriptor::cardrec::work_off();
    let held = (moved.held_by(), moved.memory_held_by());
    sends(&late);
    assert_eq!((moved.held_by(), found_older_and_nothing()), (held.0, [0, 1]));
    assert!(moved.memory_held_by() > held.1, "the memory stays all the same: the card may read it");
    crate::rt::sent(&[&waits]);
    sends(&late);
    assert!(moved.held_by() > 1);
    assert_eq!(found_older_and_nothing(), [0, 1]);
}

#[test]
fn a_view_that_shows_no_structure_any_more_is_none_a_pick_finds() {
    if !alone("a_view_that_shows_no_structure_any_more_is_none_a_pick_finds") {
        return;
    }
    let mut b = Bench::new();
    let empty = stand::rays();
    let ((over, on_over), (ends, on_ends), on_lost) = (built(&mut b, TITLE, false), built(&mut b, OTHER, false), b.list());
    drop((on_over, on_ends));
    let never = stand::build_on(Some(&on_lost), LOST, true);
    for title in [TITLE, OTHER, LOST] {
        b.record(&view(title));
    }
    let p = picks_one(1);
    let list = b.list();
    b.bind(&list, &p);
    // The title writes a buffer's view over the first, ends the second, and the list that builds the third is refused.
    b.rig.write(0, &View::Constant(0x2100_0000, 256));
    stand::end(OTHER);
    crate::rt::never_ran(&on_lost);
    drop(on_lost);
    let held = never.held_by();
    sends(&list);
    crate::rt::refuse_lost(&[&list]);
    assert_eq!(never.held_by(), held, "nothing was built there");
    for place in [1, 2] {
        assert_eq!(b.rig.card.at(b.rig.words(place)[WORD_SLOT] & SLOT_MASK), is(empty), "rays miss there");
    }
    assert_eq!((list.fault(), found_older_and_nothing()), (None, [0, 0]), "and the list runs");
    // Until no list can name their slots, the lists of then hold them. One of after does not.
    drop(list);
    b.rig.settle_of_the_host();
    let after = b.list();
    b.bind(&after, &p);
    let held = [&over, &ends, &never].map(stand::Stands::memory_held_by);
    sends(&after);
    assert_eq!([&over, &ends, &never].map(stand::Stands::memory_held_by), held);
}

/// Through a submission as the game's: the builds of its own lists are in the memory by then, and a list recorded anew picks nothing until it says so.
#[test]
fn a_submission_has_its_picking_lists_hold_the_structures_its_own_lists_build() {
    if !alone("a_submission_has_its_picking_lists_hold_the_structures_its_own_lists_build") {
        return;
    }
    let mut b = Bench::new();
    stand::rays();
    b.record(&view(TITLE));
    let p = picks_one(1);
    let (builds, picks, reads) = (b.list(), b.list(), b.list());
    b.bind(&picks, &p);
    b.bind(&reads, &reads_nothing());
    let stands = stand::build_on(Some(&builds), TITLE, false);
    let held = stands.held_by();
    run(&[&builds, &reads]);
    let without = stands.held_by();
    assert!(without <= held, "a list that picks none holds none");
    run(&[&picks]);
    assert!(b.backend.was_submitted(picks.unnamed()));
    assert!(stands.held_by() > without, "the submission holds it for the card");
    picks.reset();
    assert!(!picks.picks_structures());

    // In one submission, and at an address nothing was built at before.
    b.bind(&picks, &p);
    builds.reset();
    let moved = stand::build_on(Some(&builds), TITLE, true);
    let held = moved.held_by();
    run(&[&builds, &picks]);
    assert!(b.backend.was_submitted(picks.unnamed()));
    assert!(moved.held_by() > held, "the build of the list ahead of it");
    assert_eq!(found_older_and_nothing(), [0, 0]);
}

/// The builds of a submission count as sent before its lists run, and the card runs them in their order.
#[test]
fn a_pick_ahead_of_a_build_in_its_own_submission_finds_what_was_there_before() {
    if !alone("a_pick_ahead_of_a_build_in_its_own_submission_finds_what_was_there_before") {
        return;
    }
    let mut b = Bench::new();
    stand::rays();
    b.record(&view(TITLE));
    let p = picks_one(1);
    let lists = |b: &mut Bench| {
        let (picks, builds) = (b.list(), b.list());
        b.bind(&picks, &p);
        (picks, builds)
    };
    // The first at this address: the card faults on it, and it is said.
    let (picks, builds) = lists(&mut b);
    let first = stand::build_on(Some(&builds), TITLE, false);
    run(&[&picks, &builds]);
    assert!(b.backend.was_submitted(picks.unnamed()));
    assert_eq!(found_older_and_nothing(), [0, 1]);
    drop((picks, builds));
    // Built again there: rays find the first, with all it names.
    let (picks, builds) = lists(&mut b);
    let again = stand::build_on(Some(&builds), TITLE, false);
    run(&[&picks, &builds]);
    drop(builds);
    assert!(first.holds_its_bottom() && again.held_by() > 0, "the list that picks alone has it now");
    assert_eq!(found_older_and_nothing(), [1, 1]);
    drop(picks);
    assert!(!first.holds_its_bottom());
    // Larger at the same card address, in memory that knows of no build yet.
    let (picks, builds) = lists(&mut b);
    let grown = stand::grows_on(&builds, TITLE);
    run(&[&picks, &builds]);
    drop(builds);
    assert!(again.holds_its_bottom());
    assert_eq!(found_older_and_nothing(), [2, 1]);
    // At another card address.
    let (picks, builds) = lists(&mut b);
    let moved = stand::build_on(Some(&builds), TITLE, true);
    run(&[&picks, &builds]);
    assert_eq!(found_older_and_nothing(), [2, 2]);
    // Behind the builds none of it is said.
    let (picks, builds) = lists(&mut b);
    let last = stand::build_on(Some(&builds), TITLE, true);
    run(&[&builds, &picks]);
    assert_eq!(found_older_and_nothing(), [2, 2]);
    drop((grown, moved, last));

    // One list that picks, builds and picks again: the first pick counts. And one that builds first.
    let both = b.list();
    b.bind(&both, &p);
    stand::build_on(Some(&both), TITLE, false);
    b.bind(&both, &p);
    run(&[&both]);
    assert_eq!(found_older_and_nothing(), [3, 2]);
    let both = b.list();
    stand::build_on(Some(&both), TITLE, true);
    b.bind(&both, &p);
    run(&[&both]);
    assert_eq!(found_older_and_nothing(), [3, 2]);
}

/// Two lists build in one memory and go the other way round: what is there at last is the build recorded first, which nothing but its own list kept.
#[test]
fn a_pick_that_finds_a_build_nobody_holds_any_more_is_a_fault() {
    if !alone("a_pick_that_finds_a_build_nobody_holds_any_more_is_a_fault") {
        return;
    }
    let mut b = Bench::new();
    stand::rays();
    b.record(&view(TITLE));
    let (one, two) = (b.list(), b.list());
    let first = stand::build_on(Some(&one), TITLE, false);
    let second = stand::build_on(Some(&two), TITLE, false);
    run(&[&two]);
    run(&[&one]);
    drop((one, two));
    assert_eq!((first.held_by(), first.handle), (0, second.handle), "one memory, and the first build is gone");
    assert!(second.held_by() > 0, "the last one recorded stands for the title");
    let p = picks_one(1);
    let picks = b.list();
    b.bind(&picks, &p);
    run(&[&picks]);
    assert_eq!(found_older_and_nothing(), [0, 1]);
}

/// The card's copy of the view heap may name what the title's own shows no more.
#[test]
fn a_list_that_picks_holds_what_the_cards_copy_of_the_heap_may_still_name() {
    if !alone("a_list_that_picks_holds_what_the_cards_copy_of_the_heap_may_still_name") {
        return;
    }
    let mut b = Bench::new();
    stand::rays();
    let ((freed, on_freed), (stood, on_stood)) = (built(&mut b, TITLE, false), built(&mut b, OTHER, false));
    drop((on_freed, on_stood));
    b.record(&view(TITLE));
    b.record(&view(OTHER));
    let p = picks_one(1);
    let list = b.list();
    b.bind(&list, &p);
    b.rig.settle_of_the_host();
    // The title frees the first view: its record stays on the card until the place is given back.
    b.rig.free(0);
    // And the second one's structure moves behind the collection of the records.
    let (moved, on_moved) = built(&mut b, OTHER, true);
    drop(on_moved);
    crate::descriptor::cardrec::work_off();
    let held = [&freed, &stood, &moved].map(stand::Stands::memory_held_by);
    crate::rt::sent(&[&list]);
    at_bind::hold_picked_structures(&[&list]);
    let now = [&freed, &stood, &moved].map(stand::Stands::memory_held_by);
    assert!(now.iter().zip(held).all(|(&now, before)| now > before), "{now:?} against {held:?}");
    assert!(freed.held_by() > 1 && freed.holds_its_bottom());
    assert_eq!(found_older_and_nothing(), [0, 0]);
}

/// As with the slot lists: the card would fault on memory no build was put in.
#[test]
fn a_list_that_traces_a_top_level_whose_build_never_ran_is_refused() {
    if !alone("a_list_that_traces_a_top_level_whose_build_never_ran_is_refused") {
        return;
    }
    let mut b = Bench::new();
    let empty = stand::rays();
    let (builds, traced, after) = (b.list(), b.list(), b.list());
    stand::build_on(Some(&builds), TITLE, false);
    let record = b.record(&view(TITLE));
    let p = traces(1, 1);
    b.set(TABLE, &[record]);
    b.bind(&traced, &p);
    crate::rt::never_ran(&builds);
    crate::rt::refuse_lost(&[&traced]);
    assert_eq!(traced.fault(), Some(RecordFault::StructureLost));
    let push = b.pushed(&after, &p);
    assert_eq!(shown(&b, &push, &p, 0), is(empty), "nothing stands there now");
    crate::rt::refuse_lost(&[&after]);
    assert_eq!(after.fault(), None);
}

/// The title builds behind its fill of the table, so what the table names is older than what the bind gives. Four times the game's own compare took that for a difference.
#[test]
fn a_structure_is_compared_with_what_the_bind_gave_and_not_with_what_the_table_names() {
    if !alone("a_structure_is_compared_with_what_the_bind_gave_and_not_with_what_the_table_names") {
        return;
    }
    let mut b = Bench::new();
    stand::rays();
    let first = stand::build(TITLE, false);
    let record = b.record(&view(TITLE));
    let p = traces(1, 1);
    b.set(TABLE, &[record]);
    let moved = stand::build(TITLE, true);
    crate::descriptor::cardrec::work_off();
    // Until a walk is one that is compared.
    let push = (0..crate::shader_interface::compared_one_in()).find_map(|_| {
        let list = b.list();
        let push = b.pushed(&list, &p);
        (counted(N::Compared) != 0).then_some(push)
    });
    let push = push.expect("one walk in so many");
    assert_eq!(shown(&b, &push, &p, 0), is(moved.handle));
    assert_eq!((counted(N::Compared), counted(N::MovedSince), faulted(F::Differs)), (1, 0, 0));

    // A bind that gave the one before is told, by whatever way it came to it.
    let mut bound = b.state.records.bound[1].take().expect("the last bind");
    crate::draw::linux::records::differs::compare_structures("as given", &bound);
    assert_eq!(faulted(F::Differs), 0);
    bound.walked.push[place(&p, TABLE, 0, Kind::Slot)] = record[WORD_SLOT];
    assert_ne!(b.rig.card.at(record[WORD_SLOT] & SLOT_MASK), is(moved.handle), "the table names the one of its fill: {:?}", first.handle);
    crate::draw::linux::records::differs::compare_structures("the table's", &bound);
    assert_eq!(faulted(F::Differs), 1);
}

/// The programs whose replacement picks its structure, as the build made them: bound with their own plans, on a list nobody sends. `VSV_SHADER_REPLACE=<shader-replace-spv of a build>`, and this test alone in its process.
#[test]
#[ignore = "the replacements of a build"]
fn each_real_program_that_picks_its_structure_is_bound_and_marks_its_list() {
    crate::shader_replace::open().expect("VSV_SHADER_REPLACE names the folder");
    let caps = vesuvite_gpu_abi::DeviceCapabilities { null_descriptor: true, max_compute_work_group_count: [65535; 3], storage_image_read_without_format: true, storage_image_write_without_format: true, ..Default::default() };
    let mut b = Bench::over(RecordingMicroCaptureBackend::with_caps(caps));
    stand::rays();
    let (stands, on_first) = built(&mut b, TITLE, false);
    drop(on_first);
    let (constants, buffer) = (b.buffer(4096, 0x3c), b.buffer(4096, 0x4c));
    let records = [b.record(&View::Constant(constants, 256)), b.record(&typed(buffer, 64)), b.record(&view(TITLE))];
    for (n, hash) in (0..).zip(["07c93bfb77fecebb", "002e93a6cc2aa355", "0e64f14fae060d04", "96ccb14ef981fd85", "dbdbf36298727135"]) {
        let form = crate::shader_replace::records_form(hash, "compute").unwrap_or_else(|why| panic!("{hash} stays on lists: {why:?}"));
        // The first use of the lists form says whether the program picks. The console's words: tables 0 and 1 in words 4 and 5.
        let table = |slot| vesuvite_shader::emit::UserData { index: 4 + u32::from(slot), slot, root: vesuvite_shader::RootType::Table, dword: 0 };
        let mut host = vesuvite_shader::emit::HostShader {
            stage: vesuvite_shader::HwStage::Cs,
            user_data: vec![table(0), table(1)],
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            lds_meetings: [0; 2],
        };
        assert!(crate::shader_replace::apply(hash, "compute", &mut host).is_some(), "{hash}");
        let mut p = on(n, form.plan.clone());
        p.stages[0].heap_structures = crate::shader_replace::heap_structures(hash);
        for root in &form.plan.roots {
            assert_eq!(root.kind, RootKind::Table, "{hash}");
            let of_root = || form.plan.words.iter().filter(|word| word.slot == root.slot);
            let mut table = vec![null(0); of_root().map(|word| usize::from(word.entry) + 1).max().unwrap_or(0)];
            for word in of_root() {
                // The fixed structure of the pass, at entry 3 of table 1 by its `.views` file.
                let of = if (word.slot, word.entry) == (1, 3) { 2 } else { usize::from(word.what == What::Slot) };
                table[usize::from(word.entry)] = records[of];
            }
            b.set(root.slot, &table);
        }
        let (list, held) = (b.list(), stands.held_by());
        let push = b.pushed(&list, &p);
        assert_eq!(b.rig.card.at(push[place(&p, 1, 3, Kind::Slot)] & SLOT_MASK), is(stands.handle), "{hash}: its fixed structure");
        assert!(list.picks_structures(), "{hash}");
        assert_eq!(list.fault(), None, "{hash}");
        println!("{hash}: {} push words, bound", form.plan.words.len());
        drop(list);
        assert_eq!(stands.held_by(), held);
    }
    assert_eq!([F::NoStructureSlot, F::StructureInTable, F::Structure, F::Differs].map(faulted), [0; 4]);
    assert_eq!((counted(N::RaysMissed), found_older_and_nothing()), (0, [0, 0]));
}
