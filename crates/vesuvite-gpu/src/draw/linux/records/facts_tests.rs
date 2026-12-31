use vesuvite_gpu_abi::push_plan::{Side, Wanted, place_roots};

use super::super::super::draw::micro_capture_tests::{BackendAdapter, RecordingMicroCaptureBackend, make_compute_pipeline};
use super::*;
use crate::pipeline::host::TablePlan;

fn used(slot: u8, entry: u32, kind: ResourceType) -> UsedResource {
    UsedResource { kind, root: RootType::Table, table_offset_dwords: 8 * entry, lower_bound: entry, stride: 0, dwords: 8, user_data: 0, slot }
}

fn table(slot: u8, used: Vec<UsedResource>) -> TablePlan {
    TablePlan {
        slot,
        used,
        named: Vec::new(),
        named_bits: Vec::new(),
        indexed: Vec::new(),
        halves: vec![9],
        half_dwords: Vec::new(),
        slot_bits: Vec::new(),
        every_slot: false,
        #[cfg(feature = "diagnostics")]
        constant_reads: Vec::new(),
    }
}

/// Slot 0 is persistent, slot 1 pushed, slot 2 a table whose words did not fit.
fn facts_of(user_data: Vec<UserData>, left_in_memory: u16) -> Facts {
    pipeline_of(user_data, left_in_memory).1
}

fn pipeline_of(user_data: Vec<UserData>, left_in_memory: u16) -> (HostPipeline, Facts) {
    let mut p = make_compute_pipeline("facts", 0x7100, user_data, 0, false, Vec::new(), &[]);
    let entries = |slot| vec![used(slot, 1, ResourceType::Srv), used(slot, 4, ResourceType::Uav), used(slot, 30, ResourceType::Sampler)];
    p.stages[0].plan.tables = (0..3).map(|slot| table(slot, entries(slot))).collect();
    let roots = place_roots([(0, RootKind::Table), (1, RootKind::Table), (2, RootKind::Table), (4, RootKind::View)]).unwrap();
    let want = |slot, entry, what| Wanted { slot, entry, what };
    let wanted = vec![want(0, 11, What::Check { end: 16 }), want(1, 6, What::Slot), want(1, 6, What::TitleAddress)];
    let plan = StagePlan::seal(Side::Compute, roots, wanted, Some(0), left_in_memory).unwrap();
    let facts = make(&p, &PushPlan::join(Some(plan), None).unwrap());
    (p, facts)
}

/// Its pipelines are real ones, and those need a backend.
fn alone(name: &str) -> bool {
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_FACTS", &format!("draw::linux::records::facts::tests::{name}"), |_| ());
    if child {
        crate::backend::install_backend(Box::new(BackendAdapter(RecordingMicroCaptureBackend::new(65535))));
    }
    child
}

#[test]
fn the_entries_read_in_memory_are_those_no_push_word_stands_for() {
    if !alone("the_entries_read_in_memory_are_those_no_push_word_stands_for") {
        return;
    }
    let facts = facts_of(Vec::new(), 2);
    let read: Vec<_> = facts.in_memory.iter().map(|at| (at.slot, at.entry)).collect();
    assert_eq!(read, [(0, 1), (0, 4), (0, 9), (0, 11), (2, 1), (2, 4), (2, 9)], "halves and checked constants too, samplers never");
    assert_eq!(*facts.lens, [12, 7, 10], "one past the last entry anybody names");
    assert_eq!((&*facts.views, &*facts.table_words), (&[4][..], &[(0, 4), (1, 5), (2, 6)][..]));
    assert_eq!(facts.title_words.iter().map(|word| (word.slot, word.entry)).collect::<Vec<_>>(), [(1, 6)]);
    assert!(!facts.too_many_roots);
    let read: Vec<_> = facts_of(Vec::new(), 0).in_memory.iter().map(|at| at.slot).collect();
    assert_eq!(read, [0; 4], "every table fits, so an entry without a word is one nobody reads");
}

#[test]
fn an_entry_the_layout_does_not_name_is_told() {
    if !alone("an_entry_the_layout_does_not_name_is_told") {
        return;
    }
    use crate::tablefill::test_tables::layout;
    let (p, facts) = pipeline_of(Vec::new(), 2);
    let filled = |runs| Filled::by(layout(12, runs));
    let found = |p: &HostPipeline, slot: u8, by: Filled| names(p, &facts, slot, Described::Transient(by.layout), by.says);
    let whole = filled([&[1, 9], &[4], &[11]]);
    let known = At::of(0, Described::Transient(whole.layout), whole.says).unwrap();
    assert_eq!(found(&p, 0, whole), Names::All);
    assert!(p.of_binds.whole.has(known));
    assert_eq!(found(&p, 0, whole), Names::All);
    assert_eq!(found(&p, 0, filled([&[1], &[4], &[]])), Names::AllBut(vec![9, 11]));
    assert_eq!(names(&p, &facts, 0, Described::None, 0), Names::NotDescribed, "nothing says what a fill of an earlier list wrote");
    // Another table reads other entries, worked out at each bind anew.
    assert_eq!([(); 2].map(|()| found(&p, 1, whole)), [(); 2].map(|()| Names::AllBut(vec![6])));
    // Eight others have the room.
    let (full, _) = pipeline_of(Vec::new(), 2);
    assert!((10..18).all(|slot| full.of_binds.whole.note(At::of(slot, Described::Transient(whole.layout), whole.says).unwrap())));
    let forgotten = || report::counted(report::N::WholeForgotten);
    let before = forgotten();
    assert_eq!([(); 2].map(|()| found(&full, 0, whole)), [Names::All, Names::All]);
    assert_eq!(forgotten() - before, 2, "worked out at each bind, and counted");
}

/// The title gives a layout back between its call and the bind: what lies there by then answers for nothing, and is remembered for nothing.
#[test]
fn a_layout_that_is_gone_by_the_bind_describes_nothing() {
    if !alone("a_layout_that_is_gone_by_the_bind_describes_nothing") {
        return;
    }
    use crate::tablefill::test_tables::layout;
    crate::test_pages::faults_are_handled();
    let (p, facts) = pipeline_of(Vec::new(), 2);
    let page = 4096;
    // Layouts lie at the end of the first of two pages, so that one with more entries runs into the second.
    let at = crate::test_pages::map(0, 2 * page, crate::test_pages::Access::Write);
    let place = at + page as u64 - 4 * 10;
    let long: Vec<u32> = (0..12).collect();
    let put = |runs, entries: usize| unsafe { std::ptr::copy_nonoverlapping(layout(12, runs) as *const u32, place as *mut u32, 6 + entries) };
    let bind = |filled: Filled| names(&p, &facts, 0, Described::Transient(filled.layout), filled.says);
    let gone = || report::faulted(report::F::LayoutGone);
    let whole: [&[u32]; 3] = [&[1, 9], &[4], &[11]];

    put(whole, 4);
    let first = Filled::by(place);
    let known = At::of(0, Described::Transient(place), first.says).unwrap();
    // Another in its place: one that names less, one that names all as well, and one that says it is far longer.
    let others: [(&dyn Fn(), &str); 4] = [
        (&|| put([&[1], &[4], &[11]], 3), "one entry less"),
        (&|| put([&[9, 1], &[4], &[11]], 4), "the same entries in another order"),
        (&|| put([&long, &[], &[]], 12), "longer"),
        // SAFETY: inside the first page.
        (&|| unsafe { std::ptr::write_bytes(place as *mut u8, 0xdd, 40) }, "freed memory's pattern"),
    ];
    for (n, (other, what)) in (1..).zip(others) {
        other();
        assert_eq!((bind(first), gone()), (Names::NotDescribed, n), "{what}");
        assert!(!p.of_binds.whole.has(known), "{what}");
    }
    // The first one lies there again, and is what the fill read.
    put(whole, 4);
    assert_eq!((bind(first), gone()), (Names::All, 4));

    // The page behind its first words is gone, and then its own.
    put([&long, &[], &[]], 12);
    let longer = Filled::by(place);
    for (n, from) in [(5, page), (6, 0)] {
        crate::test_pages::protect(at + from as u64, page, crate::test_pages::Access::None);
        assert_eq!((bind(longer), gone()), (Names::NotDescribed, n));
    }
    // What is known already is asked of nobody.
    assert_eq!((bind(first), gone()), (Names::All, 6));
}

#[test]
fn a_program_given_the_view_heap_without_a_word_on_its_picks_may_pick_any_buffer() {
    let heap = UserData { index: 0, slot: 0, dword: 0, root: RootType::ResourceHeap };
    let table = [used(0, 1, ResourceType::Srv)];
    assert_eq!(picks_of(&table, &[], true, false), None);
    assert_eq!([false, true].map(|stores| picks_of(&table, &[heap], stores, false)), [Some(false), Some(true)]);
    let named = [UsedResource { root: RootType::ResourceHeap, ..used(0, 1, ResourceType::Srv) }];
    assert_eq!(picks_of(&named, &[], false, false), Some(false));
}
