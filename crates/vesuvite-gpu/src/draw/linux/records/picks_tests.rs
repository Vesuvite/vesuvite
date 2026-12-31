//! Lists whose shaders pick buffers of the view heap by index, through records: what they are told, where, and what the card then finds. Each test alone in its process.

use super::*;

/// The copy that the record at place `place` of the view heap names.
fn shown(place: u32) -> Arc<crate::shadow::Shadow> {
    at_bind::buffer_copy_at(place).expect("the record names a buffer's copy")
}

/// The first byte the card reads of what place `place` of the view heap shows, title memory at `at`.
fn card_reads(b: &Bench, place: u32, at: u64) -> u8 {
    b.backend.read_va(shown(place).gpu(at), 1)[0]
}

fn fill(at: u64, byte: u8) {
    // SAFETY: a buffer of the test's own, of 256 bytes, which only it writes.
    unsafe { std::ptr::write_bytes(at as *mut u8, byte, 256) };
}

fn run(lists: &[&HostList]) {
    crate::host::host().expect("a host").execute(lists);
}

fn count(subsystem: &str, name: &str) -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|e| (e.subsystem, e.name) == (subsystem, name)).map_or(0, |e| e.count)
}

fn times(list: &HostList, at: u64) -> usize {
    list.refresh_steps_for_test().iter().filter(|step| step.0 as u64 == at).count()
}

/// Title buffers of 256 bytes, each filled with its byte, whose mirrored copies records name. In a run they name only copies that fill themselves ([`objects`]); here the lists' refreshes show who was told what, and when.
fn named<const N: usize>(b: &Bench, fills: [u8; N]) -> [u64; N] {
    let whole = b.buffer(256 * N, 0);
    *b.rig.card.odd.lock().unwrap() = Some((whole, CardAt::Copy(0x10_0000_0000)));
    std::array::from_fn(|i| {
        let at = whole + 256 * i as u64;
        crate::shadow::register(at as usize, at, 256);
        fill(at, fills[i]);
        at
    })
}

/// Memory of the title's coherent heaps, each part filled with its byte, that no buffer lies in yet; the records name what a run's would.
fn coherent<const N: usize>(b: &Bench, fills: [u8; N]) -> [u64; N] {
    // Where the title's coherent heaps lie.
    const START: u64 = 0x1_9000_0000;
    let len = 0x8000;
    assert!(N * EACH <= len);
    crate::test_pages::map(START, len, crate::test_pages::Access::Write);
    crate::titleviews::title_memory_view(START as usize, len, 1, 0);
    b.rig.card.as_the_run.store(true, Relaxed);
    std::array::from_fn(|i| {
        let at = START as usize + i * EACH;
        // SAFETY: inside the mapping, before anybody reads it.
        unsafe { std::ptr::write_bytes(at as *mut u8, fills[i], EACH) };
        at as u64
    })
}

const EACH: usize = 0x1000;

fn object(at: u64) -> Arc<crate::bufobj::Object> {
    let object = crate::bufobj::Object::new(at as usize, EACH, 0, 0, crate::bufobj::Heap::Coherent, true, false);
    crate::shadow::register_object(Arc::clone(&object));
    object
}

/// Buffer objects of those heaps, each filled with its byte: their copies are made at the first use, and a record can name them.
fn objects<const N: usize>(b: &Bench, fills: [u8; N]) -> [u64; N] {
    let at = coherent(b, fills);
    at.iter().for_each(|&at| _ = object(at));
    at
}

/// Of a list that stores the heap's buffers are noted at the bind, and again only where the slot lists would find something to do. One that reads is left to its submission.
#[test]
fn a_bind_that_picks_tells_the_list_of_stores_once_and_leaves_reads_to_the_submission() {
    if !alone("picked::a_bind_that_picks_tells_the_list_of_stores_once_and_leaves_reads_to_the_submission") {
        return;
    }
    let mut b = Bench::new();
    let [first, second] = named(&b, [1, 2]);
    let (reads, stores) = (picks(1, false), picks(2, true));
    let mut expected = [0; 2];
    let mut bind = |b: &mut Bench, list: &HostList, p: &HostPipeline, does: [u64; 2], why: &str| {
        b.bind(list, p);
        expected = [expected[0] + does[0], expected[1] + does[1]];
        assert_eq!([counted(N::PicksStore), counted(N::PicksStood)], expected, "{why}");
    };
    let (reading, told, stood) = ([0, 0], [1, 0], [1, 1]);
    show_in_the_heap(true, 500, first);
    let list = b.list();
    bind(&mut b, &list, &reads, reading, "a read");
    assert!(list.picks_records() && list.refresh_steps_for_test().is_empty(), "noted, and nothing else");
    bind(&mut b, &list, &stores, told, "the list's first store");
    assert!(!list.refresh_steps_for_test().is_empty());
    bind(&mut b, &list, &stores, stood, "nothing since");
    bind(&mut b, &list, &reads, reading, "a read behind it");
    show_in_the_heap(false, 501, second);
    bind(&mut b, &list, &stores, told, "a copy joined");
    bind(&mut b, &list, &stores, stood, "nothing since that");
    let other = b.list();
    bind(&mut b, &other, &stores, told, "another list has its own to do");
    bind(&mut b, &list, &stores, told, "the state worked on another list meanwhile");
    bind(&mut b, &list, &stores, stood, "nothing since");
}

#[test]
fn a_list_that_picks_by_index_uses_every_buffer_the_heap_names_as_it_is_submitted() {
    if !alone("picked::a_list_that_picks_by_index_uses_every_buffer_the_heap_names_as_it_is_submitted") {
        return;
    }
    let mut b = Bench::new();
    let [first, second, third] = named(&b, [1, 2, 3]);
    let (reads, stores) = (picks(1, false), picks(2, true));
    let used = |list: &HostList| list.refresh_steps_for_test().into_iter().map(|step| step.0 as u64).collect::<std::collections::BTreeSet<_>>();
    let submit = |lists: &[&HostList]| crate::descriptor::before_submission(|| lists.to_vec());
    show_in_the_heap(false, 500, first);
    let list = b.list();
    b.bind(&list, &reads);
    b.bind(&list, &reads);
    assert!(used(&list).is_empty());
    // Written behind the list's last bind.
    show_in_the_heap(false, 501, second);
    submit(&[&list]);
    assert_eq!(used(&list), [first, second].into());
    let steps = list.refresh_steps_for_test().len();
    submit(&[&list]);
    assert_eq!((list.refresh_steps_for_test().len(), counted(N::PicksAtSubmission)), (steps, 2), "sent again, as after a hazard, it has nothing more to do");

    // The same of a list that stored: it writes what joined behind its store, too.
    let storing = b.list();
    b.bind(&storing, &stores);
    assert_eq!(used(&storing), [first, second].into());
    show_in_the_heap(true, 502, third);
    let other = b.list();
    b.bind(&other, &reads_nothing());
    submit(&[&other, &storing]);
    assert_eq!(used(&storing), [first, second, third].into());
    assert!(storing.gpu_writes_for_test().iter().any(|write| write.0 as u64 == third), "{:x?}", storing.gpu_writes_for_test());
    assert!(used(&other).is_empty(), "one that picks nothing uses none");
}

/// The console reads a record and the bytes behind it when the list runs.
#[test]
fn what_the_title_writes_behind_a_pick_is_what_the_card_finds() {
    if !alone("picked::what_the_title_writes_behind_a_pick_is_what_the_card_finds") {
        return;
    }
    let mut b = Bench::new();
    let [bytes, view] = named(&b, [1, 2]);
    show_in_the_heap(false, 500, bytes);
    let list = b.list();
    b.bind(&list, &picks(1, false));
    fill(bytes, 5);
    show_in_the_heap(false, 501, view);
    run(&[&list]);
    assert!(b.backend.was_submitted(list.unnamed()));
    assert_eq!((card_reads(&b, 500, bytes), card_reads(&b, 501, view)), (5, 2));
}

/// A view written while no list picks waits for the first that does, however many submissions go between: only the try there makes its copy, and has the record name it.
#[test]
fn a_view_written_while_no_list_picks_reaches_the_first_list_that_picks() {
    if !alone("picked::a_view_written_while_no_list_picks_reaches_the_first_list_that_picks") {
        return;
    }
    let mut b = Bench::new();
    let [bytes, view] = objects(&b, [1, 2]);
    show_in_the_heap(false, 500, bytes);
    for round in 0..3 {
        let none = b.list();
        b.bind(&none, &reads_nothing());
        run(&[&none]);
        assert!(b.rig.homeless(500), "round {round}: nobody has tried it");
    }
    show_in_the_heap(false, 501, view);
    let list = b.list();
    b.bind(&list, &picks(1, false));
    run(&[&list]);
    assert_eq!((card_reads(&b, 500, bytes), card_reads(&b, 501, view)), (1, 2));
    assert_eq!((count("gpu.records", "picked_nowhere"), count("gpu.cardrec", "homeless_not_made")), (0, 0));
}

/// A title copy is done in title memory ahead of the submission: a pick ahead of it must not see it, one behind it must.
#[test]
fn a_title_copy_behind_a_pick_finds_what_the_pick_reads_and_a_pick_behind_it_reads_anew() {
    if !alone("picked::a_title_copy_behind_a_pick_finds_what_the_pick_reads_and_a_pick_behind_it_reads_anew") {
        return;
    }
    let mut b = Bench::new();
    let [picked, beside] = named(&b, [1, 2]);
    let reads = picks(1, false);
    let copies = |list: &HostList, to: u64, from: u64| crate::list::place_title_copy(list, to as *mut u8, from as *const u8, 64, crate::host::StepFrom::CopyRegion, false);
    show_in_the_heap(false, 500, picked);

    let over = b.list();
    b.bind(&over, &reads);
    copies(&over, picked, beside);
    assert!(crate::host::deferred_copies_for_test(&over).is_empty(), "on the card, behind the pick, or the list is refused; never ahead of it");

    let aside = b.list();
    b.bind(&aside, &reads);
    copies(&aside, beside, picked);
    assert_eq!((crate::host::deferred_copies_for_test(&aside).len(), times(&aside, picked)), (1, 1));
    copies(&aside, beside, picked);
    assert_eq!(times(&aside, picked), 1, "no pick since: nothing to tell");
    b.bind(&aside, &reads);
    crate::descriptor::before_submission(|| vec![&aside]);
    assert_eq!(times(&aside, picked), 2, "and once behind the copies");

    let none = b.list();
    b.bind(&none, &reads_nothing());
    copies(&none, beside, picked);
    assert_eq!(times(&none, picked), 0);
}

/// By submission, not by recording: a list named twice in one runs once, one sent again without a reset has nothing left to run, one recorded anew gets the buffers anew, and each part of a cut list its own.
#[test]
fn every_list_that_runs_gets_the_buffers_once_in_its_submission() {
    if !alone("picked::every_list_that_runs_gets_the_buffers_once_in_its_submission") {
        return;
    }
    let mut b = Bench::new();
    let [at] = named(&b, [1]);
    let reads = picks(1, false);
    show_in_the_heap(false, 500, at);
    let list = b.list();
    b.bind(&list, &reads);
    run(&[&list, &list]);
    assert_eq!((counted(N::PicksAtSubmission), card_reads(&b, 500, at)), (1, 1));
    fill(at, 2);
    run(&[&list]);
    assert_eq!((counted(N::PicksAtSubmission), card_reads(&b, 500, at)), (1, 1), "it does not run again");
    list.reset();
    b.state.records.list_done();
    b.bind(&list, &reads);
    run(&[&list]);
    assert_eq!((counted(N::PicksAtSubmission), card_reads(&b, 500, at)), (2, 2), "recorded anew");

    fill(at, 3);
    let (first, second) = (b.list(), b.list());
    b.bind(&first, &reads);
    b.state.records.list_done();
    b.bind(&second, &reads);
    crate::descriptor::before_submission(|| vec![&first, &second]);
    assert_eq!((counted(N::PicksAtSubmission), times(&first, at), times(&second, at)), (4, 1, 1));
}

/// A buffer whose copy no record can name is null, said once however many submissions follow, and its list is sent: the title may name it and never pick it. Once the title makes a buffer object there, the view that stands is found.
#[test]
fn a_view_no_submission_can_make_is_said_once_and_is_made_once_its_memory_can_be() {
    if !alone("picked::a_view_no_submission_can_make_is_said_once_and_is_made_once_its_memory_can_be") {
        return;
    }
    let mut b = Bench::new();
    let [at] = coherent(&b, [1]);
    let reads = picks(1, false);
    crate::shadow::register(0x5401, at, EACH as u64);
    show_in_the_heap(false, 500, at);
    let submit = |b: &mut Bench| {
        let list = b.list();
        b.bind(&list, &reads);
        run(&[&list]);
        assert!(b.backend.was_submitted(list.unnamed()));
        (count("gpu.cardrec", "homeless_not_made"), count("gpu.records", "picked_nowhere"))
    };
    assert_eq!([(); 3].map(|()| submit(&mut b)), [(1, 1), (1, 2), (1, 3)]);
    crate::shadow::unregister(0x5401, at);
    object(at);
    // Its memory was told of: this submission hears it, and the next one asks again.
    submit(&mut b);
    let nowhere = count("gpu.records", "picked_nowhere");
    assert_eq!((submit(&mut b), card_reads(&b, 500, at)), ((1, nowhere), 1));
}

/// A buffer object nobody used has no copy, so no generation tells of its view: the bind that stores must look all the same.
#[test]
fn a_bind_that_stores_finds_a_view_whose_copy_nobody_made() {
    if !alone("picked::a_bind_that_stores_finds_a_view_whose_copy_nobody_made") {
        return;
    }
    let mut b = Bench::new();
    let [first, second] = objects(&b, [1, 2]);
    let (stores, list) = (picks(2, true), b.list());
    show_in_the_heap(false, 500, first);
    b.bind(&list, &stores);
    b.bind(&list, &stores);
    assert_eq!((list.holds_copy(&shown(500)), counted(N::PicksStood)), (true, 1));
    show_in_the_heap(false, 501, second);
    assert!(b.rig.homeless(501));
    b.bind(&list, &stores);
    assert_eq!((list.holds_copy(&shown(501)), counted(N::PicksStood)), (true, 1));
    b.bind(&list, &stores);
    assert_eq!(counted(N::PicksStood), 2);
}

/// What the title writes in an object under an open lock goes up with a list that is known to use it. So each list that picks must be, also of a view written once its refreshes are through, whose record goes with the submission.
#[test]
fn a_list_that_picks_uses_each_object_under_an_open_lock_however_late_its_view_came() {
    if !alone("picked::a_list_that_picks_uses_each_object_under_an_open_lock_however_late_its_view_came") {
        return;
    }
    let mut b = Bench::new();
    let [early, late, aside] = coherent(&b, [1, 2, 3]);
    let [early_object, late_object, aside_object] = [early, late, aside].map(object);
    [&early_object, &late_object, &aside_object].into_iter().for_each(|object| crate::bufobj::lock_opened(object));
    let (list, none) = (b.list(), b.list());
    b.bind(&list, &picks(1, false));
    b.bind(&none, &reads_nothing());
    show_in_the_heap(false, 500, early);
    crate::descriptor::before_submission(|| vec![&list, &none]);
    assert!(list.holds_copy(&shown(500)) && !list.note_open_use(&early_object), "noted by then");
    assert!(crate::shadow::find(late, 256).is_some(), "somebody else had the copy made");
    show_in_the_heap(false, 501, late);
    assert!(!list.holds_copy(&shown(501)));
    at_bind::use_late_copies(&[&list, &none]);
    assert!(list.holds_copy(&shown(501)) && !list.note_open_use(&late_object));
    assert!(none.note_open_use(&late_object) && list.note_open_use(&aside_object), "nobody else, and nothing no record names");
    at_bind::use_late_copies(&[&list, &none]);
    assert_eq!((count("gpu.records", "picked_joined_late"), count("gpu.records", "picked_late_unrefreshed")), (1, 0));
}

/// The title writes a view while the submission is prepared, behind the lists' refreshes, of an object it is writing under an open lock: the record goes with the submission, so the bytes of now must.
#[test]
fn a_view_written_behind_the_refreshes_of_its_submission_shows_the_bytes_of_now() {
    if !alone("picked::a_view_written_behind_the_refreshes_of_its_submission_shows_the_bytes_of_now") {
        return;
    }
    use crate::descriptor::cardrec::test_rig::stops::{Stop, hold_at};
    let mut b = Bench::new();
    let [at] = coherent(&b, [1]);
    let object = object(at);
    crate::bufobj::lock_opened(&object);
    let copy = crate::shadow::find(at, 256).expect("a bind had it made");
    // Of memory without a write watch, whose writes nobody finds but by the lists that use it.
    object.set_watched(false);
    let list = b.list();
    b.bind(&list, &picks(1, false));
    let gate = crate::descriptor::test_gate::TestGate::new();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            gate.wait_paused();
            fill(at, 5);
            show_in_the_heap(false, 500, at);
            gate.resume();
        });
        hold_at(Stop::Collect, None, &gate);
        run(&[&list]);
    });
    assert!(Arc::ptr_eq(&shown(500), &copy) && b.backend.was_submitted(list.unnamed()));
    assert!(list.holds_copy(&copy), "the copy lives as long as the list may read it");
    assert_eq!((count("gpu.records", "picked_joined_late"), card_reads(&b, 500, at)), (1, 5));
}

/// What a list may write by a view that joined late is declared, of memory at its own address too; a view that only reads such memory needs nothing.
#[test]
fn a_store_through_a_view_that_came_late_is_declared() {
    if !alone("picked::a_store_through_a_view_that_came_late_is_declared") {
        return;
    }
    let mut b = Bench::new();
    b.rig.card.as_the_run.store(true, Relaxed);
    let [read, written] = [0, 1].map(super::passed::own);
    let (stores, reads) = (b.list(), b.list());
    b.bind(&stores, &picks(2, true));
    b.bind(&reads, &picks(1, false));
    crate::descriptor::before_submission(|| vec![&stores, &reads]);
    show_in_the_heap(false, 500, read);
    show_in_the_heap(true, 501, written);
    assert!(at_bind::buffer_copy_at(500).is_none());
    let told = [&stores, &reads].map(|list| list.heap_writes_told());
    at_bind::use_late_copies(&[&stores, &reads]);
    assert_eq!([&stores, &reads].map(|list| list.heap_writes_told()), [told[0] + 1, told[1]]);
}

/// A buffer object's copy is made at its first use. That is the submission, and the record its list reads names the copy.
#[test]
fn the_record_of_a_buffer_object_names_the_copy_the_submission_made() {
    if !alone("picked::the_record_of_a_buffer_object_names_the_copy_the_submission_made") {
        return;
    }
    let mut b = Bench::new();
    let [at] = objects(&b, [7]);
    show_in_the_heap(false, 500, at);
    let list = b.list();
    b.bind(&list, &picks(1, false));
    assert!(b.rig.homeless(500), "nobody has used the object");
    run(&[&list]);
    let copy = shown(500);
    assert!(copy.uploaded_object().is_some());
    b.rig.slot(500, &typed(at, 64), copy.gpu(at));
    assert_eq!(count("gpu.records", "picked_nowhere"), 0);
}

/// The copy may read what the shaders stored: it goes behind them, and a pick behind it stores anew.
#[test]
fn a_pick_that_stores_is_declared_on_both_sides_of_a_title_copy() {
    if !alone("picked::a_pick_that_stores_is_declared_on_both_sides_of_a_title_copy") {
        return;
    }
    let mut b = Bench::new();
    let [stored, beside, far, aside] = named(&b, [1, 2, 3, 4]);
    let stores = picks(2, true);
    show_in_the_heap(true, 500, stored);
    let list = b.list();
    let copies = |to: u64, from: u64| crate::list::place_title_copy(&list, to as *mut u8, from as *const u8, 64, crate::host::StepFrom::CopyRegion, false);
    let told = || (times(&list, stored), list.gpu_writes_for_test().iter().filter(|write| write.0 as u64 == stored).count());
    let in_title_memory = || crate::host::deferred_copies_for_test(&list).len();
    b.bind(&list, &stores);
    assert!(told().0 > 0 && told().1 > 0, "at the bind");
    copies(beside, stored);
    assert_eq!(in_title_memory(), 0, "never ahead of the shaders that store");
    let ahead = told();
    copies(aside, far);
    assert_eq!((in_title_memory(), told()), (1, ahead));
    b.bind(&list, &stores);
    crate::descriptor::before_submission(|| vec![&list]);
    assert_eq!(told(), (ahead.0 + 1, ahead.1 + 1));
}

/// What the card wrote stands though its flight has not landed and title memory lacks it, and what the title wrote beside it since, in the same buffer, is there too.
#[test]
fn a_pick_leaves_what_a_flight_in_the_air_wrote() {
    if !alone("picked::a_pick_leaves_what_a_flight_in_the_air_wrote") {
        return;
    }
    let mut b = Bench::new();
    let [stored, beside] = named(&b, [1, 2]);
    show_in_the_heap(true, 500, stored);
    show_in_the_heap(false, 501, beside);
    *b.backend.lands_at_a_wait.lock().unwrap() = Some(Arc::new(|| ()));
    let (writes, reads) = (b.list(), b.list());
    b.bind(&writes, &picks(2, true));
    run(&[&writes]);
    let copy = shown(500);
    b.backend.on_card(copy.buffer, copy.offset(stored) as usize, &[9; 64]);
    fill(beside, 5);
    // SAFETY: the second half of the test's own buffer of 256 bytes.
    unsafe { std::ptr::write_bytes((stored + 128) as *mut u8, 6, 128) };
    b.bind(&reads, &picks(1, false));
    run(&[&reads]);
    // Where the write watch cannot say which bytes are the title's, the submission waits for the flight; the card must find the same.
    let waited = b.backend.lands_at_a_wait.lock().unwrap().is_none();
    assert!(b.backend.was_submitted(reads.unnamed()));
    assert_eq!((card_reads(&b, 500, stored), card_reads(&b, 500, stored + 128), card_reads(&b, 501, beside)), (9, 6, 5), "waited: {waited}");
}

/// The submission waits for a flight, and the title writes a view meanwhile: its record goes with the submission, so its copy must.
#[test]
fn a_view_written_while_the_submission_waits_for_a_flight_goes_with_it() {
    if !alone("picked::a_view_written_while_the_submission_waits_for_a_flight_goes_with_it") {
        return;
    }
    let mut b = Bench::new();
    let [stored, beside, late] = named(&b, [1, 2, 3]);
    show_in_the_heap(true, 500, stored);
    *b.backend.lands_at_a_wait.lock().unwrap() = Some(Arc::new(move || show_in_the_heap(false, 501, late)));
    let (writes, reads) = (b.list(), b.list());
    b.bind(&writes, &picks(2, true));
    run(&[&writes]);
    b.bind(&reads, &picks(1, false));
    // Done in title memory, which has the shaders' bytes once the flight has landed.
    reads.defer_copy(beside as *mut u8, stored as *const u8, 64, crate::host::StepFrom::CopyRegion);
    run(&[&reads]);
    assert!(b.backend.lands_at_a_wait.lock().unwrap().is_none(), "it waited");
    assert_eq!((card_reads(&b, 501, late), b.backend.was_submitted(reads.unnamed())), (3, true));
}

/// Each thread writes bytes and a view, and its list finds both, whoever made the view.
#[test]
fn two_threads_that_submit_at_once_each_find_what_they_wrote() {
    if !alone("picked::two_threads_that_submit_at_once_each_find_what_they_wrote") {
        return;
    }
    const ROUNDS: u32 = 200;
    let b = Bench::new();
    let buffers = named(&b, [0; 4]);
    let heap = std::ptr::from_ref(b.state.view_heap().unwrap()) as usize;
    let start = std::sync::Barrier::new(2);
    let (start, backend) = (&start, &b.backend);
    std::thread::scope(|scope| {
        let submits = [0, 1u32].map(|thread| {
            let mine = [buffers[thread as usize], buffers[thread as usize + 2]];
            scope.spawn(move || {
                let mut state = State::default();
                state.set_heaps(&[heap as This]);
                let reads = picks(1 + thread, false);
                for round in 0..ROUNDS {
                    let (at, byte) = (mine[round as usize % 2], (1 + round % 250) as u8);
                    fill(at, byte);
                    show_in_the_heap(false, u64::from(500 + thread), at);
                    let list = HostList::new(CmdListHandle::from_parts(0xa000 + 0x1000 * thread + round, 1));
                    assert!(state.bind(&list, &reads, true));
                    start.wait();
                    run(&[&list]);
                    let copy = shown(500 + thread);
                    assert_eq!((copy.span().0, backend.read_va(copy.gpu(at), 1)[0]), (at, byte), "thread {thread}, round {round}");
                }
            })
        });
        // A thread adds up its counts as it goes, behind its closure: the scope's own end does not wait for that, a join does.
        submits.into_iter().for_each(|thread| thread.join().unwrap());
    });
    assert_eq!(counted(N::PicksAtSubmission), 2 * u64::from(ROUNDS));
}

/// Whether a cold texture object gets its image by the number of its views in the view heap, where shaders reach it by index alone. First with 64 of them, then with one more, each time behind a submission that picks.
#[test]
fn a_cold_object_with_more_than_64_views_in_the_view_heap_gets_its_image() {
    if !alone("picked::a_cold_object_with_more_than_64_views_in_the_view_heap_gets_its_image") {
        return;
    }
    let mut b = Bench::new();
    let null: This = std::ptr::null();
    let submits = |b: &mut Bench, id: u32| {
        let list = b.list();
        b.bind(&list, &picks(id, true));
        run(&[&list]);
    };
    submits(&mut b, 1);
    let mut found = Vec::new();
    // 0x4: shaders may write it.
    for (n, writes) in [(0u32, false), (1, true)] {
        let mut desc = [0; 14];
        (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9], desc[12]) = (3, 64, 64, 1 << 16 | 1, 28, 1, 4);
        let object = crate::resource::test_texture_at(0x5_E800_0000 + (u64::from(n) << 24), &desc);
        let words = if writes { [28, 4, 0, 0, 0, 0, 0, 0, 0, 0] } else { [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0] };
        let first = 100 + 100 * n;
        let view = |place: u32| {
            let handle = HELD.at + 32 * u64::from(place);
            if writes {
                crate::descriptor::create_uav(null, object, null, &words, handle);
            } else {
                crate::descriptor::create_srv(null, object, &words, handle);
            }
        };
        (first..first + 64).for_each(view);
        submits(&mut b, 2 + 2 * n);
        let before = (crate::resource::test_tried(object), b.rig.seen(first).is_some());
        view(first + 64);
        let at_the_write = crate::resource::test_tried(object);
        submits(&mut b, 3 + 2 * n);
        let shown = (first..first + 65).filter(|&place| b.rig.seen(place).is_some()).count();
        found.push((writes, before, at_the_write, crate::resource::test_tried(object), shown));
    }
    assert_eq!(found, [(false, (false, false), false, true, 65), (true, (false, false), false, true, 65)]);
    assert_eq!(count("gpu.cardrec", "made_by_many_views"), 2);
}

/// The kinds of a view that only an index reaches, each written into the view heap before anything of it is on the card: what a pick finds behind the submission. Asked of base-3 and of the cut alike.
#[test]
fn what_a_pick_finds_of_each_kind_of_cold_view_that_only_an_index_reaches() {
    if !alone("picked::what_a_pick_finds_of_each_kind_of_cold_view_that_only_an_index_reaches") {
        return;
    }
    use crate::descriptor::cardrec::now::ShownId;
    use crate::descriptor::cardrec::test_rig::InSlot;
    let mut b = Bench::new();
    *b.backend.described.lock().unwrap() = Some(Default::default());
    let null: This = std::ptr::null();
    let handle = |place: u32| HELD.at + 32 * u64::from(place);
    let submits = |b: &mut Bench, id: u32| {
        let p = pipeline(id, vec![], None);
        facts::known_for_test(&p, facts::Facts { picks: Some(true), picks_structures: true, ..facts::make(&p, p.layout.plan()) });
        let list = b.list();
        b.bind(&list, &p);
        run(&[&list]);
    };
    let empty = crate::rt::stand::rays();
    submits(&mut b, 1);
    let mut found: Vec<(&str, Vec<bool>)> = Vec::new();

    let [at] = objects(&b, [7]);
    show_in_the_heap(false, 500, at);
    let before = b.rig.homeless(500);
    submits(&mut b, 2);
    found.push(("buffer: waits at the write, shown at the submission", vec![before, !b.rig.homeless(500)]));

    const TITLE: u64 = 0x5_8500_0000;
    let mut words = [0; 10];
    (words[1], words[4], words[5]) = (11, TITLE as u32, (TITLE >> 32) as u32);
    crate::descriptor::create_srv(null, null, &words, handle(501));
    submits(&mut b, 3);
    let is = |b: &Bench, top| b.rig.seen(501) == Some(InSlot::Image(ShownId::Structure(top)));
    let first = is(&b, empty);
    let built = crate::rt::stand::build(TITLE, false);
    submits(&mut b, 4);
    found.push(("ray structure: the empty one before the build, the built one at the next submission", vec![first, is(&b, built.handle)]));

    for (n, plane, format) in [(0u32, "depth", 46u32), (1, "stencil", 47)] {
        for (m, placed) in [(0u32, false), (1, true)] {
            let i = 2 * n + m;
            let mut desc = [0; 14];
            (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9], desc[12]) = (3, 64, 64, 1 << 16 | 1, 45, 1, 6);
            let title_at = 0x5_E900_0000 + (u64::from(i) << 24);
            let object = crate::resource::test_texture_at(title_at, &desc);
            let words = [format, 4, 0, 0, 0, 0, 0, 0, 0, 0];
            if placed {
                let mut view = [0; 16];
                view[..10].copy_from_slice(&words);
                (view[10], view[11]) = (title_at as u32, (title_at >> 32) as u32);
                crate::descriptor::create_placed_uav(null, &desc, &view, handle(510 + i));
            } else {
                crate::descriptor::create_uav(null, object, null, &words, handle(510 + i));
            }
            submits(&mut b, 10 + 2 * i);
            let cold = crate::resource::test_tried(object);
            // As the title's barrier does.
            let twin = crate::resource::host_side(object).expect("made").1.expect("a twin");
            let told = |twin: &crate::resource::Twin| if n == 0 { twin.test_asked() == [true; 2] } else { twin.stencil.viewed() };
            let at_the_making = told(&twin);
            submits(&mut b, 11 + 2 * i);
            let what = match (plane, placed) {
                ("depth", false) => "depth twin, object's view",
                ("depth", true) => "depth twin, placed view",
                (_, false) => "stencil twin, object's view",
                _ => "stencil twin, placed view",
            };
            // Image at the first submission; twin told as somebody makes the image; told behind the next submission; shown there.
            found.push((what, vec![cold, at_the_making, told(&twin), b.rig.seen(510 + i).is_some()]));
        }
    }
    let (twin, untold) = (vec![false, false, true, true], vec![false, false, false, true]);
    let expected = vec![
        ("buffer: waits at the write, shown at the submission", vec![true, true]),
        ("ray structure: the empty one before the build, the built one at the next submission", vec![true, true]),
        ("depth twin, object's view", twin.clone()),
        ("depth twin, placed view", untold.clone()),
        ("stencil twin, object's view", twin),
        ("stencil twin, placed view", untold),
    ];
    assert_eq!(found, expected, "{found:#?}");
}

/// A placed view tells the twin of a depth texture as a bind of a program that writes images uses it, ahead of the title's barriers behind the draw.
#[test]
fn a_bind_of_a_program_that_writes_images_through_a_placed_view_tells_the_twin() {
    if !alone("picked::a_bind_of_a_program_that_writes_images_through_a_placed_view_tells_the_twin") {
        return;
    }
    let mut b = Bench::new();
    *b.backend.described.lock().unwrap() = Some(Default::default());
    for (n, format, told) in [(0u32, 46u32, [true, true]), (1, 47, [true, false])] {
        let at = 0x5_ED00_0000 + (u64::from(n) << 24);
        let mut desc = [0; 14];
        (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9], desc[12]) = (3, 64, 64, 1 << 16 | 1, 45, 1, 6);
        let object = crate::resource::test_texture_at(at, &desc);
        let twin = crate::resource::host_side(object).expect("made").1.expect("a twin");
        let mut view = [0; 16];
        (view[0], view[1], view[10], view[11]) = (format, 4, at as u32, (at >> 32) as u32);
        let record = b.record(&View::Placed(true, desc, view));
        assert_eq!((twin.test_asked(), twin.stencil.viewed()), ([false; 2], false), "the view alone says nothing");
        b.set(TABLE, &[record]);
        let mut binds = |id: u32, stores: bool| {
            let p = pipeline(id, vec![want(TABLE, 0, What::Slot)], None);
            facts::known_for_test(&p, facts::Facts { stores_images: [stores, false], ..facts::make(&p, p.layout.plan()) });
            let list = b.list();
            b.bind(&list, &p);
            twin.test_asked()
        };
        assert_eq!(binds(0x40 + n, false), [false; 2], "format {format}: the program only loads through it");
        assert_eq!(binds(0x50 + n, true), told, "format {format}: it stores");
        assert!(format != 47 || twin.stencil.viewed());
    }
    assert_eq!(count("gpu.twin", "placed_shown_untold"), 2);
}
