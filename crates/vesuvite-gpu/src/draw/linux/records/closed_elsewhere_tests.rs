//! A title list whose draws read records, closed and so run by another thread after the title has gone on: what a bind reads is what the title's calls named. Without list workers the thread that closes it runs it, with them a worker does; `worker_tests` has the orders only they make.

use vesuvite_gpu_abi::push_plan::{Kind, PUSH_WORDS};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, SLOT_MASK, null};

use super::super::draw::micro_capture_tests::{SimRecordsBind, title_compute_pipeline};
use super::super::mixed_stage_tests::{ConsoleStage, table_container};
use super::late::Words;
use super::live_tests::{Bench, memory, typed};
use super::program_tests::bench;
use super::report::{F, faulted};
use super::worker_tests::{by_workers, on_a_worker};
use crate::descriptor::cardrec::bound;
use crate::descriptor::cardrec::test_rig::InSlot;
use crate::object::This;
use crate::tablefill::test_tables::{layout, persistent_table};

const CLOSER: &str = "closer";

/// The list's own method in `slot`.
pub(super) unsafe fn method<F: Copy>(list: This, slot: usize) -> F {
    // SAFETY: the object starts with its table; the caller names the method's type.
    unsafe { std::mem::transmute_copy(&*(*list.cast::<*const *const ()>()).add(slot)) }
}

/// The title writes `record` into its persistent table at `at`.
pub(super) fn rewrite(at: u64, record: Words) {
    let _writing = crate::tablefill::writing(at, 32);
    // SAFETY: in the bench's mapping, and no other thread reads the table past its version.
    unsafe { (at as *mut Words).write(record) };
}

/// The title's calls: the persistent table, whose bytes change behind each dispatch, then a table of its own fill.
struct Calls {
    heap: This,
    pipeline: This,
    persistent: u64,
    filled: u64,
    /// The title writes a null view into the entry ahead of each new one, and leaves one there at the end.
    by_null: bool,
}

impl Calls {
    fn make(&self, set: impl Fn(u64), dispatch: impl Fn()) {
        let write = |record| rewrite(self.persistent, record);
        write(memory(7));
        for next in [9, 11] {
            set(self.persistent);
            dispatch();
            if self.by_null {
                write(null(0));
            }
            write(memory(next));
        }
        set(self.filled);
        dispatch();
        write(if self.by_null { null(0) } else { memory(7) });
    }

    fn in_place(&self, b: &mut Bench) -> Vec<SimRecordsBind> {
        let list = b.list();
        let _live = list.recording();
        let state = std::cell::RefCell::new(&mut b.state);
        state.borrow_mut().set_pipeline(self.pipeline);
        self.make(
            |table| state.borrow_mut().set_table(true, 0, table, bound(table, list.live_serial())),
            || state.borrow_mut().dispatch(&list, 1, 1, 1, false),
        );
        b.backend.take_records_binds()
    }

    /// Closed by a thread of its own. With workers the list is left to them: nobody asks for it before the last bind has come.
    fn closed_elsewhere(&self, b: &Bench, workers: usize) -> Vec<SimRecordsBind> {
        let (_allocator, list) = crate::list::test_newer_list();
        // SAFETY: the types of the methods in the table (`list::tables`).
        let (close, dispatch, pipeline, heaps, table): (
            extern "win64" fn(This) -> i32,
            extern "win64" fn(This, u32, u32, u32),
            extern "win64" fn(This, This),
            extern "win64" fn(This, u32, *const This),
            extern "win64" fn(This, u32, u64),
        ) = unsafe { (method(list, 9), method(list, 14), method(list, 25), method(list, 32), method(list, 35)) };
        heaps(list, 1, &raw const self.heap);
        pipeline(list, self.pipeline);
        self.make(|at| table(list, 0, at), || dispatch(list, 1, 1, 1));
        assert!(b.backend.take_records_binds().is_empty(), "the packets wait, and the table has been written since");
        let at = list as usize;
        let closed = std::thread::Builder::new().name(CLOSER.into()).spawn(move || close(at as This)).unwrap().join();
        assert_eq!(closed.unwrap(), 0);
        let mut binds = if workers > 0 { by_workers(b, 3) } else { Vec::new() };
        crate::list::settle(list);
        binds.extend(b.backend.take_records_binds());
        binds
    }
}

#[test]
fn a_records_list_that_another_thread_closes_binds_what_the_titles_calls_named() {
    alone_with("a_records_list_that_another_thread_closes_binds_what_the_titles_calls_named", 0, false);
}

#[test]
fn a_records_list_that_another_thread_closes_and_a_worker_runs_binds_what_the_titles_calls_named() {
    alone_with("a_records_list_that_another_thread_closes_and_a_worker_runs_binds_what_the_titles_calls_named", 8, false);
}

// As the title rewrites a block's table between two draws: the null view, then the view of a fresh copy.
#[test]
fn no_bind_of_a_list_that_another_thread_closes_shows_the_null_view_the_title_wrote_between_two_calls() {
    alone_with("no_bind_of_a_list_that_another_thread_closes_shows_the_null_view_the_title_wrote_between_two_calls", 0, true);
}

#[test]
fn no_bind_of_a_list_that_a_worker_runs_shows_the_null_view_the_title_wrote_between_two_calls() {
    alone_with("no_bind_of_a_list_that_a_worker_runs_shows_the_null_view_the_title_wrote_between_two_calls", 8, true);
}

/// Test `name` in a process of its own that has `workers` list workers, whatever the suite was started with.
fn alone_with(name: &str, workers: usize, by_null: bool) {
    let test = format!("{}::{name}", module_path!().split_once("::").expect("a module of the crate").1);
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_WORKER", &test, |command| {
        // The check of late packets keeps every list until its submission.
        command.env("VSV_LIST_WORKERS", workers.to_string()).env_remove("VSV_PACKET_CHECK");
    });
    if child {
        binds_what_the_calls_named(workers, by_null);
    }
}

fn binds_what_the_calls_named(workers: usize, by_null: bool) {
    let code = table_container(ConsoleStage::Compute);
    let mut b = bench();
    assert_eq!(crate::workers::count(), workers);
    let heap = std::ptr::from_ref(b.state.view_heap().expect("the bench's")) as This;
    let at = b.buffer(4096, 0x3c);
    // Memory the card has nowhere: the bind finds the copy and makes the slot, on whichever thread it runs.
    let view = typed(at, 64);
    let homeless = b.record(&view);
    let (persistent, filled) = (b.table(&[memory(7)]), b.table(&[homeless]));
    persistent_table(layout(1, [&[0], &[], &[]]), persistent);
    let calls = Calls { heap, pipeline: title_compute_pipeline(&code), persistent, filled, by_null };
    let p = crate::pipeline::host_pipeline(calls.pipeline).expect("made");
    let first = p.layout.plan().first.clone().unwrap();
    let slot = usize::from(first.place(0, 0, Kind::Slot).expect("pushed"));
    let root = usize::from(first.roots[0].at);

    let here = calls.in_place(&mut b);
    let there = calls.closed_elsewhere(&b, workers);
    assert_eq!((here.len(), there.len()), (3, 3));
    let ran_it = |bind: &SimRecordsBind| if workers > 0 { on_a_worker(bind) } else { bind.thread == CLOSER };
    assert!(!here.iter().any(ran_it) && there.iter().all(ran_it), "{there:?}");
    assert!(here.iter().chain(&there).all(|bind| bind.push[slot] & SLOT_MASK != NULL_SLOT), "a null view: {there:?}");
    let slots = |binds: &[SimRecordsBind]| [0, 1].map(|i| binds[i].push[slot]);
    assert_eq!((slots(&here), slots(&there)), ([7, 9], [7, 9]), "the bytes at each of the title's binds, not those at the run");
    let tables: Vec<u32> = there.iter().map(|bind| bind.push[root]).collect();
    assert!(tables[0] != tables[1] && !tables[..2].contains(&(persistent as u32)) && tables[2] == filled as u32, "{tables:x?}");
    for (here, there) in here.iter().zip(&there) {
        assert_eq!((here.compute, here.pipeline, &here.words), (there.compute, there.pipeline, &there.words));
        // Each round has rooms and slots of its own.
        let others = (0..usize::from(PUSH_WORDS)).filter(|&word| word != slot && word != root);
        assert!(others.into_iter().all(|word| here.push[word] == there.push[word]));
        assert_eq!(here.push[slot] >> 20, there.push[slot] >> 20);
    }
    let made = there[2].push[slot] & 0xf_ffff;
    assert_eq!(b.rig.card.at(made), Some(InSlot::Typed(view)));
    assert_eq!([F::NoVersion, F::NoOwnTable, F::Nowhere, F::NoSlot, F::Differs].map(faulted), [0; 5]);
}
