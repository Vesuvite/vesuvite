//! The title counts pixels itself: the counts are summed in its list by compute passes of ours, behind which the list has no pipeline.

use super::*;

/// The numbers of the methods in the title's table (`list::tables`).
const BEGIN_QUERY: usize = 28;
const END_QUERY: usize = 29;
const RESOLVE_QUERIES: usize = 30;

/// No recording here: these are calls of the title's alone, in a player's game.
#[test]
fn draws_and_dispatches_behind_the_titles_own_resolve_all_run() {
    if !alone(module_path!(), "draws_and_dispatches_behind_the_titles_own_resolve_all_run") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    b.backend.counts_pixels.store(true, std::sync::atomic::Ordering::Relaxed);
    let [compute, vertex, mesh] = pipes(&code);
    let [one, other] = [0, 1].map(|_| b.table(&[vesuvite_gpu_abi::view_record::null(0)]));
    let answers = b.buffer(4096, 0);
    let (heap, into) = (crate::query::test_occlusion_heap(8), crate::resource::test_buffer_at(answers, 4096));
    let list = TitleList::new(&b);
    let this = list.this;
    // SAFETY: the types of the methods in the table.
    let (begin, end, resolve) = unsafe {
        (
            method::<extern "win64" fn(This, This, u32, u32)>(this, BEGIN_QUERY),
            method::<extern "win64" fn(This, This, u32, u32)>(this, END_QUERY),
            method::<extern "win64" fn(This, This, u32, u32, u32, This, u64)>(this, RESOLVE_QUERIES),
        )
    };
    let mut worked = 0;
    let mut works = |pipe: &Pipe, at: u64| {
        list.calls(&Call::work(pipe, at, None));
        worked += 1;
    };
    for index in 0..4 {
        works(&compute, one);
        for pipe in [&mesh, &vertex] {
            works(pipe, one);
            begin(this, heap, crate::query::OCCLUSION, index);
            works(pipe, one);
            end(this, heap, crate::query::OCCLUSION, index);
            resolve(this, heap, crate::query::OCCLUSION, index, 1, into, 8 * u64::from(index));
            // The very words the shaders had, and then others.
            works(pipe, one);
            works(pipe, other);
            works(&compute, one);
            works(&compute, other);
            works(pipe, other);
        }
    }
    list.close();
    within_looks(|| crate::list::pending().is_none().then_some(())).expect("the workers run every list to its end");
    crate::list::settle(this);
    assert_eq!(b.backend.recorded_op_count(list.cmd), worked, "every draw and dispatch ran");
    assert_eq!([F::Backend, F::Forgotten].map(faulted), [0; 2], "the draw state knew it");
    list.release();
    workers::stop();
}

/// A pass that nobody told the draw state of: the next bind names its pipeline after all, and it is a fault. A bind refused for anything else is not made again and is no such fault.
#[test]
fn a_bind_behind_a_pass_nobody_told_of_is_made_and_said() {
    if !alone(module_path!(), "a_bind_behind_a_pass_nobody_told_of_is_made_and_said") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    b.backend.counts_pixels.store(true, std::sync::atomic::Ordering::Relaxed);
    let [_, _, mesh] = pipes(&code);
    let [one, other] = [0, 1].map(|_| b.table(&[vesuvite_gpu_abi::view_record::null(0)]));
    let list = b.list();
    let _live = list.recording();
    let mut state = State::default();
    state.set_heaps(&[heap_of(&b)]);
    state.set_pipeline(mesh.title);
    for at in [one, other] {
        state.set_table(false, 0, at, bound(at, list.live_serial()));
        state.dispatch_mesh(&list, 1, 1, 1);
        crate::backend::backend().expect("installed").cmd_sum_counts(list.unnamed(), vesuvite_gpu_abi::BufferId::from_parts(1, 1), &[], &[]);
    }
    assert_eq!(b.backend.recorded_op_count(list.unnamed()), 2, "both draws ran");
    assert_eq!([F::Backend, F::Forgotten].map(faulted), [0, 1]);

    let mut draw = |at: u64| {
        state.set_table(false, 0, at, bound(at, list.live_serial()));
        state.dispatch_mesh(&list, 1, 1, 1);
        b.backend.recorded_op_count(list.unnamed())
    };
    // The pipeline is bound again, so this bind names none.
    assert_eq!((draw(one), [F::Backend, F::Forgotten].map(faulted)), (3, [0, 2]), "behind the second pass");
    b.backend.refuses_next_bind.store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!((draw(other), [F::Backend, F::Forgotten].map(faulted)), (3, [1, 2]), "refused once, and its draw with it");
    assert_eq!((draw(one), [F::Backend, F::Forgotten].map(faulted)), (4, [1, 2]));
    workers::stop();
}
