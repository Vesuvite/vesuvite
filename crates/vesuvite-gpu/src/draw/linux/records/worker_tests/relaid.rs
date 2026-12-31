//! What a table's layout said at the fill goes with the title's bind to the worker, however late it runs the list: another layout at the address of one that is gone, for the same table and the same programs, gets none of the answers the first one had.

use super::*;

#[test]
fn a_layout_made_anew_where_another_lay_is_held_against_the_table_in_a_list_a_worker_runs_later() {
    if !alone(module_path!(), "a_layout_made_anew_where_another_lay_is_held_against_the_table_in_a_list_a_worker_runs_later") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let pipes = pipes(&code);
    // The programs read entry 0; a record lies there all along.
    let [table, beside] = [[memory(7), memory(8)], [memory(9); 2]].map(|records| b.table(&records));
    let [names_it, names_another] = [[0], [1]].map(|entry| layout(2, [&entry, &[], &[]]));
    let place = Box::leak(Box::new([0u32; 7])).as_mut_ptr();
    // SAFETY: a layout of one entry has 7 words, and nobody reads this one meanwhile: no list that names it waits.
    let put = |from: u64| unsafe { std::ptr::copy_nonoverlapping(from as *const u32, place, 7) };
    let calls = || pipes.iter().flat_map(|pipe| Call::work(pipe, table, Some(place as u64)));
    let run = |b: &Bench, calls: Vec<Call>, held: bool| -> Vec<Vec<u32>> {
        let gates = held.then(all_workers_held);
        let list = TitleList::new(b);
        list.calls(&calls);
        list.close();
        if let Some(gates) = gates {
            assert!(b.backend.take_records_binds().is_empty(), "the list waits");
            gates.iter().for_each(|gate| gate.open());
        }
        let binds = by_workers(b, KINDS);
        list.is_through(b, KINDS);
        binds.iter().zip(&pipes).map(|(bind, pipe)| pipe.slots(bind)).collect()
    };
    let shows = |slot: u32| pipes.iter().map(|pipe| vec![slot; pipe.slots.len()]).collect::<Vec<_>>();

    put(names_it);
    assert_eq!(run(&b, calls().collect(), false), shows(7));
    // The program goes with its layout, and the next one lies there.
    put(names_another);
    // Behind its calls, ahead of the worker, the title fills another table, and the same one again as it was at first.
    let goes_on = Call::Beside(Box::new(move || {
        crate::tablefill::filled(beside, names_it);
        crate::tablefill::filled(table, names_it);
    }));
    assert_eq!(run(&b, calls().chain([goes_on]).collect(), true), shows(NULL_SLOT), "no fill wrote entry 0 by this layout");
    // And back: the first answers stand.
    put(names_it);
    assert_eq!(run(&b, calls().collect(), true), shows(7));
    ended(3 * KINDS, KINDS as u64);
}

/// The title gives the layout back before a worker runs the list, which it should not: the table is read as it lies, as one that nothing describes, and each such bind is a fault.
#[test]
fn a_layout_changed_between_the_call_and_the_worker_is_a_fault_and_the_table_is_read_as_it_lies() {
    if !alone(module_path!(), "a_layout_changed_between_the_call_and_the_worker_is_a_fault_and_the_table_is_read_as_it_lies") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let pipes = pipes(&code);
    let table = b.table(&[memory(7), memory(8)]);
    let [names_it, names_another] = [[0], [1]].map(|entry| layout(2, [&entry, &[], &[]]));
    let place = Box::leak(Box::new([0u32; 7])).as_mut_ptr();
    // SAFETY: as above, but that the workers read it behind the second call, which happens after it.
    let put = |from: u64| unsafe { std::ptr::copy_nonoverlapping(from as *const u32, place, 7) };
    put(names_it);
    let gates = all_workers_held();
    let list = TitleList::new(&b);
    list.calls(&pipes.iter().flat_map(|pipe| Call::work(pipe, table, Some(place as u64))).collect::<Vec<_>>());
    list.close();
    put(names_another);
    gates.iter().for_each(|gate| gate.open());
    let binds = by_workers(&b, KINDS);
    for (bind, pipe) in binds.iter().zip(&pipes) {
        assert_eq!(pipe.slots(bind), vec![7; pipe.slots.len()]);
    }
    list.is_through(&b, KINDS);
    workers::stop();
    let kinds = KINDS as u64;
    assert_eq!(within_looks(|| Some(counted(N::Undescribed)).filter(|&told| told >= kinds)), Some(kinds));
    assert_eq!([F::LayoutGone, F::Unnamed].map(faulted), [kinds, 0]);
}
