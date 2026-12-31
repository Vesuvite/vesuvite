//! T4: two lists on two workers at once.

use std::sync::atomic::AtomicUsize;

use super::super::late::Words;
use super::super::super::mixed_stage_tests::long_table_container;
use super::*;

/// Where `WORKERS` threads wait for each other, as often as they come.
#[derive(Default)]
struct Meeting {
    here: AtomicUsize,
    missed: AtomicBool,
}

impl Meeting {
    fn arrive(&self) {
        let before = self.here.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let all = (before / WORKERS + 1) * WORKERS;
        if within_looks(|| (self.here.load(Acquire) >= all).then_some(())).is_none() {
            self.missed.store(true, Release);
        }
    }
}

/// Both lists bind the same tables, whose view has no place on the card, so each makes the slot itself, and tables that name it for the program that reads its table in memory. The workers meet where the slot is made, each in its first bind with nothing noted for its list yet, and at the end of every bind: so each bind finds what both lists have noted by then.
#[test]
fn two_lists_bound_at_once_by_two_workers_share_no_slot_and_no_table_of_a_binds_own() {
    if !alone(module_path!(), "two_lists_bound_at_once_by_two_workers_share_no_slot_and_no_table_of_a_binds_own") {
        return;
    }
    let code = programs();
    let long = long_table_container(ConsoleStage::Compute);
    let mut b = with_workers();
    let [pushed, _, graphics] = pipes(&code);
    let in_memory = Pipe::compute(&long);
    let plan = in_memory.host.layout.plan().first.as_ref().expect("on records");
    assert!(plan.persistent == Some(0) && in_memory.slots.is_empty(), "it reads its slot in the table: {plan:?}");

    let view = typed(b.buffer(4096, 0x3c), 64);
    let homeless = b.record(&view);
    let tables = [b.table(&[homeless]), b.table(&[homeless])];
    let names = layout(1, [&[0], &[], &[]]);
    let work = |pipe: &Pipe, table: usize| Call::work(pipe, tables[table], Some(names));
    let calls: Vec<Call> = [work(&pushed, 0), work(&in_memory, 0), work(&pushed, 1), work(&in_memory, 1), work(&in_memory, 0), work(&graphics, 1)].into_iter().flatten().collect();
    let pipes = [&pushed, &in_memory, &pushed, &in_memory, &in_memory, &graphics];
    let here = in_place(&mut b, &calls);

    let meeting = Arc::new(Meeting::default());
    let [at_slot, at_bind] = [(); 2].map(|()| Arc::clone(&meeting));
    *b.rig.card.at_typed.lock().unwrap() = Some(Arc::new(move || at_slot.arrive()));
    *b.backend.at_records_bind.lock().unwrap() = Some(Arc::new(move || at_bind.arrive()));
    let lists = [(); 2].map(|()| TitleList::new(&b));
    lists.iter().for_each(|list| list.calls(&calls));
    lists.iter().for_each(|list| list.close());
    let there = by_workers(&b, 12);
    lists.iter().for_each(|list| list.is_through(&b, 6));
    assert!(!meeting.missed.load(Acquire) && meeting.here.load(Acquire) == 2 * (1 + 6), "each list made one slot and six binds, both at once");
    let of = |list: &TitleList| there.iter().filter(|bind| bind.cmd == list.cmd).cloned().collect::<Vec<_>>();
    let there = lists.each_ref().map(of);
    let threads = there.each_ref().map(|binds| {
        assert!(binds.len() == 6 && binds.iter().all(|bind| bind.thread == binds[0].thread), "{binds:?}");
        binds[0].thread.clone()
    });
    assert_ne!(threads[0], threads[1]);

    let filled: Vec<(u32, Vec<Words>)> = b.rig.rooms_to_fill();
    let (mut slots, mut rooms) = (Vec::new(), Vec::new());
    for binds in [&here, &there[0], &there[1]] {
        let slot = pushed.slots(&binds[0])[0];
        assert_eq!(b.rig.card.at(slot & SLOT_MASK), Some(InSlot::Typed(view.clone())));
        assert_eq!((pushed.slots(&binds[2]), graphics.slots(&binds[5])), (vec![slot], vec![slot; 2]), "one slot a list");
        let own = [1, 3, 4].map(|n| in_memory.root(&binds[n]));
        assert_eq!(own[0], own[2], "the table's own copy, found again");
        for room in &own[..2] {
            let (_, records) = filled.iter().find(|(at, _)| at == room).expect("a table of the bind's own");
            assert_eq!(records[0][vesuvite_gpu_abi::view_record::WORD_SLOT], slot, "it names the slot of its own list");
        }
        slots.push(slot);
        rooms.extend_from_slice(&own[..2]);
        for (n, pipe) in pipes.iter().enumerate() {
            let own: Vec<usize> = pipe.slots.iter().copied().chain(pipe.slots.is_empty().then_some(pipe.root)).collect();
            same_but(&here[n], &binds[n], &own);
        }
    }
    let all = slots.len() + rooms.len();
    slots.sort_unstable();
    slots.dedup();
    rooms.sort_unstable();
    rooms.dedup();
    assert_eq!((all, slots.len(), rooms.len()), (9, 3, 6), "every list has its own: {slots:?} {rooms:x?}");
    ended(18, 0);
    assert_eq!((counted(N::SlotsAtBind), counted(N::OwnTables)), (3, 6));
}
