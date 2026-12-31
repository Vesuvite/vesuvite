//! Constants shorter than their shader reads: copied from title memory with zeros behind, by the card where it writes them.

use super::*;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_SHORT", &format!("draw::linux::records::live_tests::short::{name}"), |_| ())
}

#[test]
fn short_constants_are_counted_and_read_as_the_console_reads_them() {
    if !alone("short_constants_are_counted_and_read_as_the_console_reads_them") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let record = b.record(&View::Constant(at, 32));
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let list = b.list();
    b.set(TABLE, &[record]);
    let card = address_at(&b.pushed(&list, &p), place(&p, TABLE, 0, Kind::Constant));
    let mut bytes = [0u8; 64];
    bytes[..32].fill(0x3c);
    assert_eq!(b.backend.read_va(card, 64), bytes, "its own bytes, then zeros and not the neighbour's");
    assert_eq!((counted(N::Short), faulted(F::ShortUncopied)), (1, 0), "a count and no fault");

    // What a shader may have written there the CPU does not have, but the card does.
    let copy = crate::shadow::find(at, 32).expect("a copy");
    copy.gpu_writes(&list, at, 32);
    b.set(TABLE, &[record]);
    let next = b.list();
    let written = |b: &Bench, at: u64, with: u8| b.backend.on_card(copy.buffer, copy.offset(at) as usize, &[with; 32]);
    let ran = |b: &Bench, card: u64| (b.backend.run_copies(next.unnamed()), b.backend.read_va(card, 64));
    let with = |with: u8| [[with; 32], [0; 32]].concat();
    written(&b, at, 0x77);
    let first = address_at(&b.pushed(&next, &p), place(&p, TABLE, 0, Kind::Constant));
    assert_ne!(first, copy.gpu(at));
    assert_eq!(ran(&b, first), (vec![32], with(0x77)));
    // The same dispatch once more: its shader may have written them.
    written(&b, at, 0x78);
    let second = address_at(&b.pushed(&next, &p), place(&p, TABLE, 0, Kind::Constant));
    assert_eq!(ran(&b, second), (vec![32], with(0x78)));
    assert_eq!(b.backend.read_va(first, 64), with(0x77), "the first one may not have run yet");
    assert_eq!([N::Short, N::CopiedOnCard, N::CopyBatches].map(counted), [3, 2, 2]);
    assert_eq!([F::ShortUncopied, F::OldCopy].map(faulted), [0; 2]);

    // At the copy's end nothing lies behind them: the copy may be the last in its memory.
    let last = at + 4096 - 32;
    copy.gpu_writes(&next, last, 32);
    written(&b, last, 0x79);
    let mut record = b.record(&View::Constant(last, 32));
    let own = copy.gpu(last);
    for slot in [record[WORD_SLOT], 7] {
        if slot == 7 {
            // A record that names the copy itself.
            (record[0], record[1], record[WORD_SLOT]) = (own as u32, (own >> 32) as u32, slot);
        }
        b.set(TABLE, &[record]);
        let card = address_at(&b.pushed(&next, &p), place(&p, TABLE, 0, Kind::Constant));
        assert_eq!(ran(&b, card), (vec![32], with(0x79)));
    }
    assert_eq!([F::ShortUncopied, F::ShortUnmapped].map(faulted), [0; 2]);
}

/// However many a bind has, they stand between two barriers, and the same bytes are copied once.
#[test]
fn all_that_the_card_copies_for_one_bind_is_one_batch() {
    if !alone("all_that_the_card_copies_for_one_bind_is_one_batch") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let list = b.list();
    copy.gpu_writes(&list, at, 4096);
    let records = [at, at + 256, at].map(|at| b.record(&View::Constant(at, 32)));
    let p = pipeline(1, (0..3).map(|entry| want(TABLE, entry, What::Constant { end: 64 })).collect(), None);
    b.set(TABLE, &records);
    let push = b.pushed(&list, &p);
    let cards = [0, 1, 2].map(|entry| address_at(&push, place(&p, TABLE, entry, Kind::Constant)));
    assert!(cards[0] == cards[2] && cards[0] != cards[1], "{cards:x?}");
    assert_eq!(b.backend.copies_and_barriers(list.unnamed()), "bccb");
    assert_eq!(b.backend.run_copies(list.unnamed()), [32, 32]);
    assert_eq!([N::CopiedOnCard, N::CopyBatches].map(counted), [2, 1]);
}

/// The same choice for a table the shader reads in memory: in the bind's own table the entry names the copy.
#[test]
fn short_constants_the_card_alone_has_are_copied_for_the_binds_own_table() {
    if !alone("short_constants_the_card_alone_has_are_copied_for_the_binds_own_table") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let p = pipeline(1, vec![want(TABLE, 0, What::Check { end: 64 })], None);
    let list = b.list();
    let own = copy.gpu(at);
    let mut record = b.record(&View::Constant(at, 32));
    (record[0], record[1], record[WORD_SLOT]) = (own as u32, (own >> 32) as u32, 7);
    let (table, other) = (b.table(&[record]), b.table(&[memory(9)]));
    let bind = |b: &mut Bench| {
        for table in [other, table] {
            b.state.set_table(true, TABLE.into(), table, TableNote::Nothing);
        }
        b.bind(&list, &p);
        [N::OwnTables, N::CopiedOnCard].map(counted)
    };
    // The CPU has them: one table does for all binds of the list, until it writes them itself.
    assert_eq!([bind(&mut b), bind(&mut b)], [[1, 0]; 2]);
    copy.gpu_writes(&list, at, 4096);
    assert_eq!([bind(&mut b), bind(&mut b)], [[2, 1], [3, 2]], "of the moment, so each bind has its own");
    assert_eq!([F::ShortUncopied, F::ShortUnmapped, F::NoOwnTable].map(faulted), [0; 3]);
}

#[test]
fn short_constants_only_the_card_writes_are_not_taken_from_title_memory() {
    if !alone("short_constants_only_the_card_writes_are_not_taken_from_title_memory") {
        return;
    }
    let mut b = Bench::new();
    b.has_the_graphics_heap();
    // In the graphics heap, behind the bench's tables.
    let at = vesuvite_gpu_abi::graphics_heap::FED.at + (1 << 20);
    crate::heapfeed::cards_own(&[(at as usize + 4096, at as usize + 8192)]);
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let short = |b: &mut Bench, at: u64| {
        let mut record = b.record(&View::Constant(at, 32));
        (record[0], record[1], record[WORD_SLOT]) = (at as u32, 0, 7);
        record
    };
    let list = b.list();
    for (from, copied) in [(at + 4096, 1), (at + 8192 - 16, 2)] {
        let record = short(&mut b, from);
        b.set(TABLE, &[record]);
        assert_ne!(address_at(&b.pushed(&list, &p), place(&p, TABLE, 0, Kind::Constant)), from, "its neighbour lies there");
        assert_eq!((counted(N::CopiedOnCard), faulted(F::ShortUncopied)), (copied, 0));
    }
    assert!(!crate::heapfeed::may_be_the_cards(at + 4096 - 32, 32, 0) && !crate::heapfeed::may_be_the_cards(at + 8192, 32, 0), "beside it the title writes");
}

/// The list that writes them is not sent yet: it may be the one being recorded.
#[test]
fn short_constants_a_list_was_declared_to_write_are_the_cards_before_it_is_sent() {
    if !alone("short_constants_a_list_was_declared_to_write_are_the_cards_before_it_is_sent") {
        return;
    }
    use crate::heapfeed::{flip_for_test, may_be_the_cards};
    let mut b = Bench::new();
    let (fed, at) = b.fed();
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let record = b.constants_at(at, 32);
    let list = b.list();
    assert!(!may_be_the_cards(at, 32, 0));
    // As every bind that stores says it. Half a word: no line is ever stamped for it.
    fed.gpu_writes(&list, at + 16, 2);
    b.set(TABLE, &[record]);
    b.pushed(&list, &p);
    assert_eq!((counted(N::CopiedOnCard), faulted(F::ShortUncopied)), (1, 0));
    assert!(!may_be_the_cards(at, 16, 0) && !may_be_the_cards(at + 20, 12, 0), "the words beside it are the title's");
    (0..3).for_each(|_| flip_for_test());
    assert!(may_be_the_cards(at, 32, 0), "its list is not through");
    list.release();
    assert!(!may_be_the_cards(at, 32, 0));
}

/// Graphics and compute keep their binds apart, so a dispatch changes nothing for the draw but what it writes.
#[test]
fn a_draw_that_comes_again_after_its_list_wrote_its_constants_does_not_read_the_copy_from_before() {
    if !alone("a_draw_that_comes_again_after_its_list_wrote_its_constants_does_not_read_the_copy_from_before") {
        return;
    }
    let mut b = Bench::new();
    let (fed, at) = b.fed();
    let roots = place_roots([(TABLE, RootKind::Table)]).unwrap();
    let mut draws = on(1, StagePlan::seal(Side::First, roots, vec![want(TABLE, 0, What::Constant { end: 64 })], None, 0).unwrap());
    draws.compute = false;
    let slot = place(&draws, TABLE, 0, Kind::Constant);
    let record = b.constants_at(at, 32);
    let table = b.table(&[record]);
    let list = b.list();
    b.state.set_table(false, TABLE.into(), table, TableNote::Nothing);
    let draw = |b: &mut Bench| {
        assert!(b.state.bind(&list, &draws, false));
        b.backend.take_records_binds().first().map(|bind| address_at(&bind.push, slot))
    };
    // The first makes the list's own memory, which counts as memory that may have moved.
    let first = draw(&mut b).expect("pushed");
    let copy = draw(&mut b).unwrap_or(first);
    assert_ne!(copy, at, "a copy of title memory");
    let walks = counted(N::Walks);
    assert_eq!((draw(&mut b), counted(N::Walks)), (None, walks), "and it holds");
    fed.gpu_writes(&list, at, 16);
    // From now on the card copies them for each draw: a view that was told once is not told again.
    for n in 1..4 {
        let next = draw(&mut b).expect("another room");
        assert!(![at, copy].contains(&next));
        assert_eq!((counted(N::Walks), counted(N::CopiedOnCard), faulted(F::ShortUncopied)), (walks + n, n, 0));
    }
}

#[test]
fn constants_copied_before_a_list_that_runs_ahead_wrote_them_are_counted_at_the_submission() {
    if !alone("constants_copied_before_a_list_that_runs_ahead_wrote_them_are_counted_at_the_submission") {
        return;
    }
    let mut b = Bench::new();
    let (fed, at) = b.fed();
    let (host, backend) = (crate::host::host().unwrap(), crate::backend::backend().unwrap());
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    // Each round has its own block. The reader is recorded first, always.
    let mut round = |n: u64, writer_first: bool, together: bool| {
        let block = at + 256 * n;
        let [reads, writes] = [(); 2].map(|()| HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap()));
        let record = b.constants_at(block, 32);
        b.set(TABLE, &[record]);
        b.bind(&reads, &p);
        fed.gpu_writes(&writes, block + 30, 4);
        let order = if writer_first { [&writes, &reads] } else { [&reads, &writes] };
        if together {
            host.execute(&order);
        } else {
            order.iter().for_each(|&list| _ = host.execute(&[list]));
        }
        faulted(F::ShortOvertaken)
    };
    assert_eq!([round(0, false, true), round(1, false, false)], [0, 0], "the reader runs before: title memory is right");
    assert_eq!([round(2, true, true), round(3, true, false)], [1, 2], "in one submission, and in the one before");
    assert_eq!(faulted(F::ShortUncopied), 0, "nobody knew at the bind");
}

/// Its packets run late: the lists that wrote the constants went two flips before, and the title has flipped again.
#[test]
fn constants_copied_by_a_list_that_runs_flips_after_their_writer_went_are_counted() {
    if !alone("constants_copied_by_a_list_that_runs_flips_after_their_writer_went_are_counted") {
        return;
    }
    let mut b = Bench::new();
    let (fed, at) = b.fed();
    let (host, backend) = (crate::host::host().unwrap(), crate::backend::backend().unwrap());
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let list = || HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
    let (reads, writes) = (list(), list());
    let record = b.constants_at(at, 32);
    b.set(TABLE, &[record]);
    b.bind(&reads, &p);
    fed.gpu_writes(&writes, at + 30, 4);
    let _ = host.execute(&[&writes]);
    writes.release();
    (0..3).for_each(|_| crate::heapfeed::flip_for_test());
    let _ = host.execute(&[&reads]);
    assert_eq!([F::ShortUncopied, F::ShortOvertaken].map(faulted), [0, 1]);
    // One that is bound only now knows of it.
    let late = list();
    late.recording();
    b.set(TABLE, &[record]);
    let writer = list();
    fed.gpu_writes(&writer, at, 4);
    (0..3).for_each(|_| crate::heapfeed::flip_for_test());
    b.bind(&late, &p);
    assert_eq!((counted(N::CopiedOnCard), [F::ShortUncopied, F::ShortOvertaken].map(faulted)), (1, [0, 1]));
}

/// Memory outside the graphics heap, whose copy says of itself whether a list writes it.
#[test]
fn constants_of_other_memory_are_counted_as_those_of_the_graphics_heap() {
    if !alone("constants_of_other_memory_are_counted_as_those_of_the_graphics_heap") {
        return;
    }
    let mut b = Bench::new();
    let (host, backend) = (crate::host::host().unwrap(), crate::backend::backend().unwrap());
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let list = || HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
    let mut round = |writer_first: bool, together: bool| {
        let at = b.buffer(4096, 0x3c);
        let (reads, writes) = (list(), list());
        let record = b.record(&View::Constant(at, 32));
        b.set(TABLE, &[record]);
        b.bind(&reads, &p);
        crate::shadow::find(at, 32).expect("a copy").gpu_writes(&writes, at, 32);
        let order = if writer_first { [&writes, &reads] } else { [&reads, &writes] };
        if together {
            let _ = host.execute(&order);
        } else {
            order.iter().for_each(|&list| _ = host.execute(&[list]));
        }
        faulted(F::ShortOvertaken)
    };
    assert_eq!([round(false, true), round(false, false)], [0, 0], "the reader runs before: title memory is right");
    assert_eq!([round(true, true), round(true, false)], [1, 2], "in one submission, and in the one before");
    assert_eq!(faulted(F::ShortUncopied), 0, "nobody knew at the bind");

    // A bind that comes again after its own list wrote them walks anew.
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 32).expect("a copy");
    let record = b.record(&View::Constant(at, 32));
    b.set(TABLE, &[record]);
    let own = list();
    b.bind(&own, &p);
    let walks = counted(N::Walks);
    b.bind(&own, &p);
    assert_eq!(counted(N::Walks), walks);
    copy.gpu_writes(&own, at, 32);
    b.bind(&own, &p);
    assert_eq!((counted(N::Walks), counted(N::CopiedOnCard), faulted(F::ShortUncopied)), (walks + 1, 1, 0));
}

/// A buffer area or a block of list memory answers for its first byte, wherever the view ends.
#[test]
fn constants_that_run_past_the_end_of_memory_at_its_own_address_are_short() {
    if !alone("constants_that_run_past_the_end_of_memory_at_its_own_address_are_short") {
        return;
    }
    let mut b = Bench::new();
    const AREA: vesuvite_gpu_abi::graphics_heap::TitleRange = vesuvite_gpu_abi::address_map::BUFFER_HEAP;
    crate::fixed::insert_for_test(vesuvite_gpu_abi::BufferId::from_parts(0xf1, 1), AREA.at, AREA.at, 1 << 16);
    crate::test_pages::map(AREA.at, 1 << 16, crate::test_pages::Access::Write);
    // SAFETY: the memory just mapped, filled before anybody reads it.
    unsafe { std::ptr::write_bytes(AREA.at as *mut u8, 0x3c, 1 << 16) };
    let last = AREA.at + (1 << 16) - 32;
    let record = b.record(&View::Constant(last, 64));
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 64 })], None);
    let list = b.list();
    b.set(TABLE, &[record]);
    let card = address_at(&b.pushed(&list, &p), place(&p, TABLE, 0, Kind::Constant));
    assert_ne!(card, last, "nothing lies behind its first 32 bytes");
    let mut bytes = [0; 64];
    bytes[..32].fill(0x3c);
    assert_eq!((b.backend.read_va(card, 64), counted(N::Short)), (bytes.to_vec(), 1), "a copy with zeros behind");
    assert_eq!([F::ShortUncopied, F::ShortUnmapped, F::Nowhere].map(faulted), [0; 3]);
}
