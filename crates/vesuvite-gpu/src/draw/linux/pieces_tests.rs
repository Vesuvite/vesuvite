//! Buffers of geometry pieces (`crate::pieces::buffers`) on a card that makes them; each test alone in a process, as the table is one.

use vesuvite_gpu_abi::{BufferId, MemoryKind};
use vesuvite_gpu_abi::address_map::PIECES;

use super::tests::{MockDrawBackend, PIECES_SLOT};
use crate::fixed::{CardAt, HeapName, card_of};
use crate::pieces::{FURTHEST_READ, LARGE, TAIL};
use crate::pieces::buffers_for_test::{STEP, counts, going, idle, in_ram, open_for_test, piece, reads_with_no_piece, release, resting, settle};

const MIB: u64 = 1 << 20;
/// What pieces may take of a large buffer, and of a smaller one.
const ROOM: u64 = LARGE - TAIL;
const STEP_ROOM: u64 = STEP - TAIL;
/// Two of these leave 1 MiB of a large buffer, and none fits a smaller one.
const HALF: u64 = (ROOM - MIB) / 2;
/// One of these leaves so little of a smaller buffer that the next is due in RAM too.
const MOST_OF_A_STEP: u64 = STEP_ROOM - 4 * MIB;
const _: () = assert!(HALF > STEP_ROOM);
/// The bytes of a buffer made for one piece of `len` bytes, if that is more than the least one.
fn made_for(len: u64) -> u64 {
    (len + TAIL).next_multiple_of(MIB)
}

fn slot(n: u64) -> u64 {
    PIECES.at + n * LARGE
}

type Released = std::sync::Arc<std::sync::Mutex<Vec<BufferId>>>;

/// The body runs in a child process with the pieces' range open over a card that refuses `refuses`; `share` as on a card with little memory.
fn alone(name: &str, share: &str, refuses: Vec<u64>, body: impl FnOnce(&Released)) {
    let full = format!("draw::linux::pieces_tests::{name}");
    let key = format!("VSV_TEST_{}", name.to_uppercase());
    if !crate::test_child::run_in_isolated_child_with(&key, &full, |c| {
        c.env("VSV_ALIAS_SHARE", share);
    }) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.refuses_at) = (true, refuses);
    let released = backend.released.clone();
    crate::backend::install_backend(Box::new(backend));
    open_for_test(PIECES.at, PIECES.len / LARGE);
    idle();
    body(&released);
}

fn released(r: &Released) -> Vec<BufferId> {
    r.lock().unwrap().clone()
}

#[test]
fn a_piece_is_on_the_card_at_the_address_the_title_has() {
    alone("a_piece_is_on_the_card_at_the_address_the_title_has", "0", vec![], |_| {
        assert_eq!(counts(), ([1, 0], [1, 1, 0, 0], [0, 0]), "one is there before any is asked for");
        let (a, b) = (piece(1, 100).unwrap(), piece(2, 5 * MIB).unwrap());
        assert_eq!((a, b), (slot(0), slot(0) + 256));
        let copy = crate::shadow::find(b + 64, 4).expect("answered from the pieces");
        assert_eq!((copy.gpu(b + 64), copy.offset(b + 64), copy.buffer), (b + 64, 256 + 64, BufferId::from_parts(PIECES_SLOT, 1)));
        // Past the last place a piece may take the buffer goes on, for reads rounded up.
        assert_eq!(copy.left(slot(0) + LARGE - TAIL), TAIL);
        // Over half a large buffer: its own, with the same room behind it.
        let own = piece(3, 128 * MIB + 1).unwrap();
        assert_eq!(own, slot(1));
        assert_eq!(crate::shadow::find(own, 4).unwrap().left(own), (128 * MIB + 1 + TAIL).next_multiple_of(1 << 16));
        assert_eq!(counts().0, [1, 1]);
    });
}

#[test]
fn the_furthest_read_from_the_last_byte_of_any_buffer_stays_on_the_card() {
    for (share, name) in [("0", "VSV_TEST_TAIL_CARD"), ("1", "VSV_TEST_TAIL_RAM")] {
        let other = if share == "0" { "VSV_TEST_TAIL_RAM" } else { "VSV_TEST_TAIL_CARD" };
        if std::env::var_os(other).is_some() || !crate::test_child::run_in_isolated_child_with(name, "draw::linux::pieces_tests::the_furthest_read_from_the_last_byte_of_any_buffer_stays_on_the_card", |c| {
            c.env("VSV_ALIAS_SHARE", share);
        }) {
            continue;
        }
        let mut backend = MockDrawBackend::new();
        backend.makes_fixed = true;
        crate::backend::install_backend(Box::new(backend));
        open_for_test(PIECES.at, PIECES.len / LARGE);
        idle();
        let whole = |address: u64, len: u64| {
            let last = address + len - 1;
            assert_eq!(card_of(last, FURTHEST_READ), CardAt::Final(last), "{address:#x}");
        };
        // Four large buffers of two halves each, to their last byte; then one of the smaller ones, and one of a piece's own.
        for n in 0..4 {
            assert_eq!([2 * n, 2 * n + 1].map(|object| piece(object, ROOM / 2)), [Some(slot(n as u64)), Some(slot(n as u64) + ROOM / 2)]);
            whole(slot(n as u64) + ROOM / 2, ROOM / 2);
            idle();
        }
        assert_eq!(piece(8, STEP_ROOM), Some(slot(4)));
        whole(slot(4), STEP_ROOM);
        assert_eq!(card_of(slot(4) + STEP, 1), CardAt::NotMoved(HeapName::Pieces), "a smaller one");
        idle();
        let own = piece(9, 129 * MIB).unwrap();
        whole(own, 129 * MIB);
        assert_eq!(in_ram().0.is_empty(), share == "0");
        return;
    }
}

#[test]
fn smaller_buffers_on_the_card_do_not_ask_for_more_of_them() {
    alone("smaller_buffers_on_the_card_do_not_ask_for_more_of_them", "0", vec![], |_| {
        for n in 0..8 {
            piece(n, HALF).unwrap();
        }
        idle();
        let there = counts().0;
        assert_eq!((there, card_of(slot(4) + STEP, 1)), ([5, 0], CardAt::NotMoved(HeapName::Pieces)), "the fifth is a smaller one");
        for n in 8..20 {
            piece(n, 256).unwrap();
            idle();
        }
        assert_eq!(counts().0, there);
    });
}

#[test]
fn the_next_buffer_is_made_ahead_once_and_nobody_waits() {
    alone("the_next_buffer_is_made_ahead_once_and_nobody_waits", "0", vec![], |_| {
        let fit = (ROOM / (32 * MIB)) as usize;
        for n in 0..fit {
            piece(n, 32 * MIB).unwrap();
        }
        idle();
        assert_eq!(counts(), ([2, 0], [2, 2, 0, 0], [0, 0]), "less than 32 MiB are left in the first");
        for n in fit..2 * fit - 1 {
            piece(n, 32 * MIB).unwrap();
        }
        idle();
        assert_eq!(counts(), ([2, 0], [2, 2, 0, 0], [0, 0]), "the second has room: none more is asked for");
    });
}

#[test]
fn a_slot_is_used_again_only_after_the_lists_that_may_name_it() {
    alone("a_slot_is_used_again_only_after_the_lists_that_may_name_it", "0", vec![], |gone| {
        let own = piece(1, 200 * MIB).unwrap();
        assert_eq!(own, slot(1));
        let mut list = crate::reclaim::Live::default();
        list.begin();
        release(own);
        settle();
        assert!(crate::shadow::find(own, 4).is_some(), "a packet of the list may still name it");
        assert!(released(gone).is_empty(), "or its commands read it");
        assert_eq!(resting(), (1, 200 * MIB, 0));
        assert_eq!(piece(2, 200 * MIB).unwrap(), slot(2), "the card still has the first slot's addresses");
        list.end();
        let mut later = crate::reclaim::Live::default();
        later.begin();
        settle();
        assert_eq!(resting(), (0, 0, 0));
        assert!(crate::shadow::find(own, 4).is_none(), "no later list finds it");
        assert_eq!(card_of(own, 4), CardAt::NotMoved(HeapName::Pieces), "nor a new record");
        later.end();
        crate::frame::reap();
        crate::reclaim::shutdown_drop_worker();
        assert_eq!(released(gone), [BufferId::from_parts(PIECES_SLOT + 1, 1)]);
        assert_eq!(piece(3, 200 * MIB).unwrap(), slot(1));
    });
}

#[test]
fn one_empty_buffer_stays_and_the_second_goes() {
    alone("one_empty_buffer_stays_and_the_second_goes", "0", vec![], |gone| {
        let pieces: Vec<u64> = (0..4).map(|n| piece(n, HALF).unwrap()).collect();
        idle();
        assert_eq!((pieces[2], counts().0), (slot(1), [3, 0]));
        for &p in &pieces[2..] {
            release(p);
        }
        settle();
        crate::frame::reap();
        assert_eq!(counts().0, [2, 0], "slot 1 and the one made ahead were empty");
        assert_eq!(piece(9, HALF).unwrap(), slot(1), "the lower one stayed");
        crate::reclaim::shutdown_drop_worker();
        assert_eq!(released(gone), [BufferId::from_parts(PIECES_SLOT + 2, 1)]);
    });
}

#[test]
fn a_buffer_that_goes_waits_for_the_records_and_its_addresses_are_nobodys_meanwhile() {
    alone("a_buffer_that_goes_waits_for_the_records_and_its_addresses_are_nobodys_meanwhile", "0", vec![], |gone| {
        let rig = crate::descriptor::cardrec::test_rig::Rig::new().installed();
        let own = piece(1, 200 * MIB).unwrap();
        assert_eq!((own, going()), (slot(1), 0));
        release(own);
        settle();
        assert_eq!(card_of(own, 4), CardAt::NotMoved(HeapName::Pieces), "no new record finds it");
        crate::frame::reap();
        crate::reclaim::shutdown_drop_worker();
        assert!(released(gone).is_empty() && going() != 0, "no list is open, but a record may name it");
        assert_eq!(piece(2, 200 * MIB).unwrap(), slot(2), "the driver is not asked for addresses it has given out");
        for _ in 0..2 {
            assert!(released(gone).is_empty());
            rig.submit();
            crate::frame::reap();
        }
        assert_eq!((released(gone), going()), (vec![BufferId::from_parts(PIECES_SLOT + 1, 1)], 0));
        assert_eq!(piece(3, 200 * MIB).unwrap(), slot(1));
    });
}

#[test]
fn a_refused_slot_is_skipped_and_counted() {
    alone("a_refused_slot_is_skipped_and_counted", "0", vec![slot(0), slot(2)], |_| {
        assert_eq!((piece(1, 64).unwrap(), counts().2), (slot(1), [0, 1]));
        assert_eq!((piece(2, 200 * MIB).unwrap(), counts().2), (slot(3), [0, 2]));
        assert_eq!(crate::fixed::Heap::Pieces.elsewhere().get(), 0, "nothing lies at another address");
    });
}

#[test]
fn a_driver_that_refuses_all_slots_still_serves_pieces() {
    let all = (0..PIECES.len / LARGE).map(slot).collect();
    alone("a_driver_that_refuses_all_slots_still_serves_pieces", "0", all, |_| {
        let p = piece(1, 64).unwrap();
        assert_eq!((p, counts().2), (slot(2), [0, 2]), "after the third no more slots are tried");
        assert_eq!(crate::shadow::find(p, 4).unwrap().gpu(p), 0xDEAD_0000_0000, "through the buffer, where the card has it");
        assert_eq!(card_of(p + 8, 4), CardAt::Copy(0xDEAD_0000_0008));
        assert_eq!((piece(2, 200 * MIB).unwrap(), counts().2), (slot(3), [0, 2]));
        assert_eq!(crate::fixed::Heap::Pieces.elsewhere().get(), 2);
    });
}

type Asked = std::sync::Mutex<Vec<(u64, MemoryKind)>>;

/// [`alone`] on a card with no memory left, so that every buffer is asked for in RAM behind it: RAM there is if `ram`, at the addresses not in `refuses`; a refusal is an error if `by_error`, else memory elsewhere.
/// The body begins when the buffer the opening asks the thread for is made or given up, so that who asks first is not a race.
fn alone_in_ram(name: &str, by_error: bool, refuses: Vec<u64>, ram: bool, body: impl FnOnce(&Asked)) {
    let full = format!("draw::linux::pieces_tests::{name}");
    if !crate::test_child::run_in_isolated_child_with(&format!("VSV_TEST_{}", name.to_uppercase()), &full, |c| {
        c.env("VSV_ALIAS_SHARE", "0");
    }) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.refuses_by_error, backend.refuses_at, backend.room) = (true, by_error, refuses, (0.into(), ram));
    let asked = backend.asked.clone();
    crate::backend::install_backend(Box::new(backend));
    open_for_test(PIECES.at, PIECES.len / LARGE);
    idle();
    body(&asked);
}

/// The addresses asked for in RAM since the last call; the card is asked again only after a while, which a held process may pass.
fn in_ram_asked(asked: &Asked) -> Vec<u64> {
    std::mem::take(&mut *asked.lock().unwrap()).into_iter().filter(|(_, kind)| *kind == MemoryKind::Shared).map(|(at, _)| at).collect()
}

/// The large buffer of the opening and then an own buffer, the first address of each refused in RAM.
fn the_next_address_is_tried(asked: &Asked) {
    assert_eq!(*asked.lock().unwrap(), [(slot(0), MemoryKind::Card), (slot(0), MemoryKind::Shared), (slot(1), MemoryKind::Shared)]);
    assert_eq!(counts().2[1], 1, "counted once");
    in_ram_asked(asked);
    assert_eq!(piece(1, 200 * MIB), Some(slot(3)));
    idle();
    assert_eq!(in_ram_asked(asked), [slot(2), slot(3)]);
    assert_eq!(counts().2[1], 2, "counted once each");
    assert_eq!(crate::fixed::Heap::Pieces.elsewhere().get(), 0, "nothing lies at another address");
}

#[test]
fn ram_that_lies_elsewhere_is_asked_for_at_the_next_address() {
    alone_in_ram("ram_that_lies_elsewhere_is_asked_for_at_the_next_address", false, vec![slot(0), slot(2)], true, the_next_address_is_tried);
}

#[test]
fn ram_refused_by_an_error_is_asked_for_at_the_next_address() {
    alone_in_ram("ram_refused_by_an_error_is_asked_for_at_the_next_address", true, vec![slot(0), slot(2)], true, the_next_address_is_tried);
}

#[test]
fn ram_refused_everywhere_by_an_error_ends_after_three_addresses_and_then_after_one() {
    let all = (0..PIECES.len / LARGE).map(slot).collect();
    alone_in_ram("ram_refused_everywhere_by_an_error_ends_after_three_addresses_and_then_after_one", true, all, true, |asked| {
        assert_eq!(in_ram_asked(asked), [slot(0), slot(1), slot(2)]);
        let ask = |object| {
            assert_eq!(piece(object, 200 * MIB), None, "served from title memory");
            in_ram_asked(asked)
        };
        assert_eq!([ask(1), ask(2), ask(3)], [[slot(2)], [slot(2)], [slot(2)]], "and no slot is used up by it");
        assert_eq!(counts().2, [0, 2]);
        assert_eq!(crate::fixed::Heap::Pieces.elsewhere().get(), 0);
    });
}

#[test]
fn an_error_that_is_no_refused_address_ends_the_making_at_once() {
    alone_in_ram("an_error_that_is_no_refused_address_ends_the_making_at_once", true, vec![], false, |asked| {
        assert_eq!(*asked.lock().unwrap(), [(slot(0), MemoryKind::Card), (slot(0), MemoryKind::Shared)]);
        in_ram_asked(asked);
        assert_eq!(piece(1, 200 * MIB), None);
        assert_eq!(in_ram_asked(asked), [slot(0)]);
        assert_eq!(counts().2, [0, 0]);
    });
}

#[test]
fn a_small_card_has_four_large_buffers_and_ram_after_that() {
    alone("a_small_card_has_four_large_buffers_and_ram_after_that", "1", vec![], |_| {
        for n in 0..8 {
            assert!(piece(n, HALF).is_some(), "{n}");
        }
        idle();
        assert_eq!((counts().0, in_ram().0), ([5, 0], vec![(4, STEP)]), "the system says nothing of the card's room, so it has none");
        // SAFETY: the mock's memory for that buffer.
        let bytes = unsafe { std::slice::from_raw_parts(slot(4) as *const u8, STEP as usize) };
        assert!([0, STEP / 2, STEP - 4096].iter().all(|&from| bytes[from as usize..][..4096] == [0; 4096]), "whatever the RAM held before");
        // Bigger than the one there: one it fits in.
        let big = piece(8, HALF).unwrap();
        assert_eq!((big, in_ram()), (slot(5), (vec![(4, STEP), (5, made_for(HALF))], STEP + made_for(HALF))));
        assert_eq!(crate::shadow::find(big, 4).unwrap().gpu(big), big, "at the address the title has");
        assert_eq!(card_of(big + 8, 4), CardAt::Final(big + 8));
        assert_eq!(piece(9, MIB / 2).unwrap(), slot(0) + 2 * HALF, "what still fits on the card goes there");
        release(slot(2));
        settle();
        assert_eq!(piece(10, 100 * MIB).unwrap(), slot(2), "room on the card first");
        assert_eq!(counts().2, [2, 0], "both counted");
    });
}

#[test]
fn what_is_in_ram_goes_when_the_card_has_room_again() {
    alone("what_is_in_ram_goes_when_the_card_has_room_again", "1", vec![], |gone| {
        for n in 0..8 {
            piece(n, HALF).unwrap();
        }
        idle();
        // The thread drops a request that comes while it makes, so the second piece waits for the first one's.
        let pieces = [8, 9].map(|object| {
            let at = piece(object, MOST_OF_A_STEP).unwrap();
            idle();
            at
        });
        assert_eq!(pieces, [slot(4), slot(5)]);
        assert_eq!(in_ram().0.len(), 3, "one is made ahead");
        release(pieces[1]);
        settle();
        assert_eq!(in_ram().0.len(), 2, "one empty one stays while the card is full");
        release(slot(3));
        settle();
        release(pieces[0]);
        settle();
        assert!(in_ram().0.len() < 2);
        settle();
        crate::frame::reap();
        crate::reclaim::shutdown_drop_worker();
        assert!(released(gone).len() >= 2);
    });
}

/// A card of any size that has no memory left for one buffer more.
#[test]
fn a_card_that_refuses_memory_gets_the_geometry_from_ram() {
    let name = "a_card_that_refuses_memory_gets_the_geometry_from_ram";
    for (ram, key) in [(true, "VSV_TEST_PIECE_RAM"), (false, "VSV_TEST_PIECE_NO_RAM")] {
        let other = if ram { "VSV_TEST_PIECE_NO_RAM" } else { "VSV_TEST_PIECE_RAM" };
        if std::env::var_os(other).is_some() || !crate::test_child::run_in_isolated_child_with(key, &format!("draw::linux::pieces_tests::{name}"), |c| {
            c.env("VSV_ALIAS_SHARE", "0");
        }) {
            continue;
        }
        let mut backend = MockDrawBackend::new();
        (backend.makes_fixed, backend.room) = (true, (1.into(), ram));
        crate::backend::install_backend(Box::new(backend));
        open_for_test(PIECES.at, PIECES.len / LARGE);
        idle();
        // The first the card is asked for and refuses.
        let own = piece(4, 200 * MIB);
        assert_eq!([piece(1, HALF), piece(2, HALF)], [Some(slot(0)), Some(slot(0) + HALF)]);
        idle();
        let third = piece(3, 10 * MIB);
        if ram {
            assert_eq!((own, third), (Some(slot(1)), Some(slot(2))));
            assert_eq!(in_ram(), (vec![(1, made_for(200 * MIB)), (2, STEP)], made_for(200 * MIB) + STEP));
        } else {
            assert_eq!((own, third, in_ram().0), (None, None, vec![]), "served from title memory");
        }
        return;
    }
}

/// `len` bytes of streamed memory, each other than its neighbours' of seven on, and the pieces' range open.
fn arena(len: usize) -> (usize, &'static mut [u8]) {
    open_for_test(PIECES.at, PIECES.len / LARGE);
    let arena = crate::test_pages::map(0, len, crate::test_pages::Access::Write) as usize;
    crate::pager::open(arena, len);
    crate::titleviews::title_memory_view(arena, len, 1, 0);
    crate::pager::committed_for_test(arena, len);
    // SAFETY: the memory just mapped.
    let title = unsafe { std::slice::from_raw_parts_mut(arena as *mut u8, len) };
    title.iter_mut().enumerate().for_each(|(i, b)| *b = (i / 7) as u8);
    (arena, title)
}

/// No memory left anywhere, and one piece released: its space goes to the next as soon as the card is done, and until then a buffer is served from title memory.
#[test]
fn a_piece_with_no_room_while_released_space_waits_is_served_from_title_memory() {
    let name = "a_piece_with_no_room_while_released_space_waits_is_served_from_title_memory";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PIECE_WAITS", &format!("draw::linux::pieces_tests::{name}"), |c| {
        c.env("VSV_ALIAS_SHARE", "0");
    }) {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.makes_buffers, backend.room) = (true, true, (4.into(), false));
    let batches = backend.batches.clone();
    crate::backend::install_backend(Box::new(backend));
    const LEN: usize = 2 * MIB as usize;
    let (arena, title) = arena(4 * MIB as usize);
    let first = arena + 0x10_0000;
    let make = || crate::pieces::make(0x71, 0, first, LEN, 1);
    for n in 0..8 {
        assert!(piece(n, HALF).is_some(), "{n}");
    }
    idle();
    let mut list = crate::reclaim::Live::default();
    list.begin();
    batches[0].store(1, Relaxed);
    release(slot(2));
    assert_eq!((make(), counts().2[0], resting()), (None, 0, (1, HALF, 1)), "refused and counted, as space rests");

    // The title's object keeps the address of its memory then.
    let copy = crate::shadow::find(first as u64, LEN as u64).expect("a copy of title memory");
    assert!(copy.take_exact(&[(first, first + LEN)]).is_ok());
    // SAFETY: a buffer the mock keeps, of the copy's bytes.
    let shown = unsafe { std::slice::from_raw_parts(crate::backend::backend().unwrap().buffer_mapped_ptr(copy.buffer).unwrap().add(copy.offset(first as u64) as usize), LEN) };
    assert!(shown == &title[0x10_0000..0x10_0000 + LEN]);

    list.end();
    assert_eq!((make(), resting()), (None, (1, HALF, 2)), "a batch of then is still on the card");
    batches[1].store(1, Relaxed);
    assert_eq!((make(), resting()), (Some(slot(2)), (0, 0, 2)), "nobody else looked at the card since");
    assert_eq!(counts().0, [4, 0]);
}

/// As the title makes, fills and ends a streamed buffer: `pieces::make` in its creation, the copies with the next submission, `pieces::ended` at its release.
#[test]
fn a_streamed_buffers_bytes_go_to_its_own_address_on_the_card() {
    let name = "a_streamed_buffers_bytes_go_to_its_own_address_on_the_card";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PIECE_MADE", &format!("draw::linux::pieces_tests::{name}"), |c| {
        c.env("VSV_ALIAS_SHARE", "0");
    }) {
        return;
    }
    use crate::host::submitted_for_test;
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.makes_buffers) = (true, true);
    crate::backend::install_backend(Box::new(backend));
    let len = 4 * MIB as usize;
    let (arena, title) = arena(len);

    let (first, second) = (0x10_0000, 0x20_0000);
    let a = crate::pieces::make(0x71, 0, arena + first, 1000, 1).expect("a piece");
    let b = crate::pieces::make(0x72, 0, arena + second, 300, 1).expect("a piece");
    assert_eq!((a, b), (slot(0), slot(0) + 1024), "the addresses the title gives the card");
    assert_eq!(crate::pieces::make(0x73, 0, arena + len, 16, 1), None, "memory of no streamed buffer");
    let copies = crate::pieces::take();
    let backend = crate::backend::backend().unwrap();
    let sent = |c: &crate::host::CopyUp| {
        // SAFETY: upload memory the mock keeps.
        unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(c.from.id()).unwrap().add(c.offset as usize), c.len as usize) }
    };
    let large = BufferId::from_parts(PIECES_SLOT, 1);
    assert_eq!(copies.iter().map(|c| (c.to, PIECES.at + c.at, c.len)).collect::<Vec<_>>(), [(large, a, 1000), (large, b, 300)]);
    assert!(sent(&copies[0]) == &title[first..first + 1000] && sent(&copies[1]) == &title[second..second + 300]);

    // The records' question, and the bind's of today: the same place.
    for (at, len) in [(a, 1000), (b + 256, 44), (slot(0) + LARGE - 16, 16)] {
        assert_eq!(card_of(at, len), CardAt::Final(at));
        assert_eq!(crate::shadow::find(at, len).unwrap().gpu(at), at);
    }
    let nowhere = CardAt::NotMoved(HeapName::Pieces);
    assert_eq!((card_of(slot(0) + LARGE - 16, 17), card_of(slot(5), 4)), (nowhere, nowhere), "past the buffer, and in none");

    // Ended while submission 1, whose lists may read it, is on the card.
    submitted_for_test(1, false);
    crate::pieces::ended(0x71, arena + first);
    assert!(crate::pieces::take().is_empty());
    let c = crate::pieces::make(0x74, 0, arena + first, 1000, 1).unwrap();
    assert_eq!(c, slot(0) + 1536, "its place is not given again yet");
    submitted_for_test(1, true);
    assert_eq!(crate::pieces::take().len(), 1);
    assert_eq!(crate::pieces::make(0x75, 0, arena + first, 1000, 1), Some(a), "and is once the card is done");
}

/// The bytes a copy brings.
fn brought(copy: &crate::host::CopyUp) -> &[u8] {
    // SAFETY: upload memory the mock keeps.
    unsafe { std::slice::from_raw_parts(crate::backend::backend().unwrap().buffer_mapped_ptr(copy.from.id()).unwrap().add(copy.offset as usize), copy.len as usize) }
}

#[test]
fn the_copies_of_a_piece_go_with_its_space() {
    let name = "the_copies_of_a_piece_go_with_its_space";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PIECE_COPIES", &format!("draw::linux::pieces_tests::{name}"), |c| {
        c.env("VSV_ALIAS_SHARE", "0");
    }) {
        return;
    }
    use crate::host::submitted_for_test;
    use crate::pieces::{ended, make, take};
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.makes_buffers) = (true, true);
    crate::backend::install_backend(Box::new(backend));
    const BIG: usize = 129 * MIB as usize;
    let (arena, title) = arena(BIG + 4 * MIB as usize);
    let (first, second) = (BIG, BIG + 0x10_0000);
    let places = |copies: &[crate::host::CopyUp]| copies.iter().map(|c| (c.to, c.at, c.len)).collect::<Vec<_>>();
    let large = BufferId::from_parts(PIECES_SLOT, 1);

    // A buffer of its own, ended before any submission took its bytes: the next making drops it.
    assert_eq!(make(1, 0, arena, BIG, 1), Some(slot(1)));
    let stays = make(2, 0, arena + first, 1000, 1).expect("a piece");
    ended(1, arena);
    let next = make(3, 0, arena + second, 1000, 1).expect("a piece");
    assert!(crate::shadow::find(slot(1), 4).is_none(), "the buffer is gone");
    assert_eq!(places(&take()), [(large, stays - slot(0), 1000), (large, next - slot(0), 1000)], "no copy names it");

    // The same in a large buffer: the next piece there gets its own bytes alone.
    let old = make(4, 0, arena + first, 1000, 1).expect("a piece");
    ended(4, arena + first);
    assert_eq!(make(5, 0, arena + second, 1000, 1), Some(old));
    let copies = take();
    assert_eq!(places(&copies), [(large, old - slot(0), 1000)]);
    assert!(brought(&copies[0]) == &title[second..second + 1000]);

    // A list of before still reads the piece: its bytes go up, and the space rests until that copy is off the card.
    let mut list = crate::reclaim::Live::default();
    list.begin();
    let old = make(6, 0, arena + first, 1000, 1).expect("a piece");
    ended(6, arena + first);
    submitted_for_test(1, false);
    let copies = take();
    assert_eq!(places(&copies), [(large, old - slot(0), 1000)]);
    list.end();
    assert_ne!(make(7, 0, arena + second, 1000, 1), Some(old), "submission 1 copies there");
    submitted_for_test(1, true);
    assert_eq!(make(8, 0, arena + second, 1000, 1), Some(old));
}

/// The title's `Map` of the buffer object `this`: the memory it gets.
fn mapped(this: crate::object::This) -> u64 {
    use crate::object::This;
    // SAFETY: a resource of ours; slot 8 of its table maps it.
    let map: extern "win64" fn(This, u32, *const std::ffi::c_void, *mut *mut u8) -> i32 = unsafe { std::mem::transmute(*(*this.cast::<*const *const ()>()).add(8)) };
    let mut at = std::ptr::null_mut();
    assert_eq!(map(this, 0, std::ptr::null(), &raw mut at), crate::object::S_OK);
    at as u64
}

#[test]
fn a_read_at_a_piece_that_is_no_more_is_counted_and_gives_no_bytes() {
    let name = "a_read_at_a_piece_that_is_no_more_is_counted_and_gives_no_bytes";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PIECE_READ", &format!("draw::linux::pieces_tests::{name}"), |c| {
        c.env("VSV_ALIAS_SHARE", "0");
    }) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.makes_buffers) = (true, true);
    crate::backend::install_backend(Box::new(backend));
    let (arena, title) = arena(4 * MIB as usize);
    let at = 0x10_0000;
    // Packed indices: one block record, whose indices begin at most 40 bytes in, and two triangles.
    let words = [1u32, 2, 0, 0, 20, 0, 0];
    title[at..at + 28].copy_from_slice(words.map(u32::to_le_bytes).as_flattened());
    let memory = (arena + at) as u64;
    let p = crate::pieces::make(0x71, 0, arena + at, 1000, 4).expect("a piece");
    let object = crate::resource::test_buffer_at(p, 1000);
    let length = 12 + 16 + 4 * 2 + 2 * 20 + 256 + 4;
    assert_eq!((crate::bvh::packed_indices(memory), crate::bvh::packed_indices(p)), (Some(length), Some(length)));
    assert_eq!((mapped(object), reads_with_no_piece()), (memory, 0));

    // A constant view off 16 bytes: its bytes are on the card only, whether the piece lives or not.
    use crate::descriptor::host::{constant_counts, copy_constants};
    let mut bytes = [7u8; 24];
    crate::test_pages::faults_are_handled();
    assert!(copy_constants(memory, 24, &mut bytes));
    assert_eq!((&bytes[..], constant_counts()), (&title[at..at + 24], [1, 0]));
    assert!(!copy_constants(p + 8, 24, &mut bytes));
    assert_eq!(constant_counts(), [1, 1], "not said to be copied");

    crate::pieces::ended(0x71, arena + at);
    assert_eq!((crate::bvh::packed_indices(p), reads_with_no_piece()), (None, 1));
    assert_eq!((mapped(object), reads_with_no_piece()), (p, 2), "what the title got before it was counted");
}
