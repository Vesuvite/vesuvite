//! Pieces of streamed geometry (`crate::pieces`) that the title releases while its lists name them: each list reads its own piece, however late it runs or is sent.

use std::sync::mpsc;
use std::time::Duration;

use vesuvite_gpu_abi::address_map::PIECES;

use super::*;
use crate::host::submitted_for_test;
use crate::pieces::buffers_for_test::{idle, memory_of, open_for_test, piece};
use crate::pieces::stale_binds;

const LIMIT: Duration = Duration::from_secs(60);
const KIB: u64 = 1 << 10;

/// The title's two ways to let a piece go.
#[derive(Clone, Copy, Debug)]
enum How {
    /// Its buffer object ends.
    Ended,
    /// The pager takes the memory back, under its lock.
    Released,
}

impl How {
    fn lets_go(self, object: usize) {
        match self {
            Self::Ended => crate::pieces::ended(object, memory_of(object)),
            Self::Released => crate::pager::tests::under_the_lock(|| crate::pieces::released(memory_of(object), 16)),
        }
    }
}

/// How far the list that names the piece is at the release; it was made before in each case.
#[derive(Clone, Copy, Debug, PartialEq)]
enum At {
    /// Its packet names the piece only after the release.
    NamesLater,
    HoldsPackets,
    /// Closed, and its packets have run.
    Ran,
    /// Taken by a submission that has begun.
    Sent,
}

/// The backend, in a child without list workers and in one with eight.
fn alone(name: &str) -> Option<(Log, Title)> {
    let log = ["0", "8"].iter().find_map(|workers| {
        isolated_with(&format!("pieces::{name}"), |child| {
            child.env("VSV_LIST_WORKERS", workers).env("VSV_ALIAS_SHARE", "0");
        })
    })?;
    let title = Title::new();
    open_for_test(PIECES.at, 16);
    idle();
    Some((log, title))
}

fn cmd(list: &TitleList) -> CmdListHandle {
    list.work().lock().host_list().expect("a host list").unnamed()
}

/// Whether a list at `at` reads the piece of `len` bytes it names, though the title lets that go and makes others; `object` is the first of eight for the pieces' buffers.
fn reads_its_own(log: Log, title: Title, how: How, at: At, len: u64, object: usize) {
    let case = format!("{how:?}, {at:?}, {len:#x}");
    let old = piece(object, len).expect("a piece");
    let source = crate::resource::test_buffer_at(old, 4 * KIB);
    let list = TitleList::new();
    let names = || copy_buffer_region(list.0, title.buffers[0], 0, source, 0, 64);
    let mut others = 1..8;
    let mut next = || piece(object + others.next().expect("an object"), len).expect("a piece");
    let said = {
        let [from, to] = [old, title.address(0)].map(|at| crate::shadow::find(at, 64).expect("a copy"));
        format!("copy_buffer_region {:?}", (to.buffer, 0u64, from.buffer, from.offset(old), 64u64))
    };

    if at != At::NamesLater {
        names();
    }
    if matches!(at, At::Ran | At::Sent) {
        list.close();
        assert!(pending().is_none());
    }
    let commands = cmd(&list);
    let send = || {
        let submission = crate::host::started() + 1;
        submitted_for_test(submission, false);
        (submission, detach(&[list.0]))
    };
    let sent = (at == At::Sent).then(send);
    how.lets_go(object);
    assert_eq!(crate::pieces::system(old), None, "{case}: the title's no longer");
    assert_ne!(next(), old, "{case}: at the release");
    if at == At::NamesLater {
        names();
    }
    if matches!(at, At::NamesLater | At::HoldsPackets) {
        assert!(pending().is_some());
        list.close();
    }
    assert!(log.take(commands).contains(&said), "{case}: the list copies from its own piece");
    assert_ne!(next(), old, "{case}: it has run");
    let (submission, taken) = sent.unwrap_or_else(send);
    assert_ne!(next(), old, "{case}: it is on the card");
    submitted_for_test(submission, true);
    drop(taken);
    crate::frame::reap();
    assert_eq!(next(), old, "{case}: it is done");
}

#[test]
fn a_list_reads_its_own_piece_until_the_card_is_done_with_it() {
    let Some((log, title)) = alone("a_list_reads_its_own_piece_until_the_card_is_done_with_it") else { return };
    let mut object = 0;
    // One in a large buffer, and one with a buffer of its own.
    for len in [64 * KIB, 200 << 20] {
        for how in [How::Ended, How::Released] {
            for at in [At::NamesLater, At::HoldsPackets, At::Ran, At::Sent] {
                reads_its_own(log, title, how, at, len, object);
                for used in object + 1..object + 8 {
                    crate::pieces::ended(used, memory_of(used));
                }
                object += 8;
            }
        }
    }
}

#[test]
fn a_list_reset_unsent_lets_the_space_go() {
    let Some((_, title)) = alone("a_list_reset_unsent_lets_the_space_go") else { return };
    let old = piece(0, 64 * KIB).expect("a piece");
    let list = TitleList::new();
    copy_buffer_region(list.0, title.buffers[0], 0, crate::resource::test_buffer_at(old, 4 * KIB), 0, 64);
    list.close();
    How::Ended.lets_go(0);
    assert_ne!(piece(1, 64 * KIB), Some(old));
    list.reset();
    assert_eq!(piece(2, 64 * KIB), Some(old), "only a list reset after the release is left");
}

#[test]
fn with_no_list_and_nothing_sent_the_space_is_free_at_once() {
    if alone("with_no_list_and_nothing_sent_the_space_is_free_at_once").is_none() {
        return;
    }
    for how in [How::Ended, How::Released] {
        let old = piece(0, 64 * KIB).expect("a piece");
        how.lets_go(0);
        assert_eq!(piece(1, 64 * KIB), Some(old), "{how:?}");
        How::Ended.lets_go(1);
    }
}

#[test]
fn the_pager_lets_pieces_go_under_its_lock_while_lists_that_write_them_run() {
    let Some((_, title)) = alone("the_pager_lets_pieces_go_under_its_lock_while_lists_that_write_them_run") else { return };
    const ROUNDS: usize = 300;
    const PIECES_EACH: usize = 6;
    let (tell, told) = mpsc::channel::<usize>();
    let (done, both) = mpsc::channel();
    let releases = done.clone();
    std::thread::spawn(move || {
        for object in told {
            How::Released.lets_go(object);
        }
        releases.send(()).unwrap();
    });
    let from = title.buffers[1] as usize;
    std::thread::spawn(move || {
        let list = TitleList::new();
        for round in 0..ROUNDS {
            for object in round * PIECES_EACH..(round + 1) * PIECES_EACH {
                let at = piece(object, 4 * KIB).expect("a piece");
                // A write into a piece takes the pieces' lock as it runs.
                copy_buffer_region(list.0, crate::resource::test_buffer_at(at, 4 * KIB), 0, from as This, 0, 64);
                tell.send(object).unwrap();
            }
            list.close();
            list.reset();
        }
        drop(tell);
        done.send(()).unwrap();
    });
    for _ in 0..2 {
        both.recv_timeout(LIMIT).expect("no thread waits for another for good");
    }
}

/// A copy of 64 bytes out of the piece at `at`, recorded into `list`.
fn copies_from(list: &TitleList, title: &Title, at: u64) {
    copy_buffer_region(list.0, title.buffers[0], 0, crate::resource::test_buffer_at(at, 4 * KIB), 0, 64);
}

#[test]
fn a_bind_of_a_piece_let_go_before_the_lists_reset_is_counted() {
    let Some((_, title)) = alone("a_bind_of_a_piece_let_go_before_the_lists_reset_is_counted") else { return };
    // As much as spans several words of the units' bits, and starts inside one.
    let _before = piece(0, 3 * KIB).expect("a piece");
    let old = piece(1, 40 * KIB).expect("a piece");
    let behind = piece(2, KIB).expect("a piece");
    let (older, newer) = (TitleList::new(), TitleList::new());
    let binds = |list: &TitleList, at: u64| {
        let before = stale_binds();
        copies_from(list, &title, at);
        settle(list.0);
        let now = stale_binds();
        [now[0] - before[0], now[1] - before[1]]
    };
    copies_from(&older, &title, old);
    How::Released.lets_go(1);
    newer.reset();
    assert_eq!(binds(&older, old + 4 * KIB), [0, 0], "it rests for the lists of before, both packets");
    assert_eq!((binds(&newer, old + 36 * KIB), binds(&newer, old)), ([1, 0], [1, 0]));
    assert_eq!((binds(&newer, old - KIB), binds(&newer, behind)), ([0, 0], [0, 0]), "the pieces beside it live");
    older.reset();
    crate::pieces::buffers_for_test::settle();
    assert_eq!(binds(&newer, old), [0, 1]);
    assert_eq!(piece(3, 40 * KIB), Some(old));
    assert_eq!(binds(&newer, old), [0, 0], "another piece's by now, and nobody can tell");
}

#[test]
fn a_root_view_on_records_of_a_piece_let_go_is_counted_and_named_once() {
    use crate::pieces::names_said;
    if alone("a_root_view_on_records_of_a_piece_let_go_is_counted_and_named_once").is_none() {
        return;
    }
    let (old, live) = (piece(0, 4 * KIB).expect("a piece"), piece(1, 4 * KIB).expect("a piece"));
    let (older, newer) = (TitleList::new(), TitleList::new());
    // As a list's packets run: with its recording held.
    let binds = |list: &TitleList, at: u64| {
        let before = stale_binds();
        let rec = list.work().lock();
        assert_eq!(crate::draw::binds_root_view(rec.host_list().expect("a host list"), "a mesh program", at), Some(at), "it reads on, as on the console");
        drop(rec);
        let now = stale_binds();
        [now[0] - before[0], now[1] - before[1]]
    };
    assert_eq!((binds(&newer, old), binds(&newer, live + KIB)), ([0, 0], [0, 0]), "both live");
    How::Released.lets_go(0);
    newer.reset();
    assert_eq!(binds(&older, old), [0, 0], "it rests for the lists of before");
    assert_eq!((binds(&newer, old), binds(&newer, old), binds(&newer, live)), ([1, 0], [1, 0], [0, 0]));
    older.reset();
    crate::pieces::buffers_for_test::settle();
    assert_eq!(binds(&newer, old + KIB), [0, 1]);
    let said = |at| ("a mesh program".to_owned(), 0, at);
    assert_eq!(names_said(), [said(old), said(old + KIB)], "each address once, however often");
}

#[test]
fn the_space_rests_until_the_flight_that_reads_it_is_reaped() {
    let Some((log, title)) = alone("the_space_rests_until_the_flight_that_reads_it_is_reaped") else { return };
    let old = piece(0, 64 * KIB).expect("a piece");
    let list = TitleList::new();
    copies_from(&list, &title, old);
    list.close();
    How::Ended.lets_go(0);
    let host = crate::host::host().expect("a host");
    {
        let now = crate::list::borrow(&[list.0]);
        host.execute(&now.hosts());
    }
    host.reap_in_flight();
    assert_ne!(piece(1, 64 * KIB), Some(old), "the card has the list");
    log.done.store(u64::MAX, std::sync::atomic::Ordering::Release);
    host.reap_in_flight();
    assert_eq!(piece(2, 64 * KIB), Some(old));
}

#[test]
fn the_space_rests_until_both_parts_of_a_cut_list_are_done() {
    let Some((_, title)) = alone("the_space_rests_until_both_parts_of_a_cut_list_are_done") else { return };
    let old = piece(0, 64 * KIB).expect("a piece");
    let list = TitleList::new();
    copies_from(&list, &title, old);
    waits::wait_value(list.0, title.word, 7, 3, 0xFF, 0);
    copies_from(&list, &title, old);
    How::Released.lets_go(0);
    list.close();
    let mut parts = detach_parts(&[list.0]);
    assert_eq!(parts.len(), 2);
    drop(parts.remove(0));
    crate::frame::reap();
    assert_ne!(piece(1, 64 * KIB), Some(old), "the part behind the wait names it too");
    drop(parts);
    crate::frame::reap();
    assert_eq!(piece(2, 64 * KIB), Some(old));
}
