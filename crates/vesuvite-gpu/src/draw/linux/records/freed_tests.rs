//! Lists that pick buffers of the view heap by index where the title freed the view, through records and `crate::slotfree`. Each test alone in its process.

use std::sync::Mutex;

use super::*;
use crate::askwhy::{Ask, Who};
use crate::descriptor::cardrec::shared;
use crate::host::RecordFault;
use crate::titleread::Readout;

/// The slots given back, each with the copies the view heap's records still named then.
static PUSHED: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());

extern "win64" fn push(slot: u64) -> u64 {
    PUSHED.lock().unwrap().push((slot, shared::all().unwrap().buffer_copies_snapshot().refresh_ids.len()));
    0
}

fn pushed() -> Vec<(u64, usize)> {
    PUSHED.lock().unwrap().clone()
}

fn count(name: &str) -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|e| e.name == name).map_or(0, |e| e.count)
}

fn handle(place: u64) -> u64 {
    HELD.at + 32 * place
}

/// With the title's function that takes freed slots back.
fn bench() -> Bench {
    let b = Bench::new();
    crate::slotfree::placed(push as *const () as usize);
    b
}

/// Title buffers of 256 bytes whose copies records name.
fn buffers<const N: usize>(b: &Bench) -> [u64; N] {
    let whole = b.buffer(256 * N, 1);
    *b.rig.card.odd.lock().unwrap() = Some((whole, CardAt::Copy(0x10_0000_0000)));
    std::array::from_fn(|i| {
        let at = whole + 256 * i as u64;
        crate::shadow::register(at as usize, at, 256);
        at
    })
}

fn tell(list: &HostList) {
    crate::descriptor::before_submission(|| vec![list]);
}

/// A list that picks and was told what the heap names now.
fn told(b: &mut Bench) -> HostList {
    let list = b.list();
    b.bind(&list, &picks(1, false));
    tell(&list);
    list
}

fn refreshes(list: &HostList, at: u64) -> bool {
    list.refresh_steps_for_test().iter().any(|step| step.0 as u64 == at)
}

/// Lists that run late, or are recorded after the free, may pick a freed slot by its index until it goes back to the title's pool.
#[test]
fn a_freed_buffer_slot_keeps_its_copy_until_it_goes_back() {
    if !alone("freed::a_freed_buffer_slot_keeps_its_copy_until_it_goes_back") {
        return;
    }
    let mut b = bench();
    let [first, second, next] = buffers(&b);
    show_in_the_heap(false, 500, first);
    show_in_the_heap(false, 501, second);
    drop(told(&mut b));
    crate::slotfree::defer(handle(500));
    crate::slotfree::defer(handle(501));
    assert!([500, 501].map(handle).into_iter().all(crate::slotfree::waits));
    let late = told(&mut b);
    assert!(refreshes(&late, first) && refreshes(&late, second), "lists still bring both up to date");
    drop(late);
    for _ in 0..4 {
        assert!(pushed().is_empty());
        crate::frame::begin_for_test();
    }
    crate::slotfree::send();
    assert_eq!(pushed(), [(handle(500), 1), (handle(501), 0)], "each when nothing holds it any more");
    assert!(![500, 501].map(handle).into_iter().any(crate::slotfree::waits));
    show_in_the_heap(false, 500, next);
    assert!(refreshes(&told(&mut b), next), "the slot is any other view's afterwards");
}

/// The title may give a buffer's memory back while the freed slot that names it waits; lists that hold packets still bring its copy up to date.
#[test]
fn a_failed_read_refuses_a_list_unless_only_freed_slots_name_its_copy() {
    if !alone("freed::a_failed_read_refuses_a_list_unless_only_freed_slots_name_its_copy") {
        return;
    }
    const REFUSED: Option<RecordFault> = Some(RecordFault::TitleReadRefused);
    let mut b = bench();
    let submit = |list: &HostList, read| crate::shadow::with_test_read(read, || list.before_submit_for_test());
    let unreadable: fn(usize, &mut [u8]) -> Readout = |_, _| Readout::Unreadable;
    let discarded: fn(usize, &mut [u8]) -> Readout = |_, _| Readout::Discarded;
    let skipped = || count("freed_slot_reads_skipped");
    let [buffer, old, new] = buffers(&b);

    // Told with the slot in use, submitted before and after its free; and one that a table has read the buffer as well.
    show_in_the_heap(false, 500, buffer);
    let (in_use, waits_to_run, binds) = (told(&mut b), told(&mut b), told(&mut b));
    crate::shadow::find(buffer, 256).expect("a copy").refresh(&binds, buffer, 256, Ask::sizeless(Who::TableSrv));
    assert_eq!(submit(&in_use, unreadable), REFUSED, "a slot in use names it");
    let waiting = std::thread::spawn(crate::test_child::WaitingList::new).join().unwrap();
    crate::slotfree::defer(handle(500));
    assert_eq!((submit(&waits_to_run, unreadable), skipped()), (None, 1));
    assert_eq!((submit(&told(&mut b), discarded), skipped()), (None, 2), "recorded after the free");
    assert_eq!(submit(&binds, unreadable), REFUSED, "a table names it");

    // Another slot in use names the same buffer.
    show_in_the_heap(false, 501, buffer);
    let shared = told(&mut b);
    assert_eq!(submit(&shared, unreadable), REFUSED);
    crate::slotfree::defer(handle(501));

    // The slots go back once the lists of the time their ticket was taken have gone; a list recorded since is submitted after that.
    for _ in 0..4 {
        crate::frame::begin_for_test();
        crate::slotfree::send();
    }
    let late = told(&mut b);
    let before = skipped();
    assert_eq!((submit(&late, unreadable), skipped()), (None, before + 1));
    assert!(pushed().is_empty() && waiting.waits());
    drop((in_use, waits_to_run, binds, shared, waiting));
    crate::slotfree::send();
    assert_eq!(pushed(), [(handle(500), 1), (handle(501), 0)]);
    assert_eq!((submit(&late, unreadable), skipped()), (None, before + 2));

    // A slot the title wrote anew without a free excuses nothing.
    show_in_the_heap(false, 502, old);
    let rewritten = told(&mut b);
    show_in_the_heap(false, 502, new);
    assert_eq!(submit(&rewritten, unreadable), REFUSED);
    assert_eq!(skipped(), before + 2);
}
