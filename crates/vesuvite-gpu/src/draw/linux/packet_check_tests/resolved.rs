//! What the entries of a table resolve to, at the bind's call and as the dispatch's bind takes it: the records stand, what is behind them goes or stays.

use super::*;
use crate::mips::{self, Kind, Range};
use crate::shadow::{Peeked, peek};

const RGBA8: u32 = 28;

fn title(test: &str) -> Option<Title> {
    Title::new(&format!("resolved::{test}"))
}

/// A 64x64 texture of one level.
fn words() -> [u32; 14] {
    let mut words = [0u32; 14];
    (words[0], words[4], words[6], words[7], words[8], words[9]) = (3, 64, 64, 1 << 16 | 1, RGBA8, 1);
    words
}

/// A streamed texture whose read has landed, sent to the card.
fn handle() -> u64 {
    let size = crate::texevents::handle_shape(&crate::resource::placed_desc_key(&words()), 0).expect("a console layout").layout().size;
    let handle = mips::hand_out(&Range { kind: Kind::Whole, texinfo: 0x1000, class: 0, desc: words(), first: 0, size, cpu_read: false, shifted: false, content: None });
    let at = mips::read_into(handle, 0, size) as usize;
    mips::issued(handle);
    mips::landed(mips::destination(at, size as usize), true);
    crate::host::host().expect("a host").mips_send(1);
    handle
}

/// Entry 0 of the title's table names the texture of the mip handle.
fn show_handle(title: &Title, handle: u64) {
    show_handle_at(title.table(), handle);
}

fn show_handle_at(at: u64, handle: u64) {
    let mut desc = [0u32; 16];
    (desc[0], desc[1], desc[5], desc[10], desc[11]) = (RGBA8, 4, 1, handle as u32, (handle >> 32) as u32);
    assert!(test_write(at, View::Placed(false, words(), desc)));
}

#[track_caller]
fn compared(entries: u64) {
    let line = last_line().0;
    assert!(line.contains(&format!("resolved_entries={entries},")), "{line}");
}

#[test]
fn a_texture_behind_a_mip_handle_is_the_one_of_the_call() {
    let Some(mut title) = title("a_texture_behind_a_mip_handle_is_the_one_of_the_call") else { return };
    show_handle(&title, handle());
    title.records(title.heap, title.table(), true, 3);
    title.sends();
    no_difference();
    compared(3);
}

/// The release waits for the lists that hold packets, so a table filled meanwhile still finds the last texture, whose bytes stay (`mips::Released::end`, base-3's mips.rs:538; judged by t3/judge-base3 96d73f42), and its list keeps the slot. Behind the working-off, two frames and a ticket, a table gets null.
#[test]
fn a_released_handle_shows_its_texture_to_every_list_filled_before_the_release_is_worked_off() {
    let Some(mut title) = title("a_released_handle_shows_its_texture_to_every_list_filled_before_the_release_is_worked_off") else { return };
    let handle = handle();
    show_handle(&title, handle);
    title.records(title.heap, title.table(), true, 3);
    let before = title.list;
    mips::release(handle);
    assert!(crate::list::waits_at(handle), "queued behind that list");
    // In a slot that no bind has made.
    let after = title.table() + 4 * 32;
    show_handle_at(after, handle);
    title.records(title.heap, after, true, 1);
    crate::list::settle_submitted(&[before]);
    // A worker may be ending it.
    crate::list::releases::tests::emptied();
    assert!(!crate::list::waits_at(handle));
    no_difference();
    compared(3);
    let image = title.shown().expect("the list from before shows it");
    title.sends();
    no_difference();
    // The one from after was drawn and compared too, and has the slot of its fill, though the handle is gone by now.
    compared(4);
    let line = last_line().0;
    assert!(line.contains("draws_of_records=4,") && line.contains("resolved_entries_of_records=4,"), "{line}");
    assert_eq!(title.shown(), Some(image));

    title.bench.rig.settle();
    let late = title.table() + 8 * 32;
    show_handle_at(late, handle);
    title.records(title.heap, late, true, 1);
    title.sends();
    assert_eq!(title.shown(), None);
    no_difference();
    compared(5);
}

/// The thread that ended the lists is held in the middle of emptying the queue of releases: the submission goes on without it, the handle is still queued, and it is gone once that thread is through.
#[test]
fn a_release_that_another_thread_is_ending_is_waited_for() {
    use std::sync::mpsc::channel;
    let Some(mut title) = title("a_release_that_another_thread_is_ending_is_waited_for") else { return };
    let handle = handle();
    show_handle(&title, handle);
    title.records(title.heap, title.table(), true, 3);
    let list = title.list as usize;
    let ((is_in, is_in_there), (go, may_go)) = (channel(), channel::<()>());
    let first = crate::list::releases::Released { what: "test", at: 1..2, ..Default::default() };
    crate::list::releases::after_waiting(first, move || {
        is_in.send(std::thread::current().id()).unwrap();
        may_go.recv_timeout(std::time::Duration::from_secs(20)).expect("let go of");
    });
    mips::release(handle);
    assert!(crate::list::waits_at(handle), "queued behind that list");
    let other = std::thread::spawn(move || crate::list::settle_submitted(&[list as _]));
    let at_it = is_in_there.recv_timeout(std::time::Duration::from_secs(20)).expect("the queue is being emptied");
    // That thread, or a list worker it handed the list to.
    assert_ne!(at_it, std::thread::current().id(), "by another thread");
    crate::list::settle_submitted(&[list as _]);
    assert!(crate::list::waits_at(handle), "left to the thread that is at it");
    go.send(()).unwrap();
    crate::list::releases::tests::emptied();
    assert!(!crate::list::waits_at(handle));
    other.join().unwrap();
    title.sends();
}

#[test]
fn a_handles_texture_that_comes_after_the_call_is_told() {
    let Some(mut title) = title("a_handles_texture_that_comes_after_the_call_is_told") else { return };
    let gone = handle();
    crate::texevents::handle_released(gone);
    show_handle(&title, gone);
    title.records(title.heap, title.table(), true, 1);
    show_handle(&title, handle());
    title.sends();
    // Another handle is another record: that alone is told.
    one_difference("table_entry", &["entry 0: "]);
    assert!(last_line().0.contains("resolved_entry_of_a_changed_record=1,"));
}

#[test]
fn a_buffer_whose_copy_is_another_since_the_call_is_told() {
    let Some(mut title) = title("a_buffer_whose_copy_is_another_since_the_call_is_told") else { return };
    let (at, len) = crate::resource::buffer_bytes(title.buffers[0]).expect("a buffer");
    let at = at as u64;
    assert!(matches!(peek(at, len), Peeked::Unmade));
    let first = crate::shadow::find(at, len).expect("a copy").id();
    title.records(title.heap, title.table(), true, 2);
    crate::shadow::unregister(title.buffers[0] as usize, at);
    crate::shadow::register(title.buffers[0] as usize, at, len);
    title.sends();
    let second = crate::shadow::find(at, len).expect("a copy").id();
    assert_ne!(first, second);
    one_difference("entry_resolves_to_other_bytes", &[&format!("at the call 0x40 bytes of copy {first} at 0x0"), &format!("at the run 0x40 bytes of copy {second} at 0x0")]);
    compared(2);
}

#[test]
fn a_buffer_whose_copy_stays_is_the_one_of_the_call() {
    let Some(mut title) = title("a_buffer_whose_copy_stays_is_the_one_of_the_call") else { return };
    let (at, len) = crate::resource::buffer_bytes(title.buffers[0]).expect("a buffer");
    let _ = crate::shadow::find(at as u64, len).expect("a copy");
    // The first list makes the slot, the second finds it made.
    for _ in 0..2 {
        title.records(title.heap, title.table(), true, 1);
        title.sends();
    }
    no_difference();
    compared(2);
}

