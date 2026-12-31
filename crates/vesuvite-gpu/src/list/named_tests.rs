//! The release of a small buffer that no recording can name any more ends at once, whatever other lists hold; every other release runs the lists as before. Each test alone in its process, without list workers and with eight.

use super::*;
use crate::list::copy::copy_buffer_region;
use crate::list::releases::tests::emptied;
use crate::list::work::tests::TitleList;
use crate::list::{Cause, settle_all, settle_submitted, state};
use crate::object::This;
use crate::packets::check::late::{Late, checking, one_difference};
use crate::packets::check::views::{Use, viewed};
use crate::resource::test_buffer_at;
use crate::test_child::run_in_isolated_child_with;

fn alone(name: &str) -> bool {
    let test = format!("list::named::tests::{name}");
    ["0", "8"].iter().any(|workers| {
        run_in_isolated_child_with("VSV_TEST_NAMED", &test, |child| {
            child.env("VSV_LIST_WORKERS", workers);
        })
    })
}

fn title_memory(blocks: usize) -> u64 {
    (Box::leak(vec![0u64; (blocks + 1) << 13].into_boxed_slice()).as_ptr() as u64).next_multiple_of(1 << 16)
}

/// The title's last release of `this`, through the object's own table.
pub(in crate::list) fn release(this: This) {
    // SAFETY: an object of ours; slot 2 is its release.
    let release: extern "win64" fn(This) -> u32 = unsafe { std::mem::transmute(*(*this).table().add(2)) };
    assert_eq!(release(this), 0);
}

impl TitleList {
    /// The title's copy of 8 bytes into the buffer `to`.
    fn copies_into(&self, to: This, from: This) {
        copy_buffer_region(self.0, to, 0, from, 0, 8);
    }

    /// A call that names no memory.
    fn records(&self) {
        state::topology(self.0, 4);
    }

    fn sent(&self) {
        self.close_only();
        settle_submitted(&[self.0]);
        emptied();
    }

    fn holds(&self) -> bool {
        self.work().holds()
    }
}

/// Memory with a buffer to copy from, and `count` places for small buffers in 4 KiB steps.
struct Title {
    from: This,
    at: u64,
}

impl Title {
    fn new() -> Self {
        let at = title_memory(2);
        Self { from: test_buffer_at(at + 0x1_0000, 0x1_0000), at }
    }

    fn at(&self, n: u64) -> u64 {
        self.at + n * 0x1000 + 16
    }

    fn small(&self, n: u64) -> This {
        test_buffer_at(self.at(n), 8)
    }

    /// The last release of the buffer in place `n`, which `other`, begun by now, holds a packet beside: whether it ended with no list run for it.
    fn ends_apart(&self, n: u64, buffer: This, other: &TitleList) -> bool {
        if other.work().stage() != crate::list::work::Stage::Open {
            other.reset();
        }
        other.records();
        release(buffer);
        assert_eq!(crate::shadow::extent(self.at(n)), None, "it has left the table either way");
        other.holds()
    }
}

#[test]
fn a_buffer_named_by_recordings_that_are_over_waits_for_none() {
    if !alone("a_buffer_named_by_recordings_that_are_over_waits_for_none") {
        return;
    }
    let title = Title::new();
    let (list, other) = (TitleList::new(), TitleList::new());

    let buffer = title.small(0);
    list.copies_into(buffer, title.from);
    list.sent();
    assert!(title.ends_apart(0, buffer, &other), "its copy has run and its list is closed");

    let buffer = title.small(1);
    list.reset();
    list.copies_into(buffer, title.from);
    list.reset();
    other.sent();
    assert!(title.ends_apart(1, buffer, &other), "the recording was dropped");

    // A recording under way as the buffer is made counts as one that may name it.
    other.reset();
    let buffer = title.small(2);
    list.copies_into(buffer, title.from);
    list.sent();
    state::compute_view(other.0, 0, title.at(2) + 64);
    assert!(title.ends_apart(2, buffer, &other), "another address of the same 4 KiB");

    let buffer = title.small(3);
    other.sent();
    assert!(title.ends_apart(3, buffer, &other), "never named");
    let text = take_text(|n| n as f64);
    assert_eq!(text, "buffer_releases_named=[to_8=[over=4.00,under_way=0.00,viewed=0.00,long=0.00],to_1024=[over=0.00,under_way=0.00,viewed=0.00,long=0.00],longer=[over=0.00,under_way=0.00,viewed=0.00,long=0.00],view_steps_total=0]");
}

#[test]
fn a_buffer_that_a_recording_under_way_may_name_runs_the_lists() {
    if !alone("a_buffer_that_a_recording_under_way_may_name_runs_the_lists") {
        return;
    }
    let title = Title::new();
    let (list, other) = (TitleList::new(), TitleList::new());
    let runs = |n, buffer, what: &str| {
        assert!(!title.ends_apart(n, buffer, &other), "{what}");
        assert!(!list.holds(), "{what}: its packet ran before the buffer went");
        list.reset();
        other.reset();
    };

    let buffer = title.small(0);
    list.copies_into(buffer, title.from);
    runs(0, buffer, "its copy waits");

    let buffer = title.small(1);
    list.copies_into(buffer, title.from);
    settle_all(Cause::Object);
    runs(1, buffer, "its copy has run, and the list may go on with what it set");

    let buffer = title.small(2);
    list.copies_into(buffer, title.from);
    list.sent();
    list.reset();
    list.copies_into(buffer, title.from);
    runs(2, buffer, "the list names it again in its next recording");

    let buffer = title.small(3);
    let third = TitleList::new();
    third.copies_into(buffer, title.from);
    third.sent();
    list.copies_into(buffer, title.from);
    runs(3, buffer, "another list names it since");

    let buffer = title.small(4);
    state::graphics_view(list.0, 1, title.at(4));
    runs(4, buffer, "named by its address");

    state::graphics_view(list.0, 1, title.at(5) + 4);
    let buffer = title.small(5);
    runs(5, buffer, "an address in it was named before it stood there");

    let buffer = title.small(6);
    // SAFETY: a barrier is 32 bytes without padding: an unordered one on the buffer.
    let barrier: crate::list::Barrier = unsafe { std::mem::transmute([2u64, buffer as u64, 0, 0]) };
    crate::list::barriers::barrier(list.0, 1, &raw const barrier);
    runs(6, buffer, "named by a barrier, as an object");

    let long = test_buffer_at(title.at(7), MOST + 8);
    runs(7, long, "longer than is told apart");

    let text = take_text(|n| n as f64);
    assert!(text.contains("to_8=[over=0.00,under_way=7.00,viewed=0.00,long=0.00]") && text.contains("longer=[over=0.00,under_way=0.00,viewed=0.00,long=1.00]"), "{text}");
}

#[test]
fn a_call_that_names_nothing_where_it_could_is_no_name() {
    if !alone("a_call_that_names_nothing_where_it_could_is_no_name") {
        return;
    }
    let title = Title::new();
    let (list, other) = (TitleList::new(), TitleList::new());
    let buffer = title.small(0);
    use std::ptr::null;
    // SAFETY: a barrier is 32 bytes without padding: an unordered one on every resource, and an aliasing one between any two.
    let barriers: [crate::list::Barrier; 2] = unsafe { std::mem::transmute([[2u64, 0, 0, 0], [1, 0, 0, 0]]) };
    crate::list::barriers::barrier(list.0, 2, barriers.as_ptr());
    state::index_buffer(list.0, null());
    state::vertex_buffers(list.0, 0, 4, null());
    state::compute_view(list.0, 0, 0);
    crate::list::copy::copy_texture_region(list.0, null(), 0, 0, 0, null(), null());
    list.work().append(|stream| stream.push(crate::packets::kinds::CopyResource { to: null(), from: null() }));
    // Its recording is under way; that none of it named the buffer the table says.
    let first = super::moments(title.at(0), title.at(0) + 8).map(|moment| moment.load(SeqCst)).max();
    assert_eq!(first, Some(0), "nothing had begun as it was made, and nothing named it since");
    assert!(title.ends_apart(0, buffer, &other));
    assert!(list.holds(), "no list ran for it");
}

#[test]
fn a_buffer_that_a_view_ever_named_runs_the_lists() {
    if !alone("a_buffer_that_a_view_ever_named_runs_the_lists") {
        return;
    }
    let title = Title::new();
    let other = TitleList::new();
    let slot = (Box::leak(Box::new([0u64; 8])).as_ptr() as u64).next_multiple_of(32);
    let null = std::ptr::null();
    let words = |n: u64, dimension| {
        let (mut resource, mut view, at) = ([0u32; 14], [0u32; 16], title.at(n));
        (resource[0], resource[4]) = (dimension, 8);
        (view[0], view[1], view[10], view[11]) = (42, 1, at as u32, (at >> 32) as u32);
        (resource, view)
    };
    type View<'a> = (&'a str, &'a dyn Fn(u64, This));
    let views: [View<'_>; 5] = [
        ("constants", &|n, _| crate::descriptor::create_cbv(null, &[title.at(n) as u32, (title.at(n) >> 32) as u32, 8, 0], slot)),
        ("a shader view by address", &|n, _| {
            let (resource, view) = words(n, 1);
            crate::descriptor::create_placed_srv(null, &raw const resource, &raw const view, slot);
        }),
        ("an unordered view by address", &|n, _| {
            let (resource, view) = words(n, 1);
            crate::descriptor::create_placed_uav(null, &raw const resource, &raw const view, slot);
        }),
        ("a shader view of the object", &|_, buffer| crate::descriptor::create_srv(null, buffer, &[42, 1, 0, 0, 0, 0, 2, 0, 0, 0], slot)),
        ("the counter of an unordered view", &|_, buffer| crate::descriptor::create_uav(null, title.from, buffer, &[0, 1, 0, 0, 1, 4, 0, 0, 0, 0], slot)),
    ];
    for (n, (what, view)) in (0..).zip(views) {
        let buffer = title.small(n);
        view(n, buffer);
        // Another view takes the slot, and the first stays known.
        crate::descriptor::create_cbv(null, &[0; 4], slot);
        assert!(!title.ends_apart(n, buffer, &other), "{what}");
        other.reset();
    }
    assert!(take_text(|n| n as f64).contains("to_8=[over=0.00,under_way=0.00,viewed=5.00,long=0.00]"));
    let steps = crate::resource::buffer_steps_viewed();
    assert!(steps >= 5, "{steps}: each view above marked its own");
    for offset in [0, 0, 8, 256] {
        crate::descriptor::create_cbv(null, &[(title.at(9) + offset) as u32, (title.at(9) >> 32) as u32, 8, 0], slot);
    }
    let text = take_text(|n| n as f64);
    assert!(text.ends_with(&format!(",view_steps_total={}]", steps + 2)), "two steps of 256 bytes, each counted once and not taken by the report: {text}");
}

#[test]
fn eight_threads_that_name_and_release_leave_no_packet_behind_a_buffer_that_went() {
    if !alone("eight_threads_that_name_and_release_leave_no_packet_behind_a_buffer_that_went") {
        return;
    }
    let apart = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let apart = &apart;
            scope.spawn(move || {
                let title = Title::new();
                let (list, other) = (TitleList::new(), TitleList::new());
                for round in 0..300u64 {
                    let n = (round + thread) % 8;
                    let buffer = title.small(n);
                    // Enough that a worker goes after the open list.
                    (0..round % 3 * 300).for_each(|_| list.records());
                    list.copies_into(buffer, title.from);
                    let over = round % 2 == 0;
                    if over {
                        list.sent();
                    }
                    if title.ends_apart(n, buffer, &other) {
                        apart.fetch_add(1, Relaxed);
                    }
                    assert!(!list.holds(), "round {round}: a packet that names the buffer waits, and the buffer has gone");
                    list.reset();
                    other.reset();
                }
            });
        }
    });
    let text = take_text(|n| n as f64);
    assert!(apart.load(Relaxed) > 0 || text.contains("to_8=[over=0.00"), "{text}");
    assert!(!text.contains("to_8=[over=0.00"), "{text}");
}

#[test]
fn the_check_of_late_packets_tells_of_a_run_that_asks_for_a_buffer_let_go_of() {
    if !checking("list::named::tests::the_check_of_late_packets_tells_of_a_run_that_asks_for_a_buffer_let_go_of") {
        return;
    }
    let title = Title::new();
    let buffer = title.small(0);
    // Its call names the buffer and does not say so, as a kind of packet with a fault in its names would.
    let late = Late::call();
    assert!(!missed(title.at(0), asof::number()));
    let before = asof::number();
    let_go(title.at(0), title.at(0) + 8);
    release(buffer);
    assert!(missed(title.at(0), before) && !missed(title.at(0) + 8, before) && !missed(title.at(0), asof::number()));
    late.run(|| viewed(Use::Root, title.at(0), None));
    one_difference("buffer_released_as_named_by_nobody", &[&format!("{:#x}", title.at(0))]);
}

#[test]
fn a_waiting_copy_write_or_wait_at_a_buffer_let_go_of_is_told() {
    for (what, asked) in [
        ("copy", "let_go_asked_by_buffer_copies=2,"),
        ("write", "let_go_asked_by_value_writes=1,"),
        // Comparison 8 is always met.
        ("wait", "let_go_asked_by_value_waits=1,"),
    ] {
        let child = run_in_isolated_child_with("VSV_TEST_PACKET_CHECK", "list::named::tests::a_waiting_copy_write_or_wait_at_a_buffer_let_go_of_is_told", |child| {
            child.env("VSV_PACKET_CHECK", "1").env("VSV_TEST_NAMED_BY", what);
        });
        if !child || std::env::var("VSV_TEST_NAMED_BY").as_deref() != Ok(what) {
            continue;
        }
        let title = Title::new();
        let (buffer, list) = (title.small(0), TitleList::new());
        match what {
            "copy" => list.copies_into(buffer, title.from),
            "write" => crate::list::waits::write64(list.0, title.at(0), 7, 0, 0),
            _ => crate::list::waits::wait_value64(list.0, title.at(0), 8, 7, 0),
        }
        list.close_only();
        // As a rule that is broken would: the buffer leaves the table, and the packet waits.
        let_go(title.at(0), title.at(0) + 8);
        crate::shadow::unregister(buffer as usize, title.at(0));
        assert!(list.holds());
        settle_submitted(&[list.0]);
        one_difference("buffer_released_as_named_by_nobody", &[&format!("{:#x}", title.at(0))]);
        let line = crate::packets::check::late::last_line().0;
        assert!(line.contains(asked) && line.contains("buffers_let_go=1,"), "{line}");
    }
}

#[test]
fn the_buffers_let_go_of_are_kept_by_place_with_their_last_number() {
    if !checking("list::named::tests::the_buffers_let_go_of_are_kept_by_place_with_their_last_number") {
        return;
    }
    let _late = Late::call();
    let before = asof::number();
    let_go(0x1_0000, 0x1_0400);
    let between = asof::number();
    (0..1000).for_each(|_| let_go(0x1_0010, 0x1_0018));
    assert_eq!(left().len(), 2);
    assert!(missed(0x1_0010, between) && missed(0x1_0017, asof::number() - 1) && !missed(0x1_0010, asof::number()));
    assert!(missed(0x1_03ff, before) && !missed(0x1_03ff, between) && !missed(0x1_0400, before) && !missed(0xffff, before));
}

#[test]
fn a_copy_left_to_title_memory_asks_for_both_its_sides() {
    if !checking("list::named::tests::a_copy_left_to_title_memory_asks_for_both_its_sides") {
        return;
    }
    let title = Title::new();
    let late = Late::call();
    let_go(title.at(0), title.at(0) + 8);
    let list = crate::host::HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(77, 1));
    late.run(|| crate::list::copy::place_title_copy(&list, title.at(0) as *mut u8, title.at(1) as *const u8, 8, crate::host::StepFrom::CopyRegion, false));
    one_difference("buffer_released_as_named_by_nobody", &["(AskedMemory)", &format!("{:#x}", title.at(0))]);
    let line = crate::packets::check::late::last_line().0;
    assert!(line.contains("let_go_asked_by_title_memory_copies=2,"), "{line}");
}

#[test]
fn a_checked_run_that_lets_nothing_go_or_asks_no_copy_says_so() {
    if !checking("list::named::tests::a_checked_run_that_lets_nothing_go_or_asks_no_copy_says_so") {
        return;
    }
    let said = || {
        let blind = crate::packets::check::late::blind();
        ["against buffers let go of", "of the buffers that buffer copies name"].map(|start| blind.iter().any(|what| what.starts_with(start)))
    };
    let title = Title::new();
    let (list, other) = (TitleList::new(), TitleList::new());
    assert_eq!(said(), [false; 2], "no small buffer was released");
    let buffer = title.small(0);
    state::graphics_view(list.0, 1, title.at(0));
    assert!(!title.ends_apart(0, buffer, &other));
    assert_eq!(said(), [true; 2]);
    list.reset();
    other.reset();
    let buffer = title.small(1);
    list.copies_into(buffer, title.from);
    list.sent();
    other.sent();
    assert!(title.ends_apart(1, buffer, &other));
    assert_eq!(said(), [false; 2]);
}
