use super::super::tests::{AT, Fake, maker, pool, pool_on, readable};
use super::*;
use crate::test_pages::writable;

pub(super) const LEN: u64 = 9000;

pub(super) fn store(at: u64, byte: u8) {
    assert!(writable(at));
    // SAFETY: asked just now.
    unsafe { (at as *mut u8).write_volatile(byte) };
}

/// Address, bytes, and the byte at `probe`, of the sends since the last ask.
pub(super) fn sent(fake: &Fake, probe: u64) -> Vec<(u64, u64, Option<u8>)> {
    let bytes = std::mem::take(&mut *fake.bytes.lock().unwrap());
    let sent = std::mem::take(&mut *fake.sent.lock().unwrap());
    sent.iter().zip(bytes).map(|((at, len, _), bytes)| (*at, *len, probe.checked_sub(*at).and_then(|i| bytes.get(i as usize).copied()))).collect()
}

pub(super) fn ordered(units: u64, data: bool) -> (Arc<Pool>, Arc<Fake>, u64) {
    let (pool, fake) = pool(AT + 2 * units * UNIT, 2);
    let at = pool.allocate(Kind::Ordered, LEN, 16, Maker { data, ..maker(false) }).unwrap();
    (pool, fake, at)
}

#[test]
fn each_submission_gets_the_bytes_of_its_turn_and_a_write_between_two_goes_with_the_second() {
    let (pool, fake, at) = ordered(100, false);
    assert!(readable(at) && readable(at + LEN - 1) && !writable(at), "RAM of zeros, closed to writes");
    pool.send_written();
    assert_eq!(sent(&fake, at), [], "nothing was written");

    assert!(pool.open(at));
    pool.locked(at, 2, LEN);
    store(at + 5000, 1);
    pool.unlocking(at, 2, LEN);
    pool.send_written();
    assert_eq!(sent(&fake, at + 5000), [(at, LEN, Some(1))]);
    assert!(!writable(at + 5000));

    // The same frame's next submission, the card still busy with the first.
    pool.locked(at, 2, LEN);
    store(at + 5000, 2);
    pool.send_written();
    assert_eq!(sent(&fake, at + 5000), [(at, LEN, Some(2))], "with the lock still open");
    // The lock is open, and its next write faults.
    assert!(!writable(at + 5000) && pool.ordered.fault(at + 5000, true) == Answer::Opened);
    store(at + 5000, 3);
    pool.unlocking(at, 2, LEN);
    pool.send_written();
    assert_eq!(sent(&fake, at + 5000), [(at + 4096, 4096, Some(3))], "its page alone");
    pool.send_written();
    assert_eq!(sent(&fake, at), []);
}

#[test]
fn initial_data_goes_up_and_a_lock_to_read_sends_nothing() {
    let (pool, fake, at) = ordered(101, true);
    store(at + LEN - 1, 7);
    pool.send_written();
    assert_eq!(sent(&fake, at + LEN - 1), [(at, LEN, Some(7))]);
    assert!(pool.open(at));
    pool.locked(at, 1, LEN);
    pool.unlocking(at, 1, LEN);
    pool.send_written();
    assert_eq!(sent(&fake, at), []);
    let line = pool.line();
    assert!(line.contains("ordered[areas=1 in_ram=0 buffers=1") && line.contains("again=0 read=0 card_only=0"), "{line}");
}

#[test]
fn a_lock_over_a_part_sends_its_pages_and_never_past_the_buffer() {
    let (pool, fake, at) = ordered(102, false);
    let next = pool.allocate(Kind::Ordered, 100, 16, maker(false)).unwrap();
    pool.locked(at + 4096, 2, LEN);
    pool.locked(next + 8, 2, 4);
    pool.send_written();
    assert_eq!(sent(&fake, at), [(at + 4096, LEN - 4096, None), (next, 100, None)]);
    assert_eq!(next, at + 3 * 4096);
    for nobodys in [next + 4096, at - 1, 0, u64::MAX] {
        assert_eq!([true, false].map(|write| pool.ordered.fault(nobodys, write)), [Answer::Nobodys; 2], "no page of a buffer: {nobodys:#x}");
    }
}

#[test]
fn a_send_without_upload_memory_is_counted_and_goes_with_the_next_submission() {
    let (pool, fake, at) = ordered(103, false);
    pool.locked(at, 2, 10);
    store(at, 4);
    fake.full.store(true, Relaxed);
    let before = NOT_SENT.get();
    pool.send_written();
    assert!(NOT_SENT.get() > before);
    assert_eq!(sent(&fake, at), []);
    fake.full.store(false, Relaxed);
    pool.send_written();
    assert_eq!(sent(&fake, at), [(at, 4096, Some(4))]);
}

#[test]
fn the_kernel_can_write_a_page_from_when_it_is_told_until_it_is_done() {
    let (pool, fake, at) = ordered(106, false);
    let part = (at + 4096 + 10, at + 4096 + 30);
    assert!(!writable(part.0));
    let write = pool.ordered.kernel_writes(part.0, part.1).unwrap();
    assert!(writable(part.0) && !writable(at));
    pool.send_written();
    assert!(writable(part.0), "a submission in between leaves it open");
    fake.sent.lock().unwrap().clear();
    fake.bytes.lock().unwrap().clear();
    store(part.0, 3);
    pool.ordered.kernel_wrote(write);
    pool.send_written();
    assert_eq!(sent(&fake, part.0), [(at + 4096, 4096, Some(3))]);
    assert!(!writable(part.0));
    // Past the buffers and the window.
    let write = pool.ordered.kernel_writes(at - 4096, u64::MAX).unwrap();
    pool.ordered.kernel_wrote(write);
    let none = pool.ordered.kernel_writes(at + 10, at + 10).unwrap();
    assert_eq!(none.pages, [], "no bytes, no pages");
    pool.ordered.kernel_wrote(none);
}

#[test]
fn what_went_with_a_submission_that_never_ran_goes_with_the_next() {
    let (pool, fake, at) = ordered(105, false);
    pool.locked(at, 2, LEN);
    store(at, 6);
    pool.send_written();
    let lost = std::mem::take(&mut *fake.sent.lock().unwrap());
    assert!(pool.send_again(at, LEN, &lost[0].2));
    fake.bytes.lock().unwrap().clear();
    pool.send_written();
    assert_eq!(sent(&fake, at), [(at, LEN, Some(6))]);

    // A buffer the card alone writes, but for a lock of the title's: its bytes lie closed.
    let (pool, fake) = super::super::tests::pool(AT + 107 * UNIT, 2);
    let card = pool.allocate(Kind::Card, 5000, 16, maker(false)).unwrap();
    assert!(pool.open(card));
    store(card + 9, 8);
    pool.unlocking(card, 2, 5000);
    let lost = std::mem::take(&mut *fake.sent.lock().unwrap());
    fake.bytes.lock().unwrap().clear();
    assert!(pool.send_again(card, 5000, &lost[0].2) && !readable(card));
    assert_eq!(sent(&fake, card + 9), [(card, 5000, Some(8))]);
    // Another buffer's by now: left alone.
    pool.free(card);
    fake.waiting.lock().unwrap().clear();
    let old = lost[0].2.clone();
    drop(lost);
    let next = pool.allocate(Kind::Card, 5000, 16, maker(false)).unwrap();
    assert!(!pool.send_again(next, 5000, &old) && fake.sent.lock().unwrap().is_empty());
}

#[test]
fn a_freed_buffer_sends_nothing_more_and_its_memory_comes_back_as_zeros_for_either_kind() {
    let (pool, fake, at) = ordered(104, false);
    pool.locked(at, 2, LEN);
    store(at, 9);
    pool.send_written();
    pool.locked(at, 2, LEN);
    pool.free(at);
    assert!(readable(at) && !writable(at), "a send may still read it");
    pool.send_written();
    assert_eq!(fake.sent.lock().unwrap().len(), 1);
    fake.waiting.lock().unwrap().clear();
    let other = pool.allocate(Kind::Ordered, LEN, 16, maker(false)).unwrap();
    assert_ne!(other, at, "the send that waits holds the range");
    pool.free(other);
    fake.waiting.lock().unwrap().clear();
    fake.sent.lock().unwrap().clear();

    let again = pool.allocate(Kind::Ordered, LEN, 16, maker(false)).unwrap();
    assert_eq!(again, at);
    // SAFETY: readable RAM of the buffer.
    assert_eq!(unsafe { (at as *const u8).read_volatile() }, 0);
    assert!(pool.zeros.lock().unwrap().contains(&(at, at + 3 * 4096)), "the card's side too");
    pool.free(again);
    fake.waiting.lock().unwrap().clear();

    let card = pool.allocate(Kind::Card, LEN, 16, maker(false)).unwrap();
    assert_eq!(card, at, "an area that holds nothing takes any kind");
    assert!(!readable(card) && !pool.ordered.holds(card), "what only the card writes has no CPU side");
}

#[test]
fn on_a_card_with_little_memory_these_buffers_take_a_part_of_an_area_and_no_other_kind_does() {
    let (pool, fake) = pool_on(AT + 112 * UNIT, 5, true);
    let mib = |n: u64| n << 20;
    let give = |kind, size| pool.allocate(kind, size, 16, maker(false)).unwrap();
    // The first of five is for mapped memory.
    let base = AT + 113 * UNIT;
    let a = give(Kind::Ordered, mib(8));
    let b = give(Kind::Ordered, mib(7));
    assert_eq!((a, b / UNIT), (base, a / UNIT), "one area of 16 MiB");
    // What was made to stand behind it is next, and gets as much behind it.
    let c = give(Kind::Ordered, mib(2));
    let d = give(Kind::Card, 64);
    assert_eq!((c, d), (base + mib(16), base + mib(64)));
    assert_eq!(*fake.lens.lock().unwrap(), [mib(16), mib(48), mib(48), UNIT]);
    // The last byte of the first two goes up, and is told from a gap.
    pool.locked(b + mib(7) - 1, 2, 1);
    store(b + mib(7) - 1, 5);
    pool.send_written();
    assert_eq!(sent(&fake, b + mib(7) - 1), [(b + mib(7) - 4096, 4096, Some(5))]);
    assert_eq!(pool.ordered.fault(a + mib(16) - 4096, true), Answer::Nobodys, "the tail is nobody's");
}

/// Writes with no lock from one thread while another submits: the last bytes sent of each page are the last written. In a process of its own, with the fault handler of the game.
#[test]
fn writes_with_no_lock_while_another_thread_submits_all_go_up() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_ORDERED", "areas::ordered::tests::writes_with_no_lock_while_another_thread_submits_all_go_up", |_| ()) {
        return;
    }
    const PAGES: u64 = 16;
    /// Until this many of the writes met a page the other thread had closed.
    const FAULTS: u64 = 5_000;
    crate::test_pages::faults_are_handled();
    let (pool, fake) = pool(AT + 110 * UNIT, 2);
    assert!(POOL.set(pool.clone()).is_ok());
    closed::install().unwrap();
    let at = pool.allocate(Kind::Ordered, PAGES * PAGE, 16, maker(false)).unwrap();
    let word = |page: u64| (at + page * PAGE + 8 * (page % 512)) as *mut u64;
    let done = std::sync::atomic::AtomicBool::new(false);
    let mut card = vec![0u64; PAGES as usize];
    let mut take = |card: &mut Vec<u64>| {
        pool.send_written();
        for ((from, len, _), bytes) in std::mem::take(&mut *fake.sent.lock().unwrap()).iter().zip(std::mem::take(&mut *fake.bytes.lock().unwrap())) {
            for page in 0..PAGES {
                let at = word(page) as u64;
                if (*from..from + len).contains(&at) {
                    let i = (at - from) as usize;
                    let seen = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
                    assert!(seen >= card[page as usize], "a later submission never holds earlier bytes");
                    card[page as usize] = seen;
                }
            }
        }
    };
    let began = Instant::now();
    std::thread::scope(|threads| {
        threads.spawn(|| {
            // As the title's threads have it: the one Rust gives a thread is too small for the handler.
            #[cfg(target_os = "linux")]
            vesuvite_loader::linux::signal::install_thread_altstack();
            let mut round = 0;
            while pool.ordered.costs.faults.load(Relaxed) < FAULTS {
                round += 1;
                // SAFETY: the buffer's RAM; a closed page faults and is opened.
                unsafe { word(round * 7 % PAGES).write_volatile(round) };
            }
            done.store(true, Release);
        });
        while !done.load(Relaxed) {
            take(&mut card);
        }
    });
    take(&mut card);
    let faults = pool.ordered.costs.faults.load(Relaxed);
    for page in 0..PAGES {
        // SAFETY: readable RAM of the buffer.
        assert_eq!(card[page as usize], unsafe { word(page).read_volatile() }, "page {page}");
    }
    assert!(faults >= FAULTS);
    println!("{faults} faults in {:?}; {}", began.elapsed(), pool.ordered.line(1.0));

    // What one write to a closed page costs the thread that writes, all of it.
    let mut whole = std::time::Duration::ZERO;
    for _ in 0..200 {
        take(&mut card);
        let began = Instant::now();
        for page in 0..PAGES {
            // SAFETY: as above.
            unsafe { word(page).write_volatile(u64::MAX) };
        }
        whole += began.elapsed();
    }
    println!("a write to a closed page: {} ns; {}", whole.as_nanos() / (200 * u128::from(PAGES)), pool.ordered.line(200.0));
}

/// Two areas with addresses and no pages, as the start leaves them: the fake's own pages are given back, or their addresses too.
fn bare(units: u64, addresses: bool) -> (Arc<Pool>, Arc<Fake>, u64) {
    let base = AT + units * UNIT;
    let (pool, fake) = pool(base, 2);
    for had in 0..2 {
        assert!(pool.grow(had, Home::Card, UNIT));
        take_away(base + had as u64 * UNIT, addresses);
    }
    (pool, fake, base)
}

/// Takes the pages of the area at `at`, and its addresses unless they are to stay: then no page there can be made.
pub(super) fn take_away(at: u64, addresses_stay: bool) {
    let (at, len) = (at as *mut std::ffi::c_void, UNIT as usize);
    // SAFETY: a whole mapping of the test's own ([`crate::test_pages::map`]).
    let done = unsafe {
        if addresses_stay {
            crate::os::decommit(at, len)
        } else {
            #[cfg(target_os = "linux")]
            let gone = libc::munmap(at, len) == 0;
            #[cfg(windows)]
            let gone = windows_sys::Win32::System::Memory::VirtualFree(at, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) != 0;
            gone
        }
    };
    assert!(done, "{}", std::io::Error::last_os_error());
}

pub(super) fn byte(at: u64) -> u8 {
    assert!(readable(at));
    // SAFETY: asked just now.
    unsafe { (at as *const u8).read_volatile() }
}

#[test]
fn closed_pages_open_again_with_their_bytes_and_go_up() {
    let (pool, fake, at) = ordered(111, false);
    pool.locked(at, 2, LEN);
    store(at + 5000, 5);
    pool.send_written();
    assert_eq!(sent(&fake, at + 5000), [(at, LEN, Some(5))]);
    assert!(!writable(at + 5000), "read-only");
    assert_eq!(pool.ordered.fault(at + 5000, true), Answer::Opened);
    assert!(writable(at + 5000) && byte(at + 5000) == 5);
    closed::shut(at, 3 * PAGE);
    assert!(!readable(at + 5000));
    pool.locked(at, 2, LEN);
    assert!(writable(at) && byte(at + 5000) == 5);
    store(at, 6);
    pool.send_written();
    assert_eq!(sent(&fake, at + 5000), [(at, LEN, Some(5))]);
    assert!(!writable(at) && byte(at) == 6);
}

#[test]
fn pages_never_committed_are_there_when_a_buffer_begins() {
    let (pool, fake, _) = bare(224, true);
    let at = pool.allocate(Kind::Ordered, LEN, 16, maker(false)).unwrap();
    assert!(byte(at) == 0 && byte(at + 3 * PAGE - 1) == 0 && !writable(at));
    pool.send_written();
    assert_eq!(sent(&fake, at), [], "closed, so nothing is noted");
    assert_eq!(pool.ordered.fault(at + PAGE, true), Answer::Opened);
    store(at + PAGE, 1);
    let data = pool.allocate(Kind::Ordered, LEN, 16, Maker { data: true, ..maker(false) }).unwrap();
    store(data, 2);
    pool.send_written();
    assert_eq!(sent(&fake, data), [(at + PAGE, PAGE, None), (data, LEN, Some(2))]);
}

/// In a process of its own: other tests touch closed pages too.
#[test]
fn a_page_that_does_not_open_is_refused_and_nobody_else_opens_it() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_REFUSED", "areas::ordered::tests::a_page_that_does_not_open_is_refused_and_nobody_else_opens_it", |_| ()) {
        return;
    }
    let (pool, fake, base) = bare(228, true);
    let at = pool.allocate(Kind::Ordered, LEN, 16, maker(false)).unwrap();
    let goes_on = |at: u64, write| closed::answered(Some(&pool.ordered), at as usize, 0x1234, write);
    let refused = || pool.ordered.refused.load(Relaxed);

    assert_eq!(pool.ordered.fault(at, false), Answer::Refused, "it can always be read: such a fault is no closed page");
    assert!(!goes_on(at, false) && !writable(at), "and opens nothing");
    assert_eq!((closed::touched(), refused()), (0, 2));
    assert!(goes_on(at + PAGE, true) && writable(at + PAGE), "a write goes on");
    pool.send_written();
    assert_eq!(sent(&fake, at), [(at + PAGE, PAGE, None)]);

    take_away(base, false);
    assert_eq!(pool.ordered.fault(at, true), Answer::Refused);
    assert!(!goes_on(at, true) && !goes_on(at, false));
    pool.locked(at, 2, LEN);
    assert_eq!(pool.ordered.take(), [], "neither a fault nor a lock notes what did not open");
    assert_eq!((closed::touched(), refused()), (0, 5));
    assert!(pool.ordered.line(1.0).ends_with("refused since the start=5"));

    let nobodys = base + UNIT;
    assert!(goes_on(nobodys, true) && closed::touched() == 1, "a page of no buffer opens as before");
}

#[test]
fn a_buffer_whose_first_pages_do_not_come_is_none_and_sends_nothing() {
    let (pool, fake, base) = bare(232, false);
    for data in [false, true] {
        assert!(!pool.ordered.begin(base, 3 * PAGE, false, data));
        assert!(!pool.ordered.holds(base));
        assert_eq!(pool.ordered.take(), [], "data {data}");
        let before = NO_ROOM.get();
        assert_eq!(pool.allocate(Kind::Ordered, LEN, 16, Maker { data, ..maker(false) }), None);
        assert!(NO_ROOM.get() > before);
        assert!(pool.book().holding(base).is_none(), "given back");
        pool.send_written();
        assert_eq!(sent(&fake, base), []);
        assert_eq!(fake.waiting.lock().unwrap().drain(..).count(), 1, "as a free: its range waits for its ticket");
    }
    crate::test_pages::map(base, UNIT as usize, crate::test_pages::Access::None);
    assert_eq!(pool.allocate(Kind::Ordered, LEN, 16, maker(false)), Some(base), "its range serves the next");
    assert!(readable(base) && !writable(base));
}

#[test]
fn a_fault_handler_the_system_did_not_take_is_an_error() {
    assert!(closed::registered(0).is_err_and(|why| why.contains("fault handler")));
    assert_eq!(closed::registered(1), Ok(()));
}

/// Windows takes no single page's address away.
#[cfg(target_os = "linux")]
#[test]
fn a_lock_whose_pages_open_in_part_leaves_none_open_without_a_note() {
    let (pool, fake, at) = ordered(118, false);
    // SAFETY: a page of the test's own mapping.
    assert_eq!(unsafe { libc::munmap((at + 2 * PAGE) as *mut _, PAGE as usize) }, 0);
    pool.locked(at, 2, LEN);
    assert!(!writable(at) && !writable(at + PAGE), "a write there would go up with no submission");
    assert_eq!(pool.ordered.take(), []);
    assert_eq!(pool.ordered.fault(at, true), Answer::Opened);
    store(at, 3);
    pool.send_written();
    assert_eq!(sent(&fake, at), [(at, PAGE, Some(3))], "its own fault notes it");
}
