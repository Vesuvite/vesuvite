//! Files read by the kernel into buffers of [`Kind::Ordered`].

use std::io::{Read, Write};
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
#[cfg(windows)]
use std::os::windows::io::FromRawHandle;

use super::super::tests::{AT, maker, pool};
use super::tests::{LEN, byte, ordered, sent, store, take_away};
use super::*;
use crate::test_pages::writable;

/// The kernel reads a pipe that holds `there` bytes of `with` into `[at, at + len)`; how many it wrote.
fn read_in(at: u64, len: u64, there: usize, with: u8) -> usize {
    let (mut from, mut to) = std::io::pipe().unwrap();
    to.write_all(&vec![with; there]).unwrap();
    drop(to);
    // SAFETY: RAM of the test's buffer, opened for this write.
    from.read(unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len as usize) }).unwrap()
}

#[test]
fn a_whole_read_goes_up_and_its_pages_close() {
    let (pool, fake, at) = ordered(120, false);
    let write = pool.ordered.kernel_writes(at, at + LEN).unwrap();
    assert_eq!(read_in(at, LEN, LEN as usize, 4), LEN as usize);
    pool.ordered.kernel_wrote(write);
    pool.send_written();
    assert_eq!(sent(&fake, at + LEN - 1), [(at, LEN, Some(4))]);
    assert!(!writable(at) && !writable(at + LEN - 1));
}

#[test]
fn another_threads_write_beside_a_short_read_goes_up() {
    let (pool, fake, at) = ordered(122, false);
    let write = pool.ordered.kernel_writes(at, at + LEN).unwrap();
    // A submission in between leaves the pages open.
    pool.send_written();
    sent(&fake, at);
    std::thread::scope(|threads| {
        threads.spawn(|| store(at + 2 * PAGE, 9));
        assert_eq!(read_in(at, LEN, 100, 4), 100);
    });
    assert_eq!(pool.ordered.costs.faults.load(Relaxed), 0, "the page was open: no fault told of the write");
    pool.ordered.kernel_wrote(write);
    pool.send_written();
    assert_eq!(sent(&fake, at + 2 * PAGE), [(at, LEN, Some(9))], "past what the read reports, and sent");
    assert_eq!(byte(at), 4);
}

#[test]
fn a_failed_read_sends_the_bytes_there_were() {
    let (pool, fake, at) = ordered(124, true);
    store(at, 6);
    pool.send_written();
    sent(&fake, at);
    let write = pool.ordered.kernel_writes(at, at + LEN).unwrap();
    pool.send_written();
    sent(&fake, at);
    let (_from, mut to) = std::io::pipe().unwrap();
    to.write_all(&[1]).unwrap();
    // SAFETY: as in [`read_in`]; the end of a pipe that is written cannot be read.
    let failed = unsafe {
        #[cfg(target_os = "linux")]
        let mut file = std::fs::File::from_raw_fd(std::os::fd::IntoRawFd::into_raw_fd(to));
        #[cfg(windows)]
        let mut file = std::fs::File::from_raw_handle(std::os::windows::io::IntoRawHandle::into_raw_handle(to));
        file.read(std::slice::from_raw_parts_mut(at as *mut u8, LEN as usize))
    };
    assert!(failed.is_err());
    pool.ordered.kernel_wrote(write);
    pool.send_written();
    assert_eq!(sent(&fake, at), [(at, LEN, Some(6))], "what the card has already");
    assert!(!writable(at));
}

#[test]
fn a_page_two_reads_share_stays_open_until_the_second_is_done() {
    let (pool, fake, at) = ordered(126, false);
    let first = pool.ordered.kernel_writes(at, at + PAGE + 10).unwrap();
    let second = pool.ordered.kernel_writes(at + PAGE + 10, at + LEN).unwrap();
    read_in(at, PAGE + 10, PAGE as usize + 10, 1);
    pool.ordered.kernel_wrote(first);
    pool.send_written();
    assert!(writable(at + PAGE) && writable(at + 2 * PAGE));
    sent(&fake, at);
    read_in(at + PAGE + 10, LEN - PAGE - 10, (LEN - PAGE - 10) as usize, 2);
    pool.ordered.kernel_wrote(second);
    pool.send_written();
    assert_eq!(sent(&fake, at + PAGE + 10), [(at, LEN, Some(2))]);
    assert!(byte(at + PAGE) == 1 && !writable(at) && !writable(at + PAGE));
    assert!(pool.ordered.kernel().is_empty());
}

#[test]
fn a_read_whose_pages_do_not_open_does_not_begin() {
    let base = AT + 256 * UNIT;
    let (pool, _fake) = pool(base, 2);
    let at = pool.allocate(Kind::Ordered, LEN, 16, maker(false)).unwrap();
    take_away(base, false);
    assert!(pool.ordered.kernel_writes(at, at + LEN).is_none());
    assert_eq!(pool.ordered.take(), []);
    assert!(pool.ordered.kernel().is_empty(), "no read is under way");
}

/// Windows takes no single page's address away.
#[cfg(target_os = "linux")]
#[test]
fn a_read_whose_pages_open_in_part_closes_them_but_for_another_reads() {
    let (pool, fake, at) = ordered(130, false);
    let other = pool.ordered.kernel_writes(at, at + 10).unwrap();
    pool.send_written();
    sent(&fake, at);
    // SAFETY: a page of the test's own mapping.
    assert_eq!(unsafe { libc::munmap((at + 2 * PAGE) as *mut _, PAGE as usize) }, 0);
    assert!(pool.ordered.kernel_writes(at, at + LEN).is_none());
    assert!(writable(at) && !writable(at + PAGE), "the other read goes on");
    assert_eq!(pool.ordered.take(), [(at, at + 2 * PAGE)], "never the page that is not there");
    pool.ordered.kernel_wrote(other);
}

/// By the layer's own way in, at the areas' own addresses: in a process of its own.
#[test]
fn the_caller_gets_an_error_before_it_reads() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_KERNEL_REFUSED", "areas::ordered::kernel_tests::the_caller_gets_an_error_before_it_reads", |_| ()) {
        return;
    }
    let (pool, _fake) = pool(BUFFER_AREAS.at, 2);
    assert!(POOL.set(pool.clone()).is_ok());
    let at = pool.allocate(Kind::Ordered, LEN, 16, maker(false)).unwrap();
    drop(crate::kernel_write_begins(at as usize, LEN as usize).expect("opens"));
    assert_eq!(pool.ordered.take(), [(at, at + 3 * PAGE)]);
    assert_eq!((pool.ordered.kernel().len(), KERNEL_REFUSED.get()), (0, 0));
    take_away(BUFFER_AREAS.at, false);
    assert_eq!(crate::kernel_write_begins(at as usize, LEN as usize).err(), Some(PagesRefused));
    assert_eq!((pool.ordered.kernel().len(), KERNEL_REFUSED.get()), (0, 1));
}
