//! The lanes on their own, over memory of the test's.

use std::cell::Cell;
use std::sync::Barrier;

use super::direct::Readers;
use super::lanes::PIECE_MOST;
use super::*;

type Read<'a> = &'a dyn Fn(usize, *mut u8, usize) -> bool;

/// Title memory and the host for a test: `read`, and `arenas` upload buffers to make, then none.
pub(super) struct Io<'a> {
    read: Read<'a>,
    arenas: Cell<u32>,
    unread: Cell<u64>,
    no_upload: Cell<u64>,
    /// What the card has done ([`Card`]): the last recording and submission begun, and the last of each that has left it.
    pub(super) begun: Cell<(u64, u64)>,
    pub(super) left: Cell<(u64, u64)>,
}

impl<'a> Io<'a> {
    pub(super) fn new(read: Read<'a>, arenas: u32) -> Io<'a> {
        Io { read, arenas: Cell::new(arenas), unread: Cell::new(0), no_upload: Cell::new(0), begun: Cell::new((0, 0)), left: Cell::new((0, 0)) }
    }
}

impl Card for Io<'_> {
    fn readers(&self) -> Readers {
        Readers { recording: self.begun.get().0, submission: self.begun.get().1 }
    }
    fn frontier(&self) -> u64 {
        self.left.get().0 + 1
    }
    fn finished(&self) -> u64 {
        self.left.get().1
    }
}

impl TitleIo for Io<'_> {
    fn read(&self, src: usize, dst: *mut u8, len: usize) -> bool {
        (self.read)(src, dst, len)
    }
    fn unreadable(&self, bytes: u64) {
        self.unread.set(self.unread.get() + bytes);
    }
    fn make(&self, want: Want) -> Option<Made> {
        self.arenas.set(self.arenas.get().checked_sub(1)?);
        Some(arena(&want))
    }
    fn no_upload_memory(&self, bytes: u64) {
        self.no_upload.set(self.no_upload.get() + bytes);
    }
}

/// Upload memory of its own, whose buffer's id is its CPU address in 1 MiB.
fn arena(want: &Want) -> Made {
    let layout = std::alloc::Layout::from_size_align(crate::staging::TEST_ARENA as usize, 1 << 20).unwrap();
    // SAFETY: a size that is not 0; never freed, as the copies point into it.
    let data = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!data.is_null());
    let id = u32::try_from(data as usize >> 20).unwrap_or_else(|_| panic!("{data:p}"));
    want.made_for_test(id, data)
}

/// The bytes a copy sends.
pub(super) fn sent(q: &Queued) -> &'static [u8] {
    // SAFETY: a piece of a leaked arena.
    unsafe { std::slice::from_raw_parts((((q.buffer.id().index() as usize) << 20) + q.offset as usize) as *const u8, q.len as usize) }
}

pub(super) fn fill(src: usize, dst: *mut u8, len: usize) -> bool {
    // SAFETY: upload memory of `len` bytes.
    unsafe { std::ptr::write_bytes(dst, src as u8, len) };
    true
}

/// Lanes of a heap over `[0, end)`, the first fill taken, with `own` as the card's own ranges.
fn fed(end: usize, own: &[(usize, usize)]) -> Lanes {
    let lanes = Lanes::new();
    assert!(lanes.fill((0, end), None, &Mutex::new(Checks::new()), &Io::new(&fill, 1), || {}));
    // By a submission that never ends, whatever other tests say has: its upload memory is not cut again.
    assert_eq!(spans(&lanes.take(u64::MAX)), [(0, end as u64)]);
    lanes.set_own(own.to_vec());
    lanes
}

pub(super) fn spans(queued: &[Queued]) -> Vec<(u64, u64)> {
    queued.iter().map(|q| (q.at, q.len)).collect()
}

#[test]
fn pieces_outside_the_cards_own_memory_are_queued_with_their_bytes() {
    let lanes = fed(0x1000, &[(0x40, 0x80), (0xc0, 0x100), (0x140, 0x180)]);
    let read = |src: usize, dst: *mut u8, len: usize| src != 0x80 && src != 0x180 && fill(src, dst, len);
    let io = Io::new(&read, 1);
    let mut out = QueueOutcome::default();
    lanes.announce(3, 0, 0x1c0, Event::WriteBack, None, &mut out, &io);
    assert_eq!((&out.succeeded[..], &out.failed[..]), (&[(0, 0x40), (0x100, 0x140)][..], &[(0x80, 0xc0), (0x180, 0x1c0)][..]));
    assert_eq!(io.unread.get(), 0x80);
    assert_eq!(lanes.waiting(), 2, "what could not be read holds no upload memory");
    let taken = lanes.take(9);
    assert_eq!(spans(&taken), [(0, 0x40), (0x100, 0x40)]);
    assert!(sent(&taken[0]).iter().all(|&b| b == 0) && sent(&taken[1]).iter().all(|&b| b == 0));
    assert_eq!((lanes.waiting(), lanes.has_queued()), (0, false));
    let (counts, used) = lanes.counts();
    assert_eq!((counts.events[Event::WriteBack as usize], counts.refused, used), ([2, 0x80], [1, 0xc0], 1));
    assert_eq!(lanes.counts().0.refused, [0, 0], "each count is given once");
}

#[test]
fn an_announcement_is_cut_to_the_heap_and_to_short_pieces() {
    let end = 4 * PIECE_MOST;
    let lanes = fed(end, &[]);
    let io = Io::new(&fill, 4);
    let mut out = QueueOutcome::default();
    lanes.announce(0, 2 * PIECE_MOST + 16, 8 * PIECE_MOST, Event::Flip, None, &mut out, &io);
    let from = 2 * PIECE_MOST + 16;
    assert_eq!(out.succeeded, [(from, from + PIECE_MOST), (from + PIECE_MOST, end)]);
    assert!(out.failed.is_empty());
    lanes.announce(0, end, 64, Event::Flip, None, &mut out, &io);
    assert_eq!(out.succeeded.len(), 2, "outside the heap there is nothing");
}

#[test]
fn before_the_first_fill_an_announcement_is_dropped_and_counted() {
    let lanes = Lanes::new();
    let mut out = QueueOutcome::default();
    lanes.announce(0, 0x100, 0x40, Event::Material, None, &mut out, &Io::new(&fill, 1));
    assert_eq!(out.failed, [(0x100, 0x140)]);
    assert!(!lanes.has_queued() && lanes.take(1).is_empty());
    assert_eq!(lanes.counts().0.dropped, [1, 0x40]);
}

#[test]
fn a_fill_that_fails_leaves_the_heap_not_fed() {
    let never = |_: usize, _: *mut u8, _: usize| false;
    let (lanes, checks) = (Lanes::new(), Mutex::new(Checks::new()));
    let unreadable = Io::new(&never, 1);
    assert!(!lanes.fill((0x1000, 0x2000), None, &checks, &unreadable, || panic!("nothing to publish")));
    let no_memory = Io::new(&fill, 0);
    let lanes = Lanes::new();
    assert!(!lanes.fill((0x1000, 0x2000), None, &checks, &no_memory, || panic!("nothing to publish")));
    assert_eq!((unreadable.unread.get(), no_memory.no_upload.get()), (0x1000, 0x1000));
    assert_eq!(lanes.range(), None);
    let published = Cell::new(0);
    for first in [true, false] {
        assert_eq!(lanes.fill((0x1000, 0x2000), None, &checks, &Io::new(&fill, 1), || published.set(published.get() + 1)), first);
    }
    assert_eq!((published.get(), lanes.range()), (1, Some((0x1000, 0x2000))));
}

#[test]
fn a_want_of_upload_memory_goes_on_from_its_piece_or_fails_the_rest() {
    let lanes = fed(0x1000, &[(0x10, 0x20), (0x30, 0x40)]);
    let io = Io::new(&fill, 0);
    let mut out = QueueOutcome::default();
    lanes.announce(1, 0, 0x100, Event::WriteBack, None, &mut out, &io);
    assert_eq!((out.failed, io.no_upload.get()), (vec![(0, 0x100)], 0x100));
    let io = Io::new(&fill, 1);
    let mut out = QueueOutcome::default();
    lanes.announce(1, 0, 0x100, Event::WriteBack, None, &mut out, &io);
    assert_eq!((out.succeeded, io.arenas.get()), (vec![(0, 0x10), (0x20, 0x30), (0x40, 0x100)], 0), "one arena for all three");
}

#[test]
fn an_arena_is_cut_again_only_after_the_submission_that_took_its_pieces() {
    let arena = super::lanes::ARENA as usize;
    let lanes = fed(arena, &[]);
    let arenas = Io::new(&fill, 100);
    let fill_arena = || {
        lanes.announce(0, 0, arena, Event::Flip, None, &mut (), &arenas);
        100 - arenas.arenas.get()
    };
    assert_eq!([fill_arena(), fill_arena()], [1, 2], "nothing was taken: all of it is still to be sent");
    let _ = lanes.take(0);
    assert_eq!(fill_arena(), 2, "taken by a submission that has finished");
    let _ = lanes.take(u64::MAX);
    assert_eq!([fill_arena(), fill_arena()], [2, 3], "one was free, the others were taken by one that has not");
}

#[test]
fn a_held_lane_is_left_out_of_a_trim_and_a_poisoned_one_goes_on() {
    let lanes = &fed(0x1000, &[]);
    let (entered, done) = (&Barrier::new(2), &Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let read = |src: usize, dst: *mut u8, len: usize| {
                entered.wait();
                done.wait();
                fill(src, dst, len)
            };
            lanes.announce(5, 0, 0x40, Event::Flip, None, &mut (), &Io::new(&read, 1));
        });
        entered.wait();
        assert!(lanes.trim(0, 0).is_empty(), "it does not wait");
        done.wait();
    });
    assert_eq!(lanes.take(2).len(), 1);
    let panics = |_: usize, _: *mut u8, _: usize| panic!("a read that unwinds");
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lanes.announce(5, 0, 0x40, Event::Flip, None, &mut (), &Io::new(&panics, 1))));
    assert!(unwound.is_err());
    lanes.announce(5, 0x80, 0x40, Event::Flip, None, &mut (), &Io::new(&fill, 1));
    assert_eq!(spans(&lanes.take(3)), [(0x80, 0x40)], "what was not read is not sent");
}

/// A send waits for a copy still being read whose place is before one it takes: leaving it for the next send would put older bytes over newer ones.
#[test]
fn a_send_leaves_no_copy_behind_one_it_takes() {
    let lanes = &fed(0x1000, &[]);
    let (entered, go) = (&Barrier::new(2), &Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let read = |src: usize, dst: *mut u8, len: usize| {
                entered.wait();
                go.wait();
                fill(src, dst, len)
            };
            lanes.announce(1, 0, 0x40, Event::Flip, None, &mut (), &Io::new(&read, 1));
        });
        entered.wait();
        lanes.announce(2, 0, 0x40, Event::Flip, None, &mut (), &Io::new(&fill, 1));
        let taker = scope.spawn(move || lanes.take(4));
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!taker.is_finished(), "the first copy is still being read");
        go.wait();
        let taken = taker.join().unwrap();
        assert_eq!(taken.len(), 2);
        assert!(taken[0].place < taken[1].place);
    });
}

/// While a thread reads its bytes, another writes the same ones and announces them. The slower one read what lay there before, so its copy must go first, however late it is queued.
#[test]
fn bytes_read_before_another_threads_write_are_sent_before_that_threads_copy() {
    let lanes = fed(0x1000, &[]);
    let nested = Io::new(&|_, dst, len| fill(2, dst, len), 1);
    let slow = |_: usize, dst: *mut u8, len: usize| {
        let read = fill(1, dst, len);
        lanes.announce(2, 0, 0x40, Event::WriteBack, None, &mut (), &nested);
        read
    };
    lanes.announce(1, 0, 0x40, Event::WriteBack, None, &mut (), &Io::new(&slow, 1));
    let taken = lanes.take(5);
    assert_eq!(taken.iter().map(|q| sent(q)[0]).collect::<Vec<_>>(), [1, 2], "the newer bytes last");
}

/// Threads write ranges that overlap and hand them to each other, while sends go out: at the end the card has what title memory has. Each range has one writer at a time, as the title's own locks and jobs see to; half of the announcements run at once with the next writer's.
#[test]
fn whatever_threads_write_and_hand_on_the_card_ends_with_the_last_bytes() {
    const BLOCK: usize = 256;
    const BLOCKS: usize = 24;
    let end = BLOCK * BLOCKS;
    let title: &[AtomicU64] = Box::leak((0..end / 8).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice());
    let lanes = &fed(end, &[]);
    let read = |src: usize, dst: *mut u8, len: usize| {
        for (i, word) in title[src / 8..(src + len) / 8].iter().enumerate() {
            // SAFETY: upload memory of `len` bytes, on 16.
            unsafe { dst.cast::<u64>().add(i).write(word.load(Ordering::Relaxed)) };
        }
        true
    };
    let writers: &[Mutex<()>] = &(0..BLOCKS).map(|_| Mutex::new(())).collect::<Vec<_>>();
    let running = &AtomicU64::new(6);
    let mut card = vec![0u8; end];
    let mut land = |copies: Vec<Queued>| {
        for q in &copies {
            card[q.at as usize..][..q.len as usize].copy_from_slice(sent(q));
        }
    };
    std::thread::scope(|scope| {
        for t in 0..6u64 {
            scope.spawn(move || {
                let read = |src: usize, dst: *mut u8, len: usize| read(src, dst, len);
                let io = Io::new(&read, 1000);
                let mut seed = t + 1;
                let mut next = |n: u64| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    (seed >> 33) % n
                };
                for round in 0..4_000u64 {
                    let first = next(BLOCKS as u64 - 2) as usize;
                    let count = 1 + next(3) as usize;
                    // In order, so that two writers never wait for each other.
                    let mine: Vec<_> = writers[first..first + count].iter().map(|w| w.lock().unwrap()).collect();
                    for word in &title[first * BLOCK / 8..(first + count) * BLOCK / 8] {
                        word.store(t << 56 | round, Ordering::Relaxed);
                    }
                    let kept = (round % 2 == 0).then_some(mine);
                    lanes.announce(t as usize, first * BLOCK, count * BLOCK, Event::WriteBack, None, &mut (), &io);
                    drop(kept);
                }
                running.fetch_sub(1, Ordering::Release);
            });
        }
        let mut number = 2;
        while running.load(Ordering::Acquire) != 0 {
            land(lanes.take(number));
            number += 1;
        }
    });
    land(lanes.take(u64::MAX));
    let now: Vec<u8> = title.iter().flat_map(|w| w.load(Ordering::Relaxed).to_le_bytes()).collect();
    assert!(card == now, "first difference at {:?}", card.iter().zip(&now).position(|(a, b)| a != b));
}

/// With a check, what goes up and what the check keeps are the same bytes in the same order.
#[test]
fn a_checked_announcement_is_kept_in_the_model_and_only_where_it_was_queued() {
    let page = crate::watch::PAGE;
    let lanes = fed(4 * page, &[(0x100, 0x200)]);
    let mut checks = Checks::new();
    checks.verify.baseline(0, 4 * page, |_, _| Some((10, Vec::new())));
    checks.model = Some(vec![0; 4 * page]);
    let read = |src: usize, dst: *mut u8, len: usize| src == 0 && fill(0xab, dst, len);
    let mut out = QueueOutcome::default();
    lanes.announce(0, 0, 0x400, Event::WriteBack, Some(Checked { checks: &mut checks, record: true }), &mut out, &Io::new(&read, 1));
    assert_eq!((out.succeeded, out.failed), (vec![(0, 0x100)], vec![(0x200, 0x400)]));
    assert_eq!((&checks.verify.announced_bytes[..], &checks.verify.announced[..]), (&[(0, 0x100)][..], &[(0, 1)][..]));
    let model = checks.model.as_ref().unwrap();
    assert!(model[..0x100].iter().all(|&b| b == 0xab) && model[0x100..0x200].iter().all(|&b| b == 0));
    let taken = lanes.take(2);
    assert_eq!((spans(&taken), sent(&taken[0])), (vec![(0, 0x100)], &model[..0x100]));
    lanes.announce(0, 0, 0x100, Event::Flip, Some(Checked { checks: &mut checks, record: false }), &mut (), &Io::new(&read, 1));
    assert_eq!(checks.verify.announced_bytes.len(), 1, "one of the check's own is not the title's");
}

#[test]
fn a_failed_range_is_counted_and_said_once_a_frame() {
    let before = FAILED[UNREAD].load(Ordering::Relaxed);
    unreadable(64);
    unreadable(32);
    assert_eq!(FAILED[UNREAD].load(Ordering::Relaxed), before + 2);
    assert_eq!(FAILED_SAID.load(Ordering::Relaxed), crate::queue::presented());
}

#[test]
fn contiguous_copies_become_one_in_place_and_in_order() {
    let a = HostBuffer::new(BufferId::from_parts(0x7901, 1));
    let b = HostBuffer::new(BufferId::from_parts(0x7902, 1));
    let mk = |buf: &HostBuffer, offset, at, len| Queued { buffer: buf.clone(), offset, arena: Some(0), at, len, place: 0 };
    let input = vec![
        mk(&a, 0, 0x100, 64),
        mk(&a, 64, 0x140, 0),
        mk(&a, 64, 0x140, 32),
        mk(&a, 96, 0x160, 16),
        mk(&b, 0, 0x170, 32),
        mk(&a, 112, 0x190, 64),
        mk(&a, 176, 0x1b0, 64),
    ];
    let ptr_before = input.as_ptr();
    let cap_before = input.capacity();
    let out = coalesce_contiguous(input);
    assert_eq!(out.as_ptr(), ptr_before, "coalescing happens in place without reallocating");
    assert_eq!(out.capacity(), cap_before);
    let spans: Vec<(BufferId, u64, u64, u64)> = out.iter().map(|q| (q.buffer.id(), q.offset, q.at, q.len)).collect();
    assert_eq!(
        spans,
        vec![
            (a.id(), 0, 0x100, 112),
            (b.id(), 0, 0x170, 32),
            (a.id(), 112, 0x190, 64),
            (a.id(), 176, 0x1b0, 64),
        ],
        "contiguous same-buffer slices merge across dropped empty slices while buffer boundaries and overlaps stay ordered"
    );
    let overflow = coalesce_contiguous(vec![
        mk(&a, 0, 0, u64::MAX - 8),
        mk(&a, u64::MAX - 8, u64::MAX - 8, 16),
    ]);
    assert_eq!(overflow.len(), 2, "overflowing lengths stay split");
}

/// [`outside`] as it was before [`next_outside`]: the reference.
fn outside_by_filter(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[test]
fn next_outside_matches_the_vec_form_for_random_skips() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 33) % n) as usize
    };
    for _ in 0..10_000 {
        let mut points: Vec<usize> = (0..2 * next(5)).map(|_| next(256)).collect();
        points.sort_unstable();
        points.dedup();
        let skip: Vec<(usize, usize)> = points.chunks_exact(2).map(|p| (p[0], p[1])).collect();
        let (a, b) = (next(300), next(300));
        let (from, to) = (a.min(b), a.max(b));
        assert_eq!(outside(from, to, &skip), outside_by_filter(from, to, &skip), "[{from}, {to}) without {skip:?}");
    }
}
