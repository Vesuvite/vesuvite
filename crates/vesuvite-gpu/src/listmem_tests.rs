//! The pool over plain memory of the test's own, with a clock the test turns.

use super::*;
use crate::reclaim::ReclaimEpoch;

#[derive(Default)]
struct Clock {
    epoch: ReclaimEpoch<Rest>,
    submitted: Mutex<[u64; 3]>,
    no_more: std::sync::atomic::AtomicBool,
    no_card: std::sync::atomic::AtomicBool,
    ram_alone: std::sync::atomic::AtomicBool,
    refuse_coalesced: std::sync::atomic::AtomicBool,
    /// Segments of card memory asked for.
    card_asked: AtomicU64,
    made: Mutex<Vec<usize>>,
    made_ranges: Mutex<Vec<(usize, usize)>>,
}

impl Clock {
    fn submit(&self) -> u64 {
        let mut s = self.submitted.lock().unwrap();
        s[0] += 1;
        s[0]
    }
    fn finish(&self, submission: u64) {
        drop(self.epoch.reap([submission, 0, 0]));
    }
    fn end(&self, list: u64) {
        drop(self.epoch.end(list));
    }
}

impl Card for Arc<Clock> {
    fn range(&self, at: usize, len: usize, kind: MemoryKind) -> Result<(), crate::fixed::MakeRefused> {
        self.card_asked.fetch_add(u64::from(kind == MemoryKind::CardMapped), Relaxed);
        if self.refuse_coalesced.load(Relaxed) && len > SEGMENT {
            return Err(crate::fixed::MakeRefused { address_refused: true });
        }
        let made = !self.no_more.load(Relaxed) && (kind != MemoryKind::CardMapped || !self.no_card.load(Relaxed));
        if made {
            // What somebody else left there.
            bytes(at, len).fill(0x77);
            self.made.lock().unwrap().push(at);
            self.made_ranges.lock().unwrap().push((at, len));
            Ok(())
        } else {
            Err(crate::fixed::MakeRefused { address_refused: false })
        }
    }
    fn ram_alone(&self) -> bool {
        self.ram_alone.load(Relaxed)
    }
    fn retire(&self, rest: Rest) {
        let submitted = *self.submitted.lock().unwrap();
        drop(self.epoch.retire_now(submitted, [rest]));
    }
}

/// A pool with room for `segments` and what lies behind them, over memory that stays for the run.
fn pool(segments: usize) -> (Arc<Pool>, Arc<Clock>) {
    let layout = std::alloc::Layout::from_size_align((segments + BEHIND) * SEGMENT, SEGMENT).unwrap();
    // SAFETY: a size that is not 0; never freed.
    let at = unsafe { std::alloc::alloc_zeroed(layout) } as usize;
    assert_ne!(at, 0);
    let clock = Arc::new(Clock::default());
    (Pool::new(at, Box::new(clock.clone())), clock)
}

fn granules(pool: &Pool) -> u64 {
    let bits: u64 = pool.lock().iter().flat_map(|b| b.0).map(|w| u64::from(w.count_ones())).sum();
    assert_eq!(bits, pool.taken.load(Relaxed));
    bits
}

fn bytes(at: usize, len: usize) -> &'static mut [u8] {
    // SAFETY: memory of the test's pool, used by one thread at a time.
    unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) }
}

#[test]
fn lists_released_out_of_order_give_their_granules_back_after_their_own_submissions() {
    let (pool, clock) = pool(1);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (list_a, list_b) = (clock.epoch.begin(), clock.epoch.begin());
    let in_a = pool.allocate(&mut a, 100, 0).unwrap();
    let in_b = pool.allocate(&mut b, 100, 0).unwrap();
    assert_eq!(granules(&pool), 2 * PER_LIST as u64);
    clock.end(list_a);
    let sent_a = clock.submit();
    clock.end(list_b);
    let sent_b = clock.submit();
    drop(b);
    assert_eq!((granules(&pool), pool.waiting.load(Relaxed)), (8, 4), "B is let go, its submission runs");
    clock.finish(sent_a);
    assert_eq!(granules(&pool), 8, "A's submission is not B's");
    drop(a);
    assert_eq!(pool.waiting.load(Relaxed), 8, "A let go after B's submission started waits for that too");
    let mut c = Vec::new();
    let in_c = pool.allocate(&mut c, 100, 0).unwrap();
    assert!(in_c != in_a && in_c != in_b, "memory that rests is not handed out");
    clock.finish(sent_b);
    assert_eq!((granules(&pool), pool.waiting.load(Relaxed)), (4, 0), "only C's");
}

#[test]
fn memory_of_a_list_reset_unsent_waits_for_the_lists_recorded_then() {
    let (pool, clock) = pool(1);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (list_a, list_b) = (clock.epoch.begin(), clock.epoch.begin());
    let in_a = pool.allocate(&mut a, 64, 0).unwrap();
    pool.allocate(&mut b, 64, 0).unwrap();
    drop(std::mem::take(&mut a));
    clock.end(list_a);
    let list_a = clock.epoch.begin();
    assert_eq!(pool.waiting.load(Relaxed), 4, "B is recorded and not sent, and may name A's memory");
    assert_ne!(pool.allocate(&mut a, 64, 0), Some(in_a));
    let sent_b = clock.submit();
    clock.end(list_b);
    clock.finish(sent_b);
    assert_eq!(pool.waiting.load(Relaxed), 0, "B has run; A's new recording began after the reset");
    clock.end(list_a);
}

#[test]
fn memory_handed_out_again_is_zero() {
    let (pool, clock) = pool(1);
    let mut chunks = Vec::new();
    let at = pool.allocate(&mut chunks, 5000, 0).unwrap();
    bytes(at, 5000).fill(0xa5);
    drop(std::mem::take(&mut chunks));
    clock.finish(clock.submit());
    let again = pool.allocate(&mut chunks, 3990, 0).unwrap();
    assert_eq!(again, at);
    assert!(bytes(again, 3990).iter().all(|&b| b == 0));
    assert_eq!(bytes(at, 5000)[4000], 0xa5, "the requested size only, to the end of its last 32 bytes");
}

#[test]
fn every_alignment_is_kept_and_the_low_eight_bits_are_zero() {
    let (pool, _clock) = pool(1);
    let mut chunks = Vec::new();
    let mut last = 0..0;
    for alignment in [1, 16, 256, 4096, 65536, 1, 0] {
        let at = pool.allocate(&mut chunks, 100, alignment).unwrap();
        assert!(at.is_multiple_of(alignment.max(1)) && at & 0xff == 0, "{alignment}: {at:#x}");
        assert!(!last.contains(&at), "{alignment}: over the hand-out before");
        last = at..at + 100;
    }
    let at = pool.allocate(&mut chunks, 100, 1 << 20).unwrap();
    assert!(at.is_multiple_of(1 << 20));
    let refused = REFUSED.get();
    assert_eq!(pool.allocate(&mut chunks, 100, 3000), None, "no power of two");
    assert!(REFUSED.get() > refused);
}

#[test]
fn a_request_up_to_a_segment_fits_and_a_larger_one_is_refused_and_counted() {
    let (pool, _clock) = pool(3);
    let mut chunks = Vec::new();
    let small = pool.allocate(&mut chunks, 10, 0).unwrap();
    let shared = PER_LIST * GRANULE;
    assert!(pool.allocate(&mut chunks, shared, 0).is_some());
    assert_eq!(granules(&pool), 8, "256 KiB fill the granules a list takes");
    assert!(pool.allocate(&mut chunks, shared + 1, 0).is_some());
    assert_eq!(granules(&pool), 13, "one byte more takes a run of its own");
    assert_eq!(pool.lock().len(), 1);
    let whole = pool.allocate(&mut chunks, SEGMENT, 0).unwrap();
    assert_eq!((pool.lock().len(), whole), (2, pool.at + SEGMENT));
    assert!(chunks.iter().map(|c| c.count).sum::<usize>() as u64 == granules(&pool) && small != whole);
    let refused = REFUSED.get();
    assert_eq!(pool.allocate(&mut chunks, SEGMENT + 1, 0), None);
    assert!(REFUSED.get() > refused);
    assert_eq!(granules(&pool), 13 + 256, "a refusal takes nothing");
}

#[test]
fn a_run_of_its_own_leaves_the_granules_handed_out_from_in_use() {
    let (pool, _clock) = pool(1);
    let mut chunks = Vec::new();
    let first = pool.allocate(&mut chunks, 256, 0).unwrap();
    pool.allocate(&mut chunks, 1 << 20, 0).unwrap();
    assert_eq!(pool.allocate(&mut chunks, 256, 0), Some(first + 256));
}

#[test]
fn a_pool_used_up_refuses_until_its_granules_are_back() {
    let (pool, clock) = pool(1);
    let mut chunks = Vec::new();
    pool.allocate(&mut chunks, SEGMENT, 0).unwrap();
    clock.no_more.store(true, Relaxed);
    let mut other = Vec::new();
    let refused = REFUSED.get();
    assert_eq!(pool.allocate(&mut other, 1, 0), None);
    assert!(REFUSED.get() > refused && other.is_empty());
    drop(chunks);
    assert_eq!(pool.allocate(&mut other, 1, 0), Some(pool.at), "nothing was live: back at once");
    assert!(pool.line().starts_with("list_memory: calls=3 bytes=16777218 peak_granules=256 of=256 waiting_for_ticket=0 segments=1 in_ram=0 "));
}

#[test]
fn the_first_segment_is_the_cards_and_later_ones_or_a_refused_first_are_in_ram() {
    let in_ram = |pool: &Pool| (pool.lock().len(), pool.in_ram.load(Relaxed));
    let (pool_a, _clock) = pool(2);
    assert!(pool_a.grow(), "at start, before any ask");
    assert_eq!(in_ram(&pool_a), (1, 0));
    let mut chunks = Vec::new();
    pool_a.allocate(&mut chunks, SEGMENT, 0).unwrap();
    assert_eq!(in_ram(&pool_a), (1, 0), "the segment made at start serves the first ask");
    pool_a.allocate(&mut chunks, 1, 0).unwrap();
    assert_eq!(in_ram(&pool_a), (2, 1));

    let (pool_b, clock) = pool(1);
    clock.no_card.store(true, Relaxed);
    assert!(pool_b.grow());
    assert_eq!((in_ram(&pool_b), clock.card_asked.load(Relaxed)), ((1, 1), 1));

    let (pool_c, clock) = pool(1);
    clock.ram_alone.store(true, Relaxed);
    assert!(pool_c.grow());
    assert_eq!((in_ram(&pool_c), clock.card_asked.load(Relaxed)), ((1, 1), 0), "where RAM is the way the card is not asked, so nothing is refused");
    assert_eq!(*clock.made_ranges.lock().unwrap(), [(pool_c.at, (1 + BEHIND) * SEGMENT)]);
    assert!(bytes(pool_c.at, (1 + BEHIND) * SEGMENT).iter().all(|&b| b == 0), "coalesced startup range is zeroed");

    let (pool_d, clock) = pool(1);
    clock.ram_alone.store(true, Relaxed);
    clock.refuse_coalesced.store(true, Relaxed);
    assert!(pool_d.grow(), "address-refused coalesced range falls back to per-segment ranges");
    assert_eq!(*clock.made_ranges.lock().unwrap(), (0..1 + BEHIND).map(|i| (pool_d.at + i * SEGMENT, SEGMENT)).collect::<Vec<_>>());
}

#[test]
fn zeros_lie_behind_the_last_segment_lists_get_memory_from() {
    const { assert!(BEHIND * SEGMENT >= 36 << 20) };
    let (pool, clock) = pool(2);
    let mut chunks = Vec::new();
    for n in 1..=2 {
        let at = pool.allocate(&mut chunks, SEGMENT, 0).unwrap();
        bytes(at, SEGMENT).fill(0xa5);
        assert_eq!(*clock.made.lock().unwrap(), (0..n + BEHIND).map(|i| pool.at + i * SEGMENT).collect::<Vec<_>>());
        assert!(bytes(at + SEGMENT, BEHIND * SEGMENT).iter().all(|&b| b == 0));
    }
    // Nothing is handed out when what must lie behind it cannot be made.
    clock.no_more.store(true, Relaxed);
    assert_eq!((pool.allocate(&mut chunks, 1, 0), pool.lock().len()), (None, 2));
}

/// The range is there and the card gives nothing: lists have no memory of their own, and the run no records.
#[test]
fn a_range_without_a_segment_is_no_memory() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_LIST_MEMORY", "listmem::tests::a_range_without_a_segment_is_no_memory", |_| ()) {
        return;
    }
    assert!(!made());
    let why = open(AT as usize).expect_err("a failed first growth is passed on");
    assert!(why.contains("no memory at 0x1fc0000000") && why.ends_with("(list memory 0x1fc0000000+0x1000000: no backend)"), "{why}");
    assert!(POOL.get().is_some() && !made(), "no backend, so no memory");
}
