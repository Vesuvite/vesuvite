use super::*;
use super::rings::Picked;
use std::sync::atomic::AtomicBool;

pub(super) use crate::test_pages::readable;
use crate::test_pages::{Access, map};

pub(super) const AT: u64 = 0x76_0000_0000;

/// RAM of the test's at the areas' addresses, and tickets reached by hand.
#[derive(Default)]
pub(super) struct Fake {
    refuse: AtomicBool,
    /// Ranges `[start, end)` where `area` returns `address_refused = true`.
    refused_ranges: Mutex<Vec<(u64, u64)>>,
    /// If non-zero, any single `area` larger than this returns `address_refused = true`.
    max_area_len: AtomicU64,
    /// New memory holds what somebody else left in it.
    used: AtomicBool,
    made: Mutex<Vec<(u64, Home)>>,
    pub(super) waiting: Mutex<Vec<Arc<Lease>>>,
    /// Freed ranges whose ticket is reached and which nobody has let go yet.
    reached: Mutex<Vec<Arc<Lease>>>,
    /// Sends queued, by address and bytes, with the leases they hold.
    pub(super) sent: Mutex<Vec<(u64, u64, Arc<Lease>)>>,
    /// The bytes of each, as they were then.
    pub(super) bytes: Mutex<Vec<Vec<u8>>>,
    /// No upload memory: no send is taken.
    pub(super) full: AtomicBool,
    /// The bytes of each area.
    pub(super) lens: Mutex<Vec<u64>>,
    /// The last serial of a list the card has finished.
    finished: AtomicU64,
    /// Those it has not finished were never sent.
    unsent: AtomicBool,
}

impl Card for Arc<Fake> {
    fn area(&self, at: u64, len: u64, home: Home) -> Result<(), crate::fixed::MakeRefused> {
        if self.refuse.load(Relaxed) {
            return Err(crate::fixed::MakeRefused { address_refused: false });
        }
        let max_len = self.max_area_len.load(Relaxed);
        if max_len != 0 && len > max_len {
            return Err(crate::fixed::MakeRefused { address_refused: true });
        }
        if self.refused_ranges.lock().unwrap().iter().any(|&(s, e)| at < e && s < at + len) {
            return Err(crate::fixed::MakeRefused { address_refused: true });
        }
        map(at, len as usize, if home == Home::Card { Access::None } else { Access::Write });
        if self.used.load(Relaxed) && home != Home::Card {
            // SAFETY: the mapping just made.
            unsafe { std::ptr::write_bytes(at as *mut u8, 0x77, len as usize) };
        }
        self.made.lock().unwrap().push((at, home));
        self.lens.lock().unwrap().push(len);
        Ok(())
    }
    fn zero(&self, at: u64, len: u64) {
        // The mapping is zero but for what `area` left there.
        if self.used.load(Relaxed) {
            // SAFETY: as there.
            unsafe { std::ptr::write_bytes(at as *mut u8, 0, len as usize) };
        }
    }
    fn retire(&self, freed: Arc<Lease>) {
        self.waiting.lock().unwrap().push(freed);
    }
    fn send(&self, at: u64, len: u64, lease: Arc<Lease>) -> bool {
        assert!(readable(at) && readable(at + len - 1), "the send reads the title's bytes before they are closed");
        if self.full.load(Relaxed) {
            return false;
        }
        // SAFETY: readable, as asked above.
        self.bytes.lock().unwrap().push(unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) }.to_vec());
        self.sent.lock().unwrap().push((at, len, lease));
        true
    }
    fn open(&self, lists: &mut Vec<u64>, _mark: bool) -> Open {
        let live = lists.iter().copied().find(|serial| *serial > self.finished.load(Relaxed));
        match self.unsent.load(Relaxed) {
            true => Open { running: None, unsent: live },
            false => Open { running: live, unsent: None },
        }
    }
    fn catch_up(&self) {}
    fn reap(&self) {
        let reached = std::mem::take(&mut *self.reached.lock().unwrap());
        drop(reached);
    }
}

pub(super) fn pool(at: u64, units: u64) -> (Arc<Pool>, Arc<Fake>) {
    pool_on(at, units, false)
}

pub(super) fn pool_on(at: u64, units: u64, small: bool) -> (Arc<Pool>, Arc<Fake>) {
    let fake = Arc::new(Fake::default());
    (Pool::new(TitleRange { at, len: units * UNIT }, small, Box::new(fake.clone())), fake)
}

pub(super) fn maker(ring: bool) -> Maker {
    Maker { bind: 4, mem_flags: 5, ring: ring.then_some(1), data: false }
}

#[test]
fn a_buffer_reads_zero_and_its_memory_waits_for_the_ticket() {
    let (pool, fake) = pool(AT, 3);
    assert!(pool.grow(0, Home::Mapped, UNIT) && pool.grow(1, Home::Card, UNIT));
    let a = pool.allocate(Kind::Written, 1000, 16, maker(false)).unwrap();
    // SAFETY: the buffer's bytes, in the test's mapping.
    unsafe { std::ptr::write_bytes(a as *mut u8, 0x77, 1000) };
    pool.free(a);
    let b = pool.allocate(Kind::Written, 1000, 16, maker(false)).unwrap();
    assert_ne!(a, b, "a list may still read it");
    fake.waiting.lock().unwrap().clear();
    let c = pool.allocate(Kind::Written, 1000, 16, maker(false)).unwrap();
    assert_eq!(c, a);
    // SAFETY: as above.
    let bytes = unsafe { std::slice::from_raw_parts(c as *const u8, 1000) };
    assert!(bytes.iter().all(|&b| b == 0));
    assert_eq!(fake.made.lock().unwrap().len(), 2);
}

#[test]
fn an_area_full_of_waiting_ranges_makes_one_in_ram_and_a_full_window_refuses() {
    let at = AT + 136 * UNIT;
    // One place for mapped memory, three for the rest; nothing may lie in the last.
    let (pool, fake) = pool(at, 4);
    assert!(pool.grow(0, Home::Mapped, UNIT));
    let big = UNIT / 2;
    let a = pool.allocate(Kind::Written, big, 16, maker(false)).unwrap();
    pool.free(a);
    let b = pool.allocate(Kind::Written, big, 16, maker(false)).unwrap();
    assert_eq!(fake.made.lock().unwrap()[1..], [(at + UNIT, Home::Ram), (at + 2 * UNIT, Home::Ram)], "no place left for mapped memory");
    assert_eq!(b, at + UNIT);
    assert_eq!(pool.allocate(Kind::Written, big, 16, maker(false)), Some(at + 2 * UNIT));
    assert_eq!(pool.allocate(Kind::Written, big, 16, maker(false)), None, "all full, the window too");
    assert_eq!(pool.allocate(Kind::Card, 64, 16, maker(false)), None);
    fake.waiting.lock().unwrap().clear();
    assert_eq!(pool.allocate(Kind::Written, big, 16, maker(false)), Some(a), "its ticket is reached");
}

#[test]
fn ranges_the_card_is_done_with_are_taken_before_another_area_is_made() {
    let (pool, fake) = pool(AT + 56 * UNIT, 2);
    let a = pool.allocate(Kind::Written, UNIT / 2, 16, maker(false)).unwrap();
    pool.free(a);
    let done = std::mem::take(&mut *fake.waiting.lock().unwrap());
    fake.reached.lock().unwrap().extend(done);
    assert_eq!(pool.allocate(Kind::Written, UNIT / 2, 16, maker(false)), Some(a));
    assert_eq!(fake.made.lock().unwrap().len(), 2, "the second stands behind the first");
}

#[test]
fn a_refused_area_refuses_the_buffer_and_the_next_ask_tries_again() {
    let (pool, fake) = pool(AT + 16 * UNIT, 2);
    fake.refuse.store(true, Relaxed);
    let before = NO_ROOM.get();
    assert_eq!(pool.allocate(Kind::Both, 64, 16, maker(true)), None);
    assert!(NO_ROOM.get() > before);
    fake.refuse.store(false, Relaxed);
    assert_eq!(pool.allocate(Kind::Both, 64, 16, maker(true)), Some(AT + 16 * UNIT));
}

#[test]
fn a_card_only_buffer_is_zeroed_by_the_card_when_its_memory_was_used() {
    let (pool, fake) = pool(AT + 24 * UNIT, 2);
    let a = pool.allocate(Kind::Card, 5000, 16, maker(false)).unwrap();
    assert!(pool.zeros.lock().unwrap().is_empty(), "new memory is zero");
    pool.free(a);
    fake.waiting.lock().unwrap().clear();
    let b = pool.allocate(Kind::Card, 100, 16, maker(false)).unwrap();
    assert_eq!(b, a);
    assert_eq!(*pool.zeros.lock().unwrap(), [(a, a + 4096)]);
}

#[test]
fn a_lock_opens_a_card_only_buffer_and_its_free_closes_it() {
    let (pool, _fake) = pool(AT + 32 * UNIT, 2);
    let a = pool.allocate(Kind::Card, 5000, 16, maker(false)).unwrap();
    assert!(closed::holds(a as usize));
    assert!(pool.open(a));
    // SAFETY: opened just now.
    unsafe { ((a + 4999) as *mut u8).write_volatile(9) };
    assert!(readable(a) && readable(a + 4999) && !readable(a + 8192), "its own pages alone");
    pool.free(a);
    assert!(!readable(a) && !readable(a + 4999), "closed again");
    assert!(!closed::touch(a as usize - 1, 0x1234, true), "below the areas: not ours");
}

#[test]
fn a_touch_outside_a_lock_opens_one_page_and_is_counted() {
    let (pool, _fake) = pool(AT + 48 * UNIT, 2);
    let a = pool.allocate(Kind::Card, 9000, 16, maker(false)).unwrap();
    let before = closed::touched();
    assert!(closed::touch(a as usize + 5000, 0x1234, true));
    assert_eq!(closed::touched(), before + 1);
    assert!(!readable(a) && readable(a + 4096) && !readable(a + 8192));
    pool.free(a);
    assert!(!readable(a + 4096), "its free closes it, no lock seen");
}

#[test]
fn an_unlock_closes_a_card_only_buffer_and_keeps_its_bytes() {
    let (pool, fake) = pool(AT + 64 * UNIT, 2);
    let a = pool.allocate(Kind::Card, 5000, 16, maker(false)).unwrap();
    let write = |byte: u8| {
        assert!(pool.open(a));
        // SAFETY: opened for this store.
        unsafe { ((a + 10) as *mut u8).write_volatile(byte) };
    };
    write(9);
    // A second lock meanwhile: the first unlock leaves the pages open.
    assert!(pool.open(a));
    pool.unlocking(a, 2, 5000);
    assert!(readable(a));
    pool.unlocking(a, 1, 5000);
    assert!(!readable(a) && !readable(a + 4999), "closed, and a touch outside a lock faults");
    assert_eq!(fake.sent.lock().unwrap().iter().map(|s| (s.0, s.1)).collect::<Vec<_>>(), [(a, 5000)], "the write's bytes alone, a read sends none");
    assert!(pool.open(a));
    // SAFETY: opened just now.
    assert_eq!(unsafe { ((a + 10) as *const u8).read_volatile() }, 9, "the bytes of the lock before");
    pool.unlocking(a, 1, 5000);
}

#[test]
fn a_waiting_send_holds_the_range_of_a_freed_buffer() {
    let (pool, fake) = pool(AT + 72 * UNIT, 2);
    let size = UNIT - (64 << 10);
    let a = pool.allocate(Kind::Card, size, 16, maker(false)).unwrap();
    assert!(pool.open(a));
    pool.unlocking(a, 2, 64);
    pool.free(a);
    fake.waiting.lock().unwrap().clear();
    assert_eq!(pool.allocate(Kind::Card, size, 16, maker(false)), None, "its ticket is reached, and the send would still write there");
    fake.sent.lock().unwrap().clear();
    assert_eq!(pool.allocate(Kind::Card, size, 16, maker(false)), Some(a));
}

/// Members written for frame after frame, `ahead` of the one being rendered, whose ten lists have the serials 10 * frame + 1 and up. After each turn from frame 4 on: in use, and the next frame unfinished. The card is done with the lists of all frames but the last `behind` before the one rendered, as the title's own wait makes it.
fn turns(at: u64, by: Picked, members: u64, ahead: u64, behind: u64) -> [u64; 3] {
    let (pool, fake) = pool(at, 2);
    let ring: Vec<u64> = (0..members).map(|_| pool.allocate(Kind::Written, 64, 16, maker(true)).unwrap()).collect();
    let buffer = |at| pool.book().holding(at).unwrap().1.clone();
    for rendered in 2..12u64 {
        fake.finished.store(10 * (rendered - behind), Relaxed);
        let frame = rendered + ahead;
        // A few lists before the lock and the rest after it.
        for serial in 10 * rendered + 1..=10 * rendered + 10 {
            pool.frames.lock().unwrap().names(rendered as u32, serial);
            if serial % 10 == 4 {
                let at = ring[(frame % members) as usize];
                pool.ring_locked(at, &buffer(at), Some(Pick { by, frame: frame as u32, ahead: ahead as u32 }));
            }
        }
    }
    let counts = &pool.counts.rings[by as usize];
    let other = &pool.counts.rings[1 - by as usize];
    assert_eq!((counts.later.load(Relaxed), counts.ahead.load(Relaxed), other.later.load(Relaxed)), (10 - members, ahead, 0));
    [&counts.in_use, &counts.next_unfinished, &counts.first].map(|c| c.load(Relaxed))
}

/// [`RING_IN_USE`] counts for the whole process: the tests that raise it take turns.
fn in_use_counted() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn a_ring_member_is_in_use_by_the_frame_it_was_written_for_whoever_wrote_it() {
    let _alone = in_use_counted();
    let before = RING_IN_USE.get();
    // Frame R is rendered, R-1 is on the card.
    assert_eq!(turns(AT + 160 * UNIT, Picked::Render, 2, 0, 1), [0, 8, 2], "R-2 is done; a read of last frame's member would not be");
    assert_eq!(turns(AT + 162 * UNIT, Picked::Render, 3, 0, 1), [0, 0, 3]);
    assert_eq!(turns(AT + 164 * UNIT, Picked::Game, 3, 1, 1), [0, 7, 3], "R-2, and its reader R-1 is not done");
    assert_eq!(turns(AT + 166 * UNIT, Picked::Game, 2, 1, 1), [8, 8, 2], "R-1 is on the card");
    assert_eq!(turns(AT + 168 * UNIT, Picked::Render, 2, 0, 2), [8, 8, 2], "a title that waited for less");
    assert!(RING_IN_USE.get() >= before + 16, "the process's count, which other tests raise too");
}

#[test]
fn a_member_of_a_list_never_sent_is_counted_apart_and_a_case_in_use_is_named_in_the_next_line() {
    let _alone = in_use_counted();
    let (pool, fake) = pool(AT + 88 * UNIT, 2);
    let at = pool.allocate(Kind::Written, 64, 16, maker(true)).unwrap();
    let buffer = pool.book().holding(at).unwrap().1.clone();
    let write = |frame| pool.ring_locked(at, &buffer, Some(Pick { by: Picked::Render, frame, ahead: 0 }));
    pool.frames.lock().unwrap().names(1, 11);
    write(1);
    fake.unsent.store(true, Relaxed);
    write(2);
    assert!(pool.line().contains("rings_render[in_use=0 of=1 unsent=1"), "{}", pool.line());
    assert_eq!(*pool.counts.last_in_use.lock().unwrap(), None);
    pool.frames.lock().unwrap().names(2, 12);
    fake.unsent.store(false, Relaxed);
    write(3);
    let case = pool.counts.last_in_use.lock().unwrap().take().expect("named");
    assert!(case.contains(&format!("{at:#x}+0x40 bind=0x4")) && case.contains("written_for=2 not_done=12"), "{case}");
}

#[test]
fn locks_are_counted_by_what_they_mean_for_a_running_list() {
    let (pool, _fake) = pool(AT + 40 * UNIT, 2);
    let ring = pool.allocate(Kind::Written, 64, 16, maker(true)).unwrap();
    let plain = pool.allocate(Kind::Written, 64, 16, maker(false)).unwrap();
    for _ in 0..2 {
        for at in [ring, plain] {
            pool.locked(at, 2, 64);
            pool.unlocking(at, 2, 64);
        }
    }
    pool.locked(plain, 1, 64);
    pool.unlocking(plain, 1, 64);
    pool.locked(plain, 3, 64);
    pool.unlocking(plain, 3, 64);
    let counted: Vec<u64> = pool.counts.locks.iter().map(|c| c.load(Relaxed)).collect();
    assert_eq!(counted, [2, 1, 2, 1, 0], "ring, first, again, read, card-only");
    let line = pool.line();
    assert!(line.contains("rings_render[in_use=0 of=0") && line.contains("rings_game[in_use=0 of=0") && line.contains("rings_no_frame=2 rings_sent_after="), "no title, no frame: {line}");
    assert!(line.contains("cpu[areas=1 in_ram=1 buffers=2") && line.contains("locks[ring=2 first=1 again=2 read=1 card_only=0 read_write=1]"), "{line}");
}

#[test]
fn an_unknown_heap_or_no_areas_changes_nothing() {
    assert!(POOL.get().is_none(), "no test makes the process's areas");
    assert_eq!((to_cut(0x1234), allocate(64, 16), size_of(BUFFER_AREAS.at)), (None, None, None));
    assert!(!freed(BUFFER_AREAS.at) && !opened_for_lock(BUFFER_AREAS.at));
    assert!(take_zeros().is_empty());
}

/// Waits until no thread makes an area.
fn made_ahead(pool: &Pool) {
    let idle = |wait| {
        std::thread::sleep(wait / 1000);
        (!pool.making_ahead.load(Relaxed)).then_some(())
    };
    crate::test_child::within_waits(10_000, idle).expect("the thread is done");
}

#[test]
fn with_little_memory_mapped_areas_come_in_small_steps_ahead_of_need_and_ram_after_that() {
    let at = AT + 120 * UNIT;
    // Two places of 64 MiB for mapped memory, four for the rest.
    let (pool, fake) = pool_on(at, 6, true);
    for had in 0..4 {
        assert!(pool.grow(had, Home::Mapped, STEP_ON_SMALL));
    }
    let mib = |n: u64| n << 20;
    let give = |size| pool.allocate(Kind::Written, size, 16, maker(false)).unwrap();
    let made = || fake.made.lock().unwrap().clone();
    assert_eq!(give(mib(8)), at);
    made_ahead(&pool);
    assert_eq!(made().len(), 4, "enough is left");
    let second = give(mib(4));
    made_ahead(&pool);
    assert_eq!(made()[4..], [(at + mib(64), Home::Mapped)], "made before anyone needs it, right behind the others");
    assert_eq!((second / mib(16), give(mib(5))), (at / mib(16), at + mib(16)));
    // Card-only memory never lies between: the layer tells mapped memory by its addresses.
    assert_eq!(pool.allocate(Kind::Card, 64, 16, maker(false)), Some(at + 2 * UNIT));
    let mapped = std::iter::from_fn(|| {
        let given = give(mib(12));
        made_ahead(&pool);
        (given < at + 2 * UNIT).then_some(given)
    });
    assert_eq!(mapped.last(), Some(at + mib(112)), "with the card's memory behind it, the last place for mapped memory is of use too");
    // The last 9 MiB in one piece; what is left is less than an allocation is made ahead for, and there is no place for more.
    assert_eq!(give(mib(9)) / mib(16), at / mib(16) + 1);
    made_ahead(&pool);
    assert!(pool.no_more_mapped.load(Relaxed), "its places are used");
    assert_eq!(made()[5..], [(at + 2 * UNIT, Home::Card), (at + 3 * UNIT, Home::Card), (at + mib(80), Home::Mapped), (at + mib(96), Home::Mapped), (at + mib(112), Home::Mapped), (at + 4 * UNIT, Home::Ram), (at + 4 * UNIT + mib(16), Home::Ram)]);
    assert_eq!(fake.lens.lock().unwrap()[10..], [mib(16), mib(48)]);
    assert_eq!(give(mib(1)) / UNIT, at / UNIT, "mapped memory first");
}

#[test]
fn with_room_the_next_area_of_either_memory_is_made_ahead_of_need() {
    let at = AT + 144 * UNIT;
    // Four places for mapped memory, eight for the card's alone; two of each at the start, the second behind the first.
    let (pool, fake) = pool_on(at, 12, false);
    assert!(pool.grow(0, Home::Mapped, UNIT) && pool.grow(1, Home::Mapped, UNIT) && pool.grow(2, Home::Card, UNIT) && pool.grow(3, Home::Card, UNIT));
    let made = || fake.made.lock().unwrap().clone();
    for (kind, home, first) in [(Kind::Written, Home::Mapped, at), (Kind::Card, Home::Card, at + 4 * UNIT)] {
        let give = |size| pool.allocate(kind, size, 16, maker(false)).unwrap();
        let had = made().len();
        assert_eq!(give(UNIT / 2), first);
        made_ahead(&pool);
        assert_eq!(made().len(), had, "enough is left");
        give(UNIT / 2 - (4 << 20));
        made_ahead(&pool);
        assert_eq!(made()[had..], [(first + 2 * UNIT, home)], "made before anyone needs it");
        assert_eq!(give(UNIT / 2), first + UNIT);
        made_ahead(&pool);
        assert_eq!(made().len(), had + 1);
        // Little left again, but the card is done with a freed buffer: its room comes back, and no area is made.
        pool.free(first);
        let freed = std::mem::take(&mut *fake.waiting.lock().unwrap());
        fake.reached.lock().unwrap().extend(freed);
        give(UNIT / 2 - (4 << 20));
        made_ahead(&pool);
        assert_eq!((made().len(), give(UNIT / 2)), (had + 1, first));
    }
}

#[test]
fn a_card_that_gives_no_more_mapped_memory_is_asked_once() {
    let at = AT + 128 * UNIT;
    let (pool, fake) = pool_on(at, 6, true);
    fake.refuse.store(true, Relaxed);
    assert_eq!(pool.allocate(Kind::Both, 64, 16, maker(false)), None);
    fake.refuse.store(false, Relaxed);
    assert_eq!(pool.allocate(Kind::Both, 64, 16, maker(false)), Some(at + 2 * UNIT));
    assert_eq!(*fake.made.lock().unwrap(), [(at + 2 * UNIT, Home::Ram), (at + 2 * UNIT + STEP, Home::Ram)]);
}

/// Whether `len` bytes from `at` lie in areas made, with no gap.
fn covered(fake: &Fake, at: u64, len: u64) -> bool {
    let (made, lens) = (fake.made.lock().unwrap(), fake.lens.lock().unwrap());
    let mut from = at;
    while let Some(end) = made.iter().zip(lens.iter()).map(|((at, _), len)| (*at, at + len)).find(|a| a.0 <= from && from < a.1).map(|a| a.1) {
        if end >= at + len {
            return true;
        }
        from = end;
    }
    false
}

/// A shader reads a table bound by address up to 36 MiB past its first byte, whatever the title's data says. Behind every buffer lie as many bytes of the
/// areas', and those nothing was handed out from read zero, whoever had the memory before.
#[test]
fn a_read_far_behind_any_buffer_meets_memory_and_zeros_where_nobody_was() {
    use vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL;
    for (at, small) in [(AT + 172 * UNIT, true), (AT + 184 * UNIT, false)] {
        let (pool, fake) = pool_on(at, 12, small);
        for i in 0..40u64 {
            let kind = Kind::ALL[i as usize % 3];
            let size = [100, 3 << 20, 11 << 20, 70 << 20][i as usize % 4];
            let Some(given) = pool.allocate(kind, size, 16, maker(false)) else { continue };
            made_ahead(&pool);
            assert!(covered(&fake, given, size + ROOT_VIEW_TAIL), "{given:#x}+{size:#x} {kind:?}, small {small}");
        }
        assert!(fake.made.lock().unwrap().len() > 6);
    }
    let (pool, fake) = pool_on(AT + 196 * UNIT, 3, true);
    fake.used.store(true, Relaxed);
    let given = pool.allocate(Kind::Written, 4096, 16, maker(false)).unwrap();
    // SAFETY: covered by the fake's mappings, as asked first.
    assert!(covered(&fake, given, ROOT_VIEW_TAIL) && unsafe { std::slice::from_raw_parts(given as *const u8, ROOT_VIEW_TAIL as usize) }.iter().all(|&b| b == 0));
}

/// The area that would do stays closed while the card refuses the one behind it, and the title's buffer takes the way of no room.
#[test]
fn a_refused_area_behind_another_leaves_that_one_closed() {
    let at = AT + 216 * UNIT;
    let (pool, fake) = pool(at, 4);
    assert!(pool.grow(0, Home::Mapped, UNIT) && pool.grow(1, Home::Card, UNIT));
    assert_eq!(pool.allocate(Kind::Written, 64, 16, maker(false)), Some(at), "the card's area stands behind it");
    fake.refuse.store(true, Relaxed);
    let before = NO_ROOM.get();
    assert_eq!(pool.allocate(Kind::Card, 64, 16, maker(false)), None);
    assert!(NO_ROOM.get() > before);
    fake.refuse.store(false, Relaxed);
    assert_eq!(pool.allocate(Kind::Card, 64, 16, maker(false)), Some(at + UNIT));
}

/// Four areas of RAM at the start hold four buffers of a whole area: the card's own stand behind the last.
#[test]
fn where_ram_is_the_way_the_start_makes_as_many_areas_as_of_mapped_memory_and_asks_the_card_for_none() {
    const HERE: u64 = 0x7a_0000_0000;
    let whole = UNIT - (64 << 10);
    let (pool, fake) = pool(HERE, 24);
    assert_eq!(pool.first_written(true), Ok([0, 4 * UNIT]));
    for had in 4..10 {
        assert!(pool.grow(had, Home::Card, UNIT));
    }
    let ram = HERE + 8 * UNIT;
    for i in 0..4 {
        assert_eq!(pool.allocate(Kind::Written, whole, 16, maker(false)), Some(ram + i * UNIT));
        assert_eq!(pool.book().areas(), 10);
    }
    assert!(fake.made.lock().unwrap().iter().all(|&(_, home)| home != Home::Mapped));

    let (small, _) = pool_on(HERE + 24 * UNIT, 6, true);
    assert_eq!(small.first_written(true), Ok([0, 6 * STEP_ON_SMALL]));
    let (mapped, _) = pool_on(HERE + 30 * UNIT, 24, false);
    assert_eq!(mapped.first_written(false), Ok([4 * UNIT, 0]));
    let (none, fake) = pool_on(HERE + 54 * UNIT, 24, false);
    fake.refuse.store(true, Relaxed);
    assert_eq!(none.first_written(false), Ok([0, 0]), "the end of the start says it");
    let why = none.first_written(true).unwrap_err();
    assert!(why.starts_with("0 of the 4 areas of 64 MiB of RAM"), "{why}");
}

#[test]
fn startup_ram_coalesces_skips_refused_holes_and_falls_back_by_chunk() {
    const BASE: u64 = 0x7c_0000_0000;
    // Case 1: small card coalesces 6 x 16 MiB into one 96 MiB backing range.
    let (pool_a, fake_a) = pool_on(BASE, 12, true);
    let ram_a = BASE + 4 * UNIT;
    assert_eq!(pool_a.first_written(true), Ok([0, 6 * STEP_ON_SMALL]));
    assert_eq!(*fake_a.made.lock().unwrap(), [(ram_a, Home::Ram)]);
    assert_eq!(*fake_a.lens.lock().unwrap(), [6 * STEP_ON_SMALL]);
    assert_eq!(pool_a.book().areas(), 6);
    assert_eq!(pool_a.allocate(Kind::Written, 4096, 16, maker(false)), Some(ram_a));

    // Case 2: driver refuses the second 16 MiB slot (exact Windows NVIDIA 0x1db1000000 failure); coalesced startup skips past the hole.
    let (pool_b, fake_b) = pool_on(BASE + 12 * UNIT, 12, true);
    let ram_b = BASE + 16 * UNIT;
    fake_b.refused_ranges.lock().unwrap().push((ram_b + STEP_ON_SMALL, ram_b + 2 * STEP_ON_SMALL));
    assert_eq!(pool_b.first_written(true), Ok([0, 6 * STEP_ON_SMALL]));
    let shifted = ram_b + 6 * STEP_ON_SMALL;
    assert_eq!(*fake_b.made.lock().unwrap(), [(shifted, Home::Ram)]);
    assert_eq!(pool_b.allocate(Kind::Written, 4096, 16, maker(false)), Some(shifted));
    assert!(pool_b.grow(6, Home::Ram, STEP_ON_SMALL), "subsequent runtime growth continues contiguously");
    assert_eq!(fake_b.made.lock().unwrap()[1], (shifted + 6 * STEP_ON_SMALL, Home::Ram));

    // Case 3: driver rejects 96 MiB coalesced buffers AND refuses the second 16 MiB slot; falls back to contiguous 16 MiB chunks past the hole.
    let (pool_c, fake_c) = pool_on(BASE + 24 * UNIT, 12, true);
    let ram_c = BASE + 28 * UNIT;
    fake_c.max_area_len.store(STEP_ON_SMALL, Relaxed);
    fake_c.refused_ranges.lock().unwrap().push((ram_c + STEP_ON_SMALL, ram_c + 2 * STEP_ON_SMALL));
    // Slot 0 succeeded before slot 1 failed, followed by 6 contiguous chunks at slots 2..8.
    assert_eq!(pool_c.first_written(true), Ok([0, 7 * STEP_ON_SMALL]));
    assert_eq!(pool_c.book().areas(), 7);
    assert_eq!(pool_c.allocate(Kind::Written, 4096, 16, maker(false)), Some(ram_c + 2 * STEP_ON_SMALL));

    // Case 4: runtime grow skips a refused VA hole for Home::Ram, and fails closed when all slots are refused.
    let (pool_d, fake_d) = pool_on(BASE + 36 * UNIT, 6, true);
    let ram_d = BASE + 38 * UNIT;
    assert_eq!(pool_d.first_written(true), Ok([0, 6 * STEP_ON_SMALL]));
    let hole = ram_d + 6 * STEP_ON_SMALL;
    fake_d.refused_ranges.lock().unwrap().push((hole, hole + STEP_ON_SMALL));
    assert!(pool_d.grow(6, Home::Ram, STEP_ON_SMALL));
    assert_eq!(fake_d.made.lock().unwrap().last().copied(), Some((hole + STEP_ON_SMALL, Home::Ram)));

    let (pool_e, fake_e) = pool_on(BASE + 42 * UNIT, 6, true);
    fake_e.refused_ranges.lock().unwrap().push((BASE + 42 * UNIT, BASE + 48 * UNIT));
    let err = pool_e.first_written(true).unwrap_err();
    assert!(err.starts_with("0 of the 6 areas of 16 MiB of RAM"), "{err}");
}
