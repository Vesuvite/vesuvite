//! One maker, many who wait: over a block of 1,000 bytes, and over the two users' own queues.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Barrier};

use super::*;

const BLOCK: u64 = 1000;
/// So many slices that a test that gets there is a test that failed: 20 s.
const LONG: u32 = 400;
const THREADS: usize = 16;

/// A block, numbered; letting it go must find the lock free and be no part of the maker's turn.
struct Block {
    number: usize,
    used: u64,
    given_back: Option<Arc<GivenBack>>,
}

struct GivenBack {
    lock: Mutex<Option<Room>>,
    /// The numbers of the blocks, as they were let go.
    order: Mutex<Vec<usize>>,
    under_the_lock: AtomicBool,
}

impl Drop for Block {
    fn drop(&mut self) {
        let Some(back) = self.given_back.take() else { return };
        back.order.lock().unwrap().push(self.number);
        // Another thread may hold it for a moment; this one must not, and then it would never come free.
        let until = Instant::now() + Duration::from_secs(5);
        while back.lock.try_lock().is_err() {
            if Instant::now() > until {
                back.under_the_lock.store(true, SeqCst);
                return;
            }
            std::thread::yield_now();
        }
    }
}

enum Memory {
    Own(u64),
    Block(Block),
}

#[derive(Default)]
struct Room {
    block: Option<Block>,
    making: Option<Making>,
}

impl Cuts for Room {
    type Made = Memory;
    /// The block (0: a buffer of its own), and the bytes in it.
    type Cut = (usize, u64, u64);

    fn making(&mut self) -> &mut Option<Making> {
        &mut self.making
    }

    fn cut(&mut self, len: u64, made: Option<Memory>) -> Result<(Self::Cut, Option<Memory>), Lacks> {
        if len > BLOCK / 4 {
            return Err(Lacks::Own(len));
        }
        let back = if self.block.as_ref().is_none_or(|b| b.used + len > BLOCK) {
            match made {
                Some(Memory::Block(b)) => self.block.replace(b).map(Memory::Block),
                _ => return Err(Lacks::Block),
            }
        } else {
            made
        };
        let b = self.block.as_mut().unwrap();
        b.used += len;
        Ok(((b.number, b.used - len, b.used), back))
    }

    fn own(made: Memory) -> Option<Self::Cut> {
        match made {
            Memory::Own(bytes) => Some((0, 0, bytes)),
            Memory::Block(_) => None,
        }
    }

    fn unused(made: &Memory) -> bool {
        matches!(made, Memory::Block(b) if b.used == 0)
    }
}

/// The makings under way and made; a making takes a moment, as the driver's does.
#[derive(Default)]
struct Maker {
    begun: AtomicUsize,
    at_once: AtomicUsize,
    most_at_once: AtomicUsize,
}

impl Maker {
    fn block(&self) -> usize {
        self.most_at_once.fetch_max(self.at_once.fetch_add(1, SeqCst) + 1, SeqCst);
        std::thread::sleep(Duration::from_millis(3));
        self.at_once.fetch_sub(1, SeqCst);
        self.begun.fetch_add(1, SeqCst) + 1
    }

    fn make(&self, lacks: Lacks) -> Result<Memory, ()> {
        Ok(match lacks {
            Lacks::Own(bytes) => Memory::Own(bytes),
            Lacks::Block => Memory::Block(Block { number: self.block(), used: 0, given_back: None }),
        })
    }
}

/// `f` on each of the threads at once.
fn at_once<R: Send>(f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let start = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS)
            .map(|t| {
                let (f, start) = (&f, &start);
                scope.spawn(move || {
                    start.wait();
                    f(t)
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

fn cut<E>(blocks: &Blocks, lock: &Mutex<Option<Room>>, len: u64, make: impl Fn(Lacks) -> Result<Memory, E>) -> Result<(usize, u64, u64), Option<E>> {
    blocks.cut_within(lock, len, make, [LONG; 2], |told, state, slice| told.wait_timeout(state, slice).unwrap().0)
}

/// `wait`, with the guard's life said, which a closure alone does not.
fn waiting<'a, F: Fn(&Condvar, MutexGuard<'a, Option<Room>>, Duration) -> MutexGuard<'a, Option<Room>>>(_: &'a Mutex<Option<Room>>, wait: F) -> F {
    wait
}

fn making(lock: &Mutex<Option<Room>>) -> Option<u64> {
    lock.lock().unwrap().as_ref().unwrap().making.as_ref().map(|m| m.turn)
}

#[test]
fn many_that_find_the_block_full_get_one_new_block() {
    let full = Room { block: Some(Block { number: 0, used: BLOCK, given_back: None }), making: None };
    let (lock, blocks, maker) = (Mutex::new(Some(full)), Blocks::new("test"), Maker::default());
    let mut cuts = at_once(|_| cut(&blocks, &lock, 40, |lacks| maker.make(lacks)).unwrap());
    cuts.sort_unstable();
    assert_eq!(cuts, (0..THREADS as u64).map(|i| (1, i * 40, i * 40 + 40)).collect::<Vec<_>>(), "all from the one block, side by side");
    let [made, unused, waited, overdue] = blocks.counts();
    assert_eq!([made, unused, overdue], [1, 0, 0]);
    assert!(waited < THREADS as u64, "{waited}");
}

/// Over some 500 blocks: never two makers, no byte given twice, none beyond a block, and no block made that nobody used. A thread that others keep from the lock while [`LONG`] blocks come and go is outrun and gets a buffer of its own; on a full PC that happens.
#[test]
fn over_many_blocks_no_byte_is_given_twice_and_none_is_made_for_nothing() {
    let (lock, blocks, maker) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default());
    let all = at_once(|t| {
        let mut random = t as u64 * 7919 + 1;
        (0..300)
            .map(|_| {
                random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let len = 1 + (random >> 40) % 300;
                (len, cut(&blocks, &lock, len, |lacks| maker.make(lacks)).unwrap())
            })
            .collect::<Vec<_>>()
    });
    let mut cuts: Vec<(usize, u64, u64)> = Vec::new();
    let mut outrun = 0;
    for (len, (block, from, to)) in all.into_iter().flatten() {
        assert_eq!(to - from, len);
        assert!(block == 0 || len <= BLOCK / 4, "a long one has a buffer of its own");
        outrun += u64::from(block == 0 && len <= BLOCK / 4);
        if block != 0 {
            assert!(to <= BLOCK);
            cuts.push((block, from, to));
        }
    }
    cuts.sort_unstable();
    assert!(cuts.windows(2).all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1), "two cuts share bytes");
    let made = maker.begun.load(SeqCst);
    assert_eq!((1..=made).filter(|n| cuts.binary_search_by_key(n, |c| c.0).is_err()).count(), 0, "every block was cut from");
    assert_eq!(maker.most_at_once.load(SeqCst), 1);
    assert_eq!(blocks.counts()[..2], [made as u64, 0]);
    assert_eq!(blocks.outrun.load(SeqCst), outrun, "a short one has a buffer of its own only if its thread was outrun");
    assert!(made > 400 && blocks.counts()[3] == 0);
}

/// The making fails once: its thread is told, and the next one makes the block for the rest.
#[test]
fn after_a_making_that_failed_the_next_who_waits_tries() {
    let (lock, blocks, maker, failed) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default(), AtomicBool::new(false));
    let make = |lacks| if failed.swap(true, SeqCst) { maker.make(lacks) } else { std::thread::sleep(Duration::from_millis(3)); Err(()) };
    let cuts = at_once(|_| cut(&blocks, &lock, 40, make));
    assert_eq!(cuts.iter().filter(|c| **c == Err(Some(()))).count(), 1, "one refusal, as the driver gave one");
    assert!(cuts.iter().flatten().all(|c| c.0 == 1));
    assert_eq!([blocks.counts()[0], blocks.counts()[3]], [1, 0]);
}

/// It always fails: each thread is told, once, and none waits on.
#[test]
fn when_no_block_can_be_made_every_thread_is_told() {
    let (lock, blocks, tries) = (Mutex::new(None::<Room>), Blocks::new("test"), AtomicUsize::new(0));
    let make = |_: Lacks| -> Result<Memory, usize> { Err(tries.fetch_add(1, SeqCst)) };
    let mut told: Vec<usize> = at_once(|_| cut(&blocks, &lock, 40, make)).into_iter().map(|c| c.unwrap_err().unwrap()).collect();
    told.sort_unstable();
    assert_eq!(told, (0..THREADS).collect::<Vec<_>>());
    assert_eq!(blocks.counts()[3], 0);
    assert_eq!(making(&lock), None);
}

#[test]
fn a_making_that_panics_lets_the_turn_go() {
    let (lock, blocks, maker, broke) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default(), AtomicBool::new(false));
    let make = |lacks| if broke.swap(true, SeqCst) { maker.make(lacks) } else { panic!("planted by the test") };
    let cuts = at_once(|_| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cut(&blocks, &lock, 40, make).unwrap())));
    assert_eq!(cuts.iter().filter(|c| c.is_err()).count(), 1);
    assert!(cuts.iter().flatten().all(|c| c.0 == 1));
    assert_eq!([blocks.counts()[0], blocks.counts()[3]], [1, 0]);
}

/// All who wait are told, and none has to find out by itself that the block is there. (Tried three times: a process that is held in the middle comes back with all its waits over, once.)
#[test]
fn all_who_wait_are_woken() {
    let for_nothing = || {
        let (lock, blocks, maker, over) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default(), AtomicUsize::new(0));
        at_once(|_| {
            let wait = |told: &Condvar, state, _| {
                let (state, ended) = told.wait_timeout(state, Duration::from_secs(5)).unwrap();
                over.fetch_add(usize::from(ended.timed_out()), SeqCst);
                state
            };
            blocks.cut_within(&lock, 40, |lacks| maker.make(lacks), [LONG; 2], wait).unwrap()
        });
        over.load(SeqCst)
    };
    assert!((0..3).any(|_| for_nothing() == 0));
}

fn overdue_faults() -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|f| f.name == "block_overdue").map_or(0, |f| f.count)
}

/// These raise and read a count of the whole process.
static OVERDUE_TESTS: Mutex<()> = Mutex::new(());

/// A maker that never comes back: who waits gives up after [`PATIENCE`] slices, not one sooner, says it, counts it and makes a block of its own; whoever comes after cuts from that one.
#[test]
fn a_maker_that_never_comes_back_holds_nobody_for_ever() {
    let _alone = OVERDUE_TESTS.lock().unwrap_or_else(PoisonError::into_inner);
    let (lock, blocks, maker, before) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default(), overdue_faults());
    // Its turn is taken, and nothing will end it.
    *lock.lock().unwrap() = Some(Room { block: None, making: Some(Making { turn: 0, thread: "gone".to_owned(), since: Instant::now() }) });
    let slices = AtomicUsize::new(0);
    let wait = |_: &Condvar, state, slice| {
        assert_eq!(slice, SLICE);
        slices.fetch_add(1, SeqCst);
        state
    };
    assert_eq!(blocks.cut_within(&lock, 40, |lacks| maker.make(lacks), [PATIENCE, MAKERS], wait).unwrap(), (1, 0, 40));
    assert_eq!(slices.load(SeqCst), PATIENCE as usize);
    assert_eq!((blocks.counts(), overdue_faults() - before), ([1, 0, 1, 1], 1));
    assert_eq!(cut(&blocks, &lock, 40, |lacks| maker.make(lacks)).unwrap(), (1, 40, 80));
    assert_eq!(making(&lock), None, "the next full block has a maker again");
}

/// The engine's own bound, by the clock of a process nobody holds: about 2 s.
#[test]
fn the_wait_ends_after_two_seconds() {
    let _alone = OVERDUE_TESTS.lock().unwrap_or_else(PoisonError::into_inner);
    let (lock, blocks, maker) = (Mutex::new(Some(Room { block: None, making: Some(Making { turn: 0, thread: "gone".to_owned(), since: Instant::now() }) })), Blocks::new("test"), Maker::default());
    let began = Instant::now();
    assert_eq!(blocks.cut(&lock, 40, |lacks| maker.make(lacks)).unwrap(), (1, 0, 40));
    assert!(began.elapsed() >= Duration::from_millis(1900), "{:?}", began.elapsed());
    assert_eq!(blocks.counts()[3], 1);
}

/// The whole process is held while a block is made, for longer than the bound: that was one slice, and nobody gives up.
#[test]
fn a_process_that_was_held_has_waited_one_slice() {
    let (lock, blocks, maker) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default());
    let (begun, go_on) = (Barrier::new(2), Barrier::new(2));
    std::thread::scope(|scope| {
        let slow = scope.spawn(|| {
            cut(&blocks, &lock, 40, |lacks| {
                begun.wait();
                go_on.wait();
                maker.make(lacks)
            })
        });
        begun.wait();
        let held = AtomicBool::new(false);
        let wait = |told: &Condvar, state, slice: Duration| {
            if held.swap(true, SeqCst) {
                return told.wait_timeout(state, slice).unwrap().0;
            }
            drop(state);
            std::thread::sleep(slice * 5);
            go_on.wait();
            lock.lock().unwrap()
        };
        // Three slices are less than what passed.
        let patience = [3, 1];
        let waited = blocks.cut_within(&lock, 40, |lacks| maker.make(lacks), patience, wait).unwrap();
        assert_eq!((waited.0, slow.join().unwrap().unwrap().0), (1, 1));
    });
    assert_eq!([blocks.counts()[0], blocks.counts()[3]], [1, 0]);
}

/// Each time this thread looks another makes, as the block came and was full again: after ten of them it gets a buffer of its own. That is no maker gone missing, and it takes no turn: those who wait would count it as one more maker.
#[test]
fn who_is_outrun_ten_times_gets_a_buffer_of_its_own() {
    let (lock, blocks, maker, looks) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default(), AtomicUsize::new(0));
    let another = |turn| Some(Making { turn, thread: "another".to_owned(), since: Instant::now() });
    *lock.lock().unwrap() = Some(Room { block: None, making: another(100) });
    let wait = waiting(&lock, |_, mut state, _| {
        let n = looks.fetch_add(1, SeqCst) + 1;
        // Three slices for each: none is near the end of one maker's time.
        state.as_mut().unwrap().making = another(100 + n as u64 / 3);
        state
    });
    assert_eq!(blocks.cut_within(&lock, 40, |lacks| maker.make(lacks), [PATIENCE, MAKERS], wait).unwrap(), (0, 0, 40));
    assert_eq!(looks.load(SeqCst), 3 * MAKERS as usize);
    assert_eq!((blocks.counts(), blocks.outrun.load(Relaxed)), ([0, 0, 1, 0], 1));
    assert_eq!(making(&lock), Some(100 + u64::from(MAKERS)), "the turn is still the other's");
}

/// A maker that was given up comes back while another makes: its block goes in, and the other's turn stays the other's.
#[test]
fn a_maker_that_comes_back_late_does_not_end_anothers_turn() {
    let _alone = OVERDUE_TESTS.lock().unwrap_or_else(PoisonError::into_inner);
    let (lock, blocks, maker, begun) = (Mutex::new(None::<Room>), Blocks::new("test"), Maker::default(), AtomicUsize::new(0));
    let at = [const { AtomicBool::new(false) }; 2];
    let until = |done: &dyn Fn() -> bool| while !done() { std::thread::yield_now() };
    let make = |lacks| {
        let number = begun.fetch_add(1, SeqCst);
        until(&|| at[number].load(SeqCst));
        maker.make(lacks)
    };
    std::thread::scope(|scope| {
        let first = scope.spawn(|| cut(&blocks, &lock, 40, make).unwrap());
        until(&|| begun.load(SeqCst) == 1);
        let second = scope.spawn(|| blocks.cut_within(&lock, 40, make, [0, 1], |_, state, _| state).unwrap());
        until(&|| begun.load(SeqCst) == 2);
        assert_eq!(making(&lock), Some(2));
        at[0].store(true, SeqCst);
        assert_eq!(first.join().unwrap(), (1, 0, 40));
        assert_eq!(making(&lock), Some(2), "the second still makes");
        at[1].store(true, SeqCst);
        assert_eq!(second.join().unwrap(), (1, 40, 80), "there is room by now");
        assert_eq!(making(&lock), None);
    });
    assert_eq!(blocks.counts(), [2, 1, 1, 1], "two made, the second for nothing");
}

/// A wait is laid to whose thread it was; a long one a frame may stand for is counted, a loading thread's is not.
#[test]
fn a_wait_is_laid_to_whose_it_was() {
    let blocks = Blocks::new("test");
    let waits = |name: Option<&str>, ms: u64, submits: bool| {
        let builder = name.map_or_else(std::thread::Builder::new, |name| std::thread::Builder::new().name(name.to_owned()));
        std::thread::scope(|scope| {
            builder
                .spawn_scoped(scope, || {
                    let submission = submits.then(submitting);
                    blocks.waited_since(Some(Instant::now() - Duration::from_millis(ms)));
                    drop(submission);
                    Who::here()
                })
                .unwrap()
                .join()
                .unwrap()
        })
    };
    let counts = || (blocks.longest_us.each_ref().map(|n| n.load(Relaxed) / 1000 > 0), blocks.long.load(Relaxed));
    assert_eq!(waits(Some("dstorage 3"), 5000, false), Who::Loading);
    assert_eq!(waits(Some("vesuvite-textures"), 5000, false), Who::Loading);
    assert_eq!(counts(), ([true, false, false, false], 0));
    assert_eq!(waits(Some("vsv-list-7"), 5000, false), Who::Lists, "a frame stands for these");
    assert_eq!(counts(), ([true, true, false, false], 1));
    assert_eq!(waits(None, 5000, false), Who::Title);
    assert_eq!(counts(), ([true, true, true, false], 2));
    assert_eq!(waits(Some("vesuvite-late-wait"), 5000, true), Who::Title, "once its submission is prepared; and no loading thread");
    assert_eq!(counts(), ([true, true, true, true], 3));
    let line = blocks.line();
    assert!(line.contains("waited=5 longest_ms[loading=5") && line.contains("] over_10_ms=3 overdue=0"), "{line}");
}

/// The full block goes back once the lock is free, and the blocks go back in the order they were filled.
#[test]
fn the_full_block_goes_back_after_the_lock() {
    let back = Arc::new(GivenBack { lock: Mutex::new(None), order: Mutex::default(), under_the_lock: AtomicBool::new(false) });
    let (blocks, maker) = (Blocks::new("test"), Maker::default());
    let make = |lacks| match lacks {
        Lacks::Block => Ok::<_, ()>(Memory::Block(Block { number: maker.block(), used: 0, given_back: Some(back.clone()) })),
        own => maker.make(own),
    };
    for _ in 0..5 * 4 {
        cut(&blocks, &back.lock, 250, make).unwrap();
    }
    assert_eq!(*back.order.lock().unwrap(), [1, 2, 3, 4], "the fifth is in use");
    assert!(!back.under_the_lock.load(SeqCst));
    // The test's own: a block in the lock names the lock.
    let last = back.lock.lock().unwrap().take();
    drop(last);
}
