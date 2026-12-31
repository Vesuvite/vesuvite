//! What a bind of records costs, by its parts, on one thread and on several. No card: the backend writes each bind down behind one lock, so `pipeline` and `push` say nothing of Vulkan.
//!
//! | Switch | |
//! |---|---|
//! | `VSV_TEST_BIND_THREADS=1,4,8` | the turns, by threads that bind |
//! | `VSV_TEST_BIND_STORES=1` | what picks from the view heap may store, so its lists use the heap's buffers at the bind, as reads did before 24 December 2026, 23:00; else at their submission, one at a time |
//! | `VSV_TEST_BIND_FORGETS=1` | with `STORES`: nothing is kept of what a list used of the view heap, as before that was looked at |
//! | `VSV_TEST_BIND_WRITES=1` | the title writes a buffer view into the view heap every 30 us, about one in 300 binds of 8 threads, as at noon |
//! | `VSV_TEST_BIND_SHARES=1` | all threads bind the same tables, filled once, with the same pipelines |
//! | `VSV_TEST_BIND_COLD=1` | another thread fills a list's tables before they are bound, as the title does for a list worker |
//! | `VSV_TEST_BIND_CPUS=3f03f` | the processors of the threads that bind, a bit each |
//! | `VSV_TEST_BIND_FILL_CPUS=fc0fc0` | those of the ones that fill, with `COLD`: the same half of the processor, or the other |
//! | `VSV_RECORD_COMPARE=64`, `1024` | as in the game |

use std::sync::mpsc::sync_channel;

use super::*;
use crate::draw::linux::records::report;
use crate::host::prep_cpu::now_ns;

/// Entries a walk reads in the street of 24 December: 15, of a table filled for the draw and a persistent one read in memory.
const OWN: u32 = 8;
const SHARED: u16 = 7;
const PIPELINES: u32 = 64;
const BINDS_OF_A_LIST: u32 = 256;
const LISTS: u32 = 1200;
/// Tables of a thread's own, one after another as the title's ring has them.
const TABLES: u32 = 480;
/// Of those, the ones a list binds; every twelfth bind has none.
const OF_A_LIST: u32 = TABLES / 2;
/// Binds with a table of their own come in this order in a list.
const _: () = assert!(BINDS_OF_A_LIST - BINDS_OF_A_LIST / 12 <= OF_A_LIST);
/// Buffers in the view heap that shaders pick from.
const IN_THE_HEAP: u64 = 200;

fn made(n: u32) -> HostPipeline {
    let slots = 3 + (n % 3) as u16;
    let mut wanted: Vec<Wanted> = (0..slots).map(|entry| want(TABLE, entry, What::Slot)).collect();
    wanted.extend((slots..OWN as u16).map(|entry| want(TABLE, entry, What::Constant { end: 256 })));
    wanted.push(want(PERSISTENT, 0, What::Check { end: 128 }));
    let mut p = pipeline(0x100 + n, wanted, Some(PERSISTENT));
    in_memory(&mut p, SHARED.into());
    p
}

/// The `n`-th pipeline: three of four pick from the view heap.
fn known(n: u32, stores: bool) -> HostPipeline {
    let p = made(n);
    let picks = (n % 4 != 0).then_some(stores);
    facts::known_for_test(&p, facts::Facts { picks, ..facts::make(&p, p.layout.plan()) });
    p
}

/// What one thread that binds has.
struct Own<'a> {
    heap: usize,
    tables: u64,
    persistent: u64,
    records: &'a [Words],
    pipelines: &'a [HostPipeline],
    lists: u32,
    stores: bool,
    forgets: bool,
    /// The tables are filled by somebody else.
    fills: bool,
}

/// The calling thread runs on the processors that the switch `VSV_TEST_BIND_<of>` names, if it is set.
fn pin(of: &str) {
    let Ok(mask) = std::env::var(format!("VSV_TEST_BIND_{of}")) else { return };
    let mask = u64::from_str_radix(&mask, 16).expect("processors, a bit each");
    crate::ccd::confine(0, mask).expect("this machine has them");
}

impl Own<'_> {
    /// The `n`-th table bound in list `list`.
    fn table(&self, list: u32, n: u32) -> u64 {
        self.tables + 32 * u64::from(OWN * (list % 2 * OF_A_LIST + n))
    }

    fn fill(&self, list: u32, n: u32) {
        let from = ((list % 2 * OF_A_LIST + n) as usize * 5) % (self.records.len() - OWN as usize);
        // SAFETY: in the test's mapping, and nobody binds the table now.
        unsafe { std::ptr::copy_nonoverlapping(self.records[from..].as_ptr(), self.table(list, n) as *mut Words, OWN as usize) };
    }

    /// Binds list after list, each once `ready` says that its tables are; thread time spent.
    fn binds(&self, backend: &RecordingMicroCaptureBackend, ready: impl Fn(u32)) -> u64 {
        let mut state = State::default();
        state.set_heaps(&[self.heap as This]);
        let mut named = 0;
        let mut spent = 0;
        for n in 0..LISTS {
            ready(n);
            let began = now_ns().expect("Linux tells it");
            let list = HostList::new(CmdListHandle::from_parts(self.lists + n, 1));
            let _live = list.recording();
            let mut filled = 0;
            for bind in 0..BINDS_OF_A_LIST {
                // Two binds of five name another pipeline, one of twelve has new constants alone, and half have a persistent table bound anew.
                named += usize::from(bind % 5 == 0 || bind % 5 == 2);
                if bind % 12 != 11 {
                    if self.fills {
                        self.fill(n, filled);
                    }
                    state.set_table(true, TABLE.into(), self.table(n, filled), TableNote::Nothing);
                    filled += 1;
                    if bind % 2 == 0 {
                        state.set_table(true, PERSISTENT.into(), self.persistent, bound(self.persistent, list.live_serial()));
                    }
                }
                state.set_constants(true, CONSTANTS.into(), &[bind, n], 0);
                if self.forgets {
                    state.records.list.picked = None;
                }
                assert!(state.bind(&list, &self.pipelines[named % self.pipelines.len()], true));
            }
            {
                static SUBMITS: std::sync::Mutex<()> = std::sync::Mutex::new(());
                let _one_at_a_time = SUBMITS.lock().unwrap();
                crate::descriptor::before_submission(|| vec![&list]);
            }
            // With what was left to the submission: waiting for the turn is no time of this thread.
            spent += now_ns().expect("Linux tells it") - began;
            drop(backend.take_records_binds());
        }
        spent
    }
}

/// `VSV_TEST_RECORDS_BIND=1 <binary> --ignored --exact draw::linux::records::live_tests::bind_cost::what_a_bind_costs_by_its_parts --nocapture`, with vesuvite-gpu optimised.
#[test]
#[ignore = "a time"]
fn what_a_bind_costs_by_its_parts() {
    assert!(std::env::var_os("VSV_TEST_RECORDS_BIND").is_some(), "alone in its process");
    let [stores, forgets, writes, shares, cold] = ["STORES", "FORGETS", "WRITES", "SHARES", "COLD"].map(|of| std::env::var_os(format!("VSV_TEST_BIND_{of}")).is_some());
    let turns: Vec<u32> = std::env::var("VSV_TEST_BIND_THREADS").map_or(vec![1, 8], |turns| turns.split(',').map(|n| n.parse().expect("a number of threads")).collect());
    assert!(turns.iter().all(|threads| (1..=8).contains(threads)) && !(shares && cold));
    // As in the game: how far the view heap has memory is found by reads, some of pages that are not there.
    crate::test_pages::faults_are_handled();
    // Reads `VSV_RECORD_COMPARE` as a start of the game does.
    crate::shader_interface::read_at_start().expect("its switches");
    let mut b = Bench::new();
    b.has_the_graphics_heap();
    let records: Vec<Words> = (0..512).map(|n| b.constants_at(vesuvite_gpu_abi::graphics_heap::FED.at + 256 * (1 + n), 256)).collect();
    let shown: Vec<u64> = (0..IN_THE_HEAP).map(|_| b.buffer(256, 1)).collect();
    for (n, &at) in (0..).zip(&shown) {
        show_in_the_heap(false, 600 + n, at);
    }
    let persistent = b.table(&records[..usize::from(SHARED)]);
    persistent_table(layout(SHARED, [&[0, 1, 2], &[], &[3, 4, 5, 6]]), persistent);
    // One record right in all its words, as nearly all are in a game, where a difference would be told with a text.
    let right = {
        let copy = crate::shadow::find(shown[0], 256).expect("a copy");
        let mut record = b.record(&View::Constant(shown[0], 256));
        (record[0], record[1], record[WORD_SLOT]) = (copy.gpu(shown[0]) as u32, (copy.gpu(shown[0]) >> 32) as u32, 7);
        record
    };
    assert!(matches!(compare(&right, 0), Compared::Same));
    let list = b.list();
    let times = |what: &str, mut once: Box<dyn FnMut() + '_>| {
        let mut ns: Vec<u64> = (0..2_000).map(|_| { let began = std::time::Instant::now(); once(); began.elapsed().as_nanos() as u64 }).collect();
        ns.sort_unstable();
        println!("{what}: median {} ns, nine of ten below {} ns", ns[1_000], ns[1_800]);
    };
    times("one entry compared", Box::new(|| drop(std::hint::black_box(compare(&right, 0)))));
    times("the heap's views compared behind one walk", Box::new(|| { list.note_compares_picks(0); crate::draw::compare_picked(&[&list]) }));
    {
        // As many values as a bind of the street has: the host's three, three roots and the words of eight entries.
        let p = pipeline(3, (0..8).flat_map(|entry| [want(TABLE, entry, What::Slot), want(TABLE, entry, What::Constant { end: 256 })]).collect(), None);
        b.set(TABLE, &[right; 8]);
        assert!(b.state.bind(&list, &p, true));
        let bound = b.state.records.bound[1].take().expect("a bind");
        times("the push data of one bind compared", Box::new(|| b.state.compare_words(&p.name, p.samples, p.layout.plan(), facts::of(&p, p.layout.plan()), true, &bound, false)));
        b.state.records.bound[1] = Some(bound);
    }
    let heap = std::ptr::from_ref(b.state.view_heap().expect("the test's heap")) as usize;
    let tables = HELD.at + 32 * u64::from(b.free);
    assert!(tables + 32 * u64::from(8 * TABLES * OWN) <= HELD.at + MAPPED as u64);
    let load = || std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim().to_owned();
    let mut seen = report::totals_for_test();
    for (turn, &threads) in turns.iter().enumerate() {
        let before = load();
        let pipelines: Vec<Vec<HostPipeline>> = (0..if shares { 1 } else { threads }).map(|_| (0..PIPELINES).map(|n| known(n, stores)).collect()).collect();
        let over = std::sync::atomic::AtomicBool::new(false);
        let spent: u64 = std::thread::scope(|scope| {
            if writes {
                let (over, shown) = (&over, &shown);
                scope.spawn(move || {
                    for n in 0.. {
                        if over.load(Relaxed) {
                            return;
                        }
                        show_in_the_heap(false, 600 + n % IN_THE_HEAP, shown[(n * 7 % IN_THE_HEAP) as usize]);
                        let from = std::time::Instant::now();
                        while from.elapsed().as_micros() < 30 {
                            std::hint::spin_loop();
                        }
                    }
                });
            }
            let run = |thread: u32| {
                let of = if shares { 0 } else { thread };
                let own = |fills: bool| Own { heap, tables: tables + 32 * u64::from(of * TABLES * OWN), persistent, records: &records, pipelines: &pipelines[of as usize], lists: 0x10_0000 * (1 + turn as u32) + 0x1_0000 * thread, stores, forgets, fills };
                let (binds, title) = (own(!cold && !shares), own(true));
                if shares && thread == 0 {
                    (0..2).for_each(|list| (0..OF_A_LIST).for_each(|n| title.fill(list, n)));
                }
                let backend = &b.backend;
                // A list's tables are filled while the one before it is bound.
                let ((filled, ready), (done, over)) = (sync_channel(1), sync_channel(1));
                if cold {
                    scope.spawn(move || {
                        pin("FILL_CPUS");
                        for n in 0..LISTS {
                            (0..OF_A_LIST).for_each(|table| title.fill(n, table));
                            filled.send(n).expect("who binds is there");
                            // The next one goes over the tables of the list before this one.
                            if n != 0 && over.recv().is_err() {
                                return;
                            }
                        }
                    });
                }
                scope.spawn(move || {
                    pin("CPUS");
                    let ready = |n: u32| {
                        if cold {
                            if n != 0 {
                                let _ = done.send(());
                            }
                            assert_eq!(ready.recv(), Ok(n));
                        }
                    };
                    binds.binds(backend, ready)
                })
            };
            let threads: Vec<_> = (0..threads).map(run).collect();
            let spent = threads.into_iter().map(|thread| thread.join().expect("its binds are good")).sum();
            over.store(true, Relaxed);
            spent
        });
        let binds = u64::from(threads * LISTS * BINDS_OF_A_LIST);
        println!("{threads} threads, stores={stores} forgets={forgets} writes={writes} shares={shares} cold={cold}: thread_ns={} of {binds} binds with their fills and all; {}; load {before} before, {} after", spent / binds, report::costs_since_for_test(&mut seen), load());
    }
    // Each compare that finds a difference costs more than one that finds none.
    println!("entries that differ from today's resolver: {} of {}", faulted(F::Differs), counted(N::Compared));
    assert_eq!([F::Walk, F::Table, F::NoVersion, F::Unnamed, F::NoSlot, F::Backend].map(faulted), [0; 6]);
    assert_eq!((counted(N::OwnTables), counted(N::SlotsAtBind), counted(N::Short)), (0, 0, 0), "every record says where its memory is");
}
