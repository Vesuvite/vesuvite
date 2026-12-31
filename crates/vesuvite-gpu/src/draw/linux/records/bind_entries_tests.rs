//! What a bind costs by the entries its program reads of a persistent table, where each bind has another program, as the title's lists of ray hits do. No card, thread time; the backend takes a bind and does nothing.
//!
//! | Switch | |
//! |---|---|
//! | `VSV_TEST_ENTRIES_ONLY=70` | the turns with so many entries in the persistent table alone, for a sampler |
//! | `VSV_TEST_ENTRIES_LISTS=200` | lists a turn |
//! | `VSV_TEST_ENTRIES_COLD=1` | the processor's caches are emptied before each list, so that a list's first bind of a program finds nothing there |
//! | `VSV_TEST_ENTRIES_THREADS=8` | so many threads bind lists of the same programs at once |

use super::*;
use crate::draw::linux::records::report;
use crate::host::prep_cpu::now_ns;

/// The dispatches of the longest list at noon on 25 December, each with a table filled for it.
const BINDS: u32 = 440;
/// Entries of the table that is filled for the bind.
const OWN: u32 = 8;
/// Constants among the entries of the persistent table: one in twelve.
const ONE_IN: u16 = 12;
/// One past the last entry of the persistent table.
const MOST: u16 = 96;

/// Reads `shared` entries of the persistent table in memory, spread over it.
fn made(n: u32, shared: u16) -> HostPipeline {
    let mut wanted: Vec<Wanted> = (0..4).map(|entry| want(TABLE, entry, What::Slot)).collect();
    wanted.extend((4..OWN as u16).map(|entry| want(TABLE, entry, What::Constant { end: 256 })));
    // The programs of one list read nearly the same entries.
    let from = (n % 3) as u16;
    wanted.extend((from..from + shared).filter(|entry| entry % ONE_IN == 0).map(|entry| want(PERSISTENT, entry, What::Check { end: 128 })));
    let mut p = pipeline(0x1000 + 0x1000 * u32::from(shared) + n, wanted, Some(PERSISTENT));
    in_memory(&mut p, u32::from(from + shared));
    p.stages[0].plan.tables[0].used.drain(..usize::from(from));
    p
}

/// What a thread binds from.
#[derive(Clone, Copy)]
struct From<'a> {
    heap: usize,
    persistent: u64,
    /// Room for the tables of a list, this thread's own.
    tables: u64,
    records: &'a [Words],
    pipelines: &'a [HostPipeline],
    /// By pipeline, how its own table is laid out: title data of each program's own.
    layouts: &'a [u64],
    /// Handles of its lists.
    lists: u32,
    cold: bool,
}

impl From<'_> {
    /// Binds `lists` lists; thread time spent.
    fn binds(self, lists: u32) -> u64 {
        let mut state = State::default();
        state.set_heaps(&[self.heap as This]);
        // Four times the third-level cache of one half of the processor.
        let mut others = vec![1u8; if self.cold { 128 << 20 } else { 0 }];
        let mut spent = 0;
        for n in 0..lists {
            let list = HostList::new(CmdListHandle::from_parts(self.lists + n, 1));
            let _live = list.recording();
            let table = |bind: u32| self.tables + 32 * u64::from(bind * OWN);
            let mut notes = Vec::with_capacity(BINDS as usize);
            for bind in 0..BINDS {
                let from = (bind * 5 + n) as usize % (self.records.len() - OWN as usize);
                // SAFETY: in the test's mapping, this thread's, and nobody binds the table now.
                unsafe { std::ptr::copy_nonoverlapping(self.records[from..].as_ptr(), table(bind) as *mut Words, OWN as usize) };
                crate::tablefill::filled(table(bind), self.layouts[bind as usize % self.layouts.len()]);
                notes.push(bound(table(bind), list.live_serial()));
            }
            others.iter_mut().step_by(64).for_each(|line| *line = line.wrapping_add(1));
            std::hint::black_box(&mut others);
            let began = now_ns().expect("Linux tells it");
            for (bind, note) in (0..BINDS).zip(notes) {
                state.set_table(true, TABLE.into(), table(bind), note);
                state.set_table(true, PERSISTENT.into(), self.persistent, bound(self.persistent, list.live_serial()));
                state.set_constants(true, CONSTANTS.into(), &[bind, n], 0);
                assert!(state.bind(&list, &self.pipelines[bind as usize % self.pipelines.len()], true));
            }
            spent += now_ns().expect("Linux tells it") - began;
        }
        spent
    }
}

/// `VSV_TEST_RECORDS_BIND=1 <binary> --ignored --exact draw::linux::records::live_tests::bind_entries::what_a_bind_costs_by_its_entries --nocapture`, with vesuvite-gpu optimised.
#[test]
#[ignore = "a time"]
fn what_a_bind_costs_by_its_entries() {
    assert!(std::env::var_os("VSV_TEST_RECORDS_BIND").is_some(), "alone in its process");
    let number = |name: &str| std::env::var(name).ok().map(|n| n.parse::<u32>().expect("a number"));
    let (only, lists) = (number("VSV_TEST_ENTRIES_ONLY"), number("VSV_TEST_ENTRIES_LISTS").unwrap_or(200));
    let (threads, cold) = (number("VSV_TEST_ENTRIES_THREADS").unwrap_or(1), number("VSV_TEST_ENTRIES_COLD").is_some());
    crate::shader_interface::read_at_start().expect("its switches");
    let mut b = Bench::new();
    b.has_the_graphics_heap();
    b.backend.forgets_records_binds.store(true, Relaxed);
    let mut records: Vec<Words> = (0..u64::from(MOST)).map(|n| b.constants_at(vesuvite_gpu_abi::graphics_heap::FED.at + 256 * (1 + n), 256)).collect();
    // Each its own slot, none of which asks for more.
    records.iter_mut().zip(0..).for_each(|(record, n)| record[WORD_SLOT] = 20_000 + 37 * n);
    let persistent = b.table(&records);
    let every: Vec<u32> = (0..MOST.into()).collect();
    persistent_table(layout(MOST, [&every, &[], &[]]), persistent);
    let heap = std::ptr::from_ref(b.state.view_heap().expect("the test's heap")) as usize;
    let tables: Vec<u64> = (0..threads).map(|_| b.table(&vec![null(0); (BINDS * OWN) as usize])).collect();
    let mut seen = report::totals_for_test();
    let mut made_lists = 0x20_0000;
    let mut at_once = std::collections::BTreeMap::new();
    for turn in 0..3 {
        for shared in [1, 7, 20, 40, 70, 90].into_iter().filter(|&shared| only.is_none_or(|only| only == shared)) {
            for (what, programs) in [("another program at each bind", BINDS), ("one program", 1)] {
                let pipelines: Vec<HostPipeline> = (0..programs).map(|n| made(n, shared as u16)).collect();
                let layouts: Vec<u64> = (0..programs).map(|_| layout(OWN as u16, [&[0, 1, 2, 3], &[], &[4, 5, 6, 7]])).collect();
                let spent: u64 = std::thread::scope(|scope| {
                    let run = |&tables: &u64| {
                        made_lists += lists;
                        let from = From { heap, persistent, tables, records: &records, pipelines: &pipelines, layouts: &layouts, lists: made_lists, cold };
                        scope.spawn(move || from.binds(lists))
                    };
                    let threads: Vec<_> = tables.iter().map(run).collect();
                    threads.into_iter().map(|thread| thread.join().expect("its binds are good")).sum()
                });
                let each = spent / u64::from(threads * lists * BINDS);
                at_once.entry((what, shared)).or_insert_with(Vec::new).push(each);
                println!("turn {turn}, {threads} threads, cold={cold}, {shared} entries of a persistent table and {OWN} of its own, {what}: thread_ns={each} a bind; {}", report::costs_since_for_test(&mut seen));
            }
        }
    }
    for ((what, shared), each) in at_once {
        println!("{what}, {shared} entries: {each:?} ns a bind");
    }
    assert_eq!([F::Walk, F::Table, F::NoVersion, F::Unnamed, F::NoSlot, F::Backend].map(faulted), [0; 6]);
    assert_eq!((counted(N::OwnTables), counted(N::SlotsAtBind), counted(N::Short)), (0, 0, 0), "every record says where its memory is");
}
