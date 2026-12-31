//! Packets that ask a table, against what stood there when the title made their call. Each test in a process of its own: no other test's calls may run its lists.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Weak};

use super::*;
use crate::list::settle_all;
use crate::list::work::tests::TitleList;
use crate::list::work::{Cause, Work, settle_work};
use crate::packets::kinds::{Epoch, Topology};
use crate::packets::{Packet, Packets};

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_LIST_ASOF", &format!("list::asof::tests::{name}"), |_| ())
}

/// A call of the title's whose packet asks for `key` when it runs.
fn ask(work: &Work, key: u32) {
    work.append(|stream| stream.push(Topology { topology: key }));
}

/// What a list's packets found, in order, and the number the last [`Epoch`] gave.
struct Found<V>(Vec<Option<V>>, u64);

impl<V: Clone> Found<V> {
    fn new() -> Self {
        Self(Vec::new(), 0)
    }

    fn run(&mut self, table: &Answers<u32, V>, mut packets: Packets) {
        while let Some(packet) = packets.next() {
            match packet {
                Packet::Epoch(&Epoch { number }) => self.1 = number,
                Packet::Topology(&Topology { topology }) => self.0.push(table.at(topology, self.1)),
                packet => panic!("a {:?} packet", packet.kind()),
            }
        }
    }

    fn settle(&mut self, table: &Answers<u32, V>, work: &Work) {
        settle_work(work, work.serial(), |_, packets| self.run(table, packets));
    }
}

/// Numbers below `below`, the same in every run.
fn drawn() -> impl FnMut(u32) -> u32 {
    let mut seed = 0x2D2D_u64;
    move |below| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as u32 % below
    }
}

#[test]
fn each_packet_finds_what_stood_at_its_call_whichever_list_runs_first() {
    if !alone("each_packet_finds_what_stood_at_its_call_whichever_list_runs_first") {
        return;
    }
    const LISTS: usize = 6;
    const KEYS: u32 = 8;
    let table = Answers::<u32, u32>::new();
    let mut below = drawn();
    let (mut asked, mut old, mut early) = (0, 0, 0);
    for round in 0..200 {
        let lists: Vec<TitleList> = (0..LISTS).map(|_| TitleList::new()).collect();
        let mut found: Vec<Found<u32>> = (0..LISTS).map(|_| Found::new()).collect();
        let mut stood: Vec<Vec<Option<u32>>> = vec![Vec::new(); LISTS];
        for call in 0..200 {
            let (list, key) = (below(LISTS as u32) as usize, below(KEYS));
            match below(16) {
                0..=2 => table.insert(&[key, (key + 1) % KEYS], &(round * 1000 + call)),
                3 => table.remove(key..key + 1 + below(3)),
                4 => found[list].settle(&table, lists[list].work()),
                _ => {
                    stood[list].push(table.now(key));
                    ask(lists[list].work(), key);
                }
            }
        }
        // The last begun first, each on a thread of its own.
        for (list, found) in lists.iter().zip(&mut found).rev() {
            let work = list.work().clone();
            std::thread::scope(|threads| threads.spawn(|| found.settle(&table, &work)).join().unwrap());
        }
        for (list, (found, stood)) in found.iter().zip(&stood).enumerate() {
            assert_eq!(&found.0, stood, "round {round}, list {list}");
            asked += stood.len();
        }
        let counts = table.take_counts();
        assert_eq!(counts.kept, 0, "every list has run");
        (old, early) = (old + counts.old, early + counts.early);
    }
    println!("{asked} asked, {old} of them behind a later change, {early} of those found nothing where something stands now");
    assert!(old > 1000 && early > 100 && asked as u64 > old);
}

/// A value and whether anything still holds it.
fn watched() -> (Arc<()>, Weak<()>) {
    let value = Arc::new(());
    let weak = Arc::downgrade(&value);
    (value, weak)
}

#[test]
fn what_a_change_replaced_goes_when_the_lists_from_before_it_have_run_reset_or_gone() {
    if !alone("what_a_change_replaced_goes_when_the_lists_from_before_it_have_run_reset_or_gone") {
        return;
    }
    let table = Answers::<u32, Arc<()>>::new();
    let replace = || {
        let (value, weak) = watched();
        table.insert(&[1], &value);
        weak
    };
    let first = replace();
    let mut standing = replace();
    assert!(first.upgrade().is_none(), "no list holds packets: nothing is kept");
    assert_eq!(table.take_counts(), Counts { changes: 2, ..Counts::default() });

    let goes: [(&str, fn(&mut Option<TitleList>, &Answers<u32, Arc<()>>)); 4] = [
        ("run, and the title goes on with the same recording", |list, table| {
            let work = list.as_ref().unwrap().work();
            Found::new().settle(table, work);
            ask(work, 1);
        }),
        ("reset", |list, _| {
            let list = list.as_ref().unwrap();
            list.reset();
            ask(list.work(), 1);
        }),
        ("released", |list, _| drop(list.take())),
        ("given up", |list, _| {
            let work = list.as_ref().unwrap().work();
            work.closed();
            work.failed(work.serial(), "a test", std::time::Instant::now());
        }),
    ];
    for (how, go) in goes {
        let mut list = Some(TitleList::new());
        ask(list.as_ref().unwrap().work(), 1);
        let replaced = std::mem::replace(&mut standing, replace());
        ask(list.as_ref().unwrap().work(), 1);
        let counts = table.take_counts();
        assert_eq!((counts.while_held, counts.kept, counts.most), (1, 1, 1), "{how}");
        assert!(replaced.upgrade().is_some(), "{how}: the list's first packet may ask for it");
        go(&mut list, &table);
        assert_eq!(table.take_counts().kept, 0, "{how}");
        assert!(replaced.upgrade().is_none(), "{how}");
        assert!(standing.upgrade().is_some());
    }
}

#[test]
fn an_open_list_left_alone_keeps_no_more_than_the_limit() {
    if !alone("an_open_list_left_alone_keeps_no_more_than_the_limit") {
        return;
    }
    let table = Answers::<u32, u32>::new();
    let (idle, busy) = (TitleList::new(), TitleList::new());
    ask(idle.work(), 4);
    let mut asked_to_run = 0;
    for change in 0..4 * MOST_KEPT as u32 {
        ask(busy.work(), 4);
        if table.full() {
            settle_all(Cause::Rays);
            assert!(!table.full(), "all have run");
            ask(idle.work(), 4);
            asked_to_run += 1;
        }
        table.insert(&[change % 32], &change);
        busy.close();
        busy.reset();
    }
    assert_eq!(asked_to_run, 3);
    assert_eq!(table.take_counts().most, MOST_KEPT as u64);
}

/// Changes on one thread, calls on others, runs on yet others, nothing between them but what they do here: each packet finds an answer from between the last change that had returned before its call and the last that had begun when its call returned, and never an older one than the packet before it.
#[test]
fn a_call_beside_a_change_finds_either_answer_and_none_from_outside() {
    use std::sync::atomic::Ordering::SeqCst;
    if !alone("a_call_beside_a_change_finds_either_answer_and_none_from_outside") {
        return;
    }
    const CALLS: usize = 30_000;
    let table = Answers::<u32, u64>::new();
    let (begun, returned, over) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    table.insert(&[4], &0);
    let lists: Vec<TitleList> = (0..3).map(|_| TitleList::new()).collect();
    let works: Vec<Arc<Work>> = lists.iter().map(|list| list.work().clone()).collect();
    let (mut apart, mut old) = (0, 0);
    std::thread::scope(|threads| {
        threads.spawn(|| {
            let mut value = 0;
            while !over.load(SeqCst) {
                if table.full() {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                    continue;
                }
                value += 1;
                begun.store(value, SeqCst);
                table.insert(&[4], &value);
                returned.store(value, SeqCst);
            }
        });
        let titles: Vec<_> = works
            .iter()
            .map(|work| {
                let (table, begun, returned) = (&table, &begun, &returned);
                let finished = Arc::new(AtomicBool::new(false));
                let ended = finished.clone();
                let calls = threads.spawn(move || {
                    let mut around = Vec::with_capacity(CALLS);
                    for _ in 0..CALLS {
                        let before = returned.load(SeqCst);
                        ask(work, 4);
                        around.push((before, begun.load(SeqCst)));
                    }
                    ended.store(true, SeqCst);
                    around
                });
                let runs = threads.spawn(move || {
                    let mut found = Found::new();
                    loop {
                        let last = finished.load(SeqCst);
                        found.settle(table, work);
                        if last {
                            return found.0;
                        }
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                });
                (calls, runs)
            })
            .collect();
        let results: Vec<_> = titles.into_iter().map(|(calls, runs)| (calls.join(), runs.join())).collect();
        over.store(true, SeqCst);
        for (around, found) in results {
            let (around, found) = (around.unwrap(), found.unwrap());
            assert_eq!((around.len(), found.len()), (CALLS, CALLS));
            let mut last = 0;
            for ((before, after), found) in around.into_iter().zip(found) {
                let found = found.expect("an answer always stands");
                assert!((before..=after).contains(&found) && found >= last, "{found}, not in {before}..={after} or behind {last}");
                apart += u64::from(before != after);
                last = found;
            }
        }
        old = table.take_counts().old;
    });
    println!("{} changes, {apart} of {} calls beside one, {old} answered behind a later change", returned.load(SeqCst), 3 * CALLS);
    assert!(old > 0);
}

/// Nanoseconds a packet's append takes, alone and with a change before each.
#[test]
#[ignore = "a measurement"]
fn how_long_an_append_takes() {
    if !alone("how_long_an_append_takes") {
        return;
    }
    const CALLS: u32 = 2_000_000;
    let list = TitleList::new();
    let work = list.work();
    let time = |what: &str, call: &dyn Fn()| {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let from = std::time::Instant::now();
            (0..CALLS).for_each(|_| call());
            best = best.min(from.elapsed().as_nanos() as f64 / f64::from(CALLS));
            settle_work(work, work.serial(), |_, _| ());
        }
        println!("{what}: {best:.2} ns");
    };
    time("append", &|| ask(work, 4));
    time("append behind a change", &|| {
        NUMBER.fetch_add(1, Ordering::Relaxed);
        ask(work, 4);
    });
    time("a change's number alone", &|| {
        NUMBER.fetch_add(1, Ordering::Relaxed);
    });
    time("the check alone", &|| {
        std::hint::black_box(std::hint::black_box(Some(7)) != Some(number()));
    });
}
