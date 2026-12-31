//! What is released while lists hold packets ends behind them, in order, and the release waits for none. Each test alone in its process, without list workers and with eight.

use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::mpsc;

use super::*;
use std::sync::Arc;
use crate::list::work::tests::TitleList;
use crate::list::work::{Stage, list_of, pending, settle_for, settle_work};
use crate::list::{LIST_IIDS, state};
use crate::object::{S_OK, This};
use crate::test_child::run_in_isolated_child_with;

const LIMIT: Duration = Duration::from_secs(20);

/// In a child of the test `name`, one without workers and one with eight.
fn alone(name: &str) -> bool {
    let test = format!("list::releases::tests::{name}");
    ["0", "8"].iter().any(|workers| {
        run_in_isolated_child_with("VSV_TEST_RELEASES", &test, |child| {
            child.env("VSV_LIST_WORKERS", workers);
        })
    })
}

/// A list of the title's, with no host list behind it.
struct List(This);
// SAFETY: a test uses each on one thread at a time, as the title must.
unsafe impl Send for List {}

impl List {
    fn new() -> Self {
        let mut list: This = std::ptr::null();
        assert_eq!(crate::list::create_list(std::ptr::null(), 0, 0, std::ptr::dangling(), std::ptr::null(), &LIST_IIDS[0], &raw mut list), S_OK);
        Self(list)
    }

    /// One with a packet.
    fn holding() -> Self {
        let list = Self::new();
        list.records();
        list
    }

    /// One more packet, in a new recording if the last is over.
    fn records(&self) {
        if list_of(self.0).expect("a list").work.stage() != Stage::Open {
            self.reset();
        }
        state::topology(self.0, 4);
    }

    fn close(&self) {
        assert_eq!(crate::list::create::close(self.0), S_OK);
    }

    fn reset(&self) {
        assert_eq!(crate::list::create::reset(self.0, std::ptr::dangling(), std::ptr::null()), S_OK);
    }

    /// Closed and sent: all of it has run on return.
    fn sent(&self) {
        self.close();
        crate::list::settle_submitted(&[self.0]);
        emptied();
    }
}

impl Drop for List {
    fn drop(&mut self) {
        assert_eq!(crate::list::create::list_release(self.0), 0);
    }
}

/// A thing of the title's known as `n`.
fn released(n: u64, keeps: Keeps) -> Released {
    Released { what: "test", at: n..n + 1, keeps, ..Released::default() }
}

/// Once no thread empties the queue: a worker that is at it does what [`empty`] here would have done.
pub(crate) fn emptied() {
    let since = Instant::now();
    while queue().emptied_by.is_some() {
        assert!(since.elapsed() < LIMIT, "{} still queued", WAITING.load(SeqCst));
        std::thread::sleep(LOOK_AGAIN);
    }
}

/// The numbers of the ends that ran, in order.
#[derive(Clone, Default)]
struct Ended(Arc<Mutex<Vec<u64>>>);

impl Ended {
    fn release(&self, n: u64) {
        self.release_of(n, Keeps::default());
    }

    fn release_of(&self, n: u64, keeps: Keeps) {
        let ended = self.clone();
        after_waiting(released(n, keeps), move || ended.0.lock().unwrap().push(n));
    }

    fn now(&self) -> Vec<u64> {
        self.0.lock().unwrap().clone()
    }

    /// Once `count` have ended, on whatever thread.
    fn at(&self, count: usize) -> Vec<u64> {
        let since = Instant::now();
        while self.now().len() < count {
            assert!(since.elapsed() < LIMIT, "{:?} of {count} ended", self.now());
            std::thread::sleep(LOOK_AGAIN);
        }
        self.now()
    }
}

#[test]
fn a_release_ends_at_once_or_behind_the_lists_that_held_packets_then() {
    if !alone("a_release_ends_at_once_or_behind_the_lists_that_held_packets_then") {
        return;
    }
    let ended = Ended::default();
    ended.release(1);
    assert_eq!(ended.now(), [1], "no list holds packets");

    let (first, second) = (List::holding(), List::holding());
    ended.release(2);
    ended.release(3);
    assert!(waits_at(2) && waits_at(3) && !waits_at(1));
    first.sent();
    assert_eq!(ended.now(), [1], "the other still holds one");
    first.records();
    ended.release(4);
    second.sent();
    assert_eq!(ended.now(), [1, 2, 3], "what came after them holds nobody up");
    assert!(waits_at(4) && !waits_at(3));
    second.records();
    second.sent();
    assert_eq!(ended.now().len(), 3);
    first.sent();
    assert_eq!(ended.now(), [1, 2, 3, 4]);
    assert!(!waits_at(4) && queue().keeps == Keeps::default() && WAITING.load(SeqCst) == 0);
}

#[test]
fn a_list_that_ends_without_a_run_lets_the_queue_go() {
    if !alone("a_list_that_ends_without_a_run_lets_the_queue_go") {
        return;
    }
    let ended = Ended::default();
    let list = List::holding();
    ended.release(1);
    list.reset();
    assert_eq!(ended.now(), [1], "a reset");
    list.records();
    ended.release(2);
    drop(list);
    assert_eq!(ended.now(), [1, 2], "a release");

    let list = List::holding();
    ended.release(3);
    settle_for(list.0, Cause::ReadBack);
    list.records();
    assert!(waits_at(3), "its packets of then have run, but it is open and may use what they set");
    let work = list_of(list.0).expect("a list").work.clone();
    work.closed();
    settle_work(&work, work.serial(), |_, _| ());
    assert_eq!(ended.now(), [1, 2], "a run that does not look");
    window_over();
    assert_eq!(ended.now(), [1, 2, 3], "the end of a report's window does");
    let text = take_text(|n| n as f64);
    assert!(text.starts_with("release_queue=[test=[at_once=0.00,queued=3.00]] release_queue_now=[entries=0,ram_mb=0.0,card_mb=0.0,oldest_ms=0.0] release_queue_most=[entries=1,"), "{text}");
    assert!(text.contains("release_queue_ended=[n=3.00,") && text.ends_with("release_queue_settled=[full=0,card=0,old=0,created=0,placed=0,viewed=0,unread=0,title_memory=0] release_queue_met=[] release_queue_taken_out=0"), "{text}");
    list.records();
    ended.release(4);
    let work = list_of(list.0).expect("a list").work.clone();
    work.closed();
    settle_work(&work, work.serial(), |_, _| ());
    ended.release(5);
    assert_eq!(ended.now(), [1, 2, 3, 4, 5], "the next release does");
}

#[test]
fn a_release_returns_while_another_thread_runs_the_list_and_ends_when_it_has() {
    if !alone("a_release_returns_while_another_thread_runs_the_list_and_ends_when_it_has") {
        return;
    }
    let ended = Ended::default();
    let list = List::holding();
    let work = list_of(list.0).expect("a list").work.clone();
    work.closed();
    let (entered, on_entry) = mpsc::channel();
    let (go, on_go) = mpsc::channel::<()>();
    let runs = std::thread::spawn({
        let ended = ended.clone();
        move || {
            settle_work(&work, work.serial(), |_, _| {
                entered.send(()).unwrap();
                on_go.recv_timeout(LIMIT).unwrap();
                // A release of ours on the thread that runs the packets.
                ended.release(3);
                empty();
                assert_eq!(ended.now(), [], "nothing ends in a run");
            });
            empty();
        }
    });
    on_entry.recv_timeout(LIMIT).unwrap();
    ended.release(1);
    ended.release_of(2, Keeps { ram: 7, card: 9 });
    assert_eq!((ended.now(), queue().keeps), (vec![], Keeps { ram: 7, card: 9 }));
    go.send(()).unwrap();
    runs.join().unwrap();
    assert_eq!(ended.now(), [1, 2, 3]);
}

#[test]
fn an_end_may_release_more_and_ask_for_an_empty_queue() {
    if !alone("an_end_may_release_more_and_ask_for_an_empty_queue") {
        return;
    }
    let ended = Ended::default();
    let (list, later) = (List::holding(), List::new());
    let inner = ended.clone();
    after_waiting(released(1, Keeps::default()), move || {
        assert!(waits_at(1), "until its end has run");
        inner.release(3);
        inner.release(1);
    });
    ended.release(2);
    later.records();
    list.sent();
    assert_eq!(ended.now(), [2], "what an end releases goes behind the lists of that moment");
    settle_and_empty(Cause::Object, Why::Full);
    assert_eq!(ended.now(), [2, 3, 1]);
}

#[test]
fn too_much_waiting_runs_the_lists() {
    if !alone("too_much_waiting_runs_the_lists") {
        return;
    }
    let ended = Ended::default();
    let list = List::holding();
    for n in 0..MOST_ENTRIES as u64 {
        ended.release(n);
    }
    assert!(ended.now().is_empty());
    ended.release(MOST_ENTRIES as u64);
    assert_eq!(ended.now(), (0..=MOST_ENTRIES as u64).collect::<Vec<_>>());

    list.records();
    ended.release_of(1, Keeps { ram: MOST_RAM, card: LEAST_CARD });
    assert!(waits_at(1), "as much as may wait");
    ended.release_of(2, Keeps { ram: 1, card: 0 });
    assert!(!waits_at(1) && !waits_at(2));

    list.records();
    ended.release_of(1, Keeps { ram: 0, card: LEAST_CARD });
    ended.release_of(2, Keeps { ram: 1, card: 0 });
    assert!(waits_at(1) && waits_at(2));
    ended.release_of(3, Keeps { ram: 0, card: 1 });
    assert!(!waits_at(1) && !waits_at(3), "no host tells of a card here");
    assert!(take_text(|n| n as f64).ends_with("release_queue_settled=[full=2,card=1,old=0,created=0,placed=0,viewed=0,unread=0,title_memory=0] release_queue_met=[] release_queue_taken_out=0"));
}

#[test]
fn what_may_wait_of_the_cards_memory_follows_the_card() {
    const G: u64 = 1 << 30;
    const M: u64 = 1 << 20;
    let most = |budget: u64, free: u64| {
        let card = Figures { budget, system: budget, size: budget, used: 0 };
        most_card(Some(Figures { used: card.target() - free, ..card }))
    };
    assert_eq!(most(24 * G, 8 * G), 512 * M);
    assert_eq!(most(12 * G, 4 * G), 448 * M);
    assert_eq!(most(8 * G, 4 * G), 7 * G / 24);
    assert_eq!(most(2 * G, G), 128 * M);
    assert_eq!(most(8 * G, 100 * M), 100 * M, "what is free");
    assert_eq!(most(8 * G, 0), LEAST_CARD);
    let over = Figures { budget: 8 * G, system: 8 * G, size: 8 * G, used: 9 * G };
    assert_eq!((most_card(Some(over)), most_card(None)), (LEAST_CARD, LEAST_CARD));
}

#[test]
fn eight_threads_that_record_and_release_end_everything_behind_their_own_lists() {
    if !alone("eight_threads_that_record_and_release_end_everything_behind_their_own_lists") {
        return;
    }
    const THREADS: u64 = 8;
    const ROUNDS: u64 = 400;
    static ENDS: AtomicU64 = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            scope.spawn(move || {
                let list = List::new();
                let mine = Arc::new(AtomicU64::new(0));
                for round in 0..ROUNDS {
                    list.records();
                    let serial = list_of(list.0).expect("a list").work.serial();
                    for n in 0..4 {
                        let (held, mine) = (pending().map(|lists| lists.only(serial)), mine.clone());
                        after_waiting(released(thread << 32 | n, Keeps { ram: 1 << 10, card: 0 }), move || {
                            assert!(held.is_none_or(|lists| lists.done()), "its thread's list has run or was reset");
                            assert_eq!(mine.fetch_add(1, SeqCst), round * 4 + n, "in order");
                            ENDS.fetch_add(1, SeqCst);
                        });
                    }
                    if round % 3 != 0 {
                        list.close();
                        if round % 3 == 1 {
                            list.sent();
                        }
                    }
                    list.reset();
                    if round % 64 == thread {
                        settle_and_empty(Cause::Object, Why::Full);
                        assert_eq!(mine.load(SeqCst), round * 4 + 4);
                    }
                }
            });
        }
    });
    empty();
    emptied();
    assert_eq!((ENDS.load(SeqCst), WAITING.load(SeqCst)), (THREADS * ROUNDS * 4, 0));
    let queue = queue();
    assert!(queue.keeps == Keeps::default() && queue.at.is_empty() && queue.ended == queue.last);
}

#[test]
fn a_worker_that_ran_the_last_list_empties_the_queue() {
    if !alone("a_worker_that_ran_the_last_list_empties_the_queue") {
        return;
    }
    let ended = Ended::default();
    for n in 1..=50 {
        let list = List::holding();
        ended.release(n);
        list.close();
        assert_eq!(ended.at(n as usize).last(), Some(&n), "with no call of the title's after the Close");
    }
}

/// The title's `SetPipelineState`, with an address that no run follows.
fn sets_pipeline(list: &TitleList, object: usize) {
    crate::list::work::push(list.0, crate::packets::kinds::Pipeline { pipeline: object as This });
}

#[test]
fn a_list_left_open_holds_the_queue_for_a_second_at_most_and_forgets_what_ended() {
    if !alone("a_list_left_open_holds_the_queue_for_a_second_at_most_and_forgets_what_ended") {
        return;
    }
    let mut object = 0u64;
    let object = &raw mut object as usize;
    let set = |list: &TitleList| list_of(list.0).expect("a list").work.lock().state.current_pipeline();
    let ended = Ended::default();
    let release = |n| {
        let ended = ended.clone();
        after_waiting(Released { object, ..released(n, Keeps::default()) }, move || ended.0.lock().unwrap().push(n));
    };
    // With host lists behind them, so that a run keeps what is set.
    let (left, later) = (TitleList::new(), TitleList::new());
    sets_pipeline(&left, object);
    settle_for(left.0, Cause::ReadBack);
    assert!(pending().is_none() && set(&left) == object);
    release(1);
    assert!(waits_at(1), "no packet waits, but the list is open and has it set");
    std::thread::sleep(LONGEST + Duration::from_millis(50));
    sets_pipeline(&later, object);
    release(2);
    assert_eq!((ended.now(), set(&left), set(&later)), (vec![1, 2], 0, 0), "what is set of an ended object is not set");
    let text = take_text(|n| n as f64);
    assert!(text.contains("release_queue_settled=[full=0,card=0,old=1,") && text.ends_with("release_queue_taken_out=2"), "{text}");

    // A reset with a pipeline has it from the start, with no packet.
    assert_eq!(crate::list::create::reset(left.0, std::ptr::dangling(), object as This), S_OK);
    release(3);
    later.reset();
    assert!(waits_at(3));
    left.reset();
    assert_eq!(ended.now(), [1, 2, 3]);
}

#[test]
fn a_release_apart_from_the_queue_keeps_its_longest_wait() {
    if !alone("a_release_apart_from_the_queue_keeps_its_longest_wait") {
        return;
    }
    let ended = Ended::default();
    let _open = List::holding();
    ended.release(1);
    let goes = |n| apart(&released(n, Keeps::default()), || ended.0.lock().unwrap().push(n));
    goes(2);
    assert_eq!(ended.now(), [2], "ahead of the queue, and no list ran for it");
    std::thread::sleep(LONGEST + Duration::from_millis(50));
    goes(3);
    assert_eq!(ended.now(), [2, 3, 1]);
    let text = take_text(|n| n as f64);
    assert!(text.contains("release_queue_settled=[full=0,card=0,old=1,"), "{text}");
}

/// Prints what a release costs its thread while 100 lists hold packets, with one that began since the last and with none.
#[test]
#[ignore = "a timing, nothing asserted"]
fn time_of_a_release_behind_a_hundred_lists() {
    if !alone("time_of_a_release_behind_a_hundred_lists") {
        return;
    }
    const RELEASES: u32 = 2000;
    let held: Vec<List> = (0..100).map(|_| List::holding()).collect();
    let other = List::new();
    let mut took = [Duration::ZERO; 2];
    for n in 0..RELEASES {
        for (begins, took) in took.iter_mut().enumerate() {
            if begins == 1 {
                other.reset();
                other.records();
            }
            let since = Instant::now();
            after_waiting(released(u64::from(n), Keeps::default()), || ());
            *took += since.elapsed();
        }
    }
    println!("none began: {:?}, one began: {:?}, behind {} lists", took[0] / RELEASES, took[1] / RELEASES, held.len());
}
