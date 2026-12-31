use std::sync::Barrier;

use super::*;

const SIZE: usize = 16;

/// The card's side in small: by slot the last bytes, how often each was written, and the fences.
#[derive(Default)]
struct Card {
    shown: Mutex<std::collections::BTreeMap<u32, (Vec<u8>, u32)>>,
    fences: AtomicU32,
}

impl Card {
    fn write(&self) -> impl FnMut(u32, &[u8]) + '_ {
        |slot, bytes| {
            let mut shown = self.shown.lock().unwrap();
            let entry = shown.entry(slot).or_default();
            *entry = (bytes.to_vec(), entry.1 + 1);
        }
    }

    fn fence(&self) {
        self.fences.fetch_add(1, AcqRel);
    }

    fn put(&self, outboxes: &Arc<Outboxes>, slot: u32) {
        assert!(outboxes.put(slot, |out| out.copy_from_slice(&bytes(slot)), self.write(), || self.fence()));
    }

    fn slots(&self) -> Vec<u32> {
        self.shown.lock().unwrap().keys().copied().collect()
    }

    /// Every slot shows its own bytes and was written once.
    fn whole(&self) {
        for (&slot, (shown, times)) in self.shown.lock().unwrap().iter() {
            assert_eq!((shown.as_slice(), *times), (bytes(slot).as_slice(), 1), "slot {slot}");
        }
    }
}

fn bytes(slot: u32) -> [u8; SIZE] {
    std::array::from_fn(|n| (slot >> (8 * (n % 4))) as u8 ^ n as u8)
}

#[test]
fn what_a_thread_put_is_on_the_card_behind_one_fence_when_its_outbox_is_full_or_sent() {
    let (card, outboxes) = (Card::default(), Outboxes::new(SIZE));
    for slot in 0..ROOM - 1 {
        card.put(&outboxes, slot);
    }
    assert_eq!((card.slots().len(), card.fences.load(Acquire)), (0, 0));
    card.put(&outboxes, ROOM - 1);
    assert_eq!((card.slots(), card.fences.load(Acquire)), ((0..ROOM).collect(), 1));
    (ROOM..ROOM + 5).for_each(|slot| card.put(&outboxes, slot));
    assert_eq!(outboxes.send_own(card.write(), || card.fence()), 5);
    assert_eq!(outboxes.send_own(card.write(), || card.fence()), 0);
    assert_eq!((card.slots().len(), card.fences.load(Acquire)), (ROOM as usize + 5, 2), "nothing to send, no fence");
    card.whole();
}

#[test]
fn whoever_submits_finds_what_every_thread_put_before_also_of_threads_that_ended() {
    let (card, outboxes) = (Card::default(), Outboxes::new(SIZE));
    let (put, go) = (Barrier::new(4), Barrier::new(4));
    std::thread::scope(|scope| {
        for thread in 0..3u32 {
            let (card, outboxes, put, go) = (&card, &outboxes, &put, &go);
            scope.spawn(move || {
                (0..10).for_each(|n| card.put(outboxes, 100 * thread + n));
                put.wait();
                go.wait();
                card.put(outboxes, 100 * thread + 50);
            });
        }
        put.wait();
        assert_eq!(outboxes.send_own(card.write(), || card.fence()), 0, "this thread put nothing");
        assert_eq!(outboxes.send_all(card.write(), || card.fence()), 30);
        go.wait();
    });
    assert_eq!(card.slots().len(), 30);
    // The outbox of a thread that ended goes to the next one, with what is in it.
    std::thread::scope(|scope| {
        scope.spawn(|| card.put(&outboxes, 1000));
    });
    assert_eq!(outboxes.all().len(), 3, "no fourth outbox");
    assert_eq!(outboxes.send_all(card.write(), || card.fence()), 4);
    assert_eq!(card.slots().len(), 34);
    card.whole();
}

#[test]
fn a_thread_may_write_to_two_sets_in_turn() {
    let (cards, sets) = ([Card::default(), Card::default()], [Outboxes::new(SIZE), Outboxes::new(SIZE)]);
    for n in 0..200 {
        cards[n as usize % 2].put(&sets[n as usize % 2], n);
    }
    for (card, set) in cards.iter().zip(&sets) {
        set.send_all(card.write(), || card.fence());
        assert_eq!(card.slots().len(), 100);
        card.whole();
    }
}

#[test]
fn threads_that_put_and_one_that_submits_at_once_lose_nothing_and_write_nothing_twice() {
    const EACH: u32 = 30_000;
    let (card, outboxes) = (Card::default(), Outboxes::new(SIZE));
    // By thread, how many it has told of: what a submission reads first must be on the card after it.
    let told = [const { AtomicU32::new(0) }; 4];
    std::thread::scope(|scope| {
        for (thread, told) in (0..).zip(&told) {
            let (card, outboxes) = (&card, &outboxes);
            scope.spawn(move || {
                for n in 0..EACH {
                    card.put(outboxes, thread * EACH + n);
                    told.store(n + 1, Release);
                    if n % 1000 == 999 {
                        outboxes.send_own(card.write(), || card.fence());
                    }
                }
            });
        }
        while told.iter().any(|told| told.load(Acquire) < EACH) {
            let before = told.each_ref().map(|told| told.load(Acquire));
            outboxes.send_all(card.write(), || card.fence());
            let shown = card.shown.lock().unwrap();
            for (thread, before) in (0..).zip(before).filter(|&(_, before)| before != 0) {
                for slot in [thread * EACH, thread * EACH + before - 1] {
                    assert!(shown.contains_key(&slot), "slot {slot} was told of before the submission");
                }
            }
        }
    });
    outboxes.send_all(card.write(), || card.fence());
    assert_eq!(card.slots().len() as u32, 4 * EACH);
    card.whole();
}
