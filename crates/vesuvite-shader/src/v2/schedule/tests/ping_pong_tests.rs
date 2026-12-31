use super::super::Action;
use super::super::trace_exchange::PingPong;


const PUBLISH: Action = Action::Exchange { publish: true };
const FENCE: Action = Action::Exchange { publish: false };
const ONE: u32 = 1000;

fn is_one(id: u32) -> bool {
    id == ONE
}

/// Loads slot id `slot` in the current epoch, stores through it and publishes it.
fn published(p: &mut PingPong, slot: u32) {
    p.slot_loaded(slot);
    assert!(p.store(slot), "store through slot {slot}");
    assert!(p.barrier(PUBLISH), "publish slot {slot}");
}

#[test]
fn batched_stores_of_one_epoch_share_one_publication() {
    let mut p = PingPong::default();
    p.slot_loaded(1);
    p.slot_loaded(2);
    assert!(p.store(1) && p.store(2) && p.store(1), "distinct loads of one epoch batch before one barrier");
    assert!(!p.load(1) && !p.load(2), "nothing reads before the publication barrier");
    assert!(!p.settled(), "an unpublished store is pending");
    assert!(p.barrier(PUBLISH));
    assert!(p.load(1) && p.load(2));
    assert!(p.toggle([2, ONE], is_one), "either load of the published epoch toggles");
    assert!(p.settled());
}

#[test]
fn a_published_epoch_stays_readable_until_the_next_publication() {
    let mut p = PingPong::default();
    published(&mut p, 1);
    assert!(p.toggle([ONE, 1], is_one));
    assert!(p.barrier(FENCE) && p.load(1), "a non-publish barrier keeps the epoch readable");
    assert!(p.barrier(Action::Barrier) && p.load(1));
    p.slot_loaded(2);
    assert!(p.store(2), "the next epoch writes the opposite slot");
    assert!(p.load(1), "the previous epoch's slot is untouched until the next publication");
    assert!(!p.load(2), "the next epoch is not published yet");
    assert!(p.barrier(PUBLISH));
    assert!(p.load(2));
    assert!(!p.load(1), "past the next publication a faster wave may overwrite the older slot");
}

#[test]
fn a_second_publication_of_one_parity_retires_the_older_epoch() {
    let mut p = PingPong::default();
    published(&mut p, 1);
    assert!(p.toggle([1, ONE], is_one));
    published(&mut p, 2);
    assert!(p.toggle([2, ONE], is_one));
    p.slot_loaded(3);
    assert!(p.store(3));
    assert!(!p.load(1), "epoch 2 overwrites epoch 0's slot");
    assert!(p.barrier(PUBLISH));
    assert!(p.load(3) && !p.load(1) && !p.load(2));
}

#[test]
fn stores_need_a_toggle_and_a_slot_id_of_the_current_epoch() {
    let mut p = PingPong::default();
    assert!(!p.store(9), "a store through no slot load");
    published(&mut p, 1);
    p.slot_loaded(2);
    assert!(!p.store(2), "an untoggled publication refuses the next epoch's store");
    assert!(!p.barrier(FENCE) && !p.barrier(Action::Barrier) && !p.barrier(PUBLISH), "an untoggled publication refuses every barrier");
    assert!(!p.settled());
    assert!(!p.toggle([1, 7], is_one), "a toggle by anything but one");
    assert!(!p.toggle([9, ONE], is_one), "a toggle of no slot load");
    let mut p = PingPong::default();
    published(&mut p, 1);
    assert!(p.toggle([1, ONE], is_one));
    assert!(!p.toggle([1, ONE], is_one), "one toggle per publication");
    assert!(!p.store(1), "a stale slot id of the published epoch");
    p.slot_loaded(2);
    assert!(p.store(2));
    assert!(!p.store(1), "a stale slot id beside the current epoch's stores");
    assert!(!p.barrier(FENCE), "pending stores need their publish barrier");
    assert!(p.barrier(PUBLISH));
    assert!(!p.toggle([1, ONE], is_one), "a slot id of an older epoch");
    assert!(p.toggle([2, ONE], is_one));
}
