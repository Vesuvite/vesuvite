//! Numbers, the free queue and the card's copy together: what a list that picks a place by its index finds, submission after submission.

use vesuvite_gpu_abi::ImageId;

use super::*;
use crate::descriptor::cardrec::now::ShownId;
use crate::descriptor::cardrec::report;
use crate::descriptor::cardrec::test_rig::{InSlot, Rig as Links};
use crate::texevents::TestRefill;

/// Upload memory for the calling thread's copies, but for the asks this says to refuse.
fn make_unless_refused(want: Want) -> Option<Made> {
    if REFUSED.replace(REFUSED.get().saturating_sub(1)) > 0 { None } else { make(want) }
}

thread_local! {
    static REFUSED: Cell<u32> = const { Cell::new(0) };
}

struct Joined {
    links: Links,
    copy: &'static CardCopy,
    card: RefCell<Card>,
    number: Cell<u64>,
}

impl Joined {
    fn new() -> Self {
        let copy = Box::leak(Box::new(CardCopy::new(make_unless_refused, make_back)));
        Self { links: Links::new().installed(), copy, card: RefCell::new(Card::new(true)), number: Cell::new(0) }
    }

    /// Both points and the side list, as one submission of a frame of its own.
    fn submit(&self) {
        self.submission(true);
    }

    /// [`Self::submit`], which the queue takes or not.
    fn submission(&self, goes: bool) {
        crate::frame::begin_for_test();
        self.number.set(self.number.get() + 1);
        let places = &self.links.all.places;
        self.links.submit_behind(self.copy.caught_up());
        let mut patches = self.copy.collect(places, self.number.get(), &room);
        self.links.all.point_2();
        let asks = REFUSED.get();
        patches.before_lists(places, &self.links.all.versions, |slot| self.links.all.fill_may_wait(slot));
        let refused = REFUSED.get() != asks;
        assert_eq!(patches.lacks_memory(), refused, "it may not go without what found no upload memory");
        if goes && !refused {
            self.card.borrow_mut().run(patches.steps());
            let _ = patches.sent();
        }
        crate::host::submitted_for_test(self.number.get(), true);
    }

    /// The upload memory so far is used up: the next submission with anything to stage asks for more.
    fn asks_anew(&self) {
        *self.copy.staging.lock().unwrap() = Staging::of_arenas("upload memory of view records", |_, _| {}, ARENA);
    }

    /// The bytes the card has in the room of `version`.
    fn in_room(&self, version: &TableVersion) -> Vec<Words> {
        self.card.borrow().records(TitleRange { at: version.card().into(), len: size_of_val(version.records()) as u64 })
    }

    /// Nothing is in use any more, and what was read back of the card was right all along.
    fn ended(&self) {
        let [looked, _] = report::CARD_CHECKED.seen();
        assert!(looked > 0 && sample::CARD_OLD.get() == 0, "{looked} places read back");
        self.links.all_given_back();
    }

    /// What a list that picks `place` now sees.
    fn seen(&self, place: u32) -> (u32, Option<InSlot>) {
        let slot = self.card.borrow().at(place)[WORD_SLOT] & SLOT_MASK;
        (slot, self.links.card.at(slot))
    }
}

fn shows(n: u32) -> Option<InSlot> {
    Some(InSlot::Image(ShownId::Image(ImageId::from_parts(n, 1))))
}

/// A texture the title places again and again at one address, and a view of it on the card at place 5.
fn placed(joined: &Joined) -> TestRefill {
    let (texture, view) = TestRefill::unsent(0x5_E000_0000, 0x5_EFF0_0000, ImageId::from_parts(1, 1));
    texture.hosted().set_sent(1);
    joined.links.write(5, &view);
    joined.submit();
    assert_eq!(joined.seen(5).1, shows(1));
    texture
}

fn alone(name: &str) -> bool {
    let test = format!("{}::{name}", module_path!().split_once("::").expect("a module of the crate").1);
    crate::test_child::run_in_isolated_child_with("VSV_TEST_PATCH_LINKS", &test, |_| ())
}

/// The writer of a place may wait for a lock of today's path for longer than a submission takes.
#[test]
fn a_slot_the_card_still_names_at_a_busy_place_is_nobody_elses() {
    if !alone("a_slot_the_card_still_names_at_a_busy_place_is_nobody_elses") {
        return;
    }
    let joined = Joined::new();
    let texture = placed(&joined);
    let (old, _) = joined.seen(5);
    let busy = joined.links.all.places.take(5);
    texture.placed_again(ImageId::from_parts(2, 1));
    for submission in 0..6 {
        joined.submit();
        assert_ne!(joined.links.recorded(5), old, "it moved in RAM");
        assert_eq!(joined.seen(5), (old, shows(1)), "submission {submission} with the place taken over both points");
    }
    drop(busy);
    for _ in 0..4 {
        joined.submit();
        assert_eq!(joined.seen(5).1, shows(2));
    }
    assert_eq!(joined.links.card.at(old), None, "and then the slot is free");
    joined.ended();
}

#[test]
fn a_slot_is_kept_while_the_submissions_find_no_upload_memory() {
    if !alone("a_slot_is_kept_while_the_submissions_find_no_upload_memory") {
        return;
    }
    let joined = Joined::new();
    let texture = placed(&joined);
    let (old, _) = joined.seen(5);
    joined.asks_anew();
    REFUSED.set(u32::MAX);
    texture.placed_again(ImageId::from_parts(2, 1));
    for submission in 0..6 {
        joined.submit();
        assert_eq!(joined.seen(5), (old, shows(1)), "submission {submission}: the card keeps the record it has");
    }
    REFUSED.set(0);
    for _ in 0..4 {
        joined.submit();
        assert_eq!(joined.seen(5).1, shows(2));
    }
    assert_eq!(joined.links.card.at(old), None);
    joined.ended();
}

#[test]
fn an_old_record_on_the_card_is_found_by_its_second_look() {
    if !alone("an_old_record_on_the_card_is_found_by_its_second_look") {
        return;
    }
    let joined = Joined::new();
    let _texture = placed(&joined);
    let write = |n: u64| {
        joined.links.write(9, &crate::descriptor::View::Constant(0x2100_0000 + 256 * n, 256));
        joined.submit();
    };
    write(0);
    let right = joined.card.borrow().front[32 * 5 + 16];
    joined.card.borrow_mut().front[32 * 5 + 16] = right ^ 1;
    write(1);
    assert_eq!(sample::CARD_OLD.get(), 0, "read back, and not looked at yet");
    write(2);
    write(3);
    assert_eq!(sample::CARD_OLD.get(), 1);
    joined.card.borrow_mut().front[32 * 5 + 16] = right;
    (4..8).for_each(write);
    let found = sample::CARD_OLD.get();
    (8..12).for_each(write);
    assert_eq!(sample::CARD_OLD.get(), found, "right again");
}

/// The title's one persistent table, of 8 constants at place 16.
const TABLE: u32 = 16;

fn with_table(joined: &Joined) {
    let entries: Vec<u32> = (0..8).collect();
    crate::tablefill::test_tables::persistent_table(crate::tablefill::test_tables::layout(8, [&[], &[], &entries]), joined.links.handle(TABLE));
}

/// The title rewrites the whole table and binds it.
fn rewritten(joined: &Joined, round: u32) -> Arc<TableVersion> {
    for n in 0..8 {
        joined.links.write(n, &crate::descriptor::View::Constant(0x2100_0000 + 256 * u64::from(8 * round + n), 256));
    }
    crate::descriptor::copy_simple(std::ptr::null(), 8, joined.links.handle(TABLE), joined.links.handle(0), 0);
    match crate::descriptor::cardrec::note(joined.links.handle(TABLE)) {
        crate::descriptor::cardrec::TableNote::Version(version) => version,
        _ => panic!("no version of a persistent table"),
    }
}

#[test]
fn versions_are_in_their_rooms_with_the_submission_after_their_bind_and_go_up_once() {
    if !alone("versions_are_in_their_rooms_with_the_submission_after_their_bind_and_go_up_once") {
        return;
    }
    let joined = Joined::new();
    with_table(&joined);
    // Two in the first submission, which also fills the copy; its own zeros and nulls stay out of their rooms.
    let first = [rewritten(&joined, 0), rewritten(&joined, 1)];
    joined.submit();
    let late = rewritten(&joined, 2);
    for version in &first {
        assert_eq!(joined.in_room(version), version.records());
    }
    assert_ne!(joined.in_room(&late), late.records());
    joined.submit();
    for version in first.iter().chain([&late]) {
        assert_eq!(joined.in_room(version), version.records());
    }
    let mut patches = joined.copy.collect(&joined.links.all.places, 99, &room);
    patches.before_lists(&joined.links.all.places, &joined.links.all.versions, |_| false);
    assert!(!patches.steps().iter().any(|step| matches!(step, Step::Copy { dst: BEHIND, .. })), "{:?}", patches.steps());
}

#[test]
fn versions_of_a_submission_that_never_went_go_with_the_next_and_keep_their_rooms_until_then() {
    if !alone("versions_of_a_submission_that_never_went_go_with_the_next_and_keep_their_rooms_until_then") {
        return;
    }
    let joined = Joined::new();
    with_table(&joined);
    // For want of upload memory: of the first fill, and in a later submission of the versions, which come next. Then by the queue.
    for (round, no_memory) in [(0, true), (10, true), (20, false), (30, true)] {
        let versions = [rewritten(&joined, round), rewritten(&joined, round + 1)];
        if no_memory {
            joined.asks_anew();
            REFUSED.set(1);
        }
        joined.submission(no_memory);
        assert_eq!(REFUSED.get(), 0);
        let next = rewritten(&joined, round + 2);
        joined.submit();
        for version in versions.iter().chain([&next]) {
            assert_eq!(joined.in_room(version), version.records(), "round {round}");
        }
    }
    joined.links.settle();
    for _ in 0..4 {
        joined.submit();
    }
    assert_eq!(joined.links.all.versions.used().rooms, 1, "the newest");
}
