use super::super::{COUNTS, add, counted, line as whole_line};
use super::*;

fn seen(bound: [u64; 2], title: [u64; 2]) -> Seen {
    Seen { bound, title: Some(title), ours: [0; 2] }
}

#[test]
fn a_gap_has_its_sign() {
    assert_eq!(verdict(seen([5, 3], [5, 3])), Verdict::Equal);
    assert_eq!(verdict(seen([5, 3], [6, 3])), Verdict::Gap([1, 0]), "work without a bind");
    assert_eq!(verdict(seen([5, 3], [5, 2])), Verdict::Gap([0, -1]), "refused after its bind");
    assert_eq!(verdict(Seen { title: None, ..seen([5, 3], [0; 2]) }), Verdict::NoCard);
}

#[test]
fn the_line_shows_the_card_and_what_was_left_out_alone_too() {
    let none = [0; COUNTS];
    let with = |n: N| {
        let mut counts = none;
        counts[n as usize] = 10;
        whole_line(&counts, 10)
    };
    for n in [N::ListDraws, N::ListDispatches, N::CardDraws, N::CardDispatches, N::OurDraws, N::OurDispatches] {
        assert!(with(n).is_some(), "{n:?}");
    }
    assert!(with(N::ListDraws).unwrap().contains("draws records=0.0 (0.0%) left_out=1.0,"));
    let mut counts = none;
    for (n, count) in [(N::Draws, 30), (N::Dispatches, 20), (N::CardDraws, 28), (N::CardDispatches, 21), (N::OurDraws, 5), (N::OurDispatches, 10), (N::ListDraws, 7)] {
        counts[n as usize] = count;
    }
    assert_eq!(line(&counts, 10, true), "card[recorded, an indirect call as one, lists dropped later too: title=2.8/2.1 our_own=0.5/1.0 gap=-2/+1]", "what is left out is on neither side");
    assert_eq!(line(&counts, 10, false), "card=none");
}

#[test]
fn binds_of_a_living_thread_are_read_and_a_gap_that_stands_is_a_fault() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CARD_GAP", "draw::linux::records::report::card::tests::binds_of_a_living_thread_are_read_and_a_gap_that_stands_is_a_fault", |_| ()) {
        return;
    }
    static TITLE: [FaultCounter; 2] = [FaultCounter::new(FaultKind::Count, CARD, "title_draws"), FaultCounter::new(FaultKind::Count, CARD, "title_dispatches")];
    let (bound, end) = (std::sync::Barrier::new(2), std::sync::Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            (0..3).for_each(|_| add(N::Draws, 1));
            add(N::Dispatches, 1);
            bound.wait();
            end.wait();
        });
        bound.wait();
        assert_eq!((counted(N::Draws), counted(N::Dispatches)), (3, 1), "fewer than a flush, of a thread that lives");
        assert_eq!(Seen::now().gap(), None);
        judge();
        assert_eq!(GAP.get(), 0, "a backend without counts is no gap");

        TITLE[0].add(3);
        TITLE[1].add(1);
        assert_eq!(Seen::now().gap(), Some([0, 0]));
        judge();
        assert_eq!(GAP.get(), 0);

        TITLE[1].add(2);
        judge();
        assert_eq!(GAP.get(), 2, "two dispatches past every bind");
        end.wait();
    });
}
