//! What needs no card; the draws themselves are in `crate::draw::linux::records::worker_tests::hudless`.

use super::*;
use crate::titlecopy::Frame;

mod held_tests;
mod on_card;

thread_local! {
    /// Frame generation counts as on for this thread: no version turns it on yet.
    pub(crate) static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

const SHOWN: ImageId = ImageId::from_parts(11, 1);
const OTHER: ImageId = ImageId::from_parts(12, 1);
/// Notes `crate::titlecopy` keeps.
const KEPT: usize = 8;

fn picture(n: u32) -> Arc<Picture> {
    Arc::new(Picture { image: ImageId::from_parts(n, 1), size: [64, 64], format: DxgiFormat::R8G8B8A8_UNORM })
}

/// The title's frames and what the card was given of them.
struct Title {
    copies: Copies,
    presented: u64,
}

impl Title {
    fn new() -> Self {
        Self { copies: Copies::new(), presented: 0 }
    }

    /// What a list that laid the interface over `target` hands on when the card gets it.
    fn sent(&mut self, target: ImageId, copy: Result<Arc<Picture>, Why>) {
        self.sent_of(self.presented + 1, target, copy);
    }

    /// Of a list the title submitted in its frame `frame`.
    fn sent_of(&mut self, frame: u64, target: ImageId, copy: Result<Arc<Picture>, Why>) {
        let list = OnList::default();
        list.note(Laid { target, copy });
        list.given(Frame::for_test(frame));
        self.copies.accept(&list);
    }

    /// A present that does not ask.
    fn passes(&mut self) {
        self.presented += 1;
    }

    fn asks(&mut self, shown: ImageId) -> Result<ImageId, Why> {
        self.copies.present(shown, Frame::for_test(self.presented)).map(|p| p.image)
    }

    fn presents(&mut self, shown: ImageId) -> Result<ImageId, Why> {
        self.passes();
        self.asks(shown)
    }
}

#[test]
fn only_the_titles_own_pair_lays_the_interface_over_the_frame() {
    let [vertex, pixel] = INTERFACE_COMPOSITE;
    assert_eq!((vertex.1, pixel.1), ("0602c2384acbb3b2", "a78d088fa55aa495"), "221 logs of the game name this pair");
    assert!(is_interface([vertex, pixel].into_iter()) && is_interface([pixel, vertex].into_iter()));
    let others: [&[(&str, &str)]; 6] = [
        &[],
        &[vertex],
        &[pixel],
        &[vertex, ("pixel", "a78d088fa55aa496")],
        &[("vertex", "0602c2384acbb3b3"), pixel],
        &[("mesh", "0602c2384acbb3b2"), pixel],
    ];
    for other in others {
        assert!(!is_interface(other.iter().copied()), "{other:?}");
    }
}

#[test]
fn a_present_takes_the_copy_of_its_own_frame_or_says_why_there_is_none() {
    let mut title = Title::new();
    assert_eq!(title.presents(SHOWN), Err(Why::NeverDrawn));
    title.sent(SHOWN, Ok(picture(1)));
    assert_eq!(title.presents(SHOWN), Ok(ImageId::from_parts(1, 1)));
    assert_eq!(title.presents(SHOWN), Err(Why::NoDraw), "the next frame has no interface: never the old copy");

    title.sent(OTHER, Ok(picture(2)));
    assert_eq!(title.presents(SHOWN), Err(Why::OtherTexture));
    assert_eq!(title.presents(OTHER), Err(Why::NoDraw), "a copy ends with the frame it was sent in");

    title.sent(SHOWN, Ok(picture(3)));
    title.sent(SHOWN, Ok(picture(4)));
    assert_eq!(title.presents(SHOWN), Err(Why::TwoDraws));

    title.sent(OTHER, Ok(picture(5)));
    title.sent(SHOWN, Ok(picture(6)));
    assert_eq!(title.presents(SHOWN), Ok(ImageId::from_parts(6, 1)));

    for why in [Why::QueryOpen, Why::NoFreePicture, Why::NotOneTriangle] {
        title.sent(SHOWN, Err(why));
        assert_eq!(title.presents(SHOWN), Err(why));
    }
}

#[test]
fn a_list_never_sent_leaves_nothing() {
    let mut title = Title::new();
    let list = OnList::default();
    let copy = picture(1);
    list.note(Laid { target: SHOWN, copy: Ok(copy.clone()) });
    list.clear();
    assert_eq!(Arc::strong_count(&copy), 1);
    title.copies.accept(&list);
    assert_eq!(title.presents(SHOWN), Err(Why::NoDraw));
}

#[test]
fn a_frame_with_more_interface_draws_than_are_kept_has_no_copy_and_the_next_one_has() {
    let mut title = Title::new();
    // The first and the last over the shown texture: with the first dropped, the last would look like the only one.
    title.sent(SHOWN, Ok(picture(1)));
    (1..KEPT).for_each(|_| title.sent(OTHER, Err(Why::QueryOpen)));
    title.sent(SHOWN, Ok(picture(2)));
    assert_eq!(title.presents(SHOWN), Err(Why::TooMany));
    title.sent(SHOWN, Ok(picture(4)));
    assert_eq!(title.presents(SHOWN), Ok(ImageId::from_parts(4, 1)));

    // As many as are kept are still told apart.
    (1..KEPT).for_each(|_| title.sent(OTHER, Err(Why::QueryOpen)));
    title.sent(SHOWN, Ok(picture(5)));
    assert_eq!(title.presents(SHOWN), Ok(ImageId::from_parts(5, 1)));
}

#[test]
fn a_present_is_given_its_own_frames_copy_whether_or_not_the_one_before_it_asked() {
    let of = |n| Ok(ImageId::from_parts(n, 1));
    let mut title = Title::new();
    title.sent(SHOWN, Ok(picture(1)));
    title.passes();
    assert_eq!(title.presents(SHOWN), Err(Why::NoDraw), "the copy is the frame's before");

    title.sent(SHOWN, Ok(picture(2)));
    title.passes();
    title.sent(SHOWN, Ok(picture(3)));
    assert_eq!(title.presents(SHOWN), of(3), "one that did not ask makes no second draw of the next");

    // The card gets a list only behind its present.
    title.passes();
    title.sent_of(title.presented, SHOWN, Ok(picture(7)));
    assert_eq!(title.presents(SHOWN), Err(Why::NoDraw), "it is no later frame's");

    // A list of the next frame, sent while the present is under way.
    title.sent(SHOWN, Ok(picture(4)));
    title.passes();
    title.sent(SHOWN, Ok(picture(5)));
    assert_eq!(title.asks(SHOWN), of(4));
    assert_eq!(title.asks(SHOWN), Err(Why::NoDraw), "asked twice at one present");
    assert_eq!(title.presents(SHOWN), of(5), "it was the next one's");
    assert_eq!(title.presents(SHOWN), Err(Why::NoDraw), "two presents in a row");

    let copy = picture(6);
    for _ in 0..100 {
        title.sent(SHOWN, Ok(copy.clone()));
        title.passes();
    }
    assert_eq!((title.copies.sent.len(), Arc::strong_count(&copy)), (KEPT, KEPT + 1), "nobody asking keeps little");
    title.sent(SHOWN, Ok(picture(8)));
    assert_eq!(title.presents(SHOWN), of(8), "what older frames lost is not this one's");
}

#[test]
fn every_reason_is_counted_under_a_name_of_its_own() {
    use Why::*;
    let all = [Off, NoDraw, NeverDrawn, OtherTexture, TwoDraws, TooMany, NotOneTriangle, NotOneTarget, ReadsTarget, ReadsUnknown, NotPlain, QueryOpen, NoFreePicture, NotMade, NoMemory];
    let texts: std::collections::HashSet<&str> = all.iter().map(|why| why.told().1).collect();
    assert_eq!(texts.len(), all.len());
    for why in all {
        let before = why.told().0.get();
        assert_eq!(why.note(), why);
        assert!(why.told().0.get() > before, "{why:?}");
    }
}
