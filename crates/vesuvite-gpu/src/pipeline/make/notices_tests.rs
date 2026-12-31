use super::*;
use crate::overlay::{Content, Layer, SLOTS};

const RUN: [&str; 2] = ["the run", "is odd"];

fn card(number: u64) -> Option<(u64, [String; 2])> {
    Some((number, ["the card".to_owned(), "is full".to_owned()]))
}

/// The notices, asked at seconds from the start; the answer with its end in seconds.
struct Screen(Notices, Instant);

impl Screen {
    fn new() -> Self {
        Self(Notices::new(), Instant::now())
    }

    fn at(&mut self, second: u64, card: Option<(u64, [String; 2])>, run: bool) -> Option<(Which, u64)> {
        let stands = self.0.stands(card, run.then_some(RUN), self.1 + Duration::from_secs(second))?;
        assert_eq!(stands.says[0], if stands.which == Which::Run { "the run" } else { "the card" });
        Some((stands.which, (stands.ends - self.1).as_secs()))
    }

    fn batch(&mut self, second: u64) {
        self.0.hidden(self.1 + Duration::from_secs(second));
    }
}

#[test]
fn a_run_as_it_was_asked_for_says_nothing_and_an_odd_one_a_minute_from_when_it_is_first_free_to_stand() {
    let mut s = Screen::new();
    assert_eq!(s.at(0, None, false), None);
    assert_eq!((s.at(300, None, true), s.at(359, None, true)), (Some((Which::Run, 360)), Some((Which::Run, 360))));
    assert_eq!(s.at(360, None, true), None);
}

#[test]
fn a_full_card_is_said_once_an_event() {
    let mut s = Screen::new();
    assert_eq!((s.at(10, card(1), false), s.at(69, card(1), false)), (Some((Which::Card(1), 70)), Some((Which::Card(1), 70))));
    assert_eq!((s.at(70, card(1), false), s.at(500, card(1), false)), (None, None));
    assert_eq!(s.at(600, None, false), None);
    assert_eq!(s.at(700, card(2), false), Some((Which::Card(2), 760)), "a second event is said anew");
    assert_eq!(s.at(710, None, false), None, "it goes with its event");
}

#[test]
fn neither_notice_takes_time_off_the_other() {
    let mut s = Screen::new();
    assert_eq!(s.at(0, None, true), Some((Which::Run, 60)));
    assert_eq!(s.at(20, card(1), true), Some((Which::Run, 60)), "the one that stands stays");
    assert_eq!(s.at(60, card(1), true), Some((Which::Card(1), 120)), "and the other has its full minute after");
    assert_eq!(s.at(120, card(1), true), None);
    let mut s = Screen::new();
    assert_eq!(s.at(0, card(1), true), Some((Which::Card(1), 60)));
    assert_eq!(s.at(60, card(1), true), Some((Which::Run, 120)));
    assert_eq!(s.at(90, card(2), true), Some((Which::Run, 120)));
    assert_eq!(s.at(120, card(2), true), Some((Which::Card(2), 180)));
}

#[test]
fn a_batch_in_their_place_takes_no_time_off() {
    let mut s = Screen::new();
    assert_eq!(s.at(0, card(1), true), Some((Which::Card(1), 60)));
    (10..200).for_each(|second| s.batch(second));
    assert_eq!(s.at(200, card(1), true), Some((Which::Card(1), 250)));
    assert_eq!(s.at(250, card(1), true), Some((Which::Run, 310)));
    assert_eq!(s.at(310, card(1), true), None);
    s.batch(400);
    assert_eq!(s.at(410, card(1), true), Some((Which::Run, 470)), "the run's once more behind a later batch");
    assert_eq!(s.at(470, card(1), true), None);
    s.batch(500);
    assert_eq!(s.at(510, card(1), true), None, "and no third time");
}

#[test]
fn rows_break_between_words_or_wide_signs_and_lose_nothing() {
    assert_eq!(wrapped("one two three", 7), ["one two", "three"]);
    assert_eq!(wrapped("il ralentit ; bien", 11), ["il", "ralentit ;", "bien"]);
    assert_eq!(wrapped("占用 17 GB 显存，太少。", 9), ["占用 17", "GB 显存，", "太少。"]);
    assert_eq!(wrapped("", 8), Vec::<String>::new());
}

/// Rows of what the top of the screen shows.
fn top() -> Vec<String> {
    let slot = SLOTS[Layer::Top as usize].panel.lock().unwrap();
    let Some((_, Content::Panel(panel))) = &*slot else { return Vec::new() };
    panel.rows.iter().flat_map(|row| &row.spans).map(|span| span.text.clone()).collect()
}

/// From the driver's figures to the top of the screen, through the thread that shows it. Alone in its process, as all of it is everybody's.
#[test]
fn a_full_card_reaches_the_screen_and_leaves_it() {
    let name = "pipeline::make::notices::tests::a_full_card_reaches_the_screen_and_leaves_it";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_NOTICE", name, |c| {
        c.env("VSV_LANGUAGE", "en");
    }) {
        return;
    }
    super::super::progress::progress(Instant::now());
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(top(), Vec::<String>::new());
    let start = Instant::now();
    crate::cardmem::moved::made_up(start, 0..5, 0, 17 << 30);
    crate::cardmem::moved::made_up(start, 5..15, 4 << 30, 17 << 30);
    let wait = |what: &str, is: &dyn Fn(&str) -> bool| {
        crate::test_child::within_waits(20, |second| {
            std::thread::sleep(second);
            is(&top().join(" ")).then_some(())
        })
        .unwrap_or_else(|| panic!("{what}: {:?}", top()));
    };
    wait("it is shown", &|text| text.contains("hold 17 GB of the card's memory") && text.contains("start the game again"));
    crate::cardmem::moved::made_up(start, 15..40, 0, 17 << 30);
    wait("it is over", &str::is_empty);
}
