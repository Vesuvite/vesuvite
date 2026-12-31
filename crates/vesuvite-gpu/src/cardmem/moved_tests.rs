use super::*;

const GB: u64 = 1 << 30;
const CARD: u64 = 24 * GB;
/// What the desktop and the driver hold on the PC these numbers come from.
const USUAL: u64 = 5 * GB;
const MUCH: u64 = 17 * GB;

/// A run of one look a second, by the levels in MB.
struct Run {
    watch: Watch,
    start: Instant,
    second: u64,
    others: u64,
}

impl Run {
    /// Begins as every run did: ten seconds at 24 MB.
    fn new() -> Self {
        let mut run = Self::bare();
        assert_eq!(run.at(24, 10), []);
        assert_eq!(run.watch.normal, 24 * MB);
        run
    }

    fn bare() -> Self {
        Self { watch: Watch::new(), start: Instant::now(), second: 0, others: USUAL }
    }

    fn look(&mut self, look: Look, seconds: u64) -> Vec<(u64, Change)> {
        (0..seconds)
            .filter_map(|_| {
                self.second += 1;
                let now = self.start + Duration::from_secs(self.second);
                self.watch.step(look, now).map(|change| (self.second, change))
            })
            .collect()
    }

    /// `seconds` looks at `level`, and the changes with their second.
    fn at(&mut self, level: u64, seconds: u64) -> Vec<(u64, Change)> {
        self.look(Look::At(Reading { level: level * MB, others: self.others, card: CARD }), seconds)
    }
}

fn begins(mb: u64, others: u64) -> Change {
    Change::Begins { moved: mb * MB, others }
}

#[test]
fn an_event_begins_ends_and_begins_again() {
    let mut run = Run::new();
    assert_eq!(run.at(88, 10), []);
    assert_eq!(run.watch.moved(), Some(0));
    run.others = MUCH;
    // The run of 24 December.
    assert_eq!(run.at(4119, 60), [(24, begins(4095, MUCH)), (25, Change::Tells)], "after three seconds, and told once");
    assert_eq!(run.at(4644, 60), [], "the same event");
    assert_eq!(run.watch.moved(), Some(4620 * MB));
    assert_eq!(run.at(88, 30), [(151, Change::Ends)], "ten seconds after it is gone");
    assert_eq!((run.watch.moved(), run.watch.says()), (Some(0), None));
    assert_eq!(run.at(2024, 10), [(174, begins(2000, MUCH)), (175, Change::Tells)], "a second event counts anew");
    assert_eq!(run.watch.says().unwrap().0, 2);
}

#[test]
fn a_short_rise_is_no_event_and_is_counted_all_the_same() {
    let mut run = Run::new();
    for _ in 0..10 {
        assert_eq!(run.at(3024, 3), []);
        assert_eq!(run.watch.moved(), Some(3000 * MB));
        assert_eq!(run.at(24, 1), []);
    }
}

#[test]
fn a_level_near_the_border_does_not_flicker() {
    let mut run = Run::new();
    assert_eq!(run.at(24 + 511, 60), [], "a MB below the border");
    for _ in 0..20 {
        assert_eq!([run.at(24 + 513, 2), run.at(24 + 511, 1)].concat(), []);
    }
    assert_eq!(run.at(24 + 512, 10).len(), 1, "at the border");
    for _ in 0..20 {
        assert_eq!([run.at(300, 5), run.at(700, 1), run.at(100, 9)].concat(), [], "between the borders and shortly below them it goes on");
    }
    assert_eq!(run.at(100, 30).len(), 1);
}

#[test]
fn the_highest_normal_rise_counts_as_nothing() {
    let mut run = Run::new();
    assert_eq!(run.at(120, 10), []);
    assert_eq!(run.watch.moved(), Some(0));
    run.at(24 + 129, 1);
    assert_eq!(run.watch.moved(), Some(129 * MB), "above the noise all of it counts");
}

/// `noon-names-w8`, 24 December: the card held full by others and nothing moved.
#[test]
fn a_full_card_with_nothing_moved_says_nothing() {
    let mut run = Run::new();
    run.others = MUCH;
    assert_eq!([run.at(24, 30), run.at(88, 300)].concat(), []);
    assert_eq!((run.watch.moved(), run.watch.says()), (Some(0), None));
}

#[test]
fn a_start_on_a_full_card_does_not_pass_for_normal() {
    let mut run = Run::bare();
    assert_eq!(run.at(3000, 10), [(4, begins(3000 - 128, USUAL))]);
    assert_eq!(run.watch.line(), " card_moved_mb=2872 driver_ram_mb=3000 driver_ram_normal_mb=128");
}

#[test]
fn the_normal_goes_down_only_to_a_level_that_lasts() {
    let mut run = Run::bare();
    run.at(88, 10);
    assert_eq!(run.watch.normal, 88 * MB);
    for _ in 0..10 {
        run.at(0, 2);
        run.at(88, 1);
    }
    assert_eq!(run.watch.normal, 88 * MB, "a chance reading is not it");
    run.at(30, 2);
    run.at(40, 3);
    assert_eq!(run.watch.normal, 40 * MB, "the highest of the time");
}

#[test]
fn the_player_is_told_only_where_others_hold_much_and_once_an_event() {
    let mut run = Run::new();
    assert_eq!(run.at(4000, 60), [(14, begins(3976, USUAL))], "the usual share: the log alone");
    assert_eq!(run.watch.says(), None);
    run.others = USUAL + GB - 1;
    assert_eq!(run.at(4000, 5), []);
    run.others = USUAL + GB;
    assert_eq!(run.at(4000, 5), [(76, Change::Tells)], "a GB more than at the start, taken while it lasts");
    assert_eq!(run.watch.says().unwrap().0, 1);
    run.others = MUCH;
    assert_eq!(run.at(4000, 60), [], "once");
    let look = |others| Reading { level: 0, others, card: 10 * GB };
    // The two fifths alone, whatever was held at the start.
    assert_eq!([4 * GB - 1, 4 * GB].map(|others| others_hold_much(&look(others), 9 * GB)), [false, true]);
    assert!(!others_hold_much(&Reading { level: 0, others: 9 * GB, card: 0 }, 0), "a card without a size says nothing");
}

#[test]
fn a_missing_figure_is_said_once_and_never_read_as_nothing() {
    let mut run = Run::bare();
    let missing = " card_moved_mb=n/a driver_ram_mb=n/a driver_ram_normal_mb=n/a";
    assert_eq!(run.watch.line(), missing, "before the first look");
    assert_eq!(run.look(Look::Missing("why"), 5), [(1, Change::Unknown("why"))]);
    assert_eq!(run.watch.line(), missing);
    run.at(24, 5);
    assert_eq!(run.watch.line(), " card_moved_mb=0 driver_ram_mb=24 driver_ram_normal_mb=24");
    run.others = MUCH;
    run.at(3000, 10);
    assert_eq!(run.look(Look::Missing("why"), 60), [], "it does not end an event, and is not said again");
    assert_eq!(run.watch.line(), missing);
    assert!(run.watch.says().is_some());
    assert_eq!(run.at(3000, 10), [], "nor begin it again");
}

#[test]
fn a_skipped_second_is_no_missing_figure_and_several_too_small_ones_are() {
    let mut run = Run::new();
    assert_eq!(run.look(Look::Changed, 100), []);
    assert_eq!(run.look(Look::Less, 4), []);
    assert_eq!(run.watch.line(), " card_moved_mb=0 driver_ram_mb=24 driver_ram_normal_mb=24", "what was known last stands");
    run.at(24, 1);
    assert_eq!(run.look(Look::Less, 4), [], "counted anew");
    let said = run.look(Look::Less, 10);
    assert!(matches!(said[..], [(_, Change::Unknown(_))]), "{said:?}");
    assert!(run.watch.line().contains("card_moved_mb=n/a"));
}

#[test]
fn a_look_is_the_drivers_figure_less_what_we_took_of_it() {
    let taken = |mb: u64| Some(RamTaken { bytes: mb * MB, begun: 7, ended: 7 });
    let groups = Some([[7 * GB, 6 * GB, CARD, 0], [40 * GB, 300 * MB, 48 * GB, 0]]);
    assert_eq!(read(taken(276), groups, taken(276)), Look::At(Reading { level: 24 * MB, others: MUCH, card: CARD }), "our own uploads are not the driver's doing");
    assert_eq!(read(taken(276), groups, taken(200)), Look::Changed);
    let under_way = Some(RamTaken { bytes: 276 * MB, begun: 8, ended: 7 });
    assert_eq!(read(under_way, groups, under_way), Look::Changed);
    assert_eq!(read(taken(301), groups, taken(301)), Look::Less);
    for look in [read(taken(0), None, taken(0)), read(None, groups, None)] {
        assert!(matches!(look, Look::Missing(_)), "{look:?}");
    }
}

#[test]
fn the_player_hears_how_much_is_held_and_what_to_do() {
    let mut run = Run::new();
    run.others = MUCH;
    run.at(3000, 10);
    let (_, says) = run.watch.says().expect("an event is on");
    assert!(says[0].contains("17") && !says[0].contains('{'), "{says:?}");
    assert!(!says[1].starts_with("overlay."), "{says:?}");
}

/// From the driver to the RAM line, by the look every frame has: one asking a look. Alone in its process, as all of it is everybody's.
#[test]
fn a_frames_look_reaches_the_ram_line_with_one_asking() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_MOVED", "cardmem::moved::tests::a_frames_look_reaches_the_ram_line_with_one_asking", |_| ()) {
        return;
    }
    let mut backend = StatefulHostBackend::new(std::sync::Arc::new(PersistedBinaryStore::default()), true);
    let info = vesuvite_gpu_abi::VideoMemoryInfo { local_budget: 7 * GB, local_usage: 6 * GB, local_avail_res: CARD, non_local_usage: 5000 * MB, ..Default::default() };
    backend.memory = Some((info, RamTaken { bytes: 1000 * MB, begun: 3, ended: 3 }));
    let asked = backend.memory_asked.clone();
    crate::backend::install_backend(Box::new(backend));
    assert!(crate::host::host().is_some());
    super::super::refresh();
    std::thread::sleep(Duration::from_millis(1100));
    let before = asked.load(Relaxed);
    super::super::refresh();
    assert_eq!(asked.load(Relaxed), before + 1, "one asking serves the budget and this");
    assert!(crate::ramheld::text(None).contains(" card_moved_mb=3872 driver_ram_mb=4000 "), "{}", crate::ramheld::text(None));
}

#[test]
fn the_ram_line_says_a_made_number_and_that_one_is_missing() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_MOVED", "cardmem::moved::tests::the_ram_line_says_a_made_number_and_that_one_is_missing", |_| ()) {
        return;
    }
    let start = Instant::now();
    assert!(crate::ramheld::text(None).contains(" card_moved_mb=n/a "));
    made_up(start, 0..5, 0, MUCH);
    made_up(start, 5..15, 3732 * MB, MUCH);
    assert!(crate::ramheld::text(None).contains(" card_moved_mb=3732 "));
    assert_eq!((changes(), notice().unwrap().0), (1, 1));
    take(Look::Missing("made up"), start + Duration::from_secs(15));
    assert!(crate::ramheld::text(None).contains(" card_moved_mb=n/a "));
}
