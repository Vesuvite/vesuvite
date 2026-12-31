//! The split of a list by what the backend says it records.

use super::linux_tests::{VeprofHarness, open_timing_window_direct, sent, sums, take_test_warnings};
use super::*;
use vesuvite_gpu_abi::{CardWork, CardWorkWatch, WorkBarrier, WorkImage};
use vesuvite_perf_format::card_rows::LIST_FULL;

const A: &str = "compute 00000000000000aa";
const B: &str = "compute 00000000000000bb";
const DEPTH: WorkImage = WorkImage { width: 2560, height: 1440, format: "D32_SFLOAT" };
const MEMORY: CardWork = CardWork::Barrier(WorkBarrier { all_commands: false, layouts: 0, image: None });

fn cmd() -> vesuvite_gpu_abi::CmdListHandle {
    vesuvite_gpu_abi::CmdListHandle::from_parts(21, 1)
}

fn harness() -> VeprofHarness {
    let mut h = VeprofHarness::new();
    h.set_env_mode(Some("1"));
    h.install_fake_pool_alloc();
    h
}

/// A list the backend reports to, with nothing recorded.
fn watched() -> OnList {
    let zones = OnList::default();
    zones.watched_as(cmd().raw());
    zones
}

fn bind(zones: &OnList, name: &'static str) {
    zones.bind(mark_key(name.as_ptr() as u64, None), None, || Cow::Borrowed(name));
}

fn index(at: Option<(vesuvite_gpu_abi::QueryPoolHandle, u32)>) -> Option<u32> {
    at.map(|(_, i)| i)
}

fn labels(zones: &OnList) -> Vec<String> {
    zones.marks().marks.iter().map(|m| m.label().into_owned()).collect()
}

#[test]
fn a_shaders_row_ends_where_a_barrier_or_a_clear_begins() {
    let _h = harness();
    let z = watched();
    bind(&z, A);
    assert_eq!(z.marks().marks.len(), 0, "a bind records nothing on the card");
    assert_eq!(index(z.begins(CardWork::Dispatch)), Some(0));
    assert_eq!(index(z.begins(CardWork::Dispatch)), None, "the same shader goes on in one row");
    let layout = CardWork::Barrier(WorkBarrier { all_commands: true, layouts: 2, image: Some(DEPTH) });
    assert_eq!(index(z.begins(layout)), Some(1));
    assert_eq!(index(z.begins(CardWork::ClearDepth(DEPTH))), Some(2));
    bind(&z, B);
    assert_eq!(index(z.begins(CardWork::Dispatch)), Some(3));
    assert_eq!(index(z.begins(MEMORY)), Some(4));
    assert_eq!(index(z.begins(MEMORY)), Some(5), "each barrier command is a row of its own");
    assert_eq!(index(z.begins(CardWork::Dispatch)), Some(6), "the shader begins again behind them");
    assert_eq!(index(z.ends()), Some(7));
    assert_eq!(index(z.ends()), None);
    assert_eq!(
        labels(&z),
        [
            A.to_owned(),
            format!("barrier: layout 2560x1440 D32_SFLOAT and more, all commands, after {A}"),
            format!("clear: depth 2560x1440 D32_SFLOAT, after {A}"),
            B.to_owned(),
            format!("barrier: memory, after {B}"),
            format!("barrier: memory, after {B}"),
            B.to_owned(),
        ]
    );
}

#[test]
fn shaders_with_no_barrier_between_are_told() {
    let _h = harness();
    let z = watched();
    bind(&z, A);
    z.begins(CardWork::Dispatch);
    bind(&z, B);
    z.begins(CardWork::Dispatch);
    z.begins(MEMORY);
    bind(&z, A);
    z.begins(CardWork::Dispatch);
    z.begins(CardWork::CopyBuffer { bytes: 70_000 });
    bind(&z, B);
    z.begins(CardWork::Dispatch);
    let of: Vec<(String, bool)> = z.marks().marks.iter().map(|m| (m.label().into_owned(), m.overlapped)).collect();
    let copy = format!("copy: buffer up to 128 KiB, after {A}");
    let wanted = [(A, false), (B, true), (&format!("barrier: memory, after {B}"), false), (A, false), (&copy, false), (B, true)];
    assert_eq!(of, wanted.map(|(name, overlapped)| (name.to_owned(), overlapped)));
}

#[test]
fn a_section_of_the_layer_keeps_its_name_but_not_its_barriers() {
    let _h = harness();
    let z = watched();
    const SECTION: &str = "layer: frame generation's copies";
    bind(&z, SECTION);
    z.begins(CardWork::CopyImage(DEPTH));
    z.begins(MEMORY);
    z.begins(CardWork::Dispatch);
    bind(&z, A);
    z.begins(CardWork::Layer("indirect clamp"));
    z.begins(CardWork::Dispatch);
    assert_eq!(
        labels(&z),
        [SECTION, "barrier: memory, after layer: frame generation's copies", SECTION, "layer: indirect clamp, after layer: frame generation's copies", A]
    );
}

#[test]
fn landed_rows_hold_their_own_time_and_the_barriers_are_counted() {
    let _h = harness();
    open_timing_window_direct(71);
    test_hooks::set_period_ns(Some(1000.0));
    test_hooks::set_read(Some(Box::new(|_, out| {
        for (o, v) in out.iter_mut().zip([101, 104, 154, 158, 159]) {
            *o = v;
        }
        true
    })));
    let z = watched();
    bind(&z, A);
    z.begins(CardWork::Dispatch);
    z.begins(CardWork::Barrier(WorkBarrier { all_commands: true, layouts: 1, image: Some(DEPTH) }));
    bind(&z, B);
    z.begins(CardWork::Dispatch);
    bind(&z, A);
    z.begins(CardWork::Dispatch);
    z.ends();
    flight_sent_zones(1, crate::queues::GRAPHICS, sent(1, 0), &[&z], true);
    assert!(!z.watched(), "a sent list is told of nothing more");
    flight_landed(1);

    let barrier = format!("barrier: layout 2560x1440 D32_SFLOAT, all commands, after {A}");
    let rows = sums(crate::queues::GRAPHICS);
    let ticks = |name: &str| rows.iter().find(|r| r.0 == name).map(|r| (r.1, r.2));
    let [a, b, c] = [ticks(A), ticks(B), ticks(&barrier)];
    assert!([(2, 4), (4, 2)].map(Some).contains(&a), "{A}: {a:?}");
    assert!([(1, 4), (4, 1)].map(Some).contains(&b), "{B}: {b:?}");
    assert!([(1, 50), (50, 1)].map(Some).contains(&c), "{barrier}: {c:?}");
    assert_eq!(*work::TALLY.lock().unwrap(), work::Tally { barriers: 1, all_commands: 1, layouts: 1, overlapped: 1 });
    let line = work::TALLY.lock().unwrap().line(2.0).expect("barriers landed");
    assert!(line.contains("0.5 barrier commands"), "{line}");

    let guard = TIMING_WINDOW.lock().unwrap();
    let window = guard.as_ref().and_then(|w| w.build_shader_window(0)).expect("rows");
    let row = |name: &str| window.entries.iter().find(|e| e.name == name).map(|e| (e.gpu_us_total, e.invocations, e.overlapped));
    assert_eq!(row(A), Some((4, 2, 1)), "only the stretch with no barrier ahead of it ran together with the one before");
    assert_eq!(row(B), Some((4, 1, 0)));
    assert_eq!(row(&barrier), Some((50, 1, 0)));
}

#[test]
fn a_list_out_of_timestamps_says_so_and_bills_no_shader_for_the_rest() {
    let _h = harness();
    open_timing_window_direct(72);
    let z = watched();
    bind(&z, A);
    let taken = (0..5000).filter(|i| z.begins(if i % 2 == 0 { CardWork::Dispatch } else { MEMORY }).is_some()).count();
    assert_eq!(taken as u32, TIMING_LIST_CAPACITY - 2, "all but the two kept to close the list");
    assert_eq!(index(z.ends()), Some(TIMING_LIST_CAPACITY - 2));
    assert_eq!(labels(&z).last().map(String::as_str), Some(LIST_FULL));
    assert_eq!(FULL.load(Ordering::Relaxed), 5000 - taken as u64);
    assert!(LIST_FULL_WARNED.load(Ordering::Relaxed));
    assert_eq!(take_test_warnings().len(), 1);
}

#[test]
fn a_lists_first_timestamp_stands_at_its_first_command_whatever_that_is() {
    let _h = harness();
    let z = watched();
    bind(&z, A);
    assert_eq!(index(z.begins(MEMORY)), Some(0));
    z.begins(CardWork::Dispatch);
    assert_eq!(labels(&z), ["barrier: memory", A]);
    z.reset();
    assert!(!z.watched());
}

/// All time from the first to the last timestamp of a submission is in a row: inside the lists or between them.
#[test]
fn a_submissions_rows_add_up_with_an_empty_list_and_lists_of_barriers_in_it() {
    let q = crate::queues::GRAPHICS;
    let _h = harness();
    super::linux_tests::clear(q);
    // By list: two shaders with a barrier; nothing; a barrier ahead of a shader; a barrier alone; a shader.
    let times: [&[u64]; 4] = [&[100, 130, 131, 150], &[155, 157, 190], &[193, 194], &[199, 220]];
    let mut landed = times.into_iter();
    test_hooks::set_read(Some(Box::new(move |_, out| {
        out.copy_from_slice(landed.next().expect("one read for each list with a command"));
        true
    })));
    let zones: [OnList; 5] = std::array::from_fn(|_| watched());
    let works: [&[CardWork]; 5] = [&[CardWork::Dispatch, MEMORY, CardWork::Dispatch], &[], &[MEMORY, CardWork::Dispatch], &[MEMORY], &[CardWork::Dispatch]];
    for (z, works) in zones.iter().zip(works) {
        bind(z, A);
        works.iter().for_each(|&work| _ = z.begins(work));
        assert_eq!(z.ends().is_some(), !works.is_empty(), "a list with no command has no timestamp");
        assert_eq!(z.recorded(), !works.is_empty());
    }
    flight_sent_zones(5, q, sent(5, 0), &zones.each_ref(), true);
    flight_landed(5);
    let inside: u64 = sums(q).iter().map(|(_, _, ticks)| ticks).sum();
    let mut gaps = report::between(q, 0);
    assert_eq!((inside, gaps.inside.ticks, gaps.all.ticks), (50 + 35 + 1 + 21, 5 + 3 + 5, 13));
    assert_eq!(inside + gaps.all.ticks, 220 - 100);
    // From 150 to the shader behind the barrier at 157, past the empty list; from 190 over the list of a barrier to 199.
    assert_eq!(gaps.borders, report::Borders { beside_barriers: vec![9], barrier_lists: 1, others: vec![7] });
    let line = gaps.borders.line("", 1_000_000, 1.0).expect("borders");
    assert!(line.contains("with 1.0 lists of barriers alone inside 1.0, 0.009 ms, median 9.0 us; all others, with ") && line.ends_with(" 1.0, 0.007 ms, median 7.0 us"), "{line}");
}

#[test]
fn a_border_begins_anew_with_each_submission_and_is_0_where_lists_ran_together() {
    let span = |submission, start, end, work| report::Span { start, end, work, sent: sent(submission, 0), last: Cow::Borrowed("x") };
    let landed = [
        span(1, 0, 2, None),
        span(1, 3, 10, Some(3)),
        span(1, 8, 30, Some(9)),
        span(1, 12, 20, Some(12)),
        span(1, 40, 41, Some(40)),
        span(1, 42, 43, None),
        span(2, 50, 60, Some(50)),
        span(2, 60, 70, Some(64)),
    ];
    assert_eq!(report::Borders::of(&landed), report::Borders { beside_barriers: vec![], barrier_lists: 0, others: vec![0, 0, 10, 4] });
}

#[test]
fn switching_the_times_off_ends_the_stamps_of_a_list_in_recording() {
    let mut h = VeprofHarness::new();
    h.set_env_mode(None);
    h.install_fake_pool_alloc();
    set_live_card_times(true).unwrap();
    let z = watched();
    bind(&z, A);
    assert!(z.begins(CardWork::Dispatch).is_some());
    set_live_card_times(false).unwrap();
    assert!(z.begins(MEMORY).is_none());
    assert_eq!(labels(&z), [A]);
}

#[test]
fn a_hosts_list_is_stamped_at_its_commands_and_closed_by_the_backend() {
    let h = harness();
    let writes = h.install_fake_writer();
    let list = HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(0x7a57, 1));
    let mut told = None;
    work::watch_with(&list, |_, zones| {
        told = Some(zones);
        true
    });
    own(&list, START);
    let told = told.expect("attached");
    mark(&list, 0x40, || Cow::Borrowed(A));
    assert_eq!(index(told.begins(CardWork::Dispatch)), Some(0));
    close(&list);
    assert_eq!(index(told.begins(MEMORY)), Some(1), "the backend still holds barriers back when the title closes");
    assert_eq!(index(told.ends()), Some(2));
    assert!(writes.lock().unwrap().is_empty(), "the backend puts each timestamp ahead of its command");
    assert_eq!(labels(&list.zones), [A.to_owned(), format!("barrier: memory, after {A}")]);
    flight_sent(9, crate::queues::GRAPHICS, sent(9, 0), &[&list]);
    assert_eq!(flights().take(9).map(|f| f.lists.len()), Some(1));
}

#[test]
fn a_backend_that_tells_nothing_leaves_the_marks_at_the_binds() {
    let h = harness();
    let writes = h.install_fake_writer();
    let list = HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(0x7a58, 1));
    own(&list, START);
    work::watch_with(&list, |_, _| false);
    mark(&list, 0x40, || Cow::Borrowed(A));
    close(&list);
    assert_eq!(writes.lock().unwrap().len(), 3);
    assert_eq!(labels(&list.zones), [START, A]);
}

/// Run by hand: what the zones add to each command they are told of.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_the_cost_of_a_command_told() {
    let _h = harness();
    let mut best = [f64::MAX; 2];
    for _ in 0..50 {
        let z = watched();
        bind(&z, A);
        let start = std::time::Instant::now();
        for _ in 0..1500 {
            z.begins(CardWork::Dispatch);
            z.begins(MEMORY);
        }
        best[0] = best[0].min(start.elapsed().as_nanos() as f64 / 3000.0);
        z.begins(CardWork::Dispatch);
        let start = std::time::Instant::now();
        for _ in 0..3000 {
            z.begins(CardWork::Dispatch);
        }
        best[1] = best[1].min(start.elapsed().as_nanos() as f64 / 3000.0);
    }
    eprintln!("{:.0} ns a command that opens a stretch, {:.0} ns one that goes on with it", best[0], best[1]);
}

#[test]
fn a_sent_list_without_a_command_is_told_of_nothing_more_whether_the_times_are_on_or_not() {
    let mut h = VeprofHarness::new();
    h.set_env_mode(None);
    h.install_fake_pool_alloc();
    set_live_card_times(true).unwrap();
    let (z, list) = (watched(), HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(0x7a59, 1)));
    work::watch_with(&list, |_, _| true);
    flight_sent_zones(3, crate::queues::GRAPHICS, sent(3, 0), &[&z], true);
    assert!(!z.watched() && list.zones.watched());
    set_live_card_times(false).unwrap();
    flight_sent(4, crate::queues::GRAPHICS, sent(4, 0), &[&list]);
    assert!(!list.zones.watched(), "its next recording is timed anew, or not at all");
}
