use super::super::route;
use super::super::runner::Recorder;
use super::super::runner::tests::Fake;
use super::*;

const TWO: &str = "area a\nplayer 1 2 3\np 0 0 9 0 0 5\np 40 0 9 0 0 10\narea b\nplayer 500 0 3\np 500 0 9 0 0 5\np 540 0 9 0 0 10\n";

fn recording() -> Fake {
    let fake = Fake::default();
    *fake.recorder.borrow_mut() = Recorder::Recording("/r.veprof".into());
    fake
}

/// Ticks at 20 a second until the flight is over, `each` before every tick.
fn fly(fake: &Fake, text: &str, each: impl Fn(&Fake)) -> Result<(), String> {
    let mut fly = Fly::new(route::parse(text).unwrap());
    for _ in 0..20_000 {
        fake.ms.set(fake.ms.get() + 50);
        fake.loaded.set(fake.loaded.get() + fake.loads_a_tick.get());
        each(fake);
        if fly.tick(fake, fake)? {
            return Ok(());
        }
    }
    panic!("the flight never ended: {:?}", fake.did.borrow());
}

#[test]
fn each_area_is_marked_warm_up_then_measured_for_the_ways_time() {
    let fake = recording();
    fly(&fake, TWO, |_| {}).unwrap();
    let rows = fake.rows.borrow();
    let parts: Vec<(&str, StretchPart)> = rows.iter().map(|r| (r.name.as_str(), r.part)).collect();
    use StretchPart::{CoolDown, Measured, WarmUp};
    assert_eq!(parts, [("a", WarmUp), ("a", Measured), ("b", WarmUp), ("b", Measured), ("b", CoolDown)]);
    for pair in rows.windows(2) {
        assert_eq!(pair[0].end_ns, pair[1].start_ns, "no gap and no overlap");
    }
    let ms = |r: &StretchRow| (r.end_ns - r.start_ns) / 1_000_000;
    assert_eq!([ms(&rows[1]), ms(&rows[3]), ms(&rows[4])], [10_000, 10_000, 5_000]);
    assert!(rows.iter().all(|r| !r.started_loading && r.loading_ms == 0));
    assert!(fake.did.borrow().iter().any(|d| d == "go 500 0"), "the player follows to the second area");
}

#[test]
fn the_camera_stands_until_the_way_begins_and_ends_at_the_last_pose() {
    let fake = recording();
    fly(&fake, TWO, |_| {}).unwrap();
    let poses = fake.poses.borrow();
    let standing = poses.iter().take_while(|p| p.at[0] == 0.0).count();
    assert!((95..=105).contains(&standing), "5 s at 20 a second, not {standing} ticks");
    assert_eq!(poses.last().unwrap().at, [540.0, 0.0, 9.0]);
    let jumps = poses.windows(2).filter(|w| (w[1].at[0] - w[0].at[0]).abs() > 1.0).count();
    assert_eq!(jumps, 1, "only the cut between the areas");
}

#[test]
fn a_place_that_never_falls_quiet_is_flown_and_told_as_begun_loading() {
    let fake = recording();
    fake.loads_a_tick.set(100_000);
    fly(&fake, TWO, |_| {}).unwrap();
    let rows = fake.rows.borrow();
    assert!(rows[1].started_loading && rows[3].started_loading);
    assert!(!rows[0].started_loading, "only a measured part is told so");
    assert_eq!(rows[1].loaded_bytes, 20_000_000);
    assert!((9_000..=10_000).contains(&rows[1].loading_ms), "{} ms", rows[1].loading_ms);
    assert!(rows[0].end_ns - rows[0].start_ns >= 60_000_000_000, "it waited to the limit");
}

#[test]
fn loading_on_the_way_is_timed_and_summed() {
    let fake = recording();
    fly(&fake, TWO, |fake| {
        // Some two seconds of the first way.
        let on_the_way = fake.poses.borrow().last().is_some_and(|p| (10.0..18.0).contains(&p.at[0]));
        fake.loads_a_tick.set(if on_the_way { 200_000 } else { 0 });
    })
    .unwrap();
    let rows = fake.rows.borrow();
    assert!((1_000..=3_000).contains(&rows[1].loading_ms), "{} ms", rows[1].loading_ms);
    assert!((5_000_000..=10_000_000).contains(&rows[1].loaded_bytes), "{}", rows[1].loaded_bytes);
    assert_eq!((rows[3].loading_ms, rows[3].loaded_bytes), (0, 0));
    assert!(!rows[1].started_loading);
}

#[test]
fn markers_give_a_moving_warm_up_and_a_cool_down_of_the_routes_own() {
    let fake = recording();
    fly(&fake, "area a\nplayer 1 2 3\np 0 0 9 0 0 0\nmeasured 9 0 9 0 0 3\ncooldown 30 0 9 0 0 6\np 40 0 9 0 0 2\n", |_| {}).unwrap();
    let rows = fake.rows.borrow();
    let parts: Vec<StretchPart> = rows.iter().map(|r| r.part).collect();
    assert_eq!(parts, [StretchPart::WarmUp, StretchPart::Measured, StretchPart::CoolDown]);
    assert_eq!((rows[1].end_ns - rows[1].start_ns) / 1_000_000, 6_000);
}

#[test]
fn marks_the_recorder_refuses_are_offered_again_and_none_is_lost() {
    let fake = recording();
    fake.refuses.set(30);
    fly(&fake, TWO, |_| {}).unwrap();
    assert_eq!(fake.rows.borrow().len(), 5);
    let fake = recording();
    fake.refuses.set(u32::MAX);
    assert!(fly(&fake, TWO, |_| {}).unwrap_err().contains("marks"));
}

#[test]
fn a_recording_that_ends_or_a_camera_the_title_keeps_taking_loses_the_flight() {
    let fake = recording();
    let why = fly(&fake, TWO, |fake| {
        if fake.ms.get() > 8_000 {
            *fake.recorder.borrow_mut() = Recorder::Idle(None);
        }
    });
    assert!(why.unwrap_err().contains("recording ended"));
    let fake = recording();
    fake.takes.set(2);
    fly(&fake, TWO, |_| {}).unwrap();
    assert!(fake.did.borrow().iter().any(|d| d.contains("taken back")));
    let fake = recording();
    fake.takes.set(100);
    assert!(fly(&fake, TWO, |_| {}).unwrap_err().contains("took the screen"));
}
