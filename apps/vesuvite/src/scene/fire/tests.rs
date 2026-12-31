use super::super::runner::End;
use super::super::runner::tests::{Fake, lost, play};
use super::*;

fn car(id: u64, x: f32, y: f32) -> Near {
    Near { id: [id, 0], at: [x, y, 0.0], kind: 5 }
}

#[test]
fn a_fire_on_the_ground_is_lit_once_waited_for_and_looked_at() {
    let fake = Fake::default();
    assert_eq!(play(&fake, "go field 10 20 3\nfire ground 4 4\nshot a\nwait 1\ngo pier 4 5 6\nwait 1\nexit"), End::Exit);
    let did = fake.did.borrow();
    assert_eq!(did[..2], ["go 10 20", "light 14 16"]);
    assert!(did[2].contains("the ground burns, 5.7 m from the player, -45 degrees to their left"), "{did:?}");
    let look = format!("camera {} -0.15", -std::f32::consts::FRAC_PI_4);
    // Also held through the wait after the picture, and back behind the player at the next place.
    assert_eq!(did[3..], ["shot a", &look, "go 4 5", "camera 0 -0.15"]);
}

#[test]
fn a_fire_the_title_does_not_light_loses_the_run() {
    let fake = Fake::default();
    fake.smoulders.set(None);
    let why = lost(&fake, "fire ground 4\nshot a");
    assert!(why.contains("nothing burns there after 5 s"), "{why}");
    assert!(!fake.did.borrow().iter().any(|d| d.starts_with("shot")));
}

#[test]
fn a_fire_the_title_does_not_take_loses_the_run_at_once() {
    let fake = Fake::default();
    fake.no_fire.set(true);
    let why = lost(&fake, "fire ground 4\nshot a");
    assert!(why.contains("the title takes no fire there"), "{why}");
    // The clock of a run that waits for a fire taken but never lit, up to the same step.
    let waits = Fake::default();
    waits.smoulders.set(None);
    lost(&waits, "fire ground 4\nshot a");
    assert!(fake.ms.get() + LIT_MOST_MS <= waits.ms.get(), "{} {}", fake.ms.get(), waits.ms.get());
}

#[test]
fn the_nearest_car_burns_and_one_that_does_not_is_said_and_passed_over() {
    let fake = Fake::default();
    fake.cars.replace(vec![car(1, 16.0, 0.0), car(2, 0.0, 9.0), car(3, 5.0, 0.0)]);
    fake.fireproof.replace(vec![[3, 0]]);
    assert_eq!(play(&fake, "fire car"), End::Done);
    let did = fake.did.borrow();
    assert_eq!((did[0].as_str(), did[2].as_str(), did.len()), ("burn 3", "burn 2", 4));
    assert!(did[1].contains("WARNING: fire car: a car does not burn 5 s"), "{did:?}");
    assert!(did[3].contains("the car burns, 9.0 m from the player, 90 degrees to their left"), "{did:?}");
}

#[test]
fn a_car_is_waited_for_and_none_near_loses_the_run() {
    let fake = Fake::default();
    fake.cars.replace(vec![car(1, 16.0, 0.0)]);
    let why = lost(&fake, "fire car");
    assert!(why.contains("no car within 15 m of the player in 30 s"), "{why}");
    assert!(fake.did.borrow().is_empty());
    assert!(fake.ms.get() > CAR_MOST_MS);
    let fake = Fake::default();
    fake.cars.replace(vec![car(1, 5.0, 0.0)]);
    fake.fireproof.replace(vec![[1, 0]]);
    let why = lost(&fake, "fire car 8");
    assert!(why.contains("within 8 m") && why.contains("but for 1 that did not burn"), "{why}");
}

#[test]
fn a_molotov_bursts_above_the_place_and_one_without_a_fire_is_said_twice_and_passed_over() {
    let fake = Fake::default();
    assert_eq!(play(&fake, "go field 10 20 3\nfire molotov 4 4\nshot a\nexit"), End::Exit);
    let did = fake.did.borrow();
    assert_eq!(did[..2], ["go 10 20", "molotov 14 16 4.5"], "the test's `beside` gives the height of the player, 1 m above their feet");
    assert!(did[2].contains("the molotov burns, 5.7 m from the player, -45 degrees"), "{did:?}");
    let fake = Fake::default();
    fake.smoulders.set(None);
    assert_eq!(play(&fake, "fire molotov 4\nshot a\nexit"), End::Exit);
    let did = fake.did.borrow();
    let missed: Vec<&String> = did.iter().filter(|d| d.contains("fire molotov: the ground does not burn 5 s")).collect();
    assert_eq!(missed.len(), 2, "at the step and at the end: {did:?}");
    assert!(did.iter().any(|d| d == "shot a"));
}

#[test]
fn the_nearest_plant_that_does_not_burn_yet_is_set_on_fire_and_none_is_no_end() {
    let fake = Fake::default();
    fake.plants.replace(vec![car(1, 9.0, 0.0), car(2, 0.0, 4.0)]);
    assert_eq!(play(&fake, "fire plant 12"), End::Done);
    let did = fake.did.borrow();
    assert_eq!(did[0], "burn 2");
    assert!(did[1].contains("the plant burns, 4.0 m from the player, 90 degrees to their left"), "{did:?}");
    let fake = Fake::default();
    assert_eq!(play(&fake, "fire plant 12\nshot a\nexit"), End::Exit);
    let did = fake.did.borrow();
    assert_eq!(did.iter().filter(|d| d.contains("no plant that can burn stands within 12 m")).count(), 2, "{did:?}");
    let fake = Fake::default();
    fake.plants.replace(vec![car(1, 3.0, 0.0)]);
    fake.fireproof.replace(vec![[1, 0]]);
    assert_eq!(play(&fake, "fire plant"), End::Done);
    assert_eq!(fake.did.borrow().iter().filter(|d| d.contains("the plant does not burn 5 s")).count(), 2);
}
