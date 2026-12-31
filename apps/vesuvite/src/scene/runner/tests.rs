use std::cell::{Cell, RefCell};
use std::path::Path;

use super::super::script::parse;
use super::super::camera::Rig;
use super::super::route::{self, Pose};
use super::super::script::Route;
use super::super::world::{Interior, Near};
use super::*;

/// A world where a teleport lands where it was asked, `lands` metres off, with a layer that takes what it is asked.
pub(in super::super) struct Fake {
    pub(in super::super) ms: Cell<u64>,
    pub(in super::super) waiting: Cell<Option<&'static str>>,
    pub(in super::super) at: Cell<[f32; 3]>,
    pub(in super::super) lands: Cell<f32>,
    /// How far above the asked height the title puts the player.
    pub(in super::super) lifts: Cell<f32>,
    pub(in super::super) interior: Cell<Option<Interior>>,
    /// The corners of the one room of the interior.
    pub(in super::super) room: Cell<Option<([f32; 3], [f32; 3])>>,
    /// Undoes a landing once, as a save's late spawn does.
    pub(in super::super) pulls: Cell<u32>,
    pub(in super::super) collision: Cell<bool>,
    pub(in super::super) loads_a_tick: Cell<u64>,
    pub(in super::super) asked: Cell<u64>,
    pub(in super::super) did: RefCell<Vec<String>>,
    pub(in super::super) entered: Cell<u32>,
    pub(in super::super) nudges: Cell<u32>,
    pub(in super::super) shot: RefCell<Option<Result<PathBuf, String>>>,
    pub(in super::super) recorder: RefCell<Recorder>,
    /// Parts of a flight in the recording, and how many the recorder refuses first.
    pub(in super::super) rows: RefCell<Vec<StretchRow>>,
    pub(in super::super) refuses: Cell<u32>,
    /// The camera's places, and how often the title takes the screen.
    pub(in super::super) poses: RefCell<Vec<Pose>>,
    pub(in super::super) takes: Cell<u32>,
    pub(in super::super) loaded: Cell<u64>,
    /// People near, of whom each sweep takes one; and whether the title holds them.
    pub(in super::super) people: Cell<u64>,
    pub(in super::super) held: Cell<bool>,
    /// Textures on the card, and how much they grow with each read.
    pub(in super::super) held_bytes: Cell<u64>,
    pub(in super::super) grows: Cell<u64>,
    /// For how many asks a frame reset runs, and how many are left.
    pub(in super::super) resets_for: Cell<u32>,
    pub(in super::super) resetting: Cell<u32>,
    /// Cars near, and those of them that do not burn.
    pub(in super::super) cars: RefCell<Vec<Near>>,
    pub(in super::super) plants: RefCell<Vec<Near>>,
    pub(in super::super) fireproof: RefCell<Vec<[u64; 2]>>,
    /// For how many looks a fire asked for does not burn yet; `None`: it never does.
    pub(in super::super) smoulders: Cell<Option<u32>>,
    pub(in super::super) burning: Cell<u32>,
    /// The title takes no fire on the ground.
    pub(in super::super) no_fire: Cell<bool>,
    /// After how many ticks of the button the player is under water; `None`: never.
    pub(in super::super) sinks: Cell<Option<u32>>,
    pub(in super::super) dived: Cell<u32>,
}

impl Default for Fake {
    fn default() -> Self {
        Self {
            ms: Cell::default(),
            waiting: Cell::default(),
            at: Cell::default(),
            lands: Cell::default(),
            lifts: Cell::default(),
            interior: Cell::default(),
            room: Cell::default(),
            pulls: Cell::default(),
            collision: Cell::new(true),
            loads_a_tick: Cell::default(),
            asked: Cell::default(),
            did: RefCell::default(),
            entered: Cell::default(),
            nudges: Cell::default(),
            shot: RefCell::new(Some(Ok(PathBuf::from("/shots/a.png")))),
            recorder: RefCell::new(Recorder::Idle(None)),
            rows: RefCell::default(),
            refuses: Cell::default(),
            poses: RefCell::default(),
            takes: Cell::default(),
            loaded: Cell::default(),
            people: Cell::default(),
            held: Cell::default(),
            held_bytes: Cell::default(),
            grows: Cell::default(),
            resets_for: Cell::new(3),
            resetting: Cell::default(),
            cars: RefCell::default(),
            plants: RefCell::default(),
            fireproof: RefCell::default(),
            smoulders: Cell::new(Some(3)),
            burning: Cell::default(),
            no_fire: Cell::default(),
            sinks: Cell::default(),
            dived: Cell::default(),
        }
    }
}

impl Fake {
    /// Whether a fire asked for burns by now.
    fn caught(&self) -> bool {
        let left = self.smoulders.get();
        self.smoulders.set(left.map(|n| n.saturating_sub(1)));
        left == Some(0)
    }

    fn did(&self, what: String) {
        let mut did = self.did.borrow_mut();
        if did.last() != Some(&what) {
            did.push(what);
        }
    }
}

impl World for Fake {
    fn waiting_for(&self) -> Option<&'static str> {
        self.waiting.get()
    }
    fn coords(&self) -> [f32; 3] {
        self.at.get()
    }
    fn interior(&self) -> Option<Interior> {
        self.interior.get()
    }
    fn room_at(&self, at: [f32; 3]) -> Option<u32> {
        let (low, high) = self.room.get()?;
        (0..3).all(|i| low[i] <= at[i] && at[i] <= high[i]).then_some(self.interior.get()?.index)
    }
    fn view_room(&self) -> Option<(u32, u32)> {
        self.interior.get().filter(|i| i.inside).map(|i| (i.index, i.room))
    }
    fn search_room(&self) -> bool {
        let Some(house) = self.interior.get().filter(|i| i.loaded) else { return false };
        let inside = self.room_at(self.at.get()).is_some();
        self.interior.set(Some(Interior { inside, room: if inside { 42 } else { 0 }, ..house }));
        true
    }
    fn collision_loaded(&self) -> bool {
        if self.pulls.get() > 0 {
            self.pulls.set(self.pulls.get() - 1);
            self.at.set([9000.0, 0.0, 0.0]);
        }
        self.collision.get()
    }
    fn start_teleport(&self, at: [f32; 3], _: f32) {
        self.at.set([at[0] + self.lands.get(), at[1], at[2] + super::super::world::FEET_M + self.lifts.get()]);
        self.did(format!("go {} {}", at[0], at[1]));
    }
    fn clock(&self) -> (u32, u32) {
        (21, 30)
    }
    fn set_clock(&self, h: u32, m: u32) {
        self.did(format!("clock {h}:{m}"));
    }
    fn set_weather(&self, hash: u32) {
        self.did(format!("weather {hash:#x}"));
    }
    fn camera(&self, heading: f32, pitch: f32) {
        self.did(format!("camera {heading} {pitch}"));
    }
    fn time_scale(&self, scale: f32) {
        self.did(format!("time {scale}"));
    }
    fn people(&self) -> Vec<Near> {
        (0..self.people.get()).map(|i| Near { id: [i + 1, 0], at: [i as f32, 0.0, 0.0], kind: 3 }).collect()
    }
    fn clear_streets(&self) {
        if !self.held.get() {
            self.people.set(self.people.get().saturating_sub(1));
        }
    }
    fn cars(&self) -> Vec<Near> {
        self.cars.borrow().clone()
    }
    /// A player who looks along +x.
    fn beside(&self, ahead: f32, right: f32) -> [f32; 3] {
        let [x, y, z] = self.at.get();
        [x + ahead, y - right, z]
    }
    fn light(&self, at: [f32; 3]) -> bool {
        self.burning.set(self.burning.get() + 1);
        self.did(format!("light {} {}", at[0], at[1]));
        !self.no_fire.get()
    }
    /// One burns there all the time; one asked for is counted once it caught.
    fn fires(&self, _: [f32; 3], _: f32) -> u32 {
        1 + u32::from(self.burning.get() > 0 && self.caught())
    }
    fn molotov(&self, at: [f32; 3]) {
        self.burning.set(self.burning.get() + 1);
        self.did(format!("molotov {} {} {}", at[0], at[1], at[2]));
    }
    fn plants(&self, _: f32) -> Vec<Near> {
        self.plants.borrow().clone()
    }
    fn under_water(&self) -> bool {
        self.sinks.get().is_some_and(|n| self.dived.get() >= n)
    }
    fn burn(&self, id: [u64; 2]) {
        self.did(format!("burn {}", id[0]));
    }
    fn burns(&self, id: [u64; 2]) -> bool {
        !self.fireproof.borrow().contains(&id) && self.caught()
    }
    fn player_frozen(&self, on: bool) {
        self.did(format!("frozen {on}"));
    }
    fn fly_begin(&self, _: &Pose) -> Result<Rig, String> {
        self.did("camera made".into());
        Ok(Rig::default())
    }
    fn fly(&self, _: &Rig, pose: &Pose) -> Result<bool, String> {
        self.poses.borrow_mut().push(*pose);
        let left = self.takes.get();
        self.takes.set(left.saturating_sub(1));
        Ok(left > 0)
    }
}

impl Host for Fake {
    fn ms(&self) -> u64 {
        self.ms.get()
    }
    fn reads(&self) -> Reads {
        Reads { asked: self.asked.get(), waiting: 0, loaded: self.loaded.get() }
    }
    fn held(&self) -> u64 {
        self.held_bytes.get() + self.asked.get() * self.grows.get()
    }
    fn say(&self, line: &str) {
        if ["WARNING", "burns", "room: "].iter().any(|told| line.contains(told)) {
            self.did(line.to_owned());
        }
    }
    fn entered(&self) {
        self.entered.set(self.entered.get() + 1);
    }
    fn nudge(&self) {
        self.nudges.set(self.nudges.get() + 1);
    }
    fn dive(&self, on: bool) {
        self.dived.set(self.dived.get() + u32::from(on));
        self.did(format!("dive {on}"));
    }
    fn shoot(&self, name: &str) {
        self.did(format!("shot {name}"));
    }
    fn shot(&self) -> Option<Result<PathBuf, String>> {
        self.shot.borrow().clone()
    }
    fn reset(&self) {
        self.did("reset".into());
        self.resetting.set(self.resets_for.get());
    }
    fn resetting(&self) -> bool {
        self.resetting.replace(self.resetting.get().saturating_sub(1)) > 0
    }
    fn recorder(&self) -> Recorder {
        self.recorder.borrow().clone()
    }
    fn record(&self, on: bool) -> bool {
        self.did(format!("record {on}"));
        *self.recorder.borrow_mut() = if on { Recorder::Recording("/r.veprof".into()) } else { Recorder::Idle(None) };
        true
    }
    fn recorded_ns(&self) -> Option<u64> {
        matches!(*self.recorder.borrow(), Recorder::Recording(_)).then(|| self.ms.get() * 1_000_000)
    }
    fn stretch(&self, row: &StretchRow) -> bool {
        if self.refuses.get() > 0 {
            self.refuses.set(self.refuses.get() - 1);
            return false;
        }
        self.rows.borrow_mut().push(row.clone());
        true
    }
    fn summarize(&self, recording: &Path) {
        self.did(format!("sum up {}", recording.display()));
    }
    fn summary(&self) -> Option<Result<String, String>> {
        Some(Ok("the page".into()))
    }
}

/// Ticks at 10 a second until the script ends, or for an hour of the title's time.
pub(in super::super) fn play(fake: &Fake, text: &str) -> End {
    let mut runner = Runner::new(parse(text).unwrap());
    for _ in 0..36_000 {
        fake.ms.set(fake.ms.get() + 100);
        fake.asked.set(fake.asked.get() + 14);
        fake.loaded.set(fake.loaded.get() + fake.loads_a_tick.get());
        if let Some(end) = runner.tick(true, fake, fake) {
            return end;
        }
    }
    panic!("the script never ended: {:?}", fake.did.borrow());
}

pub(in super::super) fn lost(fake: &Fake, text: &str) -> String {
    match play(fake, text) {
        End::Lost(why) => why,
        end => panic!("{text:?} ended {end:?}"),
    }
}

#[test]
fn steps_run_in_order_and_the_script_ends_with_exit() {
    let fake = Fake::default();
    let text = "go dock 10 20 3 90\nclock 21:30\nweather am_rain\nwait 2\nrecord start\nwait 1\nrecord stop\nshot a\ngo pier 40 50 6\nexit";
    assert_eq!(play(&fake, text), End::Exit);
    let rain = format!("weather {:#x}", joaat(b"am_rain"));
    let steps = [
        "go 10 20", "clock 21:30", &rain, "camera 0 -0.15", "record true", "camera 0 -0.15", "record false", "shot a", "go 40 50",
    ];
    assert_eq!(*fake.did.borrow(), steps);
    assert_eq!(fake.entered.get(), 1);
}

#[test]
fn a_player_put_elsewhere_is_said_at_the_go_and_again_at_the_end() {
    let warned = |lands: f32, lifts: f32, text: &str| {
        let fake = Fake::default();
        (fake.lands.set(lands), fake.lifts.set(lifts));
        fake.interior.set(Some(Interior { index: 46, loaded: false, inside: false, room: 0 }));
        let end = play(&fake, text);
        let said: Vec<String> = fake.did.borrow().iter().filter(|d| d.starts_with("WARNING")).cloned().collect();
        (end, said)
    };
    // The room under the yard: 13.8 m too high.
    let (end, said) = warned(0.5, 13.8, "go mirror 471 -1233 -10.3\nshot a\nexit");
    assert_eq!((end, said.len()), (End::Exit, 2), "{said:?}");
    let line = "mirror: the player stands at 471.50 -1233.00 3.50, 0.5 m from the asked place on the ground, +13.8 m in height, in the box of interior 46, NOT loaded, the player in none of its rooms, nor is the place in one; the camera in no room";
    assert_eq!(said[0], format!("WARNING: {line}; this may be another place than the scene names"));
    assert_eq!(said[1], format!("WARNING: not where the scene asked: {line}"));
    assert_eq!(warned(0.0, -3.5, "go pit 1 2 3").1.len(), 2, "too low");
    assert_eq!(warned(3.5, 0.0, "go kerb 1 2 3").1.len(), 2, "beside it");
    assert_eq!(warned(2.9, 2.9, "go kerb 1 2 3").1.len(), 0, "under 3 m each way");
    let (end, said) = warned(0.0, 5.0, "go roof 1 2 3\ndive");
    assert!(matches!(end, End::Lost(_)) && said.len() == 2, "also when the run is lost: {end:?} {said:?}");
}

#[test]
fn face_holds_the_camera_before_the_player_until_the_next_go() {
    let fake = Fake::default();
    let text = "go dock 1 2 3\nwait 1\nshot back\nface\nwait 1\nshot front\nwait 1\nface back\nwait 1\nface\ngo pier 4 5 6\nwait 1\nexit";
    assert_eq!(play(&fake, text), End::Exit);
    let (back, front) = ("camera 0 -0.15", format!("camera {FRONT} -0.15"));
    let steps = ["go 1 2", back, "shot back", &front, "shot front", &front, back, &front, "go 4 5", back];
    assert_eq!(*fake.did.borrow(), steps);
    // Without a place too, while a picture is on its way, and said where it shows nobody.
    let fake = Fake::default();
    *fake.shot.borrow_mut() = None;
    let mut runner = Runner::new(parse("face\nshot a").unwrap());
    (0..700).for_each(|_| { fake.ms.set(fake.ms.get() + 100); runner.tick(true, &fake, &fake); });
    assert_eq!(fake.did.borrow()[..3], [front.clone(), "shot a".into(), front]);
    let fake = Fake::default();
    play(&fake, "player hide\nface");
    assert!(fake.did.borrow()[0].contains("the player is hidden"));
}

#[test]
fn what_the_script_holds_stays_held_after_its_last_step() {
    let fake = Fake::default();
    let mut runner = Runner::new(parse("freeze").unwrap());
    let ends: Vec<End> = (0..700).filter_map(|_| { fake.ms.set(fake.ms.get() + 100); runner.tick(true, &fake, &fake) }).collect();
    assert_eq!(ends, [End::Done], "the end is given once");
    fake.did.borrow_mut().clear();
    assert_eq!(runner.tick(true, &fake, &fake), None);
    assert_eq!(*fake.did.borrow(), ["time 0"]);
    assert_eq!(runner.tick(false, &fake, &fake), None, "a player gone after the script loses nothing");
}

/// The first still scene stopped time with eight people in the picture.
#[test]
fn time_stops_once_the_emptied_street_is_empty() {
    let fake = Fake::default();
    fake.people.set(3);
    assert_eq!(play(&fake, "empty\nfreeze\nshot a"), End::Done);
    assert_eq!(fake.people.get(), 0);
    assert_eq!(*fake.did.borrow(), ["time 0", "shot a"]);
}

#[test]
fn a_street_that_does_not_empty_is_said_at_the_freeze_and_at_every_picture() {
    let fake = Fake::default();
    (fake.people.set(3), fake.held.set(true));
    assert_eq!(play(&fake, "empty\nfreeze\nshot a\nrecord start\nrecord stop"), End::Done);
    let did = fake.did.borrow();
    assert!(did[0].contains("WARNING: the street did not empty in 20 s: 3 people (3 of type 3)"), "{did:?}");
    let still_there = did.iter().filter(|d| d.contains("the street is not empty")).count();
    assert_eq!((did[1].as_str(), still_there), ("time 0", 3), "{did:?}");
}

#[test]
fn nothing_runs_until_the_world_has_been_open_for_a_while() {
    let fake = Fake::default();
    let mut runner = Runner::new(parse("clock 21:30").unwrap());
    let mut ticks = |fake: &Fake, n: u32, ped: bool| {
        (0..n).filter_map(|_| { fake.ms.set(fake.ms.get() + 100); runner.tick(ped, fake, fake) }).count()
    };
    assert_eq!(ticks(&fake, 5_000, false), 0, "no player yet");
    fake.waiting.set(Some("the world to load"));
    assert_eq!(ticks(&fake, 1_000, true), 0);
    assert_eq!(fake.entered.get(), 0, "the menus may still need a press");
    fake.waiting.set(None);
    assert_eq!(ticks(&fake, 20, true), 0);
    fake.waiting.set(Some("the screen to fade in"));
    assert_eq!(ticks(&fake, 1, true), 0);
    fake.waiting.set(None);
    assert_eq!(ticks(&fake, 30, true), 0, "open 3 s in a row, counted anew");
    assert_eq!(ticks(&fake, 1, true), 1);
    assert_eq!(fake.entered.get(), 1);
}

#[test]
fn a_world_that_never_opens_loses_the_run_and_says_what_it_waited_for() {
    let fake = Fake::default();
    fake.waiting.set(Some("the screen to fade in"));
    let why = lost(&fake, "wait 1");
    assert!(why.contains("240 s") && why.contains("the screen to fade in"), "{why}");
}

#[test]
fn a_player_gone_too_long_loses_the_run() {
    let fake = Fake::default();
    let mut runner = Runner::new(parse("wait 3600").unwrap());
    let mut step = |ped| { fake.ms.set(fake.ms.get() + 100); runner.tick(ped, &fake, &fake) };
    assert!((0..1_000).all(|_| step(true).is_none()));
    assert!((0..300).all(|_| step(false).is_none()));
    assert!(step(true).is_none(), "a respawn is no loss");
    let end = (0..700).find_map(|_| step(false));
    assert!(matches!(end, Some(End::Lost(why)) if why.contains("gone")));
}

#[test]
fn a_teleport_that_ends_elsewhere_is_asked_again_and_then_loses() {
    let fake = Fake::default();
    fake.lands.set(30.0);
    let why = lost(&fake, "go dock 10 20 3");
    assert!(why.contains("go dock") && why.contains("did not arrive"), "{why}");
}

#[test]
fn a_player_put_back_after_arriving_is_placed_again() {
    let fake = Fake::default();
    fake.pulls.set(1);
    assert_eq!(play(&fake, "go dock 10 20 3"), End::Done);
    let fake = Fake::default();
    fake.pulls.set(u32::MAX);
    let why = lost(&fake, "go dock 10 20 3");
    assert!(why.contains("put the player back"), "{why}");
}

#[test]
fn a_place_still_streaming_at_the_limit_goes_on_with_a_warning() {
    let quiet = Fake::default();
    // What downtown unpacks a second once it is loaded, at ten ticks a second.
    quiet.loads_a_tick.set(10 << 10);
    assert_eq!(play(&quiet, "go dock 10 20 3"), End::Done);
    assert_eq!(*quiet.did.borrow(), ["go 10 20"]);
    let busy = Fake::default();
    busy.loads_a_tick.set(100 << 10);
    assert_eq!(play(&busy, "go dock 10 20 3"), End::Done);
    assert!(busy.did.borrow().iter().any(|d| d.contains("still streaming after 60 s")), "{:?}", busy.did.borrow());
    assert!(busy.ms.get() > quiet.ms.get() + 50_000);
}

/// Downtown at noon, still-base-1: up to 40 MB a second a minute after arrival, and the same 1.6 GB held throughout.
#[test]
fn a_busy_place_is_loaded_once_what_comes_replaces_what_goes() {
    let place = |held: u64, grows: u64| {
        let fake = Fake::default();
        fake.loads_a_tick.set(4 << 20);
        (fake.held_bytes.set(held), fake.grows.set(grows));
        let before = fake.ms.get();
        assert_eq!(play(&fake, "go dock 10 20 3"), End::Done);
        let warned = fake.did.borrow().iter().any(|d| d.contains("still streaming"));
        (fake.ms.get() - before, warned)
    };
    let (steady, warned) = place(1_600 << 20, 0);
    assert!(!warned, "after {steady} ms");
    // 140 reads a second in this world: 9 MB a second more.
    let (growing, warned) = place(400 << 20, 64 << 10);
    assert!(warned && growing > steady + 30_000, "{growing} ms against {steady}");
    assert!(place(0, 0).1, "nothing held is no measure of a place");
}

#[test]
fn a_place_whose_ground_never_loads_loses_the_run() {
    let fake = Fake::default();
    fake.collision.set(false);
    assert!(lost(&fake, "go dock 10 20 3").contains("the ground did not load"));
}

#[test]
fn a_shot_or_recording_that_fails_loses_the_run_and_nothing_runs_after_it() {
    let failed = Fake::default();
    *failed.shot.borrow_mut() = Some(Err("disk full".into()));
    assert!(lost(&failed, "shot a\nclock 21:30").contains("disk full"));
    let never = Fake::default();
    *never.shot.borrow_mut() = None;
    assert!(lost(&never, "shot a\nclock 21:30").contains("not written in 30 s"));
    for fake in [failed, never] {
        assert_eq!(*fake.did.borrow(), ["shot a"]);
    }
    let cases = [
        (Recorder::Closed, "record start", "not there"),
        (Recorder::Busy, "record start", "not done in 30 s"),
        (Recorder::Recording("/f10.veprof".into()), "record start", "already running"),
    ];
    for (state, text, what) in cases {
        let fake = Fake::default();
        *fake.recorder.borrow_mut() = state;
        assert!(lost(&fake, text).contains(what), "{what}");
    }
}

#[test]
fn a_reset_is_waited_for_and_one_that_never_ends_loses_the_run() {
    let fake = Fake::default();
    assert_eq!(play(&fake, "shot a\nreset\nshot b\nreset\nshot c\nexit"), End::Exit);
    assert_eq!(*fake.did.borrow(), ["shot a", "reset", "shot b", "reset", "shot c"]);
    let never = Fake::default();
    never.resets_for.set(u32::MAX);
    assert!(lost(&never, "reset\nshot a").contains("not done in 60 s"));
    assert_eq!(*never.did.borrow(), ["reset"]);
}

#[test]
fn a_clock_the_title_does_not_take_is_said() {
    let fake = Fake::default();
    assert_eq!(play(&fake, "clock 6:00"), End::Done);
    assert!(fake.did.borrow()[1].contains("the title reads 21:30"), "{:?}", fake.did.borrow());
}

#[test]
fn a_wait_holds_the_camera_only_when_the_script_placed_the_player_or_froze_the_world() {
    let views = |text| {
        let fake = Fake::default();
        assert_eq!(play(&fake, text), End::Done);
        let seen = fake.did.borrow().iter().any(|d| d.starts_with("camera"));
        (seen, fake.nudges.get())
    };
    assert_eq!(views("wait 30"), (false, 0));
    assert_eq!(views("go dock 10 20 3\nwait 30"), (true, 3));
    assert_eq!(views("freeze\nwait 5"), (true, 1));
}

#[test]
fn a_flight_is_recorded_from_before_it_to_after_it_and_summed_up() {
    let fake = Fake::default();
    let areas = route::parse("area a\nplayer 1 2 3\np 0 0 9 0 0 1\np 9 0 9 0 0 2").unwrap();
    let steps = vec![Step::Record(true), Step::Fly(Route(areas)), Step::Record(false), Step::Summary, Step::Exit];
    let mut runner = Runner::new(steps);
    let end = (0..5_000).find_map(|_| {
        fake.ms.set(fake.ms.get() + 100);
        runner.tick(true, &fake, &fake)
    });
    assert_eq!(end, Some(End::Exit));
    let did = fake.did.borrow();
    let at = |what: &str| did.iter().position(|d| d == what).unwrap_or_else(|| panic!("no {what}: {did:?}"));
    assert!(at("record true") < at("camera made") && at("camera made") < at("record false"));
    assert_eq!(did.last().unwrap(), "sum up /r.veprof");
    assert_eq!(fake.rows.borrow().len(), 3, "warm-up, measured, cool-down");
}

#[test]
fn a_player_gone_during_a_flight_loses_the_run_at_once() {
    let fake = Fake::default();
    let areas = route::parse(route::STREETS).unwrap();
    let mut runner = Runner::new(vec![Step::Record(true), Step::Fly(Route(areas))]);
    let mut tick = |ped| {
        fake.ms.set(fake.ms.get() + 100);
        runner.tick(ped, &fake, &fake)
    };
    assert!((0..700).all(|_| tick(true).is_none()));
    assert!(matches!(tick(false), Some(End::Lost(why)) if why.contains("during the flight")));
}
