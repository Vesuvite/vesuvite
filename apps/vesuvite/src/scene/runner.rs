//! Runs a scene's steps, one tick of the title's scripts at a time, once the world is up.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/route/scene.rs`, GPL-3.0); recording, `exit`
//! and the world left as the script set it after the last step are ours.

use std::path::{Path, PathBuf};

use vesuvite_perf_format::StretchRow;

use super::dive::Dive;
use super::fire::Lighting;
use super::fly::Fly;
use super::go::{Go, Reads};
use super::hold::Hold;
use super::room::Room;
use super::script::Step;
use super::street::{self, Street};
use super::world::{World, joaat};

/// Ticks with the player there before the world counts as up: loading can still put them back at the spawn.
const UP_TICKS: u32 = 560;
/// The world stays open this long in a row before the first step.
const OPEN_MS: u64 = 3_000;
const OPEN_MOST_MS: u64 = 240_000;
/// The player may be gone this long once the script runs (a respawn), no longer.
const GONE_MOST_MS: u64 = 60_000;
const SHOT_MOST_MS: u64 = 30_000;
const RECORD_START_MOST_MS: u64 = 30_000;
/// A long recording's footer takes a while to write.
const RECORD_STOP_MOST_MS: u64 = 120_000;
const RESET_MOST_MS: u64 = 60_000;
const SUMMARY_MOST_MS: u64 = 120_000;
/// Time does not stop before the street has been empty this long, or after the second at the latest.
const EMPTY_MS: u64 = 1_000;
const EMPTY_MOST_MS: u64 = 20_000;
/// Each look makes a list in the title's script memory.
const EMPTY_LOOK_MS: u64 = 250;
/// The camera's pitch while a wait holds it behind the player.
const PITCH: f32 = -0.15;
/// How far `face` turns the camera round the player from behind them, in radians: ten degrees short of the front, off the angle where left and right round are equally near and the title could change its mind.
const FRONT: f32 = 170.0 * std::f32::consts::PI / 180.0;
const NUDGE_EVERY_MS: u64 = 10_000;
/// No nudge this close to a wait's end, so none shows in the step after it.
const NUDGE_CLEAR_MS: u64 = 700;

/// The veprof recorder, as far as a script needs to know it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Recorder {
    /// Not recording; what went wrong with the last recording, if anything.
    Idle(Option<String>),
    Busy,
    Recording(PathBuf),
    Closed,
}

/// What a scene needs from the layer; a test stands in its own.
pub(super) trait Host {
    /// Milliseconds since some moment.
    fn ms(&self) -> u64;
    fn reads(&self) -> Reads;
    /// Bytes of the title's textures on the card.
    fn held(&self) -> u64;
    /// Says a line in the terminal and the log.
    fn say(&self, line: &str);
    /// The world is open: nothing more is pressed in the menus.
    fn entered(&self);
    /// A short push of the right stick, which keeps the title's idle camera away.
    fn nudge(&self);
    /// Holds the button that dives, or lets it go.
    fn dive(&self, on: bool);
    /// Asks for the next frame shown as `name`.png.
    fn shoot(&self, name: &str);
    /// The shot asked for, once it is written or has failed.
    fn shot(&self) -> Option<Result<PathBuf, String>>;
    /// Asks the title for a frame reset.
    fn reset(&self);
    /// Whether one is asked for or running.
    fn resetting(&self) -> bool;
    fn recorder(&self) -> Recorder;
    /// Asks the recorder to start or stop; false if it cannot take that now.
    fn record(&self, on: bool) -> bool;
    /// The recording's clock, `None` when nothing records.
    fn recorded_ns(&self) -> Option<u64>;
    /// Puts an ended part of a flight into the recording; false if it could not take it now.
    fn stretch(&self, row: &StretchRow) -> bool;
    /// Starts to sum up a finished recording, and gives the page once.
    fn summarize(&self, recording: &Path);
    fn summary(&self) -> Option<Result<String, String>>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum End {
    /// The last step is done; the world stays as the script left it.
    Done,
    /// The script asked for the game to end.
    Exit,
    Lost(String),
}

/// The wait for the world: since when, what for now, and since when it has been open in a row.
#[derive(Debug, Clone, Copy, Default)]
struct Open {
    since: Option<u64>,
    waiting: Option<&'static str>,
    steady: Option<u64>,
}

enum Doing {
    World(Open),
    Next,
    Go(Box<Go>),
    Room(Room),
    Wait { until: u64 },
    /// The street empties before time stops: since when, when to look next, and since when nobody is seen.
    Empty { since: u64, next: u64, nobody: Option<u64> },
    Shot { name: String, since: u64 },
    Reset { since: u64 },
    Record { on: bool, since: u64, asked: bool },
    Fire(Lighting),
    Dive(Dive),
    Fly(Box<Fly>),
    Summary { since: u64 },
    /// The script is over; what it holds stays held.
    Over,
    Lost,
}

pub(super) struct Runner {
    steps: std::vec::IntoIter<Step>,
    /// A script that places the player also keeps the camera behind them while it waits.
    places: bool,
    doing: Doing,
    hold: Hold,
    /// How far to the left `face` or `fire` turned the camera from behind the player, until the next `go`.
    turned: Option<f32>,
    up_ticks: u32,
    gone_since: Option<u64>,
    entered: bool,
    nudged: Option<u64>,
    /// The last recording this script started.
    recording: PathBuf,
    /// The street as time stopped.
    stopped: Option<Street>,
    /// The places the title did not put the player at, and the fires that did not burn, said once more at the end.
    astray: Vec<String>,
    missed: Vec<String>,
}

impl Runner {
    pub(super) fn new(steps: Vec<Step>) -> Self {
        Self {
            places: steps.iter().any(|s| matches!(s, Step::Go(_) | Step::Room(Some(_)))),
            steps: steps.into_iter(),
            doing: Doing::World(Open::default()),
            hold: Hold::default(),
            turned: None,
            up_ticks: 0,
            gone_since: None,
            entered: false,
            nudged: None,
            recording: PathBuf::new(),
            stopped: None,
            astray: Vec::new(),
            missed: Vec::new(),
        }
    }

    /// One tick, `ped` saying whether the player exists. Gives how the script ended, once.
    pub(super) fn tick(&mut self, ped: bool, world: &dyn World, host: &dyn Host) -> Option<End> {
        if matches!(self.doing, Doing::Lost) {
            return None;
        }
        let end = match self.player(ped, host) {
            Ok(false) => return None,
            Ok(true) => {
                self.hold.tick(world);
                // Also through a shot or a recording's start: only a wait holds the camera behind them.
                if let Some(left) = self.turned
                    && matches!(self.doing, Doing::Shot { .. } | Doing::Record { .. } | Doing::Reset { .. } | Doing::Empty { .. })
                {
                    world.camera(left, PITCH);
                }
                self.run(world, host)
            }
            Err(why) => Err(why),
        };
        let end = end.unwrap_or_else(|why| {
            self.doing = Doing::Lost;
            Some(End::Lost(why))
        })?;
        for line in self.astray.drain(..) {
            host.say(&format!("WARNING: not where the scene asked: {line}"));
        }
        for line in self.missed.drain(..) {
            host.say(&format!("WARNING: did not burn: {line}"));
        }
        Some(end)
    }

    /// Whether the title may be called this tick.
    fn player(&mut self, ped: bool, host: &dyn Host) -> Result<bool, String> {
        if ped {
            self.gone_since = None;
            return Ok(true);
        }
        self.up_ticks = 0;
        if matches!(self.doing, Doing::Fly(_)) {
            return Err("the player went away during the flight".to_owned());
        }
        let running = !matches!(self.doing, Doing::World(_) | Doing::Over);
        let gone = host.ms().saturating_sub(*self.gone_since.get_or_insert(host.ms()));
        if running && gone >= GONE_MOST_MS {
            return Err(format!("the player has been gone for {} s", gone / 1000));
        }
        Ok(false)
    }

    fn run(&mut self, world: &dyn World, host: &dyn Host) -> Result<Option<End>, String> {
        loop {
            let done = match &mut self.doing {
                Doing::World(open) => {
                    let open = *open;
                    self.world(open, world, host)?
                }
                Doing::Next => {
                    let end = match self.steps.next() {
                        Some(Step::Exit) => End::Exit,
                        None => End::Done,
                        Some(step) => {
                            self.doing = self.begin(step, world, host);
                            continue;
                        }
                    };
                    self.doing = Doing::Over;
                    return Ok(Some(end));
                }
                Doing::Go(go) => {
                    let loaded = go.tick(world, host)?.is_some();
                    self.astray.extend(go.astray());
                    loaded
                }
                Doing::Room(room) => {
                    let done = room.tick(world, host)?;
                    self.astray.extend(room.astray());
                    done
                }
                Doing::Wait { until } => {
                    let until = *until;
                    self.wait(until, world, host)
                }
                Doing::Empty { since, next, nobody } => {
                    let now = host.ms();
                    let done = now >= *next && emptied(now, *since, nobody, world, host);
                    *next = (*next).max(if now >= *next { now + EMPTY_LOOK_MS } else { 0 });
                    if done {
                        self.freeze(true, world);
                    }
                    done
                }
                Doing::Shot { name, since } => shot(name, *since, host)?,
                Doing::Reset { since } => reset(*since, host)?,
                Doing::Record { on, since, asked } => record(*on, *since, asked, &mut self.recording, host)?,
                Doing::Fire(fire) => {
                    let left = fire.tick(world, host)?;
                    self.turned = left.or(self.turned);
                    self.missed.extend(fire.missed());
                    left.is_some()
                }
                Doing::Dive(dive) => dive.tick(world, host)?,
                Doing::Fly(fly) => fly.tick(world, host)?,
                Doing::Summary { since } => summary(*since, host)?,
                Doing::Over | Doing::Lost => return Ok(None),
            };
            if !done {
                return Ok(None);
            }
            self.doing = Doing::Next;
        }
    }

    /// Whether the world has been up and open long enough for the first step.
    fn world(&mut self, mut open: Open, world: &dyn World, host: &dyn Host) -> Result<bool, String> {
        self.up_ticks = self.up_ticks.saturating_add(1);
        let now = host.ms();
        let since = *open.since.get_or_insert(now);
        let waiting = world.waiting_for();
        if waiting != open.waiting {
            tracing::info!("scene: {}", waiting.map_or("the world is open".to_owned(), |w| format!("waiting for {w}")));
            open.waiting = waiting;
        }
        open.steady = if waiting.is_some() { None } else { open.steady.or(Some(now)) };
        self.doing = Doing::World(open);
        if waiting.is_none() && !std::mem::replace(&mut self.entered, true) {
            host.entered();
        }
        let steady = open.steady.is_some_and(|from| now.saturating_sub(from) >= OPEN_MS);
        if !steady && now.saturating_sub(since) >= OPEN_MOST_MS {
            return Err(format!("the world did not open in {} s: waiting for {}", OPEN_MOST_MS / 1000, waiting.unwrap_or("a steady view")));
        }
        if !steady || self.up_ticks < UP_TICKS {
            return Ok(false);
        }
        world.max_wanted_level(0);
        host.say(&format!("scene: the world is up; {} step(s) to run", self.steps.len()));
        Ok(true)
    }

    fn begin(&mut self, step: Step, world: &dyn World, host: &dyn Host) -> Doing {
        let since = host.ms();
        tracing::info!(?step, at = ?world.coords(), "scene: step");
        match step {
            Step::Go(place) => {
                self.turned = None;
                return Doing::Go(Box::new(Go::new(place)));
            }
            Step::Load => return Doing::Go(Box::new(Go::stay("this place", host))),
            Step::Room(within) => {
                self.turned = self.turned.filter(|_| within.is_none());
                return Doing::Room(Room::new(within));
            }
            Step::Wait(ms) => {
                self.nudged = None;
                return Doing::Wait { until: since + ms };
            }
            Step::Shot(name) => {
                if self.hold.hides() && world.player_shown() {
                    host.say(&format!("WARNING: shot {name}: the player is hidden by the script, but the title shows them"));
                }
                self.look(&format!("shot {name}"), world, host);
                host.shoot(&name);
                return Doing::Shot { name, since };
            }
            Step::Fire(fire) => {
                world.invincible();
                return Doing::Fire(Lighting::new(fire, since));
            }
            Step::Dive(ms) => return Doing::Dive(Dive::new(ms, since)),
            Step::Fly(route) => return Doing::Fly(Box::new(Fly::new(route.0))),
            Step::Summary => {
                host.summarize(&self.recording);
                return Doing::Summary { since };
            }
            Step::Record(on) => {
                self.look(if on { "record start" } else { "record stop" }, world, host);
                return Doing::Record { on, since, asked: false };
            }
            Step::Reset => {
                host.reset();
                return Doing::Reset { since };
            }
            Step::Clock(h, m) => {
                world.set_clock(h, m);
                let read = world.clock();
                if read != (h, m) {
                    host.say(&format!("WARNING: clock {h}:{m:02} asked, the title reads {}:{:02}", read.0, read.1));
                }
            }
            Step::Weather(name) => {
                let hash = joaat(name.as_bytes());
                world.set_weather(hash);
                tracing::info!(name, asked = format_args!("{hash:#010x}"), reads = format_args!("{:#010x}", world.weather()), "scene: weather");
            }
            Step::Freeze(true) if self.hold.empties() => return Doing::Empty { since, next: since, nobody: None },
            Step::Freeze(on) => {
                self.freeze(on, world);
                return Doing::Next;
            }
            Step::Empty(on) => self.hold.set_empty(on),
            Step::Population(on) => self.hold.set_population(on),
            Step::HidePlayer(on) => self.hold.set_hidden(on),
            Step::Face(on) => {
                if on && self.hold.hides() {
                    host.say("WARNING: face: the player is hidden by the script");
                }
                self.turned = on.then_some(FRONT);
                world.camera(self.turned.unwrap_or(0.0), PITCH);
            }
            // Taken by `run`, which ends with it.
            Step::Exit => return Doing::Over,
        }
        // Each hold is set in the tick that asks for it.
        self.hold.tick(world);
        Doing::Next
    }

    fn freeze(&mut self, on: bool, world: &dyn World) {
        self.hold.set_frozen(on);
        self.hold.tick(world);
        self.stopped = None;
    }

    /// In a held scene, says who is there and whether time stands still since the first look after the freeze.
    fn look(&mut self, what: &str, world: &dyn World, host: &dyn Host) {
        let (empty, frozen) = (self.hold.empties(), self.hold.frozen());
        if !empty && !frozen {
            return;
        }
        let now = Street::look(world);
        street::report(what, &now, self.stopped.as_ref(), empty, frozen, host);
        if frozen && self.stopped.is_none() {
            self.stopped = Some(now);
        }
    }

    /// A wait, the camera held behind a player the script placed or where `face` or `fire` put it (a frozen view is held too: the idle camera would wander).
    fn wait(&mut self, until: u64, world: &dyn World, host: &dyn Host) -> bool {
        let now = host.ms();
        if self.places || self.turned.is_some() || self.hold.frozen() {
            world.camera(self.turned.unwrap_or(0.0), PITCH);
            let due = self.nudged.is_none_or(|at| now >= at + NUDGE_EVERY_MS);
            if due && now + NUDGE_CLEAR_MS < until {
                self.nudged = Some(now);
                host.nudge();
            }
        }
        now >= until
    }
}

/// Whether time may stop: nobody has been near for a while, or it took too long, which is said.
fn emptied(now: u64, since: u64, nobody: &mut Option<u64>, world: &dyn World, host: &dyn Host) -> bool {
    let people = world.people();
    *nobody = if people.is_empty() { nobody.or(Some(now)) } else { None };
    if nobody.is_some_and(|from| now - from >= EMPTY_MS) {
        tracing::info!(ms = now - since, "scene: the street is empty");
        return true;
    }
    if now - since < EMPTY_MOST_MS {
        return false;
    }
    let left = Street { people, ..Street::default() };
    host.say(&format!("WARNING: the street did not empty in {} s: {}; time stops all the same", EMPTY_MOST_MS / 1000, left.people_by_kind()));
    true
}

fn shot(name: &str, since: u64, host: &dyn Host) -> Result<bool, String> {
    match host.shot() {
        Some(Ok(path)) => {
            host.say(&format!("scene: shot {name}: {}", path.display()));
            Ok(true)
        }
        Some(Err(why)) => Err(format!("shot {name}: {why}")),
        None if host.ms().saturating_sub(since) >= SHOT_MOST_MS => {
            Err(format!("shot {name}: not written in {} s", SHOT_MOST_MS / 1000))
        }
        None => Ok(false),
    }
}

fn reset(since: u64, host: &dyn Host) -> Result<bool, String> {
    let took = host.ms().saturating_sub(since);
    if !host.resetting() {
        host.say(&format!("scene: the frame reset is done, {took} ms after it was asked for"));
        return Ok(true);
    }
    if took >= RESET_MOST_MS { Err(format!("reset: not done in {} s", RESET_MOST_MS / 1000)) } else { Ok(false) }
}

fn record(on: bool, since: u64, asked: &mut bool, recording: &mut PathBuf, host: &dyn Host) -> Result<bool, String> {
    let (what, most) = if on { ("start", RECORD_START_MOST_MS) } else { ("stop", RECORD_STOP_MOST_MS) };
    match host.recorder() {
        Recorder::Closed => return Err(format!("record {what}: the recorder is not there")),
        Recorder::Recording(path) if on && *asked => {
            host.say(&format!("scene: recording to {}", path.display()));
            *recording = path;
            return Ok(true);
        }
        Recorder::Recording(_) if on => return Err("record start: a recording is already running (F10?)".to_owned()),
        Recorder::Idle(Some(why)) if *asked => return Err(format!("record {what}: {why}")),
        Recorder::Idle(None) if !on && *asked => {
            host.say("scene: recording stopped and written");
            return Ok(true);
        }
        Recorder::Idle(_) if !on => return Err("record stop: the recording ended by itself (F10?)".to_owned()),
        // Refused only while the recorder's state changes under it: asked again next tick.
        Recorder::Idle(_) | Recorder::Recording(_) if !*asked => *asked = host.record(on),
        _ => {}
    }
    if host.ms().saturating_sub(since) >= most {
        return Err(format!("record {what}: not done in {} s", most / 1000));
    }
    Ok(false)
}

fn summary(since: u64, host: &dyn Host) -> Result<bool, String> {
    match host.summary() {
        Some(Ok(page)) => {
            host.say(&page);
            Ok(true)
        }
        Some(Err(why)) => Err(format!("the flight's summary: {why}")),
        None if host.ms().saturating_sub(since) >= SUMMARY_MOST_MS => Err("the flight's summary took too long".to_owned()),
        None => Ok(false),
    }
}

#[cfg(test)]
pub(super) mod tests;
