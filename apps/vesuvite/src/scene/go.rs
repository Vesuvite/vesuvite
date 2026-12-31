//! One `go`: the engine's own teleport, then the wait until the place is there.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/route/tour.rs`, GPL-3.0): setting the player's
//! coordinates hung or crashed the title in about one call of twenty, so the engine's teleport is used;
//! it can end away from the place (asked again), and a save's late spawn can pull the player back
//! after it (placed again). The wait for quiet reads is ours.

use super::room;
use super::runner::Host;
use super::script::Place;
use super::world::{FEET_M, World};

const ARRIVED_M: f32 = 5.0;
/// Farther than this from the place once it has loaded, the title pulled the player back.
const PULLED_M: f32 = 50.0;
/// From this far off, on the ground or in height, a scene may show another place than it names. No error: some places
/// name a height the title rightly corrects.
const ASTRAY_M: f32 = 3.0;
const PLACINGS: u32 = 4;
const TELEPORT_MOST_MS: u64 = 60_000;
/// Ticks before a teleport that ended elsewhere is asked again.
const RETRY_TICKS: u32 = 60;

const LOAD_LEAST_MS: u64 = 5_000;
const LOAD_MOST_MS: u64 = 60_000;
const WINDOW_MS: u64 = 1_000;
/// A place counts as loaded when this many windows in a row together unpacked at most [`QUIET_BYTES`] of
/// textures and geometry. The count of reads does not tell: downtown never asks for fewer than 36 a second,
/// but after 51 MB on arrival it unpacks some 0.1 MB a second.
const QUIET_WINDOWS: usize = 5;
const QUIET_BYTES: u64 = 2 << 20;
/// A place with people never falls quiet: a minute after arrival downtown still unpacks 1 to 40 MB a second, though
/// no read waits. It counts as loaded too when the textures held on the card, averaged over this many windows, are
/// within [`STEADY_PARTS`] of what they were over as many before: what comes then replaces what goes.
const STEADY_WINDOWS: usize = 10;
const STEADY_PARTS: u64 = 100;
/// More than this unpacked in one second of a flight is loading that shows in its frames.
pub(super) const BUSY_BYTES: u64 = 1 << 20;

/// The title's reads from its packages so far: how many it has asked for, how many are not done, and the bytes
/// of textures and geometry unpacked.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Reads {
    pub(super) asked: u64,
    pub(super) waiting: u64,
    pub(super) loaded: u64,
}

/// How the wait for a place ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Loaded {
    Quiet,
    /// It still loads, but holds no more than before.
    Steady,
    /// Its longest time was over and the title still loaded.
    AtLimit,
}

#[derive(Debug, Clone, Copy)]
struct Trip {
    since: u64,
    ticks: u32,
    asked: u32,
    unstuck: bool,
}

#[derive(Debug, Clone)]
struct Load {
    since: u64,
    window: u64,
    reads: Reads,
    /// What the last windows unpacked, in a ring, and how many there have been.
    unpacked: [u64; QUIET_WINDOWS],
    windows: usize,
    /// The textures held on the card at the end of each window.
    held: Vec<u64>,
    /// Windows in a row that ended with no read waiting.
    done: usize,
}

impl Load {
    fn new(now: u64, reads: Reads) -> Self {
        Self { since: now, window: now, reads, unpacked: [0; QUIET_WINDOWS], windows: 0, held: Vec::new(), done: 0 }
    }

    fn quiet(&self) -> bool {
        self.windows >= QUIET_WINDOWS && self.unpacked.iter().sum::<u64>() <= QUIET_BYTES
    }

    fn steady(&self) -> bool {
        let Some(start) = self.held.len().checked_sub(2 * STEADY_WINDOWS) else { return false };
        let (before, now) = self.held[start..].split_at(STEADY_WINDOWS);
        let (before, now): (u64, u64) = (before.iter().sum(), now.iter().sum());
        self.done >= QUIET_WINDOWS && now > 0 && now.abs_diff(before) <= before / STEADY_PARTS
    }
}

#[derive(Debug, Clone)]
enum Phase {
    Place,
    Trip(Trip),
    Load(Load),
}

#[derive(Debug)]
pub(super) struct Go {
    place: Place,
    /// Whether the player's own ground must load: not when a flight's camera has the title load elsewhere.
    ground: bool,
    /// Whether the player is to be at the place at all.
    placed: bool,
    phase: Phase,
    placings: u32,
    /// Where the title put the player, if that is [`ASTRAY_M`] off.
    astray: Option<String>,
}

impl Go {
    pub(super) fn new(place: Place) -> Self {
        Self { place, ground: true, placed: true, phase: Phase::Place, placings: 0, astray: None }
    }

    /// As [`Go::new`] for a player nobody sees: only the reads have to fall quiet.
    pub(super) fn unseen(place: Place) -> Self {
        Self { ground: false, ..Self::new(place) }
    }

    /// Only the wait for quiet reads, wherever the player is.
    pub(super) fn stay(name: &str, host: &dyn Host) -> Self {
        let place = Place { name: name.to_owned(), at: [0.0; 3], heading: 0.0 };
        let now = host.ms();
        let phase = Phase::Load(Load::new(now, host.reads()));
        Self { placed: false, phase, ..Self::unseen(place) }
    }

    /// One tick; how it loaded once the player stands there and the wait is over.
    pub(super) fn tick(&mut self, world: &dyn World, host: &dyn Host) -> Result<Option<Loaded>, String> {
        match self.phase.clone() {
            Phase::Place => {
                self.placings += 1;
                world.invincible();
                self.ask(world);
                self.phase = Phase::Trip(Trip { since: host.ms(), ticks: 0, asked: 0, unstuck: false });
                Ok(None)
            }
            Phase::Trip(trip) => self.trip(world, host, trip).map(|()| None),
            Phase::Load(load) => self.load(world, host, load),
        }
    }

    fn ask(&self, world: &dyn World) {
        world.start_teleport(self.place.at, self.place.heading.to_radians());
    }

    fn away(&self, world: &dyn World) -> f32 {
        let at = world.coords();
        (at[0] - self.place.at[0]).hypot(at[1] - self.place.at[1])
    }

    /// Once the step is over: where the player stands, if not where the scene asked.
    pub(super) fn astray(&mut self) -> Option<String> {
        self.astray.take()
    }

    /// Says where the title put the player, and gives the line if that is too far off. Asked once the place has loaded: until then they may still fall or be lifted.
    fn stands(&self, world: &dyn World, host: &dyn Host) -> Option<String> {
        let ([x, y, z], ground) = (world.coords(), self.away(world));
        let feet = z - FEET_M;
        let up = feet - self.place.at[2];
        let line = format!("{}: the player stands at {x:.2} {y:.2} {feet:.2}, {ground:.1} m from the asked place on the ground, {up:+.1} m in height{}", self.place.name, room::line(world));
        if ground >= ASTRAY_M || up.abs() >= ASTRAY_M {
            host.say(&format!("WARNING: {line}; this may be another place than the scene names"));
            return Some(line);
        }
        host.say(&line);
        None
    }

    fn trip(&mut self, world: &dyn World, host: &dyn Host, mut trip: Trip) -> Result<(), String> {
        trip.ticks += 1;
        self.phase = Phase::Trip(trip);
        if trip.ticks < 3 {
            return Ok(());
        }
        let (active, away) = (world.teleport_active(), self.away(world));
        let elapsed = host.ms().saturating_sub(trip.since);
        let there = away <= ARRIVED_M;
        // While it is under way the player is at the place for a few ticks and is then put back: no arrival yet.
        if elapsed < TELEPORT_MOST_MS {
            if active {
                if !there && !trip.unstuck && elapsed >= TELEPORT_MOST_MS / 2 {
                    world.stop_teleport();
                    world.request_collision(self.place.at);
                    self.phase = Phase::Trip(Trip { unstuck: true, asked: trip.ticks.saturating_sub(RETRY_TICKS), ..trip });
                }
                return Ok(());
            }
            if !there {
                if trip.ticks - trip.asked >= RETRY_TICKS {
                    tracing::info!(place = %self.place.name, away, "scene: not there yet; asking the engine's teleport again");
                    world.request_collision(self.place.at);
                    self.ask(world);
                    self.phase = Phase::Trip(Trip { asked: trip.ticks, ..trip });
                }
                return Ok(());
            }
        }
        if active {
            world.stop_teleport();
        }
        if !there {
            return Err(format!("go {}: the player did not arrive in {elapsed} ms, {away:.0} m away", self.place.name));
        }
        world.finish_teleport();
        tracing::info!(place = %self.place.name, at = ?world.coords(), ms = elapsed, "scene: arrived");
        let now = host.ms();
        self.phase = Phase::Load(Load::new(now, host.reads()));
        Ok(())
    }

    fn load(&mut self, world: &dyn World, host: &dyn Host, mut load: Load) -> Result<Option<Loaded>, String> {
        let now = host.ms();
        if now.saturating_sub(load.window) >= WINDOW_MS {
            let reads = host.reads();
            let (asked, loaded) = (reads.asked.saturating_sub(load.reads.asked), reads.loaded.saturating_sub(load.reads.loaded));
            load.unpacked[load.windows % QUIET_WINDOWS] = loaded;
            let held = host.held();
            load.held.push(held);
            load.done = if reads.waiting == 0 { load.done + 1 } else { 0 };
            (load.window, load.reads, load.windows) = (now, reads, load.windows + 1);
            tracing::info!(asked, waiting = reads.waiting, loaded_kb = loaded >> 10, held_mb = held >> 20, "scene: loading, the last second");
        }
        let (quiet, steady) = (load.quiet(), load.steady());
        self.phase = Phase::Load(load.clone());
        let (waited, collision) = (now.saturating_sub(load.since), !self.ground || world.collision_loaded());
        let limit = waited >= LOAD_MOST_MS;
        if !limit && !(collision && (quiet || steady) && waited >= LOAD_LEAST_MS) {
            return Ok(None);
        }
        let name = &self.place.name;
        if !collision {
            return Err(format!("go {name}: the ground did not load in {waited} ms"));
        }
        let away = if self.placed { self.away(world) } else { 0.0 };
        if away > PULLED_M {
            if self.placings >= PLACINGS {
                return Err(format!("go {name}: the title put the player back {PLACINGS} times, {away:.0} m away"));
            }
            tracing::warn!(place = %name, away, "scene: the title put the player back; placing again");
            self.phase = Phase::Place;
            return Ok(None);
        }
        if self.placed && self.ground {
            self.astray = self.stands(world, host);
        }
        if limit && !quiet && !steady {
            host.say(&format!("WARNING: {name}: still streaming after {} s (the limit); going on, what follows may show it", waited / 1000));
            return Ok(Some(Loaded::AtLimit));
        }
        let how = if quiet { "loaded and quiet" } else { "loaded; what still comes replaces what goes," };
        host.say(&format!("{name}: {how} after {:.1} s", waited as f64 / 1000.0));
        Ok(Some(if quiet { Loaded::Quiet } else { Loaded::Steady }))
    }
}
