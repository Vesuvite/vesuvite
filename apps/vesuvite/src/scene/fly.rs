//! Flies a route: at each area a cut to its first pose, a wait until the place has loaded, then the
//! measured way, every part marked in the recording.
//!
//! The course is PengVIn's (`crates/pengvin-runtime/src/route/flight.rs`, GPL-3.0). Waiting for the
//! place to load, not only for the hold's seconds, and what is noted of loading are ours.

use vesuvite_perf_format::StretchRow;
use vesuvite_perf_format::v1::StretchPart;

use super::camera::Rig;
use super::go::{BUSY_BYTES, Go, Loaded};
use super::route::{Area, Pose};
use super::runner::Host;
use super::script::Place;
use super::world::World;

/// The same light in every area and every run.
pub(super) const CLOCK: (u32, u32) = (12, 0);
const CLOCK_EVERY_MS: u64 = 1_000;
const SAMPLE_EVERY_MS: u64 = 1_000;
/// After the last area, for a route without a cool-down of its own.
const COOL_DOWN_S: f32 = 5.0;
/// The camera taken back this often is a flight not worth comparing.
const TAKEN_MOST: u32 = 5;
/// Rows the recorder could not take at once are offered again; more than this waiting is a loss.
const ROWS_MOST: usize = 4;

#[derive(Debug)]
enum Phase {
    /// Standing at the area's first pose; the place loads.
    Settle { since: u64, clock_at: u64, loading: Box<Go>, loaded: Option<Loaded> },
    /// On the way since this moment.
    Way { since: u64 },
    /// At the last pose, for the end of the last area's work to be seen.
    Rest { since: u64 },
}

/// What is noted of the part under way.
#[derive(Debug, Clone, Copy)]
struct Part {
    part: StretchPart,
    start_ns: u64,
    /// Bytes unpacked at its start and at the last sample.
    loaded: u64,
    sampled_loaded: u64,
    loading_ms: u64,
    sampled: u64,
}

pub(super) struct Fly {
    areas: Vec<Area>,
    area: usize,
    phase: Option<Phase>,
    rig: Option<Rig>,
    part: Option<Part>,
    started_loading: bool,
    taken: u32,
    rows: Vec<StretchRow>,
}

impl Fly {
    pub(super) fn new(areas: Vec<Area>) -> Self {
        Self { areas, area: 0, phase: None, rig: None, part: None, started_loading: false, taken: 0, rows: Vec::new() }
    }

    /// One tick; `Ok(true)` once the route is flown and every part is in the recording.
    pub(super) fn tick(&mut self, world: &dyn World, host: &dyn Host) -> Result<bool, String> {
        let now = host.ms();
        if self.phase.is_none() {
            self.rig = Some(world.fly_begin(&self.areas[0].pose(0.0))?);
            self.settle(world, host, now)?;
        }
        self.sample(host, now);
        let done = self.advance(world, host, now)?;
        let pose = self.pose(now);
        if let Some(rig) = &self.rig
            && world.fly(rig, &pose)?
        {
            self.taken += 1;
            host.say(&format!("WARNING: {}: the title took the screen from the flight's camera; taken back", self.areas[self.area].name));
            if self.taken > TAKEN_MOST {
                return Err(format!("the title took the screen from the flight's camera {} times", self.taken));
            }
        }
        self.send(host)?;
        Ok(done && self.rows.is_empty())
    }

    /// Seconds into the area: at its first pose until the way begins.
    fn time(&self, now: u64) -> f32 {
        let area = &self.areas[self.area];
        match self.phase {
            Some(Phase::Way { since }) => area.hold() + now.saturating_sub(since) as f32 / 1000.0,
            Some(Phase::Rest { .. }) => area.length(),
            _ => 0.0,
        }
    }

    fn pose(&self, now: u64) -> Pose {
        self.areas[self.area].pose(self.time(now))
    }

    fn settle(&mut self, world: &dyn World, host: &dyn Host, now: u64) -> Result<(), String> {
        let area = &self.areas[self.area];
        let loading = match area.player {
            // The first area's place is where the flight's `go` has put the player.
            Some(at) if self.area > 0 => {
                world.player_frozen(false);
                Go::unseen(Place { name: area.name.clone(), at, heading: 0.0 })
            }
            _ => Go::stay(&area.name, host),
        };
        self.phase = Some(Phase::Settle { since: now, clock_at: 0, loading: Box::new(loading), loaded: None });
        self.begin(host, StretchPart::WarmUp, now)
    }

    fn advance(&mut self, world: &dyn World, host: &dyn Host, now: u64) -> Result<bool, String> {
        let hold_ms = (self.areas[self.area].hold() * 1000.0) as u64;
        match &mut self.phase {
            Some(Phase::Settle { since, clock_at, loading, loaded }) => {
                if now >= *clock_at {
                    world.set_clock(CLOCK.0, CLOCK.1);
                    *clock_at = now + CLOCK_EVERY_MS;
                }
                if loaded.is_none() {
                    *loaded = match loading.tick(world, host) {
                        Ok(loaded) => loaded,
                        // The player is out of the picture: the flight goes on, and the area is told as not loaded.
                        Err(why) => {
                            host.say(&format!("WARNING: {why}; the flight goes on without them there"));
                            Some(Loaded::AtLimit)
                        }
                    };
                    if loaded.is_some() {
                        world.player_frozen(true);
                    }
                }
                let Some(loaded) = *loaded else { return Ok(false) };
                if now.saturating_sub(*since) < hold_ms {
                    return Ok(false);
                }
                self.started_loading = loaded == Loaded::AtLimit;
                self.phase = Some(Phase::Way { since: now });
                self.mark(host, now)?;
                Ok(false)
            }
            Some(Phase::Way { .. }) => {
                self.mark(host, now)?;
                let area = &self.areas[self.area];
                if self.time(now) < area.length() {
                    return Ok(false);
                }
                if self.area + 1 < self.areas.len() {
                    self.finish(host)?;
                    self.area += 1;
                    self.settle(world, host, now)?;
                } else {
                    let own = area.measured().end < area.length();
                    if !own {
                        self.finish(host)?;
                        self.begin(host, StretchPart::CoolDown, now)?;
                    }
                    let since = if own { now.saturating_sub((COOL_DOWN_S * 1000.0) as u64) } else { now };
                    self.phase = Some(Phase::Rest { since });
                }
                Ok(false)
            }
            Some(Phase::Rest { since }) => {
                let done = now.saturating_sub(*since) >= (COOL_DOWN_S * 1000.0) as u64;
                if done && self.part.is_some() {
                    self.finish(host)?;
                }
                Ok(done)
            }
            None => Ok(false),
        }
    }

    /// Begins the part the way is in now, if it is another one.
    fn mark(&mut self, host: &dyn Host, now: u64) -> Result<(), String> {
        let (t, measured) = (self.time(now), self.areas[self.area].measured());
        let part = if t < measured.start {
            StretchPart::WarmUp
        } else if t < measured.end || measured.end >= self.areas[self.area].length() {
            StretchPart::Measured
        } else {
            StretchPart::CoolDown
        };
        if self.part.is_some_and(|p| p.part == part) {
            return Ok(());
        }
        self.finish(host)?;
        self.begin(host, part, now)
    }

    fn begin(&mut self, host: &dyn Host, part: StretchPart, now: u64) -> Result<(), String> {
        let start_ns = recorded(host)?;
        if part == StretchPart::Measured {
            host.say(&format!("flight: {} ({} of {}): measured from here", self.areas[self.area].name, self.area + 1, self.areas.len()));
        }
        let loaded = host.reads().loaded;
        self.part = Some(Part { part, start_ns, loaded, sampled_loaded: loaded, loading_ms: 0, sampled: now });
        Ok(())
    }

    fn finish(&mut self, host: &dyn Host) -> Result<(), String> {
        let Some(part) = self.part.take() else { return Ok(()) };
        self.rows.push(StretchRow {
            name: self.areas[self.area].name.clone(),
            part: part.part,
            start_ns: part.start_ns,
            end_ns: recorded(host)?,
            loaded_bytes: host.reads().loaded.saturating_sub(part.loaded),
            loading_ms: part.loading_ms,
            started_loading: part.part == StretchPart::Measured && self.started_loading,
        });
        Ok(())
    }

    fn sample(&mut self, host: &dyn Host, now: u64) {
        let Some(part) = &mut self.part else { return };
        let since = now.saturating_sub(part.sampled);
        if since < SAMPLE_EVERY_MS {
            return;
        }
        part.sampled = now;
        let loaded = host.reads().loaded;
        if loaded.saturating_sub(std::mem::replace(&mut part.sampled_loaded, loaded)) > BUSY_BYTES {
            part.loading_ms += since;
        }
    }

    fn send(&mut self, host: &dyn Host) -> Result<(), String> {
        while self.rows.first().is_some_and(|row| host.stretch(row)) {
            self.rows.remove(0);
        }
        recorded(host)?;
        if self.rows.len() > ROWS_MOST {
            return Err("the recorder does not take the flight's marks".to_owned());
        }
        Ok(())
    }
}

fn recorded(host: &dyn Host) -> Result<u64, String> {
    host.recorded_ns().ok_or_else(|| "the recording ended during the flight (F10?)".to_owned())
}

#[cfg(test)]
mod tests;
