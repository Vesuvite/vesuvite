//! A `fire` step: a fire on the ground beside the player, a molotov there, or the nearest car or plant set on fire, and
//! the look that it burns. A fire on the ground or a car that does not burn ends the run; a molotov without a fire and a plant that is
//! not there or does not burn are said, again at the end, and the run goes on: such a scene tries several.
//!
//! Read from build 1.0.2.1. A fire is lit some frames after it is asked for, and the title may refuse it without a
//! word (under water; a model that does not burn). So the step waits until the title itself counts the fire.

use super::runner::Host;
use super::script::Fire;
use super::world::{Near, World};

mod ground;
pub(super) use ground::Starter;

/// How long a fire asked for may take to burn.
const LIT_MOST_MS: u64 = 5_000;
/// How long a car may take to come near.
const CAR_MOST_MS: u64 = 30_000;
/// Each look makes a list in the title's script memory.
const LOOK_MS: u64 = 250;
/// Fires this near the place asked for count as lit there, in metres.
const NEAR_M: f32 = 3.0;
/// The same for a molotov, whose fires fly about.
const SPLASH_M: f32 = 6.0;
/// A molotov bursts this far above the player's feet: the ground beside them is seldom level.
const ABOVE_M: f32 = 0.5;

/// What was asked of the title: where, and for a car or a plant which.
#[derive(Debug, Clone, Copy)]
struct Asked {
    at: u64,
    place: [f32; 3],
    /// Fires there before.
    before: u32,
    car: Option<[u64; 2]>,
}

#[derive(Debug)]
pub(super) struct Lighting {
    fire: Fire,
    since: u64,
    next: u64,
    asked: Option<Asked>,
    /// Cars the title did not light.
    refused: Vec<[u64; 2]>,
    /// What did not burn, though the run goes on.
    missed: Option<String>,
}

impl Lighting {
    pub(super) fn new(fire: Fire, since: u64) -> Self {
        Self { fire, since, next: since, asked: None, refused: Vec::new(), missed: None }
    }

    /// Once the step is over: what did not burn.
    pub(super) fn missed(&mut self) -> Option<String> {
        self.missed.take()
    }

    fn miss(&mut self, what: String, host: &dyn Host) {
        host.say(&format!("WARNING: {what}; the run goes on"));
        self.missed = Some(what);
    }

    /// One tick; once it burns, where it is from the player: radians to the left of their front.
    pub(super) fn tick(&mut self, world: &dyn World, host: &dyn Host) -> Result<Option<f32>, String> {
        let now = host.ms();
        if let Some(asked) = self.asked {
            let lit = match asked.car {
                Some(car) => world.burns(car),
                None => world.fires(asked.place, self.near_m()) > asked.before,
            };
            if lit {
                let what = match self.fire {
                    Fire::Ground { .. } => "the ground",
                    Fire::Car { .. } => "the car",
                    Fire::Molotov { .. } => "the molotov",
                    Fire::Plant { .. } => "the plant",
                };
                // It may have driven on since.
                let now_at = asked.car.and_then(|id| world.cars().into_iter().find(|c| c.id == id)).map_or(asked.place, |c| c.at);
                let (away, left) = seen(world, now_at);
                host.say(&format!("scene: fire: {what} burns, {away:.1} m from the player, {:.0} degrees to their left, {} ms after it was asked for", left.to_degrees(), now - asked.at));
                return Ok(Some(left));
            }
            if now - asked.at < LIT_MOST_MS {
                return Ok(None);
            }
            if matches!(self.fire, Fire::Molotov { .. } | Fire::Plant { .. }) {
                let what = if asked.car.is_some() { "fire plant: the plant" } else { "fire molotov: the ground" };
                self.miss(format!("{what} does not burn {} s after it was asked for", LIT_MOST_MS / 1000), host);
                return Ok(Some(seen(world, asked.place).1));
            }
            let Some(car) = asked.car else {
                return Err(format!("fire ground: nothing burns there after {} s; is the place under water?", LIT_MOST_MS / 1000));
            };
            host.say(&format!("WARNING: fire car: a car does not burn {} s after it was asked for; trying another", LIT_MOST_MS / 1000));
            self.refused.push(car);
            self.asked = None;
        }
        match self.fire {
            Fire::Ground { ahead, right } => {
                let place = world.beside(ahead, right);
                self.asked = Some(Asked { at: now, place, before: world.fires(place, NEAR_M), car: None });
                if !world.light(place) {
                    return Err("fire ground: the title takes no fire there".to_owned());
                }
            }
            Fire::Molotov { ahead, right } => {
                let mut place = world.beside(ahead, right);
                self.asked = Some(Asked { at: now, place, before: world.fires(place, self.near_m()), car: None });
                place[2] += ABOVE_M;
                world.molotov(place);
            }
            Fire::Plant { within } => {
                let me = world.coords();
                let plants = world.plants(within).into_iter().filter(|p| !world.burns(p.id));
                let Some(plant) = plants.min_by(|a, b| distance(a.at, me).total_cmp(&distance(b.at, me))) else {
                    self.miss(format!("fire plant: no plant that can burn stands within {within} m of the player"), host);
                    return Ok(Some(0.0));
                };
                self.asked = Some(Asked { at: now, place: plant.at, before: 0, car: Some(plant.id) });
                world.burn(plant.id);
            }
            Fire::Car { within } => {
                if now < self.next {
                    return Ok(None);
                }
                self.next = now + LOOK_MS;
                if let Some(car) = self.nearest(within, world) {
                    self.asked = Some(Asked { at: now, place: car.at, before: 0, car: Some(car.id) });
                    world.burn(car.id);
                } else if now - self.since >= CAR_MOST_MS {
                    let tried = if self.refused.is_empty() { String::new() } else { format!(", but for {} that did not burn", self.refused.len()) };
                    return Err(format!("fire car: no car within {within} m of the player in {} s{tried}", CAR_MOST_MS / 1000));
                }
            }
        }
        Ok(None)
    }

    /// Fires this near the place asked for count as lit there.
    fn near_m(&self) -> f32 {
        if matches!(self.fire, Fire::Molotov { .. }) { SPLASH_M } else { NEAR_M }
    }

    fn nearest(&self, within: f32, world: &dyn World) -> Option<Near> {
        let me = world.coords();
        let away = |car: &Near| distance(car.at, me);
        world.cars().into_iter().filter(|c| away(c) <= within && !self.refused.contains(&c.id)).min_by(|a, b| away(a).total_cmp(&away(b)))
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt()
}

/// How far `place` is from the player, and how far to the left of their front.
fn seen(world: &dyn World, place: [f32; 3]) -> (f32, f32) {
    let me = world.beside(0.0, 0.0);
    let along = |to: [f32; 3]| (0..2).map(|i| (place[i] - me[i]) * (to[i] - me[i])).sum::<f32>();
    let (ahead, right) = (along(world.beside(1.0, 0.0)), along(world.beside(0.0, 1.0)));
    (ahead.hypot(right), (-right).atan2(ahead))
}

#[cfg(test)]
mod tests;
