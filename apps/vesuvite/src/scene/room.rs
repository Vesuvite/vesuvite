//! Which room of an interior the player and the camera are in, and the `room` step.
//!
//! Read from build 1.0.2.1. Each room of a loaded interior is a closed volume (list at title+0x76D4EC0). After a jump the title
//! looks once which volume holds the player (0x79DC70); from then on only doors and other openings between rooms count. A jump
//! into an interior that has not loaded yet can so leave the player outside of every room, and its rooms are then not drawn.

use super::go::Go;
use super::runner::Host;
use super::script::Place;
use super::world::{FEET_M, World};

/// How long the title may take to put the player into a room once asked.
const SEARCH_MOST_MS: u64 = 3_000;
/// Places looked at each tick: every one is a sum over all triangles of the rooms whose boxes hold it.
const LOOKS: usize = 400;
/// The places looked at are this far apart, and one counts only if this much room is round it.
const STEP_M: f32 = 1.0;
const CLEAR_M: f32 = 0.5;
/// The step down from a place found to its floor.
const DOWN_M: f32 = 0.25;

/// Where the title counts the player and the camera, as an end of the line on where the player stands.
pub(super) fn line(world: &dyn World) -> String {
    let player = match world.interior() {
        None => ", in no interior".to_owned(),
        Some(i) => {
            let loaded = if i.loaded { "loaded" } else { "NOT loaded" };
            if i.inside {
                format!(", in room {:#010x} of interior {}, {loaded}", i.room, i.index)
            } else {
                let volume = match world.room_at(world.coords()) {
                    Some(found) => format!("though the place is in a room of interior {found}"),
                    None => "nor is the place in one".to_owned(),
                };
                format!(", in the box of interior {}, {loaded}, the player in none of its rooms, {volume}", i.index)
            }
        }
    };
    let camera = match world.view_room() {
        None => "in no room".to_owned(),
        Some((interior, room)) => format!("in room {room:#010x} of interior {interior}"),
    };
    format!("{player}; the camera {camera}")
}

#[derive(Debug)]
enum Phase {
    Ask,
    Search { since: u64 },
    /// The places still to be looked at, the nearest last.
    Look { left: Vec<[f32; 3]> },
    Go(Box<Go>),
}

/// A `room` step: has the title look for the player's room again; with `within`, then takes the player to the nearest place in a
/// room if they are in none.
#[derive(Debug)]
pub(super) struct Room {
    within: Option<f32>,
    phase: Phase,
}

impl Room {
    pub(super) fn new(within: Option<f32>) -> Self {
        Self { within, phase: Phase::Ask }
    }

    /// Once the step is over: where the player stands, if not where it took them.
    pub(super) fn astray(&mut self) -> Option<String> {
        if let Phase::Go(go) = &mut self.phase { go.astray() } else { None }
    }

    fn inside(world: &dyn World) -> bool {
        world.interior().is_some_and(|i| i.inside)
    }

    /// One tick; true once it is over. A player in no room at its end is a warning: the pictures after it still show something.
    pub(super) fn tick(&mut self, world: &dyn World, host: &dyn Host) -> Result<bool, String> {
        match &mut self.phase {
            Phase::Ask => {
                host.say(&format!("room: before{}", line(world)));
                if Self::inside(world) {
                    return Ok(true);
                }
                if !world.search_room() {
                    host.say("WARNING: room: the player is in the box of no loaded interior; the title has nothing to search");
                    return Ok(true);
                }
                self.phase = Phase::Search { since: host.ms() };
            }
            Phase::Search { since } => {
                let took = host.ms().saturating_sub(*since);
                let inside = Self::inside(world);
                if !inside && took < SEARCH_MOST_MS {
                    return Ok(false);
                }
                host.say(&format!("room: {took} ms after the title was asked to search again{}", line(world)));
                let Some(within) = self.within.filter(|_| !inside) else {
                    if !inside {
                        host.say("WARNING: room: the player is still in no room");
                    }
                    return Ok(true);
                };
                self.phase = Phase::Look { left: places(world.coords(), within) };
            }
            Phase::Look { left } => {
                let from = left.len().saturating_sub(LOOKS);
                let found = left.drain(from..).rev().find(|&at| clear(at, world));
                let Some(at) = found else {
                    if from == 0 {
                        host.say(&format!("WARNING: room: no place in a room within {} m of the player", self.within.unwrap_or_default()));
                    }
                    return Ok(from == 0);
                };
                let place = floor(at, world);
                let [x, y, z] = place.at;
                host.say(&format!("room: the nearest place in a room is {x:.2} {y:.2} {z:.2}, heading {:.0}", place.heading));
                self.phase = Phase::Go(Box::new(Go::new(place)));
            }
            Phase::Go(go) => return Ok(go.tick(world, host)?.is_some()),
        }
        Ok(false)
    }
}

/// Every place on a grid round the player that is not farther than `within`, the nearest last.
fn places(from: [f32; 3], within: f32) -> Vec<[f32; 3]> {
    let most = (within / STEP_M) as i32;
    let axis = || (-most..=most).map(|i| i as f32 * STEP_M);
    let away = |[x, y, z]: [f32; 3]| x * x + y * y + z * z;
    let mut all: Vec<[f32; 3]> = axis().flat_map(|x| axis().flat_map(move |y| axis().map(move |z| [x, y, z]))).collect();
    all.retain(|&d| away(d) <= within * within);
    all.sort_by(|a, b| away(*b).total_cmp(&away(*a)));
    all.into_iter().map(|d| [from[0] + d[0], from[1] + d[1], from[2] + d[2]]).collect()
}

/// Whether a place is in a room, with some of the same interior on every side.
fn clear(at: [f32; 3], world: &dyn World) -> bool {
    let Some(interior) = world.room_at(at) else { return false };
    let [x, y, z] = at;
    [[x - CLEAR_M, y, z], [x + CLEAR_M, y, z], [x, y - CLEAR_M, z], [x, y + CLEAR_M, z]].iter().all(|&near| world.room_at(near) == Some(interior))
}

/// The place's floor as one to go to, the player looking back to where they stand now.
fn floor(at: [f32; 3], world: &dyn World) -> Place {
    let most = (FEET_M * 4.0 / DOWN_M) as i32;
    let down = (1..=most).take_while(|&i| world.room_at([at[0], at[1], at[2] - i as f32 * DOWN_M]).is_some()).last().unwrap_or(0);
    let from = world.coords();
    // The title counts headings from north to the west.
    let heading = (at[0] - from[0]).atan2(from[1] - at[1]).to_degrees().rem_euclid(360.0);
    Place { name: "room".to_owned(), at: [at[0], at[1], at[2] - down as f32 * DOWN_M], heading }
}

#[cfg(test)]
mod tests {
    use super::super::runner::End;
    use super::super::runner::tests::{Fake, play};
    use super::super::world::Interior;

    const HOUSE: Interior = Interior { index: 46, loaded: true, inside: false, room: 0 };

    fn said(fake: &Fake, what: &str) -> bool {
        fake.did.borrow().iter().any(|d| d.contains(what))
    }

    #[test]
    fn a_player_the_title_left_outside_is_searched_again() {
        let fake = Fake::default();
        fake.interior.set(Some(HOUSE));
        // The place itself is in a room from the start.
        fake.room.set(Some(([-9.0; 3], [9.0; 3])));
        assert_eq!(play(&fake, "go hall 1 2 3\nroom\nshot a"), End::Done);
        assert!(said(&fake, "in none of its rooms, though the place is in a room of interior 46; the camera in no room"), "{:?}", fake.did);
        assert!(said(&fake, "in room 0x0000002a of interior 46, loaded; the camera in room 0x0000002a of interior 46"), "{:?}", fake.did);
        assert!(!said(&fake, "WARNING"), "{:?}", fake.did);
    }

    #[test]
    fn a_place_in_no_room_is_said_and_the_nearest_one_is_gone_to() {
        let fake = Fake::default();
        fake.interior.set(Some(HOUSE));
        fake.room.set(Some(([4.6, -9.0, -0.1], [9.0, 9.0, 3.0])));
        assert_eq!(play(&fake, "go wall 0 0 0\nroom\nshot a"), End::Done);
        assert!(said(&fake, "in none of its rooms, nor is the place in one"), "{:?}", fake.did);
        assert!(said(&fake, "WARNING: room: the player is still in no room"), "{:?}", fake.did);
        assert_eq!(fake.at.get(), [0.0, 0.0, 1.0], "only `room nearest` moves the player");

        assert_eq!(play(&fake, "go wall 0 0 0\nroom nearest 8\nshot b"), End::Done);
        // Half a metre from the wall at 4.6, on the floor, looking back west: 90 degrees.
        assert!(said(&fake, "the nearest place in a room is 6.00 0.00 0.00, heading 90"), "{:?}", fake.did);
        assert_eq!(fake.at.get(), [6.0, 0.0, 1.0]);
    }

    #[test]
    fn no_interior_and_no_room_near_are_warnings() {
        let fake = Fake::default();
        assert_eq!(play(&fake, "room nearest\nshot a"), End::Done);
        assert!(said(&fake, "WARNING: room: the player is in the box of no loaded interior"), "{:?}", fake.did);
        fake.interior.set(Some(HOUSE));
        assert_eq!(play(&fake, "room nearest 5\nshot a"), End::Done);
        assert!(said(&fake, "WARNING: room: no place in a room within 5 m"), "{:?}", fake.did);
    }
}
