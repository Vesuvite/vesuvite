//! Who is on the street: what a scene empties, how it knows that nobody is left, and whether time stands still.
//!
//! Read from build 1.0.2.1: the number of people the title keeps around the player is its limit times
//! `_SET_MAX_AMBIENT_PED_DENSITY_MULTIPLIER`, which lasts until set again. Walkers are placed by
//! `_SET_WANDERING_PED_DENSITY_MULTIPLIER_THIS_FRAME`, groups by `SET_PED_DENSITY_MULTIPLIER_THIS_FRAME`.
//! `SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME` only writes a number that nothing reads.

use super::runner::Host;
use super::world::{Near, World};

/// A person or car moved if it is this far from where it was, in metres.
const MOVED: f32 = 0.02;

/// The street at one moment.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Street {
    pub(super) people: Vec<Near>,
    pub(super) cars: Vec<Near>,
    /// The game's own clock, which its time scale slows.
    pub(super) game_ms: u32,
}

impl Street {
    pub(super) fn look(world: &dyn World) -> Self {
        Self { people: world.people(), cars: world.cars(), game_ms: world.game_ms() }
    }

    /// The same number in two runs whose people and cars stand in the same places.
    fn mark(&self) -> u32 {
        let mut places: Vec<[i32; 3]> = self.people.iter().chain(&self.cars).map(|n| n.at.map(|v| (v * 10.0).round() as i32)).collect();
        places.sort_unstable();
        let bytes: Vec<u8> = places.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let hash = blake3::hash(&bytes);
        u32::from_le_bytes(hash.as_bytes()[..4].try_into().unwrap_or_default())
    }

    /// How many of `before` are gone or stand elsewhere, and how many came.
    fn moved(&self, before: &Self) -> usize {
        let changed = |now: &[Near], then: &[Near]| {
            let same = then.iter().filter(|t| now.iter().any(|n| n.id == t.id && apart(n.at, t.at) <= MOVED)).count();
            now.len().max(then.len()) - same
        };
        changed(&self.people, &before.people) + changed(&self.cars, &before.cars)
    }

    /// People by the title's population type.
    pub(super) fn people_by_kind(&self) -> String {
        let mut kinds = std::collections::BTreeMap::new();
        for person in &self.people {
            *kinds.entry(person.kind).or_insert(0) += 1;
        }
        let kinds: Vec<_> = kinds.iter().map(|(kind, n)| format!("{n} of type {kind}")).collect();
        if kinds.is_empty() { "nobody".to_owned() } else { format!("{} people ({})", self.people.len(), kinds.join(", ")) }
    }
}

fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt()
}

/// Says who is near the player at a shot or recording of a held scene, and what changed since `before`.
pub(super) fn report(what: &str, now: &Street, before: Option<&Street>, empty: bool, frozen: bool, host: &dyn Host) {
    host.say(&format!("scene: {what}: near the player are {} and {} cars; mark {:08x}", now.people_by_kind(), now.cars.len(), now.mark()));
    if empty && !now.people.is_empty() {
        host.say(&format!("WARNING: {what}: the street is not empty: {}", now.people_by_kind()));
    }
    let Some(before) = before.filter(|_| frozen) else { return };
    let (moved, clock) = (now.moved(before), now.game_ms.wrapping_sub(before.game_ms));
    if moved > 0 || clock > 0 {
        host.say(&format!("WARNING: {what}: time does not stand still: the game's clock went on by {clock} ms, {moved} people or cars moved, came or went"));
    } else {
        host.say(&format!("scene: {what}: time stands still: the game's clock and everyone near are as at the freeze"));
    }
}

#[cfg(test)]
mod tests {
    use super::super::runner::tests::Fake;
    use super::*;

    fn near(id: u64, x: f32) -> Near {
        Near { id: [id, 0], at: [x, 2.0, 3.0], kind: id as u32 % 2 }
    }

    fn street(people: &[Near], game_ms: u32) -> Street {
        Street { people: people.to_vec(), cars: vec![near(9, 50.0)], game_ms }
    }

    fn said(now: &Street, before: &Street, empty: bool) -> Vec<String> {
        let fake = Fake::default();
        report("shot a", now, Some(before), empty, true, &fake);
        fake.did.take()
    }

    #[test]
    fn a_still_street_is_no_warning_and_a_step_a_newcomer_or_a_running_clock_is() {
        let then = street(&[near(1, 1.0), near(2, 5.0)], 100);
        assert!(said(&then, &then, false).is_empty());
        for (now, what) in [
            (street(&[near(1, 1.0), near(2, 5.1)], 100), "by 0 ms, 1 people"),
            (street(&[near(1, 1.0), near(2, 5.0), near(3, 7.0)], 100), "by 0 ms, 1 people"),
            (street(&[near(1, 1.0)], 100), "by 0 ms, 1 people"),
            (street(&[near(1, 1.0), near(2, 5.0)], 133), "by 33 ms, 0 people"),
        ] {
            let said = said(&now, &then, false);
            assert!(said.len() == 1 && said[0].contains(what), "{said:?}, not {what}");
        }
    }

    #[test]
    fn people_on_an_emptied_street_are_named_by_type() {
        let now = street(&[near(1, 1.0), near(2, 5.0), near(3, 6.0)], 100);
        let said = said(&now, &now, true);
        assert!(said.len() == 1 && said[0].contains("3 people (1 of type 0, 2 of type 1)"), "{said:?}");
    }

    #[test]
    fn the_mark_is_that_of_the_places_and_not_of_their_order() {
        let a = street(&[near(1, 1.0), near(2, 5.0)], 1);
        assert_eq!(a.mark(), street(&[near(7, 5.0), near(8, 1.0)], 2).mark());
        assert_ne!(a.mark(), street(&[near(1, 1.0), near(2, 5.2)], 1).mark());
    }
}
