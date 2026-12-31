//! A `dive` step: a player who swims at the surface goes under it, by the title's own button, until the title says so.

use super::runner::Host;
use super::world::World;

/// How long the player may take to get under.
const UNDER_MOST_MS: u64 = 10_000;

#[derive(Debug)]
pub(super) struct Dive {
    /// How long the button is held on once they are under.
    hold: u64,
    since: u64,
    under: Option<u64>,
}

impl Dive {
    pub(super) fn new(hold: u64, since: u64) -> Self {
        Self { hold, since, under: None }
    }

    /// One tick; true once they have dived. The button is let go at each end of the step.
    pub(super) fn tick(&mut self, world: &dyn World, host: &dyn Host) -> Result<bool, String> {
        let now = host.ms();
        if self.under.is_none() {
            if world.under_water() {
                self.under = Some(now);
            } else if now - self.since >= UNDER_MOST_MS {
                host.dive(false);
                return Err(format!("dive: the player is not under water after {} s of holding the button; do they swim?", UNDER_MOST_MS / 1000));
            }
        }
        let on = self.under.is_none_or(|at| now - at < self.hold);
        host.dive(on);
        if !on {
            host.say(&format!("scene: dive: the player is under water, at z {:.1}", world.coords()[2]));
        }
        Ok(!on)
    }
}

#[cfg(test)]
mod tests {
    use super::super::runner::End;
    use super::super::runner::tests::{Fake, lost, play};

    #[test]
    fn the_button_is_held_until_the_title_says_under_water_and_let_go_after() {
        let fake = Fake::default();
        fake.sinks.set(Some(20));
        assert_eq!(play(&fake, "dive 2\nshot a\nexit"), End::Exit);
        assert_eq!(*fake.did.borrow(), ["dive true", "dive false", "shot a"]);
        // Twenty looks of 100 ms until they are under, then 2 s.
        assert_eq!(fake.dived.get(), 40, "ticks the button was held");
    }

    #[test]
    fn a_player_who_does_not_get_under_loses_the_run_with_the_button_let_go() {
        let fake = Fake::default();
        let why = lost(&fake, "dive\nshot a");
        assert!(why.contains("not under water after 10 s"), "{why}");
        assert_eq!(*fake.did.borrow(), ["dive true", "dive false"]);
    }
}
