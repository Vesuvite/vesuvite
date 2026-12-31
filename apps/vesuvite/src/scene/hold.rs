//! What a scene keeps set from tick to tick: time stopped, no pedestrians or traffic, the player hidden.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/route/hold.rs`, GPL-3.0), with what its title
//! runs found: the title's own pause also stops the scripts a scene runs on, so time is stopped by a
//! time scale of 0, asked again each tick; trees sway by their own clock, so the wind is set to 0 with it.

use super::world::World;

/// How often an emptied street is swept again: people also come by ways no density stops.
const SWEEP_TICKS: u32 = 60;
/// How often a hidden player is looked at, and hidden again if the title showed them.
const HIDE_TICKS: u32 = 60;
/// The title keeps one hiding per script that asked, so a show is asked once a tick until the player is seen.
const SHOW_TICKS: u32 = 600;

#[derive(Debug, Default)]
pub(super) struct Hold {
    frozen: bool,
    frozen_applied: bool,
    empty: bool,
    /// Those there go too.
    sweeps: bool,
    /// The title's limits are ours, to be handed back.
    limits: bool,
    swept: Option<u32>,
    hidden: bool,
    hidden_applied: bool,
    showing: u32,
    ticks: u32,
}

impl Hold {
    pub(super) fn set_frozen(&mut self, on: bool) {
        self.frozen = on;
    }

    pub(super) fn frozen(&self) -> bool {
        self.frozen
    }

    /// No new pedestrians or traffic, and those there go.
    pub(super) fn set_empty(&mut self, on: bool) {
        self.empty = on;
        self.sweeps = on;
        self.swept = None;
    }

    pub(super) fn empties(&self) -> bool {
        self.sweeps
    }

    /// Off: no new pedestrians or traffic; those there stay.
    pub(super) fn set_population(&mut self, on: bool) {
        self.empty = !on;
        self.sweeps = false;
    }

    pub(super) fn set_hidden(&mut self, on: bool) {
        self.hidden = on;
    }

    pub(super) fn hides(&self) -> bool {
        self.hidden
    }

    /// One tick, with the player there.
    pub(super) fn tick(&mut self, world: &dyn World) {
        self.ticks = self.ticks.wrapping_add(1);
        self.time(world);
        self.player(world);
        if !self.empty {
            if std::mem::take(&mut self.limits) {
                world.population_back();
            }
            return;
        }
        self.limits = true;
        world.no_population();
        // Nothing is taken away under a stopped clock: a recording would show it.
        if self.sweeps && !self.frozen && self.swept.is_none_or(|at| self.ticks.wrapping_sub(at) >= SWEEP_TICKS) {
            if self.swept.is_none() {
                tracing::info!("scene: the streets are emptied, and swept again every {SWEEP_TICKS} ticks until time stops");
            }
            world.clear_streets();
            self.swept = Some(self.ticks);
        }
    }

    fn time(&mut self, world: &dyn World) {
        if self.frozen != self.frozen_applied {
            if self.frozen {
                world.wind_speed(0.0);
            } else {
                world.time_scale(1.0);
                // A negative speed hands the wind back to the title.
                world.wind_speed(-1.0);
            }
            self.frozen_applied = self.frozen;
        }
        if self.frozen {
            world.time_scale(0.0);
        }
    }

    fn player(&mut self, world: &dyn World) {
        if self.hidden != self.hidden_applied {
            self.hidden_applied = self.hidden;
            self.showing = if self.hidden { 0 } else { SHOW_TICKS };
            if self.hidden {
                world.player_visible(false);
            }
        } else if self.hidden && self.ticks.is_multiple_of(HIDE_TICKS) && world.player_shown() {
            tracing::info!("scene: the title showed the hidden player; hidden again");
            world.player_visible(false);
        }
        if self.showing == 0 {
            return;
        }
        if world.player_shown() {
            self.showing = 0;
            return;
        }
        world.player_visible(true);
        self.showing -= 1;
        if self.showing == 0 {
            tracing::warn!("scene: the player is still hidden after {SHOW_TICKS} asks to show them");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    /// The hidings of the player still in force (the title keeps one per script).
    #[derive(Default)]
    struct Calls(RefCell<Vec<String>>, Cell<u32>);

    impl World for Calls {
        fn time_scale(&self, scale: f32) {
            self.0.borrow_mut().push(format!("scale {scale}"));
        }
        fn wind_speed(&self, speed: f32) {
            self.0.borrow_mut().push(format!("wind {speed}"));
        }
        fn player_visible(&self, on: bool) {
            self.0.borrow_mut().push(format!("visible {on}"));
            self.1.set(if on { self.1.get().saturating_sub(1) } else { self.1.get() + 1 });
        }
        fn player_shown(&self) -> bool {
            self.1.get() == 0
        }
        fn no_population(&self) {
            self.0.borrow_mut().push("no population".into());
        }
        fn population_back(&self) {
            self.0.borrow_mut().push("population back".into());
        }
        fn clear_streets(&self) {
            self.0.borrow_mut().push("clear".into());
        }
    }

    fn tick(hold: &mut Hold) -> Vec<String> {
        let world = Calls::default();
        hold.tick(&world);
        world.0.take()
    }

    #[test]
    fn a_freeze_stops_time_every_tick_and_hands_time_and_wind_back_once() {
        let mut hold = Hold::default();
        assert!(tick(&mut hold).is_empty());
        hold.set_frozen(true);
        assert_eq!(tick(&mut hold), ["wind 0", "scale 0"]);
        assert_eq!(tick(&mut hold), ["scale 0"]);
        hold.set_frozen(false);
        assert_eq!(tick(&mut hold), ["scale 1", "wind -1"]);
        assert!(tick(&mut hold).is_empty());
    }

    #[test]
    fn empty_sweeps_until_time_stops_and_no_population_only_stops_new_ones() {
        let mut hold = Hold::default();
        hold.set_empty(true);
        assert_eq!(tick(&mut hold), ["no population", "clear"]);
        let sweeps = |hold: &mut Hold| (0..SWEEP_TICKS).flat_map(|_| tick(hold)).filter(|did| did == "clear").count();
        assert_eq!(sweeps(&mut hold), 1);
        hold.set_frozen(true);
        assert_eq!(sweeps(&mut hold), 0, "nobody goes in a still picture");
        hold.set_frozen(false);
        tick(&mut hold);
        hold.set_population(false);
        assert_eq!(sweeps(&mut hold), 0);
        assert_eq!(tick(&mut hold), ["no population"]);
        hold.set_population(true);
        assert_eq!(tick(&mut hold), ["population back"], "the limits last until set again");
        assert!(tick(&mut hold).is_empty());
    }

    #[test]
    fn a_player_hidden_more_than_once_is_asked_to_show_until_seen() {
        let (world, mut hold) = (Calls::default(), Hold::default());
        hold.set_hidden(true);
        for _ in 0..=HIDE_TICKS {
            hold.tick(&world);
        }
        assert_eq!(world.1.get(), 1, "a player still hidden is not hidden again");
        world.1.set(2);
        world.0.take();
        hold.set_hidden(false);
        for _ in 0..4 {
            hold.tick(&world);
        }
        assert_eq!(world.0.take(), ["visible true", "visible true"]);
    }
}
