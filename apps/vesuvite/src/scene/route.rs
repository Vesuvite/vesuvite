//! A flight's route: areas of camera poses, and the smooth curve through each.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/route/flight.rs`, GPL-3.0). One pose a line,
//! `NAME X Y Z HEADING PITCH SECONDS`: the seconds of an area's first line are a hold there, of any
//! other the time from the line before. `area NAME` starts an area; `player X Y Z` is where the
//! player stands meanwhile. In an area whose poses are named `measured` and `cooldown`, those
//! bound the measured part; in any other all of the way after the hold is measured.

use std::ops::Range;

/// The route `--flight` takes without a file.
pub(super) const STREETS: &str = include_str!("../../../../scenes/flights/streets.txt");

#[derive(Debug, Clone, PartialEq)]
struct Knot {
    /// x, y, z, heading and pitch, in metres and degrees.
    at: [f32; 5],
    seconds: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Area {
    pub(super) name: String,
    pub(super) player: Option<[f32; 3]>,
    knots: Vec<Knot>,
    measured: Option<f32>,
    cooldown: Option<f32>,
}

/// Where the camera is, in metres, degrees and metres a second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Pose {
    pub(super) at: [f32; 3],
    pub(super) heading: f32,
    pub(super) pitch: f32,
    pub(super) velocity: [f32; 3],
}

/// The areas of a route file, or the first bad line (from 1) and what is wrong.
pub(super) fn parse(text: &str) -> Result<Vec<Area>, String> {
    let mut areas: Vec<Area> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let words: Vec<&str> = line.split('#').next().unwrap_or_default().split_whitespace().collect();
        let Some((name, rest)) = words.split_first() else { continue };
        take(&mut areas, name, rest).map_err(|why| format!("line {}: {why}", i + 1))?;
    }
    for (i, area) in areas.iter().enumerate() {
        let bad = |why: &str| Err(format!("area {}: {why}", area.name));
        if area.knots.len() < 2 {
            return bad("fewer than two poses");
        }
        if i == 0 && area.player.is_none() {
            return bad("the first area needs a `player X Y Z` line");
        }
        if areas[..i].iter().any(|a| a.name == area.name) {
            return bad("the name is taken");
        }
        let markers = [area.measured, area.cooldown].iter().flatten().count();
        if markers == 1 || area.cooldown.is_some_and(|c| c >= area.length()) {
            return bad("`measured` needs a `cooldown` after it, and that a pose after it");
        }
    }
    if areas.is_empty() { Err("no `area` line".to_owned()) } else { Ok(areas) }
}

fn take(areas: &mut Vec<Area>, name: &str, rest: &[&str]) -> Result<(), String> {
    if name == "area" {
        let [name] = rest else { return Err("want `area NAME`".to_owned()) };
        areas.push(Area { name: (*name).to_owned(), player: None, knots: Vec::new(), measured: None, cooldown: None });
        return Ok(());
    }
    let area = areas.last_mut().ok_or("a pose before the first `area` line")?;
    let number = |w: &&str| w.parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("`{w}` is not a number"));
    let v = rest.iter().map(number).collect::<Result<Vec<_>, _>>()?;
    if name == "player" {
        let &[x, y, z] = &v[..] else { return Err("want `player X Y Z`".to_owned()) };
        return match area.player.replace([x, y, z]) {
            Some(_) => Err("a second `player` line in one area".to_owned()),
            None => Ok(()),
        };
    }
    let &[x, y, z, heading, pitch, seconds] = &v[..] else {
        return Err("want NAME X Y Z HEADING PITCH SECONDS".to_owned());
    };
    if !(-89.0..=89.0).contains(&pitch) {
        return Err(format!("pitch {pitch} is outside -89 to 89 degrees"));
    }
    if seconds < 0.0 || (seconds == 0.0 && !area.knots.is_empty()) {
        return Err("a leg takes more than 0 seconds (an area's first pose 0 or more)".to_owned());
    }
    area.knots.push(Knot { at: [x, y, z, heading, pitch], seconds });
    let now = area.length();
    match name {
        "measured" if area.measured.is_none() => area.measured = Some(now),
        "cooldown" if area.measured.is_some_and(|m| m < now) && area.cooldown.is_none() => area.cooldown = Some(now),
        "measured" | "cooldown" => return Err(format!("`{name}` again, or not in its order")),
        _ => {}
    }
    Ok(())
}

impl Area {
    /// Seconds the camera stands at the first pose.
    pub(super) fn hold(&self) -> f32 {
        self.knots[0].seconds
    }

    /// Seconds from the area's start to its last pose, the hold included.
    pub(super) fn length(&self) -> f32 {
        self.knots.iter().map(|k| k.seconds).sum()
    }

    /// The measured seconds of the area.
    pub(super) fn measured(&self) -> Range<f32> {
        self.measured.unwrap_or_else(|| self.hold())..self.cooldown.unwrap_or_else(|| self.length())
    }

    /// The pose `t` seconds after the area's start; the first or last one outside it.
    pub(super) fn pose(&self, t: f32) -> Pose {
        let mut left = t - self.hold();
        if left >= 0.0 {
            for i in 0..self.knots.len() - 1 {
                let seconds = self.knots[i + 1].seconds;
                if left < seconds {
                    return self.leg(i, left / seconds);
                }
                left -= seconds;
            }
        }
        let [x, y, z, heading, pitch] = if left < 0.0 { self.knots[0].at } else { self.knots[self.knots.len() - 1].at };
        Pose { at: [x, y, z], heading, pitch, velocity: [0.0; 3] }
    }

    /// The cubic from pose `i` to the next, `f` of the way in time.
    fn leg(&self, i: usize, f: f32) -> Pose {
        let span = self.knots[i + 1].seconds;
        let near = self.knots[i].at[3];
        let (p, q) = (values(&self.knots[i], near), values(&self.knots[i + 1], near));
        let (m, n) = (self.rates(i), self.rates(i + 1));
        let (f2, f3) = (f * f, f * f * f);
        let value = |k: usize| {
            (2.0 * f3 - 3.0 * f2 + 1.0) * p[k] + (f3 - 2.0 * f2 + f) * span * m[k] + (3.0 * f2 - 2.0 * f3) * q[k] + (f3 - f2) * span * n[k]
        };
        let rate = |k: usize| {
            (6.0 * f2 - 6.0 * f) * (p[k] - q[k]) / span + (3.0 * f2 - 4.0 * f + 1.0) * m[k] + (3.0 * f2 - 2.0 * f) * n[k]
        };
        Pose { at: [value(0), value(1), value(2)], heading: value(3), pitch: value(4), velocity: [rate(0), rate(1), rate(2)] }
    }

    /// How fast each value changes at pose `i`: at rest at the end and after a hold, else the mean of the legs
    /// around it, at most three times the slower one's, so a slow leg between fast ones is not overshot.
    fn rates(&self, i: usize) -> [f32; 5] {
        if i + 1 == self.knots.len() || (i == 0 && self.hold() > 0.0) {
            return [0.0; 5];
        }
        let near = self.knots[i].at[3];
        let (here, after) = (self.knots[i].at, values(&self.knots[i + 1], near));
        let per = |a: [f32; 5], b: [f32; 5], dt: f32| -> [f32; 5] { std::array::from_fn(|k| (b[k] - a[k]) / dt) };
        let t = self.knots[i + 1].seconds;
        if i == 0 {
            return per(here, after, t);
        }
        let (before, s) = (values(&self.knots[i - 1], near), self.knots[i].seconds);
        let speed = |v: [f32; 5]| v[0].hypot(v[1]).hypot(v[2]);
        let mean = per(before, after, s + t);
        let most = 3.0 * speed(per(before, here, s)).min(speed(per(here, after, t)));
        let fast = speed(mean);
        if fast > most { mean.map(|v| v * most / fast) } else { mean }
    }
}

/// A pose's values with the heading taken the short way round from `near`.
fn values(knot: &Knot, near: f32) -> [f32; 5] {
    let [x, y, z, heading, pitch] = knot.at;
    [x, y, z, near + (heading - near + 180.0).rem_euclid(360.0) - 180.0, pitch]
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: &str = "area a\nplayer 1 2 3\np 0 0 10 170 0 5\np 10 0 10 -170 -10 2\np 20 0 10 -170 0 2\n";

    #[test]
    fn a_route_holds_then_passes_every_pose_and_rests_at_the_end() {
        let area = &parse(PLAIN).unwrap()[0];
        assert_eq!((area.hold(), area.length(), area.measured()), (5.0, 9.0, 5.0..9.0));
        for t in [-1.0, 0.0, 4.9] {
            assert_eq!(area.pose(t), Pose { at: [0.0, 0.0, 10.0], heading: 170.0, pitch: 0.0, velocity: [0.0; 3] });
        }
        let mid = area.pose(7.0);
        assert!((mid.at[0] - 10.0).abs() < 1e-3 && (mid.heading.rem_euclid(360.0) - 190.0).abs() < 1e-3, "{mid:?}");
        let turning = area.pose(6.0).heading;
        assert!((170.0..=190.5).contains(&turning), "the short way round: {turning}");
        assert_eq!(area.pose(9.0), Pose { at: [20.0, 0.0, 10.0], heading: -170.0, pitch: 0.0, velocity: [0.0; 3] });
    }

    #[test]
    fn the_curve_has_no_jumps_and_its_velocity_is_its_slope() {
        for area in parse(STREETS).unwrap() {
            let step = 0.005;
            let mut t = 0.0;
            while t + step <= area.length() {
                let (a, b) = (area.pose(t), area.pose(t + step));
                let moved = (0..3).map(|k| (b.at[k] - a.at[k]).powi(2)).sum::<f32>().sqrt();
                assert!(moved < 40.0 * step, "{} at {t}: {moved} m in {step} s", area.name);
                let slope: [f32; 3] = std::array::from_fn(|k| (b.at[k] - a.at[k]) / step);
                let off = (0..3).map(|k| (slope[k] - a.velocity[k]).abs()).fold(0.0, f32::max);
                assert!(off < 0.6, "{} at {t}: slope {slope:?}, velocity {:?}", area.name, a.velocity);
                t += 0.05;
            }
        }
    }

    #[test]
    fn the_shipped_route_has_its_seven_stretches() {
        let areas = parse(STREETS).unwrap();
        let names: Vec<&str> = areas.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["busydowntown", "golfisland", "busybeach", "clothingstore", "roadconstructionsite", "yhotelentrance", "fast"]);
        assert!(areas.iter().all(|a| a.hold() == 10.0 && (25.0..35.0).contains(&(a.length() - a.hold()))));
    }

    #[test]
    fn markers_bound_the_measured_part_of_a_moving_start() {
        let area = &parse("area a\nplayer 1 2 3\np 0 0 0 0 0 0\nmeasured 5 0 0 0 0 1\np 9 0 0 0 0 1\ncooldown 12 0 0 0 0 1\np 15 0 0 0 0 1").unwrap()[0];
        assert_eq!(area.measured(), 1.0..3.0);
        assert!(area.pose(0.0).velocity[0] > 1.0, "it moves from the start");
    }

    #[test]
    fn a_bad_route_is_refused_with_its_line() {
        let area = "area a\nplayer 1 2 3\n";
        let refused = [
            ("p 0 0 0 0 0 1".to_owned(), "line 1: a pose before"),
            ("area".to_owned(), "line 1: want `area NAME`"),
            (format!("{area}p 0 0 0 0 0"), "line 3: want NAME X Y Z"),
            (format!("{area}p 0 0 zero 0 0 1"), "line 3: `zero` is not a number"),
            (format!("{area}p 0 0 0 0 90 1"), "line 3: pitch 90"),
            (format!("{area}p 0 0 0 0 0 1\np 0 0 0 0 0 0"), "line 4: a leg takes more"),
            (format!("{area}player 1 2 3"), "line 3: a second `player`"),
            (format!("{area}p 0 0 0 0 0 1"), "area a: fewer than two poses"),
            (format!("{area}cooldown 0 0 0 0 0 1"), "line 3: `cooldown` again, or not"),
            (format!("{area}measured 0 0 0 0 0 1\np 1 0 0 0 0 1"), "area a: `measured` needs"),
            (format!("{area}measured 0 0 0 0 0 1\ncooldown 1 0 0 0 0 1"), "area a: `measured` needs"),
            ("area a\np 0 0 0 0 0 1\np 1 0 0 0 0 1".to_owned(), "area a: the first area needs"),
            (format!("{PLAIN}{PLAIN}"), "area a: the name is taken"),
            ("# nothing".to_owned(), "no `area` line"),
        ];
        for (text, what) in refused {
            let why = parse(&text).expect_err(&text);
            assert!(why.starts_with(what), "{text:?}: {why}");
        }
    }
}
