//! The scene file: one step a line, `#` starts a comment.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/route/scene.rs`, GPL-3.0); `record` and
//! `exit` are ours. The grammar is in `docs/scenes.md`.

use std::collections::HashSet;

use super::route::Area;

/// Every weather the title has, by its own name: any other is refused before the title starts.
pub(super) const WEATHERS: [&str; 16] = [
    "am_sunny",
    "am_clear",
    "am_scattered_clouds",
    "am_clouds",
    "am_overcast",
    "am_haze",
    "am_misty",
    "am_fog",
    "am_drizzle",
    "am_shower",
    "am_rain",
    "am_heavyrain",
    "am_thunder_storm",
    "am_tropical_storm",
    "am_hurricane",
    "sandstorm",
];

/// Where `go` puts the player: metres, `z` at the feet; the heading in degrees.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Place {
    pub(super) name: String,
    pub(super) at: [f32; 3],
    pub(super) heading: f32,
}

/// What a `fire` step sets on fire, in metres from the player.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Fire {
    /// The ground, so far ahead of the player and to their right.
    Ground { ahead: f32, right: f32 },
    /// The nearest car that is not farther.
    Car { within: f32 },
    /// A molotov's explosion on the ground there.
    Molotov { ahead: f32, right: f32 },
    /// The nearest plant that is not farther.
    Plant { within: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Step {
    Go(Place),
    Clock(u32, u32),
    Weather(&'static str),
    /// Waits until the title has loaded what it needs here.
    Load,
    /// The title looks again which room holds the player; if none does, they go to the nearest place in one within so many metres.
    Room(Option<f32>),
    /// Milliseconds.
    Wait(u64),
    Shot(String),
    Freeze(bool),
    Empty(bool),
    Population(bool),
    HidePlayer(bool),
    Fire(Fire),
    /// The player dives; milliseconds the button is held once they are under water.
    Dive(u64),
    /// The camera looks at the player's front (true) or stands behind them again.
    Face(bool),
    /// The title's frame reset, as a change of the resolution asks for.
    Reset,
    Record(bool),
    /// A camera flight; only `--flight` makes one, no file.
    Fly(Route),
    /// Sums up the last recording's flight.
    Summary,
    Exit,
}

/// A flight's areas.
#[derive(Clone, PartialEq)]
pub(super) struct Route(pub(super) Vec<Area>);

impl std::fmt::Debug for Route {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.0.iter().map(|a| &a.name)).finish()
    }
}

fn number(word: &str, what: &str) -> Result<f32, String> {
    word.parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("{what} `{word}` is not a number"))
}

fn place(rest: &[&str]) -> Result<Place, String> {
    let (name, x, y, z, heading) = match rest {
        [name, x, y, z] | [name, x, y, z, "-"] => (name, x, y, z, None),
        [name, x, y, z, heading] => (name, x, y, z, Some(heading)),
        _ => return Err(format!("`go` takes NAME X Y Z [HEADING|-], got {} words", rest.len())),
    };
    Ok(Place {
        name: (*name).to_owned(),
        at: [number(x, "x")?, number(y, "y")?, number(z, "z")?],
        heading: heading.map_or(Ok(0.0), |h| number(h, "heading"))?,
    })
}

fn clock(word: &str) -> Result<Step, String> {
    let (h, m) = word.split_once(':').unwrap_or((word, "0"));
    match (h.parse::<u32>(), m.parse::<u32>()) {
        (Ok(h), Ok(m)) if h < 24 && m < 60 => Ok(Step::Clock(h, m)),
        _ => Err(format!("clock `{word}` is not H:MM from 0:00 to 23:59")),
    }
}

fn wait(word: &str) -> Result<Step, String> {
    let seconds = number(word, "seconds")?;
    if !(0.0..=3600.0).contains(&seconds) {
        return Err(format!("wait {word}: want 0 to 3600 seconds"));
    }
    Ok(Step::Wait((f64::from(seconds) * 1000.0).round() as u64))
}

/// Nearer the player would stand in it; the title burns nothing far from them.
const FIRE_M: std::ops::RangeInclusive<f32> = 2.0..=30.0;
/// Where `fire car` and `fire plant` look for one if the file does not say.
const WITHIN_M: f32 = 15.0;

fn fire(rest: &[&str]) -> Result<Step, String> {
    let (fire, away) = match rest {
        [what @ ("ground" | "molotov"), ahead, right @ ..] if right.len() < 2 => {
            let (ahead, right) = (number(ahead, "metres ahead")?, right.first().map_or(Ok(0.0), |r| number(r, "metres to the right"))?);
            let fire = if *what == "ground" { Fire::Ground { ahead, right } } else { Fire::Molotov { ahead, right } };
            (fire, ahead.hypot(right))
        }
        [what @ ("car" | "plant"), within @ ..] if within.len() < 2 => {
            let within = within.first().map_or(Ok(WITHIN_M), |w| number(w, "metres"))?;
            (if *what == "car" { Fire::Car { within } } else { Fire::Plant { within } }, within)
        }
        _ => return Err("`fire` takes ground AHEAD [RIGHT] or car [WITHIN], molotov AHEAD [RIGHT] or plant [WITHIN]".to_owned()),
    };
    if !FIRE_M.contains(&away) {
        return Err(format!("fire {}: {away} m from the player, want {} to {} m", rest.join(" "), FIRE_M.start(), FIRE_M.end()));
    }
    Ok(Step::Fire(fire))
}

/// How long the button is held under water if the file does not say, and the longest it may be.
const DIVE_S: f32 = 1.0;
const DIVE_MOST_S: f32 = 10.0;

fn dive(rest: &[&str]) -> Result<Step, String> {
    let seconds = match rest {
        [] => DIVE_S,
        [word] => number(word, "seconds")?,
        _ => return Err("`dive` takes [SECONDS]".to_owned()),
    };
    if !(0.0..=DIVE_MOST_S).contains(&seconds) {
        return Err(format!("dive {seconds}: want 0 to {DIVE_MOST_S} s"));
    }
    Ok(Step::Dive((seconds * 1000.0) as u64))
}

/// Where `room nearest` looks if the file does not say, and the farthest it may.
const ROOM_M: f32 = 20.0;
const ROOM_MOST_M: f32 = 30.0;

fn room(rest: &[&str]) -> Result<Step, String> {
    let within = match rest {
        [] => return Ok(Step::Room(None)),
        ["nearest"] => ROOM_M,
        ["nearest", within] => number(within, "metres")?,
        _ => return Err("`room` takes nothing or nearest [WITHIN]".to_owned()),
    };
    if !(1.0..=ROOM_MOST_M).contains(&within) {
        return Err(format!("room nearest {within}: want 1 to {ROOM_MOST_M} m"));
    }
    Ok(Step::Room(Some(within)))
}

fn shot(name: &str) -> Result<Step, String> {
    let good = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.');
    if name.is_empty() || name.starts_with('.') || !name.bytes().all(good) {
        return Err(format!("shot `{name}`: a name is letters, digits, `_`, `-` and `.`, not first"));
    }
    Ok(Step::Shot(name.to_owned()))
}

fn weather(name: &str) -> Result<Step, String> {
    let known = WEATHERS.iter().find(|w| w.eq_ignore_ascii_case(name));
    known.map(|w| Step::Weather(w)).ok_or_else(|| format!("weather `{name}` is none of the title's: {}", WEATHERS.join(", ")))
}

fn switch(rest: &[&str], verb: &str, on: &str, off: &str, bare: bool) -> Result<bool, String> {
    match rest {
        [] if bare => Ok(true),
        [word] if *word == on => Ok(true),
        [word] if *word == off => Ok(false),
        _ => Err(format!("`{verb}` takes {on} or {off}")),
    }
}

fn step(verb: &str, rest: &[&str]) -> Result<Step, String> {
    let one = |what: &str| match rest {
        [word] => Ok(*word),
        _ => Err(format!("`{verb}` takes {what}, got {} words", rest.len())),
    };
    match verb {
        "go" => place(rest).map(Step::Go),
        "clock" => clock(one("H:MM")?),
        "weather" => weather(one("a weather's name")?),
        "wait" => wait(one("SECONDS")?),
        "shot" => shot(one("NAME")?),
        "freeze" => switch(rest, verb, "on", "off", true).map(Step::Freeze),
        "empty" => switch(rest, verb, "on", "off", true).map(Step::Empty),
        "population" => switch(rest, verb, "on", "off", false).map(Step::Population),
        "player" => switch(rest, verb, "hide", "show", false).map(Step::HidePlayer),
        "fire" => fire(rest),
        "dive" => dive(rest),
        "room" => room(rest),
        "face" => switch(rest, verb, "front", "back", true).map(Step::Face),
        "record" => switch(rest, verb, "start", "stop", false).map(Step::Record),
        "load" | "reset" | "exit" if !rest.is_empty() => Err(format!("`{verb}` takes nothing")),
        "load" => Ok(Step::Load),
        "reset" => Ok(Step::Reset),
        "exit" => Ok(Step::Exit),
        _ => Err(format!(
            "`{verb}` is not a step: go, load, room, clock, weather, wait, shot, freeze, empty, population, player, face, fire, dive, reset, record or exit"
        )),
    }
}

/// What the steps so far leave open, so a file that cannot run to its end is refused at its line.
#[derive(Default)]
struct Order {
    shots: HashSet<String>,
    recording: bool,
    frozen: bool,
    ended: bool,
}

impl Order {
    fn take(&mut self, step: &Step) -> Result<(), String> {
        if self.ended {
            return Err("a step after `exit` never runs".to_owned());
        }
        match step {
            // Case apart too: two names one letter case apart are one file on Windows.
            Step::Shot(name) if !self.shots.insert(name.to_ascii_lowercase()) => {
                return Err(format!("a second shot named `{name}`"));
            }
            Step::Record(on) if *on == self.recording => {
                return Err(if *on { "already recording" } else { "nothing is being recorded" }.to_owned());
            }
            Step::Record(on) => self.recording = *on,
            Step::Freeze(on) => self.frozen = *on,
            Step::Fire(_) if self.frozen => return Err("`fire` while time stands still never burns: `freeze off` first".to_owned()),
            Step::Dive(_) if self.frozen => return Err("`dive` while time stands still never ends: `freeze off` first".to_owned()),
            Step::Exit if self.recording => return Err("`exit` while recording: `record stop` first".to_owned()),
            Step::Exit => self.ended = true,
            _ => {}
        }
        Ok(())
    }
}

/// The steps of a scene, or the first bad line (from 1) and what is wrong.
pub(super) fn parse(text: &str) -> Result<Vec<Step>, String> {
    let (mut steps, mut order) = (Vec::new(), Order::default());
    for (i, line) in text.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let words: Vec<&str> = line.split('#').next().unwrap_or_default().split_whitespace().collect();
        let Some((verb, rest)) = words.split_first() else { continue };
        let taken = step(verb, rest).and_then(|step| order.take(&step).map(|()| step));
        steps.push(taken.map_err(|why| format!("line {}: {why}", i + 1))?);
    }
    if steps.is_empty() {
        return Err("no steps".to_owned());
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_step_is_read() {
        let text = "\u{FEFF}# a comment\r\n\r\ngo dock 1 2 3.5 -  # trailing\nGO_IGNORED".replace("\nGO_IGNORED", "")
            + "\ngo pier 1 2 3 90\ngo deck 4 5 6\nclock 9\nclock 21:30\nload\nwait 0.25\nweather AM_Fog\nshot dock.1\nfreeze\nfreeze off\nempty\nempty off"
            + "\npopulation off\npopulation on\nplayer hide\nplayer show\nface\nface front\nface back\nfire ground 4\nfire ground 3.5 -2\nfire car\nfire car 8\nfire molotov 5 -1\nfire plant\nroom\nroom nearest\nroom nearest 8\ndive\ndive 2.5\nreset\nrecord start\nrecord stop\nexit\n";
        let go = |name: &str, at, heading| Step::Go(Place { name: name.into(), at, heading });
        assert_eq!(
            parse(&text).unwrap(),
            [
                go("dock", [1.0, 2.0, 3.5], 0.0),
                go("pier", [1.0, 2.0, 3.0], 90.0),
                go("deck", [4.0, 5.0, 6.0], 0.0),
                Step::Clock(9, 0),
                Step::Clock(21, 30),
                Step::Load,
                Step::Wait(250),
                Step::Weather("am_fog"),
                Step::Shot("dock.1".into()),
                Step::Freeze(true),
                Step::Freeze(false),
                Step::Empty(true),
                Step::Empty(false),
                Step::Population(false),
                Step::Population(true),
                Step::HidePlayer(true),
                Step::HidePlayer(false),
                Step::Face(true),
                Step::Face(true),
                Step::Face(false),
                Step::Fire(Fire::Ground { ahead: 4.0, right: 0.0 }),
                Step::Fire(Fire::Ground { ahead: 3.5, right: -2.0 }),
                Step::Fire(Fire::Car { within: 15.0 }),
                Step::Fire(Fire::Car { within: 8.0 }),
                Step::Fire(Fire::Molotov { ahead: 5.0, right: -1.0 }),
                Step::Fire(Fire::Plant { within: 15.0 }),
                Step::Room(None),
                Step::Room(Some(20.0)),
                Step::Room(Some(8.0)),
                Step::Dive(1_000),
                Step::Dive(2_500),
                Step::Reset,
                Step::Record(true),
                Step::Record(false),
                Step::Exit,
            ]
        );
    }

    #[test]
    fn a_bad_line_is_refused_by_its_number() {
        let refused = [
            ("go 1 2 3", 1, "NAME X Y Z"),
            ("go a 1 2 north", 1, "z `north`"),
            ("go a 1 2 NaN", 1, "z `NaN`"),
            ("go a 1 2 3 4 5", 1, "6 words"),
            ("clock 6:00\nclock 24:00", 2, "24:00"),
            ("clock 6:60", 1, "6:60"),
            ("wait -1", 1, "0 to 3600"),
            ("wait soon", 1, "soon"),
            ("face left", 1, "front or back"),
            ("weather am_snow", 1, "am_sunny"),
            ("fire", 1, "ground AHEAD [RIGHT] or car"),
            ("fire bush", 1, "ground AHEAD [RIGHT] or car"),
            ("fire ground", 1, "ground AHEAD [RIGHT] or car"),
            ("fire ground 3 1 2", 1, "ground AHEAD [RIGHT] or car"),
            ("fire plant 5 5", 1, "or plant [WITHIN]"),
            ("fire molotov", 1, "molotov AHEAD [RIGHT]"),
            ("fire molotov 1", 1, "2 to 30 m"),
            ("fire car 5 5", 1, "ground AHEAD [RIGHT] or car"),
            ("fire ground near", 1, "metres ahead `near`"),
            ("fire ground 3 NaN", 1, "metres to the right `NaN`"),
            ("fire ground 1.9", 1, "2 to 30 m"),
            ("fire ground 1 -1", 1, "2 to 30 m"),
            ("fire ground 30 1", 1, "2 to 30 m"),
            ("fire car 31", 1, "2 to 30 m"),
            ("fire car -5", 1, "2 to 30 m"),
            ("room next", 1, "nearest [WITHIN]"),
            ("room nearest 31", 1, "1 to 30 m"),
            ("room nearest 0", 1, "1 to 30 m"),
            ("dive 1 2", 1, "`dive` takes [SECONDS]"),
            ("dive deep", 1, "seconds `deep`"),
            ("dive 11", 1, "0 to 10 s"),
            ("dive -1", 1, "0 to 10 s"),
            ("freeze\ndive", 2, "`freeze off` first"),
            ("freeze\nfire car", 2, "`freeze off` first"),
            ("shot ../escape", 1, "a name is"),
            ("shot a/b", 1, "a name is"),
            ("shot", 1, "NAME"),
            ("shot a\n\nshot A", 3, "second shot"),
            ("jump 3", 1, "not a step"),
            ("freeze now", 1, "on or off"),
            ("population", 1, "on or off"),
            ("player", 1, "hide or show"),
            ("record", 1, "start or stop"),
            ("record stop", 1, "nothing is being recorded"),
            ("record start\nrecord start", 2, "already recording"),
            ("record start\nexit", 2, "record stop"),
            ("exit\nwait 1", 2, "after `exit`"),
            ("exit now", 1, "takes nothing"),
            ("load 5", 1, "takes nothing"),
            ("reset now", 1, "takes nothing"),
        ];
        for (text, line, what) in refused {
            let why = parse(text).expect_err(text);
            assert!(why.starts_with(&format!("line {line}: ")) && why.contains(what), "{text:?}: {why}");
        }
        assert_eq!(parse("# only a comment\n").unwrap_err(), "no steps");
    }
}
