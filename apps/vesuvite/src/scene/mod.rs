//! Scene scripts: `vesuvite run --scene FILE` takes the title from its menu to a set place, time and
//! weather, records and photographs it, and can end the game, with nobody at the controls.
//!
//! The idea, the way into the title's scripts and most of the steps are ported from PengVIn
//! (<https://git.pengvin.dev/pengvin/pengvin>, GPL-3.0), whose files each module names. Without `--scene`
//! nothing here is read, hooked or run.

mod addresses;
mod camera;
mod dive;
mod fire;
mod fly;
mod go;
mod hold;
mod hook;
mod room;
mod route;
mod runner;
mod script;
mod street;
mod world;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context as _, Result, ensure};
use vesuvite_hle::scene_save::{Profile, Start};

use script::Step;

pub(crate) use hook::install;

/// Which save a scene starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum SceneSave {
    /// The copy made by the first scene run.
    Pinned,
    /// A new copy of the newest save, which replaces the pinned one.
    Fresh,
}

/// A scene that can run: its file is read and its save is in place.
pub(crate) struct Scene {
    name: String,
    steps: Vec<Step>,
    script_hash: String,
    profile: Profile,
    /// Where this run's pictures go.
    shots: PathBuf,
}

/// The run's private folder, for [`clean_up`].
static PRIVATE: OnceLock<PathBuf> = OnceLock::new();

/// What `vesuvite run` was asked to run.
pub(crate) enum Asked {
    /// `--scene FILE`.
    Script(PathBuf),
    /// `--flight [ROUTE]`: the built-in route's name or a file.
    Flight(String),
}

/// The built-in route's name.
pub(crate) const STREETS: &str = "streets";

impl Asked {
    pub(crate) fn from_args(scene: Option<PathBuf>, flight: Option<String>) -> Option<Self> {
        scene.map(Self::Script).or(flight.map(Self::Flight))
    }

    /// Its name, its text and its steps.
    fn read(&self) -> Result<(String, String, Vec<Step>)> {
        let named = |file: &Path, what: &str| -> Result<(String, String)> {
            let text = std::fs::read_to_string(file).with_context(|| format!("{what} {}", file.display()))?;
            Ok((file.file_stem().map_or_else(|| what.to_owned(), |n| n.to_string_lossy().into_owned()), text))
        };
        match self {
            Self::Script(file) => {
                let (name, text) = named(file, "scene")?;
                let steps = script::parse(&text).map_err(|why| anyhow::anyhow!("scene {}: {why}", file.display()))?;
                Ok((name, text, steps))
            }
            Self::Flight(route) => {
                let (name, text) = match route.as_str() {
                    STREETS => (STREETS.to_owned(), route::STREETS.to_owned()),
                    file => named(Path::new(file), "route")?,
                };
                let areas = route::parse(&text).map_err(|why| anyhow::anyhow!("route {route}: {why}"))?;
                Ok((format!("flight-{name}"), text, flight(areas)?))
            }
        }
    }
}

/// Reads what is to run and says what is wrong with it.
pub(crate) fn check(scene: Option<PathBuf>, flight: Option<String>) -> Result<()> {
    Asked::from_args(scene, flight).map_or(Ok(()), |asked| asked.read().map(|_| ()))
}

/// A flight as a scene's steps: the player to the first area, the recording, the route, its page, the end.
fn flight(areas: Vec<route::Area>) -> Result<Vec<Step>> {
    let first = &areas[0];
    let at = first.player.context("the route's first area has no player")?;
    let place = script::Place { name: first.name.clone(), at, heading: 0.0 };
    Ok(vec![
        Step::Weather("am_sunny"),
        Step::Clock(fly::CLOCK.0, fly::CLOCK.1),
        Step::HidePlayer(true),
        Step::Go(place),
        Step::Record(true),
        Step::Fly(script::Route(areas)),
        Step::Record(false),
        Step::Summary,
        Step::Exit,
    ])
}

/// Reads what is to run and prepares its save; any fault ends the start here, before the title is even loaded.
pub(crate) fn prepare(asked: &Asked, save: SceneSave, title_id: u32, recording: bool) -> Result<Scene> {
    let owner = vesuvite_core::Config::load()?.data_subdir(&format!("{title_id:08X}"))?;
    let scene = prepare_in(&owner, asked, save, recording)?;
    let _ = PRIVATE.set(scene.profile.dir().to_owned());
    scene.announce();
    Ok(scene)
}

fn prepare_in(owner: &Path, asked: &Asked, save: SceneSave, recording: bool) -> Result<Scene> {
    let (name, text, steps) = asked.read()?;
    let records = steps.iter().any(|s| matches!(s, Step::Record(_)));
    ensure!(!(records && recording), "{name} records by itself; leave out --veprof (or VSV_VEPROF)");
    let start = match save {
        SceneSave::Pinned => Start::Pinned,
        SceneSave::Fresh => Start::Fresh,
    };
    let profile = Profile::prepare(owner, start).context("scene: preparing its save")?;
    let shots = owner.join("scene").join("shots").join(format!("{name}-{}", unix_seconds()));
    if steps.iter().any(|s| matches!(s, Step::Shot(_))) {
        std::fs::create_dir_all(&shots).with_context(|| format!("creating {}", shots.display()))?;
    }
    Ok(Scene { name, steps, script_hash: blake3::hash(text.as_bytes()).to_hex()[..16].to_owned(), profile, shots })
}

/// The running program's own hash, short.
fn build_hash() -> String {
    let read = std::env::current_exe().and_then(std::fs::read);
    read.map_or_else(
        |e| {
            tracing::warn!(%e, "scene: the program could not be read to name its build");
            "unknown".to_owned()
        },
        |bytes| blake3::hash(&bytes).to_hex()[..16].to_owned(),
    )
}

fn unix_seconds() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Seconds since 1970 as `YYYY-MM-DD HH:MM` UTC.
fn date(seconds: u64) -> String {
    let (days, rest) = ((seconds / 86_400) as i64, seconds % 86_400);
    // Days to a civil date, after Howard Hinnant's `civil_from_days`.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {:02}:{:02} UTC", rest / 3_600, rest % 3_600 / 60)
}

const NOT_SAVED: &str = "progress in this session is NOT saved";

impl Scene {
    fn announce(&self) {
        let pin = &self.profile.pin;
        println!("scene          {} ({} steps, script {})", self.name, self.steps.len(), self.script_hash);
        println!(
            "scene save     {} of the save of {}, {}",
            if self.profile.made_now { "new pinned copy" } else { "pinned copy" },
            date(pin.saved),
            &pin.hash[..16]
        );
        println!("scene          {NOT_SAVED}: it plays on a throw-away copy, your own save is only read");
        tracing::info!(scene = %self.name, script = %self.script_hash, save = %pin.hash, saved = %date(pin.saved), private = %self.profile.dir().display(), "scene: prepared");
    }

    /// The storage folder the title is given in place of the owner's.
    pub(crate) fn storage(&self) -> PathBuf {
        self.profile.storage()
    }

    /// What a recording's header says of the scene, so two can be seen to share their start.
    pub(crate) fn header(&self) -> [(String, String); 5] {
        [
            ("scene", self.name.clone()),
            ("scene_script", self.script_hash.clone()),
            ("scene_save", self.profile.pin.hash.clone()),
            ("scene_save_date", date(self.profile.pin.saved)),
            // Tells two builds of one commit apart.
            ("scene_build", build_hash()),
        ]
        .map(|(key, value)| (key.to_owned(), value))
    }
}

/// Removes the run's private folder as the process ends; one left by a crash goes at the next scene's start.
pub(crate) fn clean_up() {
    if let Some(dir) = PRIVATE.get()
        && let Err(e) = std::fs::remove_dir_all(dir)
    {
        tracing::warn!(dir = %dir.display(), %e, "scene: its private folder is not removed; the next scene run removes it");
    }
}

#[cfg(test)]
mod tests;
