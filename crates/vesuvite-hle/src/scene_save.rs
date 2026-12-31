//! The save a scene run plays on: never the owner's own.
//!
//! The first scene run copies the owner's newest state (`saves` and `storage`) to `scene/pinned`;
//! every run then starts from a throw-away copy of that, so scenes stay comparable for months. The
//! title, the save API and the settings menu learn only the throw-away folder's path; the owner's
//! folders are opened for reading alone, and copied, never linked.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail, ensure};

/// What is pinned: game saves and the title's persistent local storage.
const PINNED: [&str; 2] = ["saves", "storage"];
/// The layer's settings: always the owner's current ones, copied for each run.
const SETTINGS: [&str; 2] = ["settings.ini", "menu_style.ini"];
const PIN: &str = "pin.txt";
const LOCK: &str = "lock";

/// Which save a scene starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// The copy made by the first scene run.
    Pinned,
    /// A new copy of the newest save, which replaces the pinned one.
    Fresh,
}

/// The pinned state: what it is, and when the save in it was made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pin {
    pub hash: String,
    /// Seconds since 1970 of its newest file.
    pub saved: u64,
}

impl Pin {
    fn write(&self, at: &Path) -> Result<()> {
        std::fs::write(at, format!("hash={}\nsaved={}\n", self.hash, self.saved)).with_context(|| format!("writing {}", at.display()))
    }

    fn read(at: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(at).with_context(|| format!("reading {}", at.display()))?;
        let get = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('='));
        let (Some(hash), Some(Ok(saved))) = (get("hash"), get("saved").map(str::parse)) else {
            bail!("{} is not a pinned save's; replace it with --scene-save fresh", at.display());
        };
        Ok(Self { hash: hash.to_owned(), saved })
    }
}

/// One run's own folder, laid out as the owner's.
#[derive(Debug)]
pub struct Profile {
    dir: PathBuf,
    pub pin: Pin,
    /// Whether the pinned copy was made by this run.
    pub made_now: bool,
    /// Held while the run lives, so another run knows the folder is in use.
    _lock: File,
}

impl Profile {
    /// Makes the run's folder from the pinned copy. `owner` is the title's folder under the data directory.
    pub fn prepare(owner: &Path, save: Start) -> Result<Self> {
        let scene = owner.join("scene");
        std::fs::create_dir_all(&scene).with_context(|| format!("creating {}", scene.display()))?;
        let _preparing = lock(&scene.join(LOCK)).context("another scene run is being prepared")?;
        remove_ended(&scene)?;
        let pinned = scene.join("pinned");
        let made_now = save == Start::Fresh || !pinned.join(PIN).is_file();
        if made_now {
            pin(owner, &scene, &pinned)?;
        }
        let dir = scene.join(format!("run-{}", std::process::id()));
        std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let _lock = lock(&dir.join(LOCK))?;
        for name in PINNED {
            apart(&owner.join(name), &dir)?;
        }
        let want = Pin::read(&pinned.join(PIN))?;
        let copied = copy_all(&pinned, &dir)?;
        ensure!(
            copied.hash == want.hash,
            "the pinned save in {} is not as it was made ({} instead of {}); replace it with --scene-save fresh",
            pinned.display(),
            copied.hash,
            want.hash
        );
        for name in SETTINGS {
            let from = owner.join(name);
            if from.is_file() {
                copy_file(&from, &dir.join(name))?;
            }
        }
        Ok(Self { dir, pin: want, made_now, _lock })
    }

    /// Persistent local storage; the saves and settings lie beside it, as in the owner's folder.
    pub fn storage(&self) -> PathBuf {
        self.dir.join("storage")
    }

    /// The run's folder, to be removed after it.
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

/// Refuses a private folder that is, holds or lies in one of the owner's, whatever links lead there.
pub fn apart(owner: &Path, private: &Path) -> Result<()> {
    let (theirs, ours) = (resolve(owner)?, resolve(private)?);
    ensure!(
        !ours.starts_with(&theirs) && !theirs.starts_with(&ours),
        "the private folder {} is not apart from {}; nothing was started",
        ours.display(),
        theirs.display()
    );
    Ok(())
}

/// Where a path leads, also one that is not there yet: links are followed as far as it exists.
fn resolve(path: &Path) -> Result<PathBuf> {
    let path = std::path::absolute(path).with_context(|| format!("resolving {}", path.display()))?;
    let mut there = path.as_path();
    loop {
        match std::fs::canonicalize(there) {
            Ok(real) => {
                let rest = path.strip_prefix(there).context("a path without its own beginning")?;
                ensure!(!rest.components().any(|c| c == std::path::Component::ParentDir), "{}: `..` in a folder that is not there", path.display());
                return Ok(if rest.as_os_str().is_empty() { real } else { real.join(rest) });
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !there.is_symlink() => {
                there = there.parent().with_context(|| format!("resolving {}", path.display()))?;
            }
            Err(e) => return Err(e).with_context(|| format!("resolving {}", there.display())),
        }
    }
}

fn lock(path: &Path) -> Result<File> {
    let file = File::options().create(true).truncate(false).write(true).open(path).with_context(|| format!("opening {}", path.display()))?;
    file.try_lock().with_context(|| format!("{} is locked", path.display()))?;
    Ok(file)
}

/// Removes the folders of runs that have ended (their lock is free).
fn remove_ended(scene: &Path) -> Result<()> {
    for entry in std::fs::read_dir(scene).with_context(|| format!("listing {}", scene.display()))? {
        let entry = entry?;
        let is_run = entry.file_name().to_str().and_then(|n| n.strip_prefix("run-")).is_some_and(|n| n.parse::<u32>().is_ok());
        if !is_run || !entry.file_type()?.is_dir() {
            continue;
        }
        let dir = entry.path();
        if let Ok(free) = lock(&dir.join(LOCK)) {
            drop(free);
            std::fs::remove_dir_all(&dir).with_context(|| format!("removing an ended run's {}", dir.display()))?;
        }
    }
    Ok(())
}

fn pin(owner: &Path, scene: &Path, pinned: &Path) -> Result<()> {
    let (new, old) = (scene.join("pinned.new"), scene.join("pinned.old"));
    for leftover in [&new, &old] {
        if leftover.try_exists()? {
            std::fs::remove_dir_all(leftover).with_context(|| format!("removing {}", leftover.display()))?;
        }
    }
    std::fs::create_dir(&new).with_context(|| format!("creating {}", new.display()))?;
    for name in PINNED {
        apart(&owner.join(name), &new)?;
    }
    let copied = copy_all(owner, &new).context("copying the save (is the game running? close it and try again)")?;
    ensure!(
        copied.saves > 0,
        "there is no save in {} to start a scene from: play once until the game has saved",
        owner.join("saves").display()
    );
    let saved = copied.newest.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    Pin { hash: copied.hash, saved }.write(&new.join(PIN))?;
    if pinned.try_exists()? {
        std::fs::rename(pinned, &old).with_context(|| format!("replacing {}", pinned.display()))?;
    }
    std::fs::rename(&new, pinned).with_context(|| format!("placing {}", pinned.display()))?;
    if old.try_exists()? {
        std::fs::remove_dir_all(&old).with_context(|| format!("removing {}", old.display()))?;
    }
    Ok(())
}

struct Copied {
    hash: String,
    /// Files copied from `saves`.
    saves: usize,
    newest: SystemTime,
}

/// Copies the pinned folders of `from` to `to` and hashes every name and byte on the way.
fn copy_all(from: &Path, to: &Path) -> Result<Copied> {
    let mut hash = blake3::Hasher::new();
    let (mut saves, mut newest) = (0, UNIX_EPOCH);
    for name in PINNED {
        std::fs::create_dir(to.join(name)).with_context(|| format!("creating {}", to.join(name).display()))?;
        let mut files = Vec::new();
        list(&from.join(name), name, &mut files)?;
        files.sort();
        saves += if name == "saves" { files.len() } else { 0 };
        for file in files {
            let target = to.join(&file);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
            }
            newest = newest.max(copy_file(&from.join(&file), &target)?);
            // The copy is hashed, not the source: what is checked is what the run plays on.
            let bytes = std::fs::read(&target).with_context(|| format!("reading {}", target.display()))?;
            for part in [file.as_bytes(), &bytes] {
                hash.update(&(part.len() as u64).to_le_bytes());
                hash.update(part);
            }
        }
    }
    Ok(Copied { hash: hash.finalize().to_hex().to_string(), saves, newest })
}

/// The files under `dir`, each as a path with `/` from `prefix`; none if there is no such folder.
fn list(dir: &Path, prefix: &str, out: &mut Vec<String>) -> Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        r => r.with_context(|| format!("listing {}", dir.display()))?,
    };
    for entry in entries {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).with_context(|| format!("{}: not a name in Unicode", path.display()))?;
        let name = format!("{prefix}/{name}");
        let kind = std::fs::metadata(&path).with_context(|| format!("looking at {}", path.display()))?;
        if kind.is_dir() {
            list(&path, &name, out)?;
        } else {
            ensure!(kind.is_file(), "{} is neither a file nor a folder", path.display());
            out.push(name);
        }
    }
    Ok(())
}

/// Copies one file with its time (the title is told when each save was made), and gives that time.
fn copy_file(from: &Path, to: &Path) -> Result<SystemTime> {
    let copy = || -> std::io::Result<SystemTime> {
        let mut source = File::open(from)?;
        let made = source.metadata()?.modified()?;
        let mut target = File::options().write(true).create_new(true).open(to)?;
        std::io::copy(&mut source, &mut target)?;
        target.set_modified(made)?;
        Ok(made)
    };
    copy().with_context(|| format!("copying {} to {}", from.display(), to.display()))
}

#[cfg(test)]
pub(crate) mod tests;
