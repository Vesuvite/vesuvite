//! `vesuvite run --headless`: a scene or flight without a window, on a private copy of the shader cache.
//!
//! The copy lies beside the cache's own folder and shares its data (a reflink a file), so it takes little room and
//! writing one never changes the other. Each run brings it up to date: what the original changed since the last
//! copy replaces the copy's, and what only the copy has (shaders a headless run compiled) stays.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;

use anyhow::{Context as _, Result, bail, ensure};
use vesuvite_core::Config;

/// Another place for the private copy.
const CACHE_ENV: &str = "VSV_HEADLESS_CACHE";
const PIPELINES_ENV: &str = "VSV_PIPELINE_CACHE_DIR";
/// Beside the copy: what a run writes that is no save (the title's `T:`, faults.log and crashes.log).
const DATA: &str = "data";
/// Beside the copy: each file as it was in the original when it was copied.
const COPIED: &str = "copied.txt";
const LOCK: &str = "lock";
const PART: &str = "headless-part";

/// Held as long as the process lives: one headless run at a time has the copy.
static HELD: OnceLock<File> = OnceLock::new();
/// The headless run's own data folder; empty in any other run.
static OWN_DATA: OnceLock<PathBuf> = OnceLock::new();

/// Whether this is a `--headless` run on its private copy.
pub(crate) fn is_on() -> bool {
    OWN_DATA.get().is_some()
}

/// The configuration for the files a run writes beside the saves: a headless run has its own folder for them.
pub(crate) fn own_data(cfg: &Config) -> Config {
    let mut cfg = cfg.clone();
    if let Some(own) = OWN_DATA.get() {
        cfg.data_dir.clone_from(own);
    }
    cfg
}

/// Checks that a headless run may start, brings its cache up to date and points this process at it.
/// To be called before any thread and before the first read of the environment's folders.
pub(crate) fn prepare() -> Result<()> {
    let set = |key: &str| std::env::var_os(key).is_some_and(|v| !v.is_empty());
    if let Some(pid) = running_game()? {
        bail!("a game is running (vesuvite, process {pid}); a headless run would share the card with it. Close it first");
    }
    ensure!(
        set("DISPLAY"),
        "DISPLAY is not set: no window will open, but NVIDIA's driver finds its shader cache by it. Run this from a desktop session"
    );
    ensure!(!set(PIPELINES_ENV), "{PIPELINES_ENV} is set: a headless run has its own pipelines, copied from the cache's folder. Unset it");
    let cfg = Config::load()?;
    let cache = cfg.cache_dir.clone();
    let private = std::env::var_os(CACHE_ENV).filter(|v| !v.is_empty()).map_or_else(|| beside(&cache), |v| Ok(std::path::absolute(v)?))?;
    let root = private.parent().context("the private cache needs a folder to lie in")?;
    let data = apart_from_the_owners(&cfg, &private, root)?;
    std::fs::create_dir_all(&private).with_context(|| format!("creating {}", private.display()))?;
    let held = File::options().create(true).truncate(false).write(true).open(root.join(LOCK)).with_context(|| format!("opening {}", root.join(LOCK).display()))?;
    held.try_lock().with_context(|| format!("another headless run has {}", private.display()))?;
    let _ = HELD.set(held);
    println!("headless       bringing {} up to date (the first time takes a few minutes)", private.display());
    let own = own_files(&private, reflink)?;
    if own > 0 {
        println!("headless       {own} files of the copy were links to others and are now its own");
    }
    let done = update(&cache, &private, &root.join(COPIED), reflink)?;
    println!("headless       {} files, {} copied anew, {} gone", done.files, done.copied, done.removed);
    for key in ["WAYLAND_DISPLAY", "WAYLAND_SOCKET"] {
        // SAFETY: main has only parsed arguments, before any thread exists.
        unsafe { std::env::remove_var(key) };
    }
    println!("headless       temporary files, faults.log and crashes.log go into {}", data.display());
    let _ = OWN_DATA.set(data);
    let set = [
        ("VSV_HEADLESS", "1".into()),
        ("VSV_CACHE_DIR", private.clone().into_os_string()),
        ("__GL_SHADER_DISK_CACHE_PATH", private.join("gl-shader-cache").into_os_string()),
    ];
    for (key, value) in set {
        // SAFETY: as above.
        unsafe { std::env::set_var(key, value) };
    }
    Ok(())
}

/// `~/.cache/vesuvite` (or `~/.cache/vesuvite/cache`) has its private copy at
/// `~/.cache/vesuvite-headless/cache`, with `data`, `lock` and `copied.txt` beside it
/// under `~/.cache/vesuvite-headless`.
fn beside(cache: &Path) -> Result<PathBuf> {
    let split = || {
        let (name, parent) = (cache.file_name()?, cache.parent()?);
        if name == "cache" {
            let mut folder = parent.file_name()?.to_owned();
            folder.push("-headless");
            Some(parent.with_file_name(folder).join(name))
        } else if !parent.as_os_str().is_empty() {
            let mut folder = name.to_owned();
            folder.push("-headless");
            Some(parent.join(folder).join("cache"))
        } else {
            None
        }
    };
    split().with_context(|| format!("no place beside {} for a private copy; name one with {CACHE_ENV}", cache.display()))
}

/// The run's data folder, once neither it nor the copy leads into the owner's cache or saves. Creates nothing.
fn apart_from_the_owners(owner: &Config, private: &Path, root: &Path) -> Result<PathBuf> {
    let data = root.join(DATA);
    for theirs in [&owner.cache_dir, &owner.data_dir] {
        for ours in [root, private, &data] {
            vesuvite_hle::scene_save::apart(theirs, ours).with_context(|| format!("{CACHE_ENV} needs a folder away from the cache and the saves"))?;
        }
    }
    Ok(data)
}

/// The process of a running game, this one apart.
fn running_game() -> Result<Option<u32>> {
    let own = std::process::id();
    for entry in std::fs::read_dir("/proc").context("listing the running programs")? {
        let entry = entry?;
        let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse::<u32>().ok()).filter(|&p| p != own) else { continue };
        // A process may end while it is looked at.
        if is_game(&std::fs::read(entry.path().join("cmdline")).unwrap_or_default()) {
            return Ok(Some(pid));
        }
    }
    Ok(None)
}

/// By the program's own name: the main thread's, which `comm` holds, changes while vesuvite runs.
fn is_game(cmdline: &[u8]) -> bool {
    let mut args = cmdline.split(|&b| b == 0);
    let program = args.next().and_then(|a| a.rsplit(|&b| b == b'/' || b == b'\\').next()).unwrap_or_default();
    (program == b"vesuvite" || program.eq_ignore_ascii_case(b"vesuvite.exe")) && args.any(|arg| arg == b"run")
}

/// A file as the original had it: size and time.
type Seen = (u64, u128);

#[derive(Debug, Default, PartialEq, Eq)]
struct Done {
    files: usize,
    copied: usize,
    removed: usize,
}

type Clone = fn(&File, &File) -> io::Result<()>;

/// Gives every file of the copy that is a link its own data, so that a run never writes into the file it leads to (a
/// copy made with `cp -al` would be the owner's cache itself). A folder that is a link stops the run.
#[cfg(unix)]
fn own_files(copy_root: &Path, clone: Clone) -> Result<usize> {
    use std::os::unix::fs::MetadataExt as _;
    let (mut own, mut folders) = (0, vec![copy_root.to_owned()]);
    while let Some(folder) = folders.pop() {
        // The whole list first: the loop makes files in the folder.
        let list = || std::fs::read_dir(&folder)?.collect::<io::Result<Vec<_>>>();
        for entry in list().with_context(|| format!("listing {}", folder.display()))? {
            let (at, kind) = (entry.path(), entry.file_type()?);
            if kind.is_dir() {
                folders.push(at);
                continue;
            }
            // Left by an interrupted copy; copying the file it was for has replaced it, if that came first.
            if at.extension().is_some_and(|e| e == PART) {
                match std::fs::remove_file(&at) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e).with_context(|| format!("removing {}", at.display())),
                    _ => continue,
                }
            }
            if kind.is_symlink() {
                let leads_to = std::fs::metadata(&at).with_context(|| format!("{} is a link to nothing; remove it", at.display()))?;
                ensure!(!leads_to.is_dir(), "{} is a link to a folder: a headless run would write there. Remove it", at.display());
            }
            if kind.is_symlink() || (kind.is_file() && entry.metadata()?.nlink() > 1) {
                copy(&at, &at, clone)?;
                own += 1;
            }
        }
    }
    Ok(own)
}

#[cfg(not(unix))]
fn own_files(_: &Path, _: Clone) -> Result<usize> {
    Ok(0)
}

/// Makes `to` hold every file of `from` as it is now; `copied` lists what the last update found.
fn update(from: &Path, to: &Path, copied: &Path, clone: Clone) -> Result<Done> {
    let mut before = read_list(copied)?;
    let mut done = Done::default();
    let mut list = String::new();
    let mut folders = vec![String::new()];
    while let Some(folder) = folders.pop() {
        std::fs::create_dir_all(to.join(&folder)).with_context(|| format!("creating {}", to.join(&folder).display()))?;
        let at = from.join(&folder);
        for entry in std::fs::read_dir(&at).with_context(|| format!("listing {}", at.display()))? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_str().with_context(|| format!("{}: not a name in Unicode", entry.path().display()))?;
            let path = if folder.is_empty() { name.to_owned() } else { format!("{folder}/{name}") };
            let meta = std::fs::metadata(entry.path()).with_context(|| format!("looking at {}", entry.path().display()))?;
            if meta.is_dir() {
                folders.push(path);
                continue;
            }
            // Sockets and the like are nobody's cache.
            if !meta.is_file() {
                continue;
            }
            let seen = seen(&meta)?;
            let target = to.join(&path);
            let known = before.remove(&path);
            let there = std::fs::metadata(&target).ok();
            // Unlisted but alike: a copy somebody made with the times kept.
            let current = there.is_some_and(|t| known == Some(seen) || (known.is_none() && self::seen(&t).is_ok_and(|t| t == seen)));
            if !current {
                copy(&entry.path(), &target, clone)?;
                done.copied += 1;
            }
            done.files += 1;
            list.push_str(&format!("{} {} {path}\n", seen.0, seen.1));
        }
    }
    for path in before.keys() {
        match std::fs::remove_file(to.join(path)) {
            Ok(()) => done.removed += 1,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("removing {}", to.join(path).display())),
        }
    }
    let part = copied.with_extension("part");
    let write = || -> io::Result<()> {
        File::create(&part)?.write_all(list.as_bytes())?;
        std::fs::rename(&part, copied)
    };
    write().with_context(|| format!("writing {}", copied.display()))?;
    Ok(done)
}

fn seen(meta: &std::fs::Metadata) -> Result<Seen> {
    Ok((meta.len(), meta.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos()))
}

/// The list of the last update; none before the first, or if that did not finish.
fn read_list(at: &Path) -> Result<HashMap<String, Seen>> {
    let text = match std::fs::read_to_string(at) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(HashMap::new()),
        r => r.with_context(|| format!("reading {}", at.display()))?,
    };
    let entry = |line: &str| {
        let mut words = line.splitn(3, ' ');
        let seen = (words.next()?.parse().ok()?, words.next()?.parse().ok()?);
        Some((words.next()?.to_owned(), seen))
    };
    text.lines().map(|l| entry(l).with_context(|| format!("{}: not a line of it: {l}; remove the file", at.display()))).collect()
}

/// Through a new file and a rename, so an interrupted copy never stands as a whole one.
fn copy(from: &Path, to: &Path, clone: Clone) -> Result<()> {
    let mut part = to.as_os_str().to_owned();
    part.push(".");
    part.push(PART);
    let part = PathBuf::from(part);
    let made = || -> io::Result<()> {
        let source = File::open(from)?;
        // One left by an interrupted copy; new, so that no link is ever written through.
        match std::fs::remove_file(&part) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        let target = File::create_new(&part)?;
        clone(&source, &target)?;
        target.set_modified(source.metadata()?.modified()?)?;
        std::fs::rename(&part, to)
    };
    made().or_else(|e| {
        let _ = std::fs::remove_file(&part);
        Err(e).with_context(|| format!("copying {} to {}", from.display(), to.display()))
    })
}

/// Shares the file's data with its copy; an error where the file system cannot, never a full copy of a cache of 100 GB.
#[cfg(target_os = "linux")]
fn reflink(from: &File, to: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd as _;
    // SAFETY: two open files of ours.
    if unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE as _, from.as_raw_fd()) } == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    Err(io::Error::new(
        e.kind(),
        format!("the file system cannot share data between two files here ({e}); put {CACHE_ENV} on the cache's own btrfs or xfs file system"),
    ))
}

#[cfg(not(target_os = "linux"))]
fn reflink(_: &File, _: &File) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "--headless is there on Linux only"))
}

#[cfg(test)]
mod tests;
