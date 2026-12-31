use std::collections::BTreeMap;
use std::time::Duration;

use super::*;

/// A title's folder under a data directory, with a save, storage and settings, removed at the end.
pub(crate) struct Owner(pub(crate) PathBuf);

impl Owner {
    pub(crate) fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("vesuvite-scene-save-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (file, text) in [
            ("saves/1/cfg/SARC0015~1/v7/0", "autosave"),
            ("saves/1/cfg/SARC0015~1/v7/manifest", "names"),
            ("storage/prefs.bin", "prefs"),
            ("settings.ini", "upscaler = 1"),
            ("faults.log", "not a setting"),
        ] {
            let at = root.join(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(&at, text).unwrap();
            File::options().write(true).open(&at).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(1_700_000_000)).unwrap();
        }
        Self(root)
    }

    /// Every file of the owner's own, with its bytes, time and link count.
    pub(crate) fn own(&self) -> BTreeMap<PathBuf, (Vec<u8>, SystemTime, u64)> {
        let mut all = BTreeMap::new();
        for name in PINNED {
            let mut files = Vec::new();
            list(&self.0.join(name), name, &mut files).unwrap();
            for file in files {
                let at = self.0.join(&file);
                let meta = std::fs::metadata(&at).unwrap();
                #[cfg(unix)]
                let links = std::os::unix::fs::MetadataExt::nlink(&meta);
                #[cfg(not(unix))]
                let links = 1;
                all.insert(at.clone(), (std::fs::read(&at).unwrap(), meta.modified().unwrap(), links));
            }
        }
        all
    }

    pub(crate) fn prepare(&self, start: Start) -> Result<Profile> {
        let made = Profile::prepare(&self.0, start);
        if let Ok(profile) = &made {
            // One process prepares several here: each goes, as it does when its process ends.
            assert_eq!(profile.dir().file_name().unwrap().to_str().unwrap(), format!("run-{}", std::process::id()));
        }
        made
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn end(profile: Profile) {
    std::fs::remove_dir_all(profile.dir()).unwrap();
}

#[test]
fn a_run_gets_its_own_copy_and_the_owners_files_stay_as_they_were() {
    let owner = Owner::new("copy");
    let before = owner.own();
    let run = owner.prepare(Start::Pinned).unwrap();
    assert!(run.made_now);
    assert_eq!(run.pin.saved, 1_700_000_000);
    let save = run.dir().join("saves/1/cfg/SARC0015~1/v7/0");
    assert_eq!(std::fs::read(&save).unwrap(), b"autosave");
    assert_eq!(std::fs::metadata(&save).unwrap().modified().unwrap(), UNIX_EPOCH + Duration::from_secs(1_700_000_000));
    assert_eq!(std::fs::read(run.storage().join("prefs.bin")).unwrap(), b"prefs");
    assert_eq!(std::fs::read(run.dir().join("settings.ini")).unwrap(), b"upscaler = 1");
    assert!(!run.dir().join("faults.log").exists());
    std::fs::write(&save, "changed by the run").unwrap();
    std::fs::remove_dir_all(run.storage()).unwrap();
    assert_eq!(owner.own(), before);
    end(run);
}

#[test]
fn later_runs_start_from_the_pinned_save_until_a_fresh_one_is_asked_for() {
    let owner = Owner::new("pin");
    let first = owner.prepare(Start::Pinned).unwrap();
    let pin = first.pin.clone();
    std::fs::write(first.dir().join("saves/1/cfg/SARC0015~1/v7/0"), "played on").unwrap();
    end(first);
    let saved = owner.0.join("saves/1/cfg/SARC0015~1/v7/0");
    std::fs::write(&saved, "weeks later").unwrap();
    let second = owner.prepare(Start::Pinned).unwrap();
    assert!(!second.made_now);
    assert_eq!(second.pin, pin);
    assert_eq!(std::fs::read(second.dir().join("saves/1/cfg/SARC0015~1/v7/0")).unwrap(), b"autosave");
    end(second);
    let third = owner.prepare(Start::Fresh).unwrap();
    assert!(third.made_now && third.pin.hash != pin.hash && third.pin.saved > pin.saved);
    assert_eq!(std::fs::read(third.dir().join("saves/1/cfg/SARC0015~1/v7/0")).unwrap(), b"weeks later");
    end(third);
}

#[test]
fn a_changed_pinned_save_no_save_and_a_save_that_cannot_be_read_are_refused() {
    let owner = Owner::new("refused");
    end(owner.prepare(Start::Pinned).unwrap());
    std::fs::write(owner.0.join("scene/pinned/storage/prefs.bin"), "tampered").unwrap();
    let why = format!("{:#}", owner.prepare(Start::Pinned).unwrap_err());
    assert!(why.contains("not as it was made") && why.contains("--scene-save fresh"), "{why}");
    let empty = Owner::new("empty");
    std::fs::remove_dir_all(empty.0.join("saves")).unwrap();
    let why = format!("{:#}", empty.prepare(Start::Pinned).unwrap_err());
    assert!(why.contains("no save"), "{why}");
    assert!(!empty.0.join("scene/pinned").exists(), "nothing half made is pinned");
}

#[test]
#[cfg(unix)]
fn a_scene_folder_that_leads_into_the_owners_saves_is_refused() {
    let owner = Owner::new("apart");
    std::os::unix::fs::symlink(owner.0.join("saves"), owner.0.join("scene")).unwrap();
    let before = owner.own();
    let why = format!("{:#}", owner.prepare(Start::Pinned).unwrap_err());
    assert!(why.contains("not apart"), "{why}");
    // The lock and an empty folder may lie there, but none of the owner's files has changed.
    let after = owner.own();
    assert!(before.iter().all(|(at, was)| after.get(at) == Some(was)));
}

#[test]
fn a_folder_that_is_not_there_yet_is_judged_by_where_it_would_lie() {
    let owner = Owner::new("not-there");
    let theirs = &owner.0;
    assert!(apart(theirs, &theirs.join("a/b")).is_err());
    let beside = theirs.with_extension("beside");
    apart(theirs, &beside.join("a/b")).unwrap();
    assert!(!beside.exists(), "a check makes nothing");
    assert!(apart(theirs, &beside.join("../x")).is_err(), "`..` through a folder that is not there");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(theirs, &beside).unwrap();
        let why = apart(theirs, &beside.join("a/b")).unwrap_err().to_string();
        std::fs::remove_file(&beside).unwrap();
        assert!(why.contains("not apart"), "{why}");
    }
}

#[test]
fn an_ended_runs_folder_goes_and_a_running_ones_stays() {
    let owner = Owner::new("ended");
    let (running, ended) = (owner.0.join("scene/run-11"), owner.0.join("scene/run-12"));
    for dir in [&running, &ended] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let _held = lock(&running.join(LOCK)).unwrap();
    std::fs::create_dir_all(owner.0.join("scene/run-notes")).unwrap();
    end(owner.prepare(Start::Pinned).unwrap());
    assert!(running.is_dir() && !ended.exists() && owner.0.join("scene/run-notes").is_dir());
}
