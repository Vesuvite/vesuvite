use super::*;

struct Folders(PathBuf);

impl Folders {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("vesuvite-headless-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (file, text) in [("a/shader", "one"), ("a/b/pipeline", "two"), ("list", "three")] {
            let at = root.join("cache").join(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, text).unwrap();
        }
        Self(root)
    }
    fn update(&self) -> Result<Done> {
        update(&self.0.join("cache"), &self.0.join("copy"), &self.0.join(COPIED), |mut a, mut b| io::copy(&mut a, &mut b).map(|_| ()))
    }
    fn write(&self, file: &str, text: &str) {
        std::fs::write(self.0.join(file), text).unwrap();
    }
    fn read(&self, file: &str) -> String {
        std::fs::read_to_string(self.0.join(file)).unwrap()
    }
}

impl Drop for Folders {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const fn done(files: usize, copied: usize, removed: usize) -> Done {
    Done { files, copied, removed }
}

#[test]
fn an_update_takes_what_the_original_changed_and_keeps_what_the_copy_added() {
    let f = Folders::new("update");
    assert_eq!(f.update().unwrap(), done(3, 3, 0));
    assert_eq!(f.read("copy/a/b/pipeline"), "two");
    assert_eq!(f.update().unwrap(), done(3, 0, 0), "nothing changed, nothing is copied");
    // A headless run compiled one and extended another; the original did neither.
    f.write("copy/a/compiled", "new");
    f.write("copy/list", "three and more");
    assert_eq!(f.update().unwrap(), done(3, 0, 0));
    assert_eq!((f.read("copy/a/compiled").as_str(), f.read("copy/list").as_str()), ("new", "three and more"));
    // The original moved on.
    f.write("cache/list", "three, four");
    std::fs::remove_file(f.0.join("cache/a/shader")).unwrap();
    f.write("cache/a/later", "five");
    assert_eq!(f.update().unwrap(), done(3, 2, 1));
    assert_eq!((f.read("copy/list").as_str(), f.read("copy/a/later").as_str()), ("three, four", "five"));
    assert!(!f.0.join("copy/a/shader").exists() && f.0.join("copy/a/compiled").exists());
}

#[test]
fn a_copy_made_with_its_times_kept_is_taken_over_and_an_older_one_replaced() {
    let f = Folders::new("adopt");
    f.update().unwrap();
    std::fs::remove_file(f.0.join(COPIED)).unwrap();
    assert_eq!(f.update().unwrap(), done(3, 0, 0));
    std::fs::remove_file(f.0.join(COPIED)).unwrap();
    f.write("copy/list", "stale");
    assert_eq!(f.update().unwrap(), done(3, 1, 0));
    assert_eq!(f.read("copy/list"), "three");
}

#[test]
fn a_file_that_cannot_be_shared_stops_the_update_and_leaves_nothing_half_made() {
    let f = Folders::new("refused");
    let refuse: Clone = |_, _| Err(io::Error::new(io::ErrorKind::Unsupported, "cannot share"));
    let why = update(&f.0.join("cache"), &f.0.join("copy"), &f.0.join(COPIED), refuse).unwrap_err();
    assert!(format!("{why:#}").contains("cannot share"));
    assert!(!f.0.join(COPIED).exists());
    assert_eq!(f.update().unwrap(), done(3, 3, 0), "no part file is left to count");
    let left = std::fs::read_dir(f.0.join("copy")).unwrap().filter(|e| e.as_ref().unwrap().path().to_string_lossy().contains(PART)).count();
    assert_eq!(left, 0);
}

#[test]
#[cfg(target_os = "linux")]
fn a_reflink_shares_the_bytes_or_says_why_not() {
    let f = Folders::new("reflink");
    match copy(&f.0.join("cache/list"), &f.0.join("shared"), reflink) {
        Ok(()) => assert_eq!(f.read("shared"), "three"),
        Err(why) => assert!(format!("{why:#}").contains("cannot share data"), "{why:#}"),
    }
}

#[test]
fn only_a_run_of_vesuvite_counts_as_a_game() {
    assert!(is_game(b"/x/vesuvite\0run\0--execute\0/games/a.exe\0"));
    assert!(is_game(b"vesuvite.exe\0--lang\0en\0run\0a.exe\0"));
    assert!(is_game(b"Z:\\games\\Vesuvite.exe\0run\0a.exe\0"));
    assert!(!is_game(b"/x/vesuvite\0prepare-pipelines\0"));
    assert!(!is_game(b"vesuvite-gpu-vk\0run\0"));
    assert!(!is_game(b"/x/vesuvite\0prof\0"));
    assert!(!is_game(b"/usr/bin/tail\0/x/vesuvite\0run\0"));
    assert!(!is_game(b""));
}

/// The kernel names a process after its main thread, and that name changes while vesuvite runs.
#[test]
#[cfg(target_os = "linux")]
fn a_running_game_is_found_whatever_its_main_thread_is_called() {
    let f = Folders::new("running");
    let program = f.0.join("vesuvite");
    std::fs::copy("/bin/sh", &program).unwrap();
    let mut game = std::process::Command::new(&program)
        .args(["-c", "echo renamed > /proc/$$/comm; echo ready; read end", "run"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut ready = [0; 5];
    io::Read::read_exact(game.stdout.as_mut().unwrap(), &mut ready).unwrap();
    let name = std::fs::read_to_string(format!("/proc/{}/comm", game.id())).unwrap();
    let ours = is_game(&std::fs::read(format!("/proc/{}/cmdline", game.id())).unwrap());
    let found = running_game().unwrap();
    drop(game.stdin.take());
    game.wait().unwrap();
    assert_eq!(name.trim(), "renamed");
    // Which one is not said: the owner may be playing.
    assert!(ours && found.is_some(), "{found:?}");
}

/// A copy made with `cp -al` or by hand with links: writing into it would write into the owner's cache.
#[test]
#[cfg(unix)]
fn links_into_the_owners_cache_become_files_of_the_copy() {
    let f = Folders::new("links");
    let share: Clone = |mut a, mut b| io::copy(&mut a, &mut b).map(|_| ());
    std::fs::create_dir_all(f.0.join("copy/a/b")).unwrap();
    for file in ["a/shader", "a/b/pipeline"] {
        std::fs::hard_link(f.0.join("cache").join(file), f.0.join("copy").join(file)).unwrap();
    }
    std::os::unix::fs::symlink(f.0.join("cache/list"), f.0.join("copy/list")).unwrap();
    // One the update does not look at, as the cache has none of that name, and a part that was left behind.
    std::fs::hard_link(f.0.join("cache/list"), f.0.join("copy/other")).unwrap();
    std::fs::hard_link(f.0.join("cache/list"), f.0.join(format!("copy/list.{PART}"))).unwrap();
    assert_eq!(own_files(&f.0.join("copy"), share).unwrap(), 4);
    assert!(!f.0.join(format!("copy/list.{PART}")).exists());
    f.update().unwrap();
    for file in ["a/shader", "a/b/pipeline", "list", "other"] {
        let copy = f.0.join("copy").join(file);
        assert!(!copy.is_symlink() && copy.exists(), "{file}");
        std::fs::OpenOptions::new().append(true).open(&copy).unwrap().write_all(b" and the run's").unwrap();
    }
    assert_eq!([f.read("cache/a/shader"), f.read("cache/a/b/pipeline"), f.read("cache/list")], ["one", "two", "three"]);
    assert_eq!((f.read("copy/list").as_str(), f.read("copy/other").as_str()), ("three and the run's", "three and the run's"));
    assert_eq!(own_files(&f.0.join("copy"), share).unwrap(), 0, "once is enough");
}

#[test]
#[cfg(unix)]
fn a_folder_of_the_copy_that_is_a_link_stops_the_run() {
    let f = Folders::new("folder-link");
    std::fs::create_dir_all(f.0.join("copy")).unwrap();
    std::os::unix::fs::symlink(f.0.join("cache/a"), f.0.join("copy/a")).unwrap();
    let why = own_files(&f.0.join("copy"), |_, _| Ok(())).unwrap_err();
    assert!(format!("{why:#}").contains("a link to a folder"), "{why:#}");
}

#[test]
fn a_copy_in_the_owners_cache_or_saves_is_refused_before_anything_is_made() {
    let f = Folders::new("owners");
    let owner = Config { game_dir: None, cache_dir: f.0.join("cache"), data_dir: f.0.join("saves/data") };
    std::fs::create_dir_all(&owner.data_dir).unwrap();
    let ask = |private: &str| {
        let private = f.0.join(private);
        apart_from_the_owners(&owner, &private, private.parent().unwrap())
    };
    // The last one has the saves' folder for its own data.
    for private in ["cache/copy", "saves/data/copy/cache", "saves", "saves/copy"] {
        let why = ask(private).unwrap_err();
        assert!(format!("{why:#}").contains("not apart"), "{private}: {why:#}");
    }
    assert_eq!(ask("own/cache").unwrap(), f.0.join("own/data"));
    assert!(!f.0.join("own").exists() && !f.0.join("saves/copy").exists() && !f.0.join("cache/copy").exists());
}

#[test]
fn the_copy_lies_beside_the_caches_own_folder() {
    assert_eq!(beside(Path::new("/home/a/.cache/vesuvite/cache")).unwrap(), Path::new("/home/a/.cache/vesuvite-headless/cache"));
    assert_eq!(beside(Path::new("/home/a/.cache/vesuvite")).unwrap(), Path::new("/home/a/.cache/vesuvite-headless/cache"));
    assert_eq!(beside(Path::new("/home/a/.cache/vesuvite-headless")).unwrap(), Path::new("/home/a/.cache/vesuvite-headless-headless/cache"));
    assert!(beside(Path::new("/cache")).is_err());
    assert!(beside(Path::new("/")).is_err());
    assert!(beside(Path::new("vesuvite")).is_err());
}

#[test]
fn default_linux_cache_layout_stays_apart_and_never_copies_into_itself() {
    let f = Folders::new("linux-layout");
    let cache = f.0.join(".cache/vesuvite");
    let data = f.0.join(".local/share/vesuvite/data");
    std::fs::create_dir_all(&cache).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    let owner = Config { game_dir: None, cache_dir: cache.clone(), data_dir: data };
    let private = beside(&cache).unwrap();
    assert_eq!(private, f.0.join(".cache/vesuvite-headless/cache"));
    assert_eq!(
        apart_from_the_owners(&owner, &private, private.parent().unwrap()).unwrap(),
        f.0.join(".cache/vesuvite-headless/data")
    );
    // Copying into the cache itself or into a child of it is refused.
    for bad in [cache.clone(), cache.join("sub"), f.0.join(".cache/vesuvite-headless")] {
        let err = apart_from_the_owners(&owner, &bad, bad.parent().unwrap()).unwrap_err();
        assert!(format!("{err:#}").contains("not apart"), "{}: {err:#}", bad.display());
    }
}
