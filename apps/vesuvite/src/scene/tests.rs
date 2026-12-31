use super::*;

pub(super) const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("vesuvite-scene-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("saves/a")).unwrap();
        std::fs::write(root.join("saves/a/save"), "a save").unwrap();
        Self(root)
    }

    fn prepare(&self, text: &str, recording: bool) -> Result<Scene> {
        let file = self.0.join("dock night.scene");
        std::fs::write(&file, text).unwrap();
        prepare_in(&self.0, &Asked::Script(file), SceneSave::Pinned, recording)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_prepared_scene_names_its_file_save_and_private_storage() {
    let folder = Folder::new("ready");
    let scene = folder.prepare("clock 12:00\nshot a\nexit", true).unwrap();
    assert_eq!(scene.storage().parent(), Some(scene.profile.dir()));
    assert!(scene.storage().is_dir() && scene.shots.is_dir());
    let header = scene.header();
    let get = |key: &str| header.iter().find(|(k, _)| k == key).unwrap().1.clone();
    assert_eq!(get("scene"), "dock night");
    assert_eq!(get("scene_save"), scene.profile.pin.hash);
    assert_eq!(get("scene_script").len(), 16);
}

#[test]
fn a_bad_scene_is_refused_before_anything_is_made() {
    let folder = Folder::new("refused");
    let refused = |text, recording| format!("{:#}", folder.prepare(text, recording).err().expect(text));
    let why = refused("clock 12:00\nfly", false);
    assert!(why.contains("dock night.scene") && why.contains("line 2"), "{why}");
    assert!(refused("record start\nwait 1\nrecord stop", true).contains("--veprof"));
    assert!(!folder.0.join("scene").exists(), "no copy is made for a scene that cannot run");
    let missing = prepare_in(&folder.0, &Asked::Script(folder.0.join("nowhere")), SceneSave::Pinned, false).err().unwrap();
    assert!(format!("{missing:#}").contains("nowhere"));
}

#[test]
fn every_scene_shipped_can_run() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes");
    let mut seen = 0;
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        script::parse(&text).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
        seen += 1;
    }
    assert!(seen > 0);
}

#[test]
fn a_date_reads_as_the_calendar_has_it() {
    assert_eq!(date(0), "1970-01-01 00:00 UTC");
    assert_eq!(date(951_782_400), "2000-02-29 00:00 UTC");
    assert_eq!(date(1_798_042_140), "2026-12-23 16:09 UTC");
}

#[test]
fn the_command_line_takes_a_scene_and_its_save() {
    use clap::Parser as _;
    let run = |args: &[&str]| crate::Cli::try_parse_from(["vesuvite", "run", "game.exe"].iter().chain(args));
    let scene = |args: &[&str]| match run(args).unwrap().command {
        crate::Command::Run { scene, scene_save, .. } => (scene, scene_save),
        _ => unreachable!(),
    };
    assert_eq!(scene(&[]), (None, SceneSave::Pinned));
    assert_eq!(scene(&["--scene", "a.txt"]), (Some("a.txt".into()), SceneSave::Pinned));
    assert_eq!(scene(&["--scene", "a.txt", "--scene-save", "fresh"]).1, SceneSave::Fresh);
    assert!(run(&["--scene-save", "fresh"]).is_err(), "it means nothing without a scene");
    assert!(run(&["--scene"]).is_err());
    let flight = |args: &[&str]| match run(args).unwrap().command {
        crate::Command::Run { flight, .. } => flight,
        _ => unreachable!(),
    };
    assert_eq!(flight(&[]), None);
    assert_eq!(flight(&["--flight"]).as_deref(), Some(STREETS));
    assert_eq!(flight(&["--flight=my.txt", "--scene-save", "fresh"]).as_deref(), Some("my.txt"));
    assert!(run(&["--flight", "--scene", "a.txt"]).is_err(), "one or the other");
    assert!(run(&["--headless"]).is_err(), "a game nobody sees needs a script");
    assert!(matches!(run(&["--flight", "--headless"]).unwrap().command, crate::Command::Run { headless: true, .. }));
}

#[test]
fn a_flight_is_steps_that_record_fly_sum_up_and_exit() {
    let folder = Folder::new("flight");
    let scene = prepare_in(&folder.0, &Asked::Flight(STREETS.to_owned()), SceneSave::Pinned, false).unwrap();
    assert_eq!(scene.name, "flight-streets");
    assert_eq!(scene.steps.last(), Some(&Step::Exit));
    let at = |found: fn(&Step) -> bool| scene.steps.iter().position(found).unwrap();
    let order = [
        at(|s| matches!(s, Step::Go(_))),
        at(|s| matches!(s, Step::Record(true))),
        at(|s| matches!(s, Step::Fly(_))),
        at(|s| matches!(s, Step::Record(false))),
        at(|s| matches!(s, Step::Summary)),
    ];
    assert!(order.is_sorted(), "{order:?}");
    let refused = |route: &str, recording| {
        format!("{:#}", prepare_in(&folder.0, &Asked::Flight(route.to_owned()), SceneSave::Pinned, recording).err().unwrap())
    };
    assert!(refused(STREETS, true).contains("--veprof"));
    assert!(refused("no-such-route", false).contains("no-such-route"));
}
