//! A whole archive of the command as it ships, taken apart again: no name of the player's is left in any byte of it. The player, the folders and the computer are made up; what the system says of this account and this computer is looked for too, and never printed.

use std::process::{Command, Output};

use super::*;

const SELF: &str = "ziplogs::archive_tests::the_command_as_it_ships";
const HOST: &str = "brimstead";

/// `vesuvite zip-logs` in a process of its own, for the tests below.
#[test]
fn the_command_as_it_ships() {
    if std::env::var_os("VSV_TEST_ZIP_LOGS").is_some() {
        run().unwrap();
    }
}

/// A folder of a build, beside a home and a cache folder outside of it.
struct Scene {
    top: PathBuf,
    user: &'static str,
    marks: Vec<String>,
}

impl Drop for Scene {
    fn drop(&mut self) {
        for shut in self.shut() {
            _ = fs::set_permissions(shut, std::os::unix::fs::PermissionsExt::from_mode(0o755));
        }
        _ = fs::remove_dir_all(&self.top);
    }
}

fn system_says(program: &str, argument: &str) -> String {
    let said = Command::new(program).arg(argument).output().unwrap().stdout;
    String::from_utf8(said).unwrap().trim().to_owned()
}

fn utf16(text: &str) -> Vec<u8> {
    [0xFF, 0xFE].into_iter().chain(text.encode_utf16().flat_map(u16::to_le_bytes)).collect()
}

impl Scene {
    fn new(name: &str, user: &'static str) -> Self {
        let exe = std::env::current_exe().unwrap();
        let top = exe.parent().unwrap().join(format!("zip-scene-{name}-{}", std::process::id()));
        _ = fs::remove_dir_all(&top);
        fs::create_dir_all(top.join("build/bin")).unwrap();
        let own = top.join("build/bin/vesuvite");
        fs::hard_link(&exe, &own).or_else(|_| fs::copy(&exe, &own).map(|_| ())).unwrap();
        fs::create_dir_all(top.join("people").join(user)).unwrap();
        fs::create_dir_all(top.join("profiles").join(user)).unwrap();
        Self { top, user, marks: Vec::new() }
    }

    fn home(&self) -> PathBuf {
        self.top.join("people").join(self.user)
    }

    fn cache(&self) -> PathBuf {
        self.top.join("profiles").join(self.user)
    }

    fn shut(&self) -> [PathBuf; 2] {
        [self.top.join("build/logs/shut.log"), self.top.join("build/data/5H07")]
    }

    /// What a log says of the player, between two marks that no other file has.
    fn text(&mut self) -> [String; 2] {
        let (user, home, cache) = (self.user, self.home(), self.cache());
        let n = self.marks.len();
        self.marks.push(format!("mark-{n:03}"));
        let planted = format!(
            "home {home} cache {cache}/vesuvite/cache/pipelines and /home/{user}/.config\r\n\
             socket /run/user/1000/wayland-1, disk /run/media/{user}/Games, prefix Z:\\home\\{user}\\x and C:\\\\users\\\\{user}\\\\y\r\n\
             user={user} {user}@{HOST}.lan {{\"user\":\"{user}\",\"host\":\"{HOST}\"}} on BRIMSTEAD\r\n\
             the system: user={} host={}\r\n",
            system_says("id", "-un"),
            system_says("uname", "-n"),
            home = home.display(),
            cache = cache.display(),
        );
        [format!("mark-{n:03}-begin\r\n{planted}"), format!("{planted}mark-{n:03}-end\r\n")]
    }

    fn plant(&mut self, path: PathBuf) {
        let text = self.text().concat();
        self.write(&path, text.as_bytes());
    }

    fn write(&self, path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    /// Every kind of file that goes in; how many there are.
    fn plant_all(&mut self) -> usize {
        let (build, linux, user) = (self.top.join("build"), self.home().join(".local/share/vesuvite"), self.user);
        let mut files = vec![build.join("options.ini"), build.join("controls.ini"), build.join("bin/logs/play.log"), linux.join("play.log")];
        files.extend(["play.log".into(), "vesuvite-1.log".into(), format!("{user}.log"), format!("{user}trace.log"), format!("run-{HOST}.log")].map(|log| build.join("logs").join(log)));
        for data in [build.join("data"), linux.join("data")] {
            for title in ["7952987A", user] {
                files.extend(DATA_FILES.iter().map(|file| data.join(title).join(file)));
            }
        }
        for file in files {
            self.plant(file);
        }
        let wide = utf16(&self.text().concat());
        self.write(&build.join("logs/wide.log"), &wide);
        let [ahead, behind] = self.text();
        self.write(&build.join("logs/cut.log"), &[ahead.as_bytes(), &[0; 4096], behind.as_bytes()].concat());
        self.marks.len()
    }

    fn zip_logs(&self, env: &[(&str, &Path)]) -> Output {
        let mut child = Command::new(self.top.join("build/bin/vesuvite"));
        child.args(["--exact", SELF, "--nocapture"]).env_clear().env("VSV_TEST_ZIP_LOGS", "1").current_dir(&self.top);
        child.envs(env.iter().copied()).output().unwrap()
    }

    fn zip_logs_of_the_player(&self) -> (Vec<(String, Vec<u8>)>, String, String) {
        let (home, cache) = (self.home(), self.cache());
        let done = self.zip_logs(&[("USER", Path::new(self.user)), ("HOME", &home), ("XDG_CACHE_HOME", &cache), ("HOSTNAME", Path::new(HOST))]);
        let (out, err) = (String::from_utf8(done.stdout).unwrap(), String::from_utf8(done.stderr).unwrap());
        assert!(done.status.success(), "{out}\n{err}");
        (taken_apart(&self.archive()), out, err)
    }

    fn archive(&self) -> Vec<u8> {
        let mut zips = fs::read_dir(self.top.join("build/logs")).unwrap().map(|entry| entry.unwrap().path()).filter(|path| path.extension().is_some_and(|e| e == "zip"));
        let zip = fs::read(zips.next().expect("a zip")).unwrap();
        assert!(zips.next().is_none());
        zip
    }

    /// Each file that was planted is one entry, from its beginning to its end.
    fn all_are_whole(&self, entries: &[(String, Vec<u8>)]) {
        assert_eq!(entries.len(), self.marks.len());
        for mark in &self.marks {
            let own: Vec<_> = entries.iter().filter(|(_, bytes)| has(bytes, mark)).collect();
            assert_eq!(own.len(), 1, "{mark}");
            let text = std::str::from_utf8(&own[0].1).unwrap();
            assert!(text.starts_with(&format!("{mark}-begin\r\n")) && text.ends_with(&format!("{mark}-end\r\n")) && text.matches("mark-").count() == 2, "{mark}");
        }
    }
}

/// The names and bytes of a written archive, by its central directory; every byte of it belongs to something.
fn taken_apart(zip: &[u8]) -> Vec<(String, Vec<u8>)> {
    let u16_at = |at: usize| usize::from(u16::from_le_bytes([zip[at], zip[at + 1]]));
    let u32_at = |at: usize| u32::from_le_bytes(zip[at..at + 4].try_into().unwrap()) as usize;
    let end = zip.len() - 22;
    assert_eq!(u32_at(end), 0x0605_4B50);
    let mut at = u32_at(end + 16);
    let mut entries = Vec::new();
    let mut next = 0;
    for _ in 0..u16_at(end + 10) {
        assert_eq!((u32_at(at), u16_at(at + 10)), (0x0201_4B50, 0), "stored as it is");
        let (size, name_len, local) = (u32_at(at + 24), u16_at(at + 28), u32_at(at + 42));
        assert_eq!((local, u32_at(local)), (next, 0x0403_4B50));
        let name = String::from_utf8(zip[at + 46..at + 46 + name_len].to_vec()).unwrap();
        assert_eq!(&zip[local + 30..local + 30 + name_len], name.as_bytes());
        let data = local + 30 + name_len;
        let bytes = zip[data..data + size].to_vec();
        assert_eq!(crc32(&bytes), u32_at(at + 16) as u32);
        entries.push((name, bytes));
        next = data + size;
        at += 46 + name_len;
    }
    assert_eq!((next, at), (u32_at(end + 16), end));
    entries
}

/// Whether `bytes` have `name` anywhere in any case, as bytes or in either order of UTF-16.
fn has(bytes: &[u8], name: &str) -> bool {
    let found = |needle: Vec<u8>| bytes.windows(needle.len()).any(|at| at.eq_ignore_ascii_case(&needle));
    found(name.into()) || found(name.encode_utf16().flat_map(u16::to_le_bytes).collect()) || found(name.encode_utf16().flat_map(u16::to_be_bytes).collect())
}

/// In every entry: nothing of the folders, and both lines the system's names were in.
fn no_folder_and_no_system_name(name: &str, bytes: &[u8], user: &str) {
    let text = std::str::from_utf8(bytes).unwrap();
    for planted in [format!("/{user}"), format!("\\{user}"), format!("user={user}"), format!("{user}@"), format!("\"{user}\""), HOST.to_owned(), "/user/1000".to_owned()] {
        assert!(!has(bytes, &planted), "{planted} is in {name}");
    }
    for kept in ["home <home> cache <cache>/vesuvite/cache/pipelines and /home/<user>/.config", "/run/user/<user>/wayland-1", "user=<user> <user>@<host> {\"user\":\"<user>\",\"host\":\"<host>\"} on <host>"] {
        assert_eq!(text.matches(kept).count(), 2, "{kept} in {name}");
    }
    assert!(text.matches("the system: user=<user> host=<host>\r\n").count() == 2, "a name the system says is in {name}");
}

#[test]
fn no_byte_of_an_archive_has_a_name_of_the_player() {
    let mut scene = Scene::new("names", "quillon");
    let planted = scene.plant_all();
    let (entries, out, err) = scene.zip_logs_of_the_player();
    scene.all_are_whole(&entries);
    for (name, bytes) in &entries {
        no_folder_and_no_system_name(name, bytes, "quillon");
        assert!(![name.as_bytes(), bytes].iter().any(|at| has(at, "quillon") || has(at, HOST)), "{name}");
    }
    let zip = scene.archive();
    assert!(!has(&zip, "quillon") && !has(&zip, HOST), "between the entries");
    let names: HashSet<&str> = entries.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.len(), planted, "every name once");
    for name in ["options.ini", "controls.ini", "logs/user.log", "logs/usertrace.log", "logs/run-host.log", "logs/play.log", "logs/play-2.log", "logs/play-3.log", "data/user/crashes.log", "data/user/faults.log", "data-beside-vesuvite/7952987A/settings.ini"] {
        assert!(names.contains(name), "{name} is not among {names:?}");
    }
    let before = out.find(PROMISE).expect("the promise").max(out.find(STAYS).expect("what stays"));
    assert!(before < out.find("in the zip:").unwrap(), "said before it is done");
    assert!(out.contains(&format!("the log of linux/run.sh: {}/.local/share/vesuvite/play.log (last written 20", scene.home().display())));
    assert!(!out.contains("NOT in the zip") && !out.to_lowercase().contains("safe") && !err.contains("could not be found out"));
}

#[test]
fn a_name_that_is_a_common_word_is_taken_from_folders_and_file_names_and_said() {
    let mut scene = Scene::new("common", "max");
    scene.plant_all();
    scene.write(&scene.top.join("build/logs/prose.log"), b"at max speed, max=5");
    let (mut entries, out, err) = scene.zip_logs_of_the_player();
    let prose = entries.iter().position(|(name, _)| name == "logs/prose.log").unwrap();
    assert_eq!(entries.remove(prose).1, b"at max speed, max=5");
    scene.all_are_whole(&entries);
    for (name, bytes) in &entries {
        no_folder_and_no_system_name(name, bytes, "max");
        assert!(!has(name.as_bytes(), "max") && !has(name.as_bytes(), HOST), "{name}");
    }
    for said in [&out, &err] {
        assert!(said.contains("STAYS in running text"));
    }
}

#[test]
fn what_cannot_be_cleaned_or_read_is_left_out_and_said() {
    let mut scene = Scene::new("left-out", "quillon");
    let planted = scene.plant_all();
    let logs = scene.top.join("build/logs");
    scene.write(&logs.join("dump-quillon.log"), b"\x7FELF\x01\0\0quillon\0brimstead\0");
    // UTF-16 without its mark: no rule would find a name in it.
    scene.write(&logs.join("nomark.log"), &utf16("by quillon")[2..]);
    let [file, folder] = scene.shut();
    scene.write(&file, b"quillon");
    scene.write(&folder.join("crashes.log"), b"quillon");
    for shut in [&file, &folder] {
        fs::set_permissions(shut, std::os::unix::fs::PermissionsExt::from_mode(0)).unwrap();
    }
    if fs::read(&file).is_ok() {
        println!("skipped: this account reads files that are shut (root)");
        return;
    }
    let (entries, out, _) = scene.zip_logs_of_the_player();
    assert_eq!(entries.len(), planted);
    assert!(!has(&scene.archive(), "quillon"));
    for said in ["logs/dump-user.log (it is no text", "logs/nomark.log (it is no text", "logs/shut.log (it cannot be read", "data-beside-vesuvite/5H07/crashes.log (it cannot be read"] {
        assert!(out.contains(&format!("NOT in the zip: {said}")), "{said}:\n{out}");
    }
}

#[test]
fn a_data_folder_that_is_named_is_taken_without_a_home_and_one_that_is_not_there_is_said() {
    let mut scene = Scene::new("named", "quillon");
    let data = scene.top.join("saves");
    scene.plant(data.join("7952987A/crashes.log"));
    fs::create_dir_all(scene.top.join("build/logs")).unwrap();
    let done = scene.zip_logs(&[("USER", Path::new("quillon")), ("VSV_DATA_DIR", &data)]);
    assert!(done.status.success());
    let entries = taken_apart(&scene.archive());
    assert_eq!((entries.len(), entries[0].0.as_str()), (1, "data/7952987A/crashes.log"));
    let done = scene.zip_logs(&[("USER", Path::new("quillon")), ("VSV_DATA_DIR", &scene.top.join("nowhere"))]);
    let out = String::from_utf8(done.stdout).unwrap();
    assert!(out.contains("NOT in the zip: data (the folder cannot be read"), "{out}");
}

#[test]
fn a_name_nobody_knows_is_said() {
    let said = gaps(&Redactor::from_env(&|_| None));
    assert!(said.len() == 2 && said[0].contains("your user name could not be found out") && said[1].contains("your computer's name could not be found out"), "{said:?}");
    let one_letter = gaps(&Redactor::from_env(&|key| Some(if key == "USER" { "q" } else if key == "HOSTNAME" { HOST } else { return None }.into())));
    assert!(one_letter.len() == 1 && one_letter[0].contains("very short"), "{one_letter:?}");
}

/// `linux.env` may name another log: then none is taken for it, and it is said.
#[test]
fn the_log_of_run_sh_is_the_one_the_environment_names_or_is_missed_aloud() {
    let mut scene = Scene::new("run-log", "quillon");
    fs::create_dir_all(scene.top.join("build/logs")).unwrap();
    let home = scene.home();
    scene.plant(home.join(".local/share/vesuvite/play.log"));
    scene.plant(scene.top.join("named.log"));
    let named = scene.top.join("named.log");
    let env = |key: &str| (key == "HOME").then(|| home.clone().into_os_string());
    let by_name = |key: &str| if key == "VSV_LINUX_LOG" { Some(named.clone().into_os_string()) } else { env(key) };
    assert_eq!(linux_run(&env).1, Some(home.join(".local/share/vesuvite/play.log")));
    scene.write(&home.join(".config/vesuvite/linux.env"), b"VSV_HOME=/elsewhere");
    assert_eq!(linux_run(&env).1, None);
    assert_eq!(linux_run(&by_name).1, Some(named.clone()));
    let out = String::from_utf8(scene.zip_logs(&[("USER", Path::new("quillon")), ("HOME", &home)]).stdout).unwrap();
    assert!(out.contains("NOT in the zip: the log of linux/run.sh; name it with VSV_LINUX_LOG"), "{out}");
    // The same file may name another data folder: said, unless the player names the folder.
    let line = format!("NOT in the zip: {MAYBE_OLD}");
    assert!(out.contains(&line), "{out}");
    let data = home.join("data");
    fs::create_dir_all(&data).unwrap();
    let out = String::from_utf8(scene.zip_logs(&[("USER", Path::new("quillon")), ("HOME", &home), ("VSV_DATA_DIR", &data)]).stdout).unwrap();
    assert!(!out.contains(&line), "{out}");
    fs::remove_file(home.join(".config/vesuvite/linux.env")).unwrap();
    let out = String::from_utf8(scene.zip_logs(&[("USER", Path::new("quillon")), ("HOME", &home)]).stdout).unwrap();
    assert!(!out.contains(&line), "{out}");
}

#[test]
fn a_date_is_the_calendars() {
    let at = |seconds| date(UNIX_EPOCH + std::time::Duration::from_secs(seconds));
    assert_eq!([0, 951_782_400, 1_798_531_200].map(at), ["1970-01-01 00:00 UTC", "2000-02-29 00:00 UTC", "2026-12-29 08:00 UTC"]);
}
