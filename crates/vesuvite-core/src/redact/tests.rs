use super::*;

fn redactor_with(vars: &[(&str, &str)]) -> Redactor {
    Redactor::from_env(&|key| vars.iter().find(|(k, _)| *k == key).map(|(_, v)| OsString::from(v)))
}

fn plain() -> Redactor {
    redactor_with(&[])
}

fn redacted(r: &Redactor, text: &str) -> String {
    r.redact(text).0
}

#[test]
fn redacts_windows_profiles_any_drive_and_separator() {
    let r = plain();
    assert_eq!(
        redacted(
            &r,
            r"C:\Users\Alex\AppData and d:/users/Bob/x and E:\USERS\carol"
        ),
        r"C:\Users\<user>\AppData and d:/users/<user>/x and E:\USERS\<user>"
    );
    assert_eq!(
        redacted(&r, r#"{"p":"C:\\Users\\alex\\Documents"}"#),
        r#"{"p":"C:\\Users\\<user>\\Documents"}"#
    );
    assert_eq!(redacted(&r, "C:/Users/alex"), "C:/Users/<user>");
}

#[test]
fn redacts_extended_length_path() {
    assert_eq!(
        redacted(&plain(), r"\\?\C:\Users\alex\file.txt"),
        r"\\?\C:\Users\<user>\file.txt"
    );
}

#[test]
fn redacts_wine_drive_c_users_and_z_home() {
    let r = plain();
    assert_eq!(
        redacted(&r, "/opt/pfx/drive_c/users/steamuser/AppData"),
        "/opt/pfx/drive_c/users/<user>/AppData"
    );
    assert_eq!(
        redacted(&r, r"DRIVE_C\Users\steamuser\x"),
        r"DRIVE_C\Users\<user>\x"
    );
    assert_eq!(redacted(&r, r"Z:\home\alex\game"), r"Z:\home\<user>\game");
    assert_eq!(redacted(&r, "Z:/home/alex/game"), "Z:/home/<user>/game");
    assert_eq!(
        redacted(&r, "/home/alex/.wine/drive_c/users/steamuser/x"),
        "/home/<user>/.wine/drive_c/users/<user>/x"
    );
}

#[test]
fn redacts_posix_home_var_home_users() {
    let r = plain();
    assert_eq!(
        redacted(&r, "/home/alex/.cache/vesuvite"),
        "/home/<user>/.cache/vesuvite"
    );
    assert_eq!(
        redacted(&r, "/var/home/alex/.cache"),
        "/var/home/<user>/.cache"
    );
    assert_eq!(
        redacted(&r, "/Users/Alex Smith/Library"),
        "/Users/<user>/Library"
    );
    assert_eq!(redacted(&r, "/mnt/c/Users/alex/x"), "/mnt/c/Users/<user>/x");
    assert_eq!(
        redacted(
            &r,
            "PATH=/home/alex:/usr/bin (\"/home/alex\") ['/home/alex']"
        ),
        "PATH=/home/<user>:/usr/bin (\"/home/<user>\") ['/home/<user>']"
    );
}

#[test]
fn redacts_exact_home_value_outside_home() {
    let r = redactor_with(&[
        ("HOME", "/data/u/alex/"),
        ("USERPROFILE", r"D:\Profiles\alex"),
    ]);
    assert_eq!(
        redacted(
            &r,
            "cache=/data/u/alex/.cache and /data/u/alexander and D:\\Profiles\\alex\\x"
        ),
        "cache=<home>/.cache and /data/u/alexander and <home>\\x"
    );
    assert_eq!(redacted(&r, "D:/Profiles/alex/x"), "<home>/x");
    let inside = redactor_with(&[("HOME", "/home/alex")]);
    assert_eq!(redacted(&inside, "/home/alex/x /home/bob/x"), "<home>/x /home/<user>/x");
    let short = redactor_with(&[("HOME", "/root")]);
    assert!(short.folders.longest() == 0);
}

#[test]
fn leaves_roots_and_other_folders() {
    let r = redactor_with(&[("USER", "alex"), ("USERNAME", "John Smith")]);
    for text in ["/root/.cache/vesuvite", "/home/", "/home", "/usr/share/Users", "C:\\Program Files\\vesuvite", "/media", "x64/media/bink", "G:/media/bink", "/run/user"] {
        assert_eq!(r.redact(text), (text.to_owned(), 0));
    }
    assert_eq!(redacted(&r, r"C:\Users\John Smith\Documents"), r"C:\Users\<user>\Documents");
    assert_eq!(redacted(&r, "/home/alexander/x"), "/home/<user>/x");
}

#[test]
fn redaction_is_idempotent_and_counts() {
    let r = redactor_with(&[("HOME", "/data/u/alex")]);
    let text = "a /home/alex/x\nb C:\\Users\\bob\\y\nc /data/u/alex/z\nd /home/<user>/ok";
    let (once, count) = r.redact(text);
    assert_eq!(count, 3);
    assert_eq!(
        once,
        "a /home/<user>/x\nb C:\\Users\\<user>\\y\nc <home>/z\nd /home/<user>/ok"
    );
    assert_eq!(r.redact(&once), (once.clone(), 0));
}

#[test]
fn hits_report_spans_and_line_numbers() {
    let r = plain();
    let text = "clean\r\nopen /home/alex/x and C:\\Users\\bob\\y\r\nclean\n/home/carol";
    let hits = r.hits("logs/a.log", text, 10);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].entry, "logs/a.log");
    assert_eq!(hits[0].line_no, 2);
    assert_eq!(hits[0].raw, "open /home/alex/x and C:\\Users\\bob\\y");
    assert_eq!(
        hits[0].redacted,
        "open /home/<user>/x and C:\\Users\\<user>\\y"
    );
    let words: Vec<&str> = hits[0]
        .spans
        .iter()
        .map(|&(a, b)| &hits[0].raw[a..b])
        .collect();
    assert_eq!(words, ["alex", "bob"]);
    assert_eq!(hits[1].line_no, 4);
    assert_eq!(r.hits("x", text, 1).len(), 1);
    assert!(r.hits("x", text, 0).is_empty());
}

#[test]
fn scan_bytes_finds_paths_in_binary() {
    let r = redactor_with(&[("HOME", "/data/u/alex")]);
    let mut blob = vec![0u8, 1, 2, 0xFF];
    blob.extend_from_slice(b"/home/alex/x\0");
    blob.extend_from_slice(b"\xFE\xFFC:\\Users\\bob\\y\0/data/u/alex");
    assert_eq!(r.scan_bytes(&blob), 3);
    assert_eq!(r.scan_bytes(b"\0\0/home/<user>/x\0Users\0"), 0);
    assert_eq!(r.scan_bytes(&[]), 0);
}

/// A player on Linux; the name is made up.
fn linux() -> Redactor {
    redactor_with(&[("HOME", "/home/quillon"), ("USER", "quillon"), ("LOGNAME", "quillon"), ("HOSTNAME", "quillon-tower.example")])
}

#[test]
fn a_linux_name_goes_as_a_word_and_in_the_folders_of_a_user() {
    let r = linux();
    for (text, want) in [
        ("cfg=/home/quillon/.config/vesuvite", "cfg=<home>/.config/vesuvite"),
        ("socket /run/user/1000/wayland-1", "socket /run/user/<user>/wayland-1"),
        ("disk /media/other/Games and /run/media/other/Games", "disk /media/<user>/Games and /run/media/<user>/Games"),
        ("PATH=/bin:/media/other/bin", "PATH=/bin:/media/<user>/bin"),
        ("quillon logged in, Quillon's (\u{bb}quillon\u{ab})", "<user> logged in, <user>'s (\u{bb}<user>\u{ab})"),
        ("/srv/games/quillon/x and save_quillon-1", "/srv/games/<user>/x and save_<user>-1"),
        ("quillon@quillon-tower on quillon-tower.example", "<user>@<host> on <host>"),
    ] {
        let once = redacted(&r, text);
        assert_eq!(once, want);
        assert_eq!(r.redact(&once), (once.clone(), 0), "a second pass finds nothing");
    }
    assert!(!r.leaves_common_words());
}

#[test]
fn a_name_inside_a_longer_word_stays() {
    for text in ["quillonite aquillon quillon7 7quillon", "quillon\u{e9} \u{e9}quillon"] {
        assert_eq!(linux().redact(text), (text.to_owned(), 0));
    }
}

#[test]
fn a_name_that_is_a_common_word_goes_only_where_it_is_a_name() {
    for name in ["game", "Max", "deck", "xy", "42", "q"] {
        let r = redactor_with(&[("USER", name), ("HOME", &format!("/home/{name}"))]);
        assert!(r.leaves_common_words(), "{name}");
        let text = format!("the {name} is {name}=5, 3 {name} user {name} {name}.log");
        assert_eq!(r.redact(&text), (text.clone(), 0));
        assert_eq!(redacted(&r, &format!("/home/{name}/x user={name} \"username\": \"{name}\" {name}@tower")), "<home>/x user=<user> \"username\": \"<user>\" <user>@tower");
        assert_eq!(r.redact_entry_name(&format!("logs/{name}.log")).0, "logs/user.log");
    }
    let r = redactor_with(&[("USER", "quillon"), ("HOSTNAME", "linux")]);
    assert_eq!(redacted(&r, "linux 7.3 quillon@linux host=linux"), "linux 7.3 <user>@<host> host=<host>");
}

#[test]
fn a_name_with_letters_beyond_ascii_goes_in_any_case() {
    let r = redactor_with(&[("USER", "\u{d6}rnekli")]);
    assert_eq!(redacted(&r, "\u{d6}rnekli \u{f6}rnekli \u{d6}RNEKLI \u{f6}rneklidir"), "<user> <user> <user> \u{f6}rneklidir");
}

#[test]
fn names_go_out_of_file_names_too() {
    let r = linux();
    for (name, want) in [
        ("logs/play-quillon.log", "logs/play-user.log"),
        ("logs/quillon-tower_1.log", "logs/host_1.log"),
        ("logs/quillontrace.log", "logs/usertrace.log"),
        ("logs/faults.log", "logs/faults.log"),
        ("data/quillon/settings.ini", "data/user/settings.ini"),
    ] {
        assert_eq!(r.redact_entry_name(name).0, want);
    }
    let mut names = HashSet::new();
    assert_eq!(["a.log", "a.log", "a.log"].map(|name| unique_entry_name(&mut names, name.into())), ["a.log", "a-2.log", "a-3.log"]);
}

#[test]
fn a_name_that_is_a_common_word_goes_from_file_names() {
    let r = redactor_with(&[("USER", "max"), ("HOSTNAME", "deck")]);
    assert_eq!(r.redact_entry_name("logs/max.log").0, "logs/user.log");
    assert_eq!(r.redact_entry_name("logs/maxtrace-deck.log").0, "logs/usertrace-host.log");
    let short = redactor_with(&[("USER", "xy")]);
    assert_eq!(short.redact_entry_name("logs/xyz-xy.log").0, "logs/xyz-user.log");
}

#[test]
fn the_players_folders_go_wherever_they_lie() {
    let r = redactor_with(&[("USER", "max"), ("HOME", "/home/max"), ("XDG_CACHE_HOME", "/mnt/profiles/max"), ("VSV_DATA_DIR", "/mnt/profiles/max/keep/"), ("XDG_CONFIG_HOME", "/home/max/conf")]);
    for (text, want) in [
        ("pipelines kept in /mnt/profiles/max/vesuvite/cache/pipelines", "pipelines kept in <cache>/vesuvite/cache/pipelines"),
        ("(/mnt/profiles/max/keep) Z:\\mnt\\profiles\\max\\keep\\x", "(<data>) Z:<data>\\x"),
        ("/home/max/conf/vesuvite and /home//max/x", "<config>/vesuvite and /home//<user>/x"),
        ("/mnt/profiles/maxi and /other/mnt/profiles/max", "/mnt/profiles/maxi and /other/mnt/profiles/max"),
    ] {
        assert_eq!(redacted(&r, text), want);
    }
    assert_eq!(r.scan_bytes(b"\x01/mnt/profiles/max/x\0"), 1);
    // The home folder is registered though a general rule knows it, or the cache folder's path would eat its front.
    let r = redactor_with(&[("USER", "max"), ("HOME", "/mnt/home/max"), ("XDG_CACHE_HOME", "/mnt/home")]);
    assert_eq!(redacted(&r, "read /mnt/home/max/controls.ini and /mnt/home/x"), "read <home>/controls.ini and <cache>/x");
    // A folder below a home folder whose own name has the player's in it.
    let r = redactor_with(&[("USER", "quillon"), ("VSV_DATA_DIR", "/home/work/quillons-saves")]);
    assert_eq!(redacted(&r, "in /home/work/quillons-saves/x"), "in <data>/x");
}

#[cfg(unix)]
#[test]
fn a_folder_behind_a_link_goes_by_both_paths() {
    let dir = std::env::temp_dir().canonicalize().unwrap().join(format!("vesuvite-redact-link-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("real-max")).unwrap();
    std::os::unix::fs::symlink(dir.join("real-max"), dir.join("link-max")).unwrap();
    let (link, real) = (dir.join("link-max").display().to_string(), dir.join("real-max").display().to_string());
    let r = redactor_with(&[("USER", "max"), ("HOME", &link)]);
    let text = redacted(&r, &format!("{link}/a {real}/b"));
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(text, "<home>/a <home>/b");
}

#[test]
fn who_plays_is_learnt_from_the_system_and_from_home() {
    let none = |_: &str| None;
    let nobody = Redactor::learn(&none, None, None);
    assert_eq!(nobody.unknown(), ["your user name", "your computer's name"]);
    let r = Redactor::learn(&none, Some("quillon".into()), Some("brimstead".into()));
    assert!(r.unknown().is_empty());
    assert_eq!(redacted(&r, "quillon on brimstead.lan."), "<user> on <host>.");
    let home = redactor_with(&[("HOME", "/srv/people/quillon")]);
    assert_eq!(redacted(&home, "by quillon"), "by <user>");
    assert_eq!(home.unknown(), ["your computer's name"]);
    assert_eq!(redactor_with(&[("HOME", "/root")]).unknown().len(), 2);
    assert!(redactor_with(&[("USER", "quillon"), ("HOSTNAME", "quillon")]).unknown().is_empty(), "both have one name");
}

/// Each path of a list without a space would have been walked back to the line's beginning.
#[test]
fn a_long_line_of_paths_takes_no_time() {
    let line = "/home/quillon/x:".repeat(200_000);
    let began = std::time::Instant::now();
    assert_eq!(linux().redact(&line).1, 200_000);
    assert!(began.elapsed() < std::time::Duration::from_secs(60), "{:?}", began.elapsed());
}
