use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use vesuvite_game::settings::{BLOCK_SIZE, SETTINGS, Target, When, size_of};

use super::{
    CAPTURE_HASH_ENV, CaptureHashEnvGuard, Opt, Pick, State, applying, capture_hash_env_active,
    capture_hash_env_active_in_mode, env_key_matches_mode, extra, file, get, legacy_ui_size,
    menu, ours, ours_status, parse, parse_capture_hash_env,
    parse_capture_hashes, parse_env_value, pipeline_inputs_enabled, pipeline_inputs_enabled_or,
    pipeline_inputs_in_menu, put, read_pipeline_inputs_in_menu, share, state,
};

pub(super) static STATE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn output_size_parses_exact_and_shorthand_presets() {
    let res = SETTINGS
        .iter()
        .find(|s| matches!(s.target, Target::OutputSize { .. }))
        .expect("resolution setting exists");
    let parsed_dims = |raw: &str| {
        parse(res, raw)
            .flatten()
            .map(|idx| size_of(res.choices[idx].value))
    };
    assert_eq!(parsed_dims("2560x1440"), Some((2560, 1440)));
    assert_eq!(parsed_dims("1440p"), Some((2560, 1440)));
    assert_eq!(parsed_dims("1080P"), Some((1920, 1080)));
    assert_eq!(parsed_dims("936p"), Some((1664, 936)));
    assert_eq!(parsed_dims("720p"), Some((1280, 720)));
    assert_eq!(parsed_dims("4k"), Some((3840, 2160)));
    assert_eq!(parsed_dims("2160p"), Some((3840, 2160)));
    assert_eq!(parse(res, "default"), Some(None));
    assert_eq!(parse(res, "800x600"), None);
}

#[test]
fn legacy_ui_size_only_uses_active_virtual_hud() {
    assert_eq!(legacy_ui_size(None), (3840, 2160));
    assert_eq!(legacy_ui_size(Some((5160, 2160))), (5160, 2160));
}

/// The title's first [`applying`] of a block holding its own `taa`:
/// with `taa` at default the block keeps the title's value (nothing of
/// ours goes in); an explicit 0, 1 or 2 is written over it. Either way
/// the title's value is read first. The only test of this module that
/// sets [`super::STATE`].
#[test]
fn taa_at_default_leaves_the_titles_value_untouched() {
    let _state_guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let taa = SETTINGS
        .iter()
        .find(|s| s.key == "taa")
        .expect("setting exists");
    let values: Vec<f64> = taa.choices.iter().map(|c| c.value).collect();
    assert_eq!(values, [0.0, 1.0, 2.0]);
    // Non-zero title value (`1` or `2` depending on profile).
    const TITLE: f64 = 2.0;
    // With `taa` at `pick`: the block's `taa` after the apply, and the
    // title's value as read.
    let apply = |pick: Pick| {
        *state() = Some(State {
            path: PathBuf::new(),
            file: file::File::parse(""),
            opts: vec![Opt {
                def: taa,
                wanted: pick,
                running: pick,
                queued: None,
                title: None,
                env: None,
            }],
            menu: menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        });
        let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = copy.as_mut_ptr().cast::<u8>();
        // SAFETY: our copy, BLOCK_SIZE bytes, on this thread only.
        let after = unsafe {
            put(block, taa.target, TITLE);
            applying(block);
            get(block, taa.target)
        };
        let title = state().take().and_then(|s| s.opts[0].title);
        (after, title)
    };
    assert_eq!(apply(None), (Some(TITLE), Some(TITLE)));
    for (i, c) in taa.choices.iter().enumerate() {
        assert_eq!(apply(Some(i)), (Some(c.value), Some(TITLE)), "taa {}", c.text);
    }
}

/// Parses an `upscaler_mode` env value directly via `parse_env_value` without mutating process env.
fn scale_from_env(value: &str) -> Option<(String, f64)> {
    let def = SETTINGS
        .iter()
        .find(|s| s.target == Target::UpscalerScale)
        .unwrap();
    parse_env_value(def, value).map(|v| (value.trim().to_owned(), v))
}

#[test]
fn upscaler_scale_env_takes_the_choice_names() {
    assert_eq!(
        scale_from_env("quality"),
        Some(("quality".to_owned(), 2.0 / 3.0))
    );
    assert_eq!(
        scale_from_env(" Ultra Performance "),
        Some(("Ultra Performance".to_owned(), 1.0 / 3.0))
    );
    assert_eq!(scale_from_env("NATIVE"), Some(("NATIVE".to_owned(), 1.0)));
    // A number still works, in range only.
    assert_eq!(scale_from_env("0.75"), Some(("0.75".to_owned(), 0.75)));
    assert_eq!(scale_from_env("0.2"), None);
    assert_eq!(scale_from_env("junk"), None);
}

#[test]
fn loading_fps_cap_defaults_ini_env_reset_and_status() {
    let def = SETTINGS
        .iter()
        .find(|s| s.target == Target::LoadingFpsCap)
        .expect("loading_fps_cap setting exists");
    assert_eq!(def.env, Some("VSV_LOADING_FPS_CAP"));

    ours(Target::LoadingFpsCap, None);
    assert_eq!(vesuvite_gpu::frame::loading_fps_cap(), vesuvite_gpu::frame::DEFAULT_LOADING_FPS_CAP);
    assert_eq!(vesuvite_gpu::frame::loading_fps_cap(), 60);

    for &(raw, expected_cap) in &[
        ("off", 0u32),
        ("0", 0),
        ("30", 30),
        ("60", 60),
        ("120", 120),
        ("default", 60),
    ] {
        let pick = parse(def, raw).unwrap_or_else(|| panic!("expected valid loading_fps_cap value: {raw}"));
        ours(Target::LoadingFpsCap, pick.map(|i| def.choices[i].value));
        assert_eq!(vesuvite_gpu::frame::loading_fps_cap(), expected_cap, "INI {raw}");
    }

    assert_eq!(parse_env_value(def, "off"), Some(0.0));
    assert_eq!(parse_env_value(def, " OFF "), Some(0.0));
    assert_eq!(parse_env_value(def, "0"), Some(0.0));
    assert_eq!(parse_env_value(def, " 45 "), Some(45.0));
    assert_eq!(parse_env_value(def, "120"), Some(120.0));
    assert_eq!(parse_env_value(def, "1000"), Some(1000.0));
    assert_eq!(parse_env_value(def, "1001"), None);
    assert_eq!(parse_env_value(def, "9999"), None);
    assert_eq!(parse_env_value(def, "junk"), None);

    let ini_30 = parse(def, "30").expect("30 parses");
    let opt = Opt {
        def,
        wanted: ini_30,
        running: ini_30,
        queued: None,
        title: None,
        env: parse_env_value(def, "45").map(|v| ("45".to_owned(), v)),
    };
    assert_eq!(opt.written(), Some(45.0));
    ours(Target::LoadingFpsCap, opt.written());
    assert_eq!(vesuvite_gpu::frame::loading_fps_cap(), 45);

    ours(Target::LoadingFpsCap, None);
    assert_eq!(vesuvite_gpu::frame::loading_fps_cap(), 60);
    assert_eq!(
        ours_status(Target::LoadingFpsCap),
        vesuvite_core::i18n::format("status.loading_cap_set", &[&60u32])
    );

    ours(Target::LoadingFpsCap, Some(0.0));
    assert_eq!(
        ours_status(Target::LoadingFpsCap),
        vesuvite_core::i18n::text("status.loading_cap_off")
    );

    ours(Target::LoadingFpsCap, None);
    assert_eq!(vesuvite_gpu::frame::loading_fps_cap(), vesuvite_gpu::frame::DEFAULT_LOADING_FPS_CAP);
}

#[test]
fn try_change_preserves_state_on_write_failure_and_persists_on_retry() {
    let dir = std::env::temp_dir().join(format!("vesuvite-try-change-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let settings_path = dir.join("settings.ini");
    std::fs::create_dir_all(&settings_path).expect("blocking dir created");

    let def = SETTINGS
        .iter()
        .find(|s| s.key == "upscaler_sharpening")
        .expect("upscaler_sharpening setting exists");
    let target_pick = parse(def, "0.5").expect("0.5 parses");
    assert!(target_pick.is_some());

    let mut s = State {
        path: settings_path.clone(),
        file: file::File::parse("[picture]\nupscaler_sharpening = default\n"),
        opts: vec![Opt {
            def,
            wanted: None,
            running: None,
            queued: None,
            title: None,
            env: None,
        }],
        menu: menu::Menu::default(),
        manager: None,
        live: true,
        applied: false,
    };

    let err = menu::try_change(&mut s, 0, target_pick);
    assert!(err.is_err(), "rename over directory must fail");
    assert_eq!(s.opts[0].wanted, None);
    assert_eq!(s.opts[0].running, None);
    assert_eq!(s.opts[0].queued, None);
    assert_eq!(s.file.text(), "[picture]\nupscaler_sharpening = default\n");

    std::fs::remove_dir(&settings_path).expect("blocking dir removed");
    menu::try_change(&mut s, 0, target_pick).expect("retry must succeed");
    assert_eq!(s.opts[0].wanted, target_pick);
    assert_eq!(s.opts[0].running, target_pick);
    assert!(s.file.text().contains("upscaler_sharpening = 0.5"));
    let on_disk = std::fs::read_to_string(&settings_path).expect("settings.ini written");
    assert!(on_disk.contains("upscaler_sharpening = 0.5"), "{on_disk:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn menu_try_helpers_preserve_state_on_write_failure_and_persist_on_retry() {
    let dir = std::env::temp_dir().join(format!("vesuvite-try-menu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let settings_path = dir.join("settings.ini");
    let menu_path = dir.join("menu_style.ini");
    std::fs::create_dir_all(&menu_path).expect("blocking menu_style.ini dir created");

    let mut s = State {
        path: settings_path,
        file: file::File::parse(""),
        opts: Vec::new(),
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };
    let initial_console = menu::series_s(&s);
    let initial_see = menu::see(&s);

    assert!(menu::try_set_value(&mut s, "custom_key", Some("val")).is_err());
    assert_eq!(menu::value(&s, "custom_key"), None);
    assert!(s.menu.initial_menu.is_none());

    assert!(menu::try_set_see(&mut s, 60).is_err());
    assert_eq!(menu::see(&s), initial_see);
    assert!(s.menu.initial_menu.is_none());

    assert!(menu::try_switch_console(&mut s).is_err());
    assert_eq!(menu::series_s(&s), initial_console);
    assert!(s.menu.initial_menu.is_none());

    std::fs::remove_dir(&menu_path).expect("blocking menu_style.ini dir removed");

    menu::try_set_see(&mut s, 60).expect("try_set_see retry succeeds");
    assert_eq!(menu::see(&s), 60);
    assert_eq!(menu::initial_value(&s, "see"), None);

    menu::try_switch_console(&mut s).expect("try_switch_console retry succeeds");
    assert_eq!(menu::series_s(&s), !initial_console);

    menu::try_set_values(&mut s, &[("custom_key", Some("val")), ("see", Some("40"))])
        .expect("try_set_values succeeds");
    assert_eq!(menu::value(&s, "custom_key").as_deref(), Some("val"));
    assert_eq!(menu::see(&s), 40);

    let on_disk = std::fs::read_to_string(&menu_path).expect("menu_style.ini written");
    assert!(on_disk.contains("custom_key = val"), "{on_disk:?}");
    assert!(on_disk.contains("see = 40"), "{on_disk:?}");
    let expected_console = if !initial_console { "series-s" } else { "series-x" };
    assert!(on_disk.contains(&format!("console = {expected_console}")), "{on_disk:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn veprof_actions_never_round_trip_or_edit_ini() {
    struct ScratchDir(PathBuf);
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = ScratchDir(std::env::temp_dir().join(format!("vesuvite-settings-veprof-{}-{id}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).expect("scratch dir");

    for key in ["*veprof", "veprof", "*card_times", "card_times"] {
        assert!(SETTINGS.iter().all(|s| s.key != key), "{key} must not be in SETTINGS");
        assert!(super::extra::STARTS.iter().all(|s| s.key != key), "{key} must not be in STARTS");
    }

    let status = super::CaptureStatus::unavailable();
    assert_eq!(status.phase, super::CapturePhase::Unavailable);
    assert_eq!(status.session_id, 0);
    assert!(!status.card_times);

    let raw_ini = "[picture]\nloading_fps_cap = default\nveprof = 1\ncard_times = 1\n";
    let settings_path = dir.0.join("settings.ini");
    std::fs::write(&settings_path, raw_ini).expect("seed settings.ini");

    let parsed = file::File::parse(raw_ini);
    assert_eq!(parsed.strays().count(), 0);
    assert_eq!(parsed.text(), raw_ini);

    let mut s = State {
        path: settings_path.clone(),
        file: parsed,
        opts: SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, queued: None, title: None, env: None })
            .collect(),
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };

    let exported = super::share::render(&super::share::snapshot(&s));
    let body: String = exported.lines().filter(|l| !l.starts_with(';')).collect::<Vec<_>>().join("\n");
    assert!(!body.to_ascii_lowercase().contains("veprof"), "{body}");
    assert!(!body.to_ascii_lowercase().contains("card_times"), "{body}");

    let import_ini = "[vesuvite-settings]\nversion = 1\n[settings]\nveprof = 1\ncard_times = 1\n[menu]\n*veprof = 1\n*card_times = 1\n";
    let planned = super::share::plan(&super::share::parse(import_ini).expect("import parses"));
    assert_eq!(planned.count(), 0);
    assert!(planned.skipped.is_empty());
    assert_eq!(planned.ignored, ["settings.veprof", "settings.card_times", "menu.*veprof", "menu.*card_times"]);

    let outcome = super::share::apply(&mut s, planned);
    assert_eq!((outcome.applied, outcome.skipped.len(), outcome.ignored), (0, 0, 4));
    assert!(!outcome.restart);
    assert_eq!(s.file.text(), raw_ini);
    assert_eq!(std::fs::read_to_string(&settings_path).expect("settings.ini"), raw_ini);
    assert!(!dir.0.join("menu_style.ini").exists());
}

#[test]
fn pipeline_inputs_persists_menu_style_ini_is_live_and_matches_capture_hash_predicate() {
    let _state_guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct StateResetGuard;
    impl Drop for StateResetGuard {
        fn drop(&mut self) {
            *state() = None;
        }
    }
    struct ScratchDir(PathBuf);
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _reset = StateResetGuard;
    *state() = None;

    let dir = ScratchDir(std::env::temp_dir().join(format!("vesuvite-pipeline-inputs-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).expect("scratch dir");
    let settings_path = dir.0.join("settings.ini");

    let pi_i = extra::start("pipeline_inputs").expect("pipeline_inputs in STARTS");
    assert_eq!(extra::STARTS[pi_i].values[0].0, "0");
    assert_eq!(extra::STARTS[pi_i].values[1].0, "1");
    assert_eq!(extra::default_index(pi_i), 0);
    assert!(extra::is_live(pi_i));
    assert!(!pipeline_inputs_in_menu(&settings_path));
    assert!(!pipeline_inputs_enabled());
    assert!(!pipeline_inputs_enabled_or(Some(&settings_path)));

    assert_eq!(parse_capture_hash_env(""), Vec::<String>::new());
    assert_eq!(parse_capture_hash_env("   "), Vec::<String>::new());
    assert_eq!(parse_capture_hash_env(",,, ; \t\r\n "), Vec::<String>::new());
    assert_eq!(parse_capture_hashes(None), Vec::<String>::new());
    assert_eq!(parse_capture_hashes(Some(",,, ; ")), Vec::<String>::new());
    assert_eq!(parse_capture_hash_env("deadbeef, cafe0123"), vec!["cafe0123", "deadbeef"]);
    assert_eq!(
        parse_capture_hashes(Some("  DEADBEEF ; cafe0123, deadbeef\t")),
        vec!["cafe0123", "deadbeef"]
    );

    for raw in [None, Some(""), Some("   "), Some(",,, ; \t ")] {
        let _env = CaptureHashEnvGuard::set(raw);
        assert!(!capture_hash_env_active(), "expected inactive for {raw:?}");
        assert!(!extra::fixed(pi_i), "expected unlocked F10 row for {raw:?}");
    }
    for raw in [Some("ab12"), Some("deadbeef, cafe0123"), Some(" ; CAFE0123 , ")] {
        let _env = CaptureHashEnvGuard::set(raw);
        assert!(capture_hash_env_active(), "expected active for {raw:?}");
        assert!(extra::fixed(pi_i), "expected env-locked F10 row for {raw:?}");
    }

    let _env = CaptureHashEnvGuard::set(None);
    let mut s = State {
        path: settings_path.clone(),
        file: file::File::parse(""),
        opts: SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, queued: None, title: None, env: None })
            .collect(),
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };
    assert_eq!(extra::current(&s, pi_i), 0);
    assert!(!extra::pending_restart(&s, pi_i));

    assert!(extra::set(&mut s, pi_i, 1).is_none());
    assert_eq!(extra::current(&s, pi_i), 1);
    assert!(!extra::pending_restart(&s, pi_i));
    let on_disk = std::fs::read_to_string(dir.0.join("menu_style.ini")).expect("menu_style.ini written");
    assert!(on_disk.contains("pipeline_inputs = 1"), "{on_disk:?}");
    assert!(pipeline_inputs_in_menu(&settings_path));
    assert!(pipeline_inputs_enabled_or(Some(&settings_path)));
    assert!(!pipeline_inputs_enabled());

    let exported = share::render(&share::snapshot(&s));
    assert!(exported.contains("pipeline_inputs = 1"), "{exported}");

    let mut reloaded = State {
        path: settings_path.clone(),
        file: file::File::parse(""),
        opts: SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, queued: None, title: None, env: None })
            .collect(),
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };
    assert_eq!(extra::current(&reloaded, pi_i), 1);

    assert!(extra::set(&mut reloaded, pi_i, 0).is_none());
    assert_eq!(extra::current(&reloaded, pi_i), 0);
    assert!(!pipeline_inputs_in_menu(&settings_path));

    let planned = share::plan(&share::parse(&exported).expect("exported settings parse"));
    let outcome = share::apply(&mut reloaded, planned);
    assert!(!outcome.restart);
    assert_eq!(extra::current(&reloaded, pi_i), 1);
    assert!(pipeline_inputs_in_menu(&settings_path));

    *state() = Some(reloaded);
    assert!(pipeline_inputs_enabled());
    assert!(pipeline_inputs_enabled_or(None));
    if let Some(live_s) = state().as_mut() {
        assert!(extra::set(live_s, pi_i, 0).is_none());
    }
    assert!(!pipeline_inputs_enabled());
    assert!(!pipeline_inputs_enabled_or(Some(&settings_path)));
    if let Some(live_s) = state().as_mut() {
        assert!(extra::set(live_s, pi_i, 1).is_none());
    }
    assert!(pipeline_inputs_enabled());
}

struct LocaleJsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> LocaleJsonParser<'a> {
    fn new(src: &'a str) -> Self {
        let src = src.strip_prefix('\u{feff}').unwrap_or(src);
        Self { src: src.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.src.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        match self.src.get(self.pos) {
            Some(&b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(&b) => Err(format!("expected {:?} at byte {}, got {:?}", expected as char, self.pos, b as char)),
            None => Err(format!("expected {:?} at EOF", expected as char)),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = *self.src.get(self.pos).ok_or("EOF in \\u escape")?;
            self.pos += 1;
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(format!("bad hex digit {:?}", b as char)),
            };
            val = (val << 4) | u16::from(digit);
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.src.get(self.pos).ok_or("EOF after \\")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("unpaired high surrogate in \\u escape".to_owned());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low surrogate in \\u escape".to_owned());
                            }
                            let cp = 0x10000 + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp).ok_or("invalid unicode escape")?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("unpaired low surrogate in \\u escape".to_owned());
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or("invalid unicode escape")?;
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("unsupported escape \\{}", other as char)),
                }
                continue;
            }
            if b < 0x20 {
                return Err(format!("control byte 0x{b:02X}"));
            }
            let rest = std::str::from_utf8(&self.src[self.pos..]).map_err(|e| e.to_string())?;
            let ch = rest.chars().next().unwrap();
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err("unterminated string".to_owned())
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_string()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                other => return Err(format!("unexpected array token {other:?}")),
            }
        }
    }

    fn parse_locale_messages(&mut self) -> Result<(String, Vec<(String, String)>), String> {
        self.expect(b'{')?;
        let mut tag = None;
        let mut messages = None;
        if self.peek() != Some(b'}') {
            loop {
                let field = self.parse_string()?;
                self.expect(b':')?;
                match field.as_str() {
                    "tag" => tag = Some(self.parse_string()?),
                    "name" => {
                        let _ = self.parse_string()?;
                    }
                    "aliases" => {
                        let _ = self.parse_string_array()?;
                    }
                    "messages" => {
                        self.expect(b'{')?;
                        let mut entries = Vec::new();
                        if self.peek() != Some(b'}') {
                            loop {
                                let k = self.parse_string()?;
                                self.expect(b':')?;
                                let v = self.parse_string()?;
                                entries.push((k, v));
                                match self.peek() {
                                    Some(b',') => self.pos += 1,
                                    Some(b'}') => {
                                        self.pos += 1;
                                        break;
                                    }
                                    other => return Err(format!("unexpected messages token {other:?}")),
                                }
                            }
                        } else {
                            self.pos += 1;
                        }
                        messages = Some(entries);
                    }
                    other => return Err(format!("unknown top-level key {other:?}")),
                }
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    other => return Err(format!("unexpected top-level token {other:?}")),
                }
            }
        } else {
            self.pos += 1;
        }
        if self.peek().is_some() {
            return Err(format!("trailing bytes at {}", self.pos));
        }
        Ok((tag.ok_or("missing tag")?, messages.ok_or("missing messages")?))
    }
}

#[test]
fn all_ten_locales_parse_utf8_and_have_pipeline_inputs_key_parity() {
    let locales_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&locales_dir)
        .expect("read locales dir")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 10, "expected 10 locale json files: {paths:?}");

    let mut catalogs: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for path in &paths {
        let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: invalid UTF-8 ({e})", path.display()));
        let (tag, entries) = LocaleJsonParser::new(&raw)
            .parse_locale_messages()
            .unwrap_or_else(|e| panic!("{}: invalid JSON ({e})", path.display()));
        for pair in entries.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "{}: keys out of sorted order {:?} >= {:?}",
                path.display(),
                pair[0].0,
                pair[1].0
            );
        }
        let map: BTreeMap<String, String> = entries.into_iter().collect();
        catalogs.insert(tag, map);
    }

    let en = catalogs.get("en").expect("en locale present");
    let en_keys: BTreeSet<&str> = en.keys().map(String::as_str).collect();
    for key in ["look.start.pipeline_inputs.label", "look.start.pipeline_inputs.about"] {
        assert!(en.get(key).is_some_and(|v| !v.trim().is_empty()), "en missing {key}");
        assert!(vesuvite_core::i18n::lookup(key).is_some_and(|v| !v.trim().is_empty()), "compiled i18n missing {key}");
    }
    for (tag, map) in &catalogs {
        let keys: BTreeSet<&str> = map.keys().map(String::as_str).collect();
        assert_eq!(keys, en_keys, "locale {tag} key-set mismatch vs en.json");
        for key in ["look.start.pipeline_inputs.label", "look.start.pipeline_inputs.about"] {
            assert!(
                map.get(key).is_some_and(|v| !v.trim().is_empty()),
                "locale {tag} missing or empty {key}"
            );
        }
    }
    assert!(!en.is_empty(), "en.json catalog must be non-empty");
    assert_eq!(vesuvite_core::i18n::languages().count(), 10);
    let tr = catalogs.get("tr").expect("tr locale present");
    assert!(
        tr.get("look.start.pipeline_inputs.about")
            .is_some_and(|v| v.starts_with("Gölgelendiricileri yeniden çalıştırmak için")),
        "unexpected tr look.start.pipeline_inputs.about: {:?}",
        tr.get("look.start.pipeline_inputs.about")
    );

    let surrogate_doc = "{\"tag\":\"test\",\"messages\":{\"emoji\":\"\\uD83D\\uDE00\"}}";
    let (stag, sentries) = LocaleJsonParser::new(surrogate_doc)
        .parse_locale_messages()
        .expect("valid UTF-16 surrogate pair must parse");
    assert_eq!(stag, "test");
    assert_eq!(sentries, vec![("emoji".to_owned(), "😀".to_owned())]);
    assert!(LocaleJsonParser::new("{\"tag\":\"test\",\"messages\":{\"bad\":\"\\uD83D\"}}").parse_locale_messages().is_err());
    assert!(LocaleJsonParser::new("{\"tag\":\"test\",\"messages\":{\"bad\":\"\\uDE00\"}}").parse_locale_messages().is_err());
}

#[test]
fn capture_hash_env_lookup_matches_os_case_sensitivity_semantics() {
    assert!(env_key_matches_mode("vsv_capture_hash", CAPTURE_HASH_ENV, true));
    assert!(env_key_matches_mode("Vsv_Capture_Hash", CAPTURE_HASH_ENV, true));
    assert!(!env_key_matches_mode("vsv_capture_hash", CAPTURE_HASH_ENV, false));
    assert!(env_key_matches_mode("VSV_CAPTURE_HASH", CAPTURE_HASH_ENV, false));

    let mixed = vec![
        (std::ffi::OsString::from("vsv_capture_hash"), std::ffi::OsString::from("DEADBEEF, cafe0123")),
    ];
    assert!(capture_hash_env_active_in_mode(mixed.clone(), true));
    assert!(!capture_hash_env_active_in_mode(mixed.clone(), false));

    let exact = vec![
        (std::ffi::OsString::from("VSV_CAPTURE_HASH"), std::ffi::OsString::from("cafe0123")),
    ];
    assert!(capture_hash_env_active_in_mode(exact.clone(), true));
    assert!(capture_hash_env_active_in_mode(exact, false));

    let pi_i = extra::start("pipeline_inputs").expect("pipeline_inputs in STARTS");
    let _guard = CaptureHashEnvGuard::set_pairs(mixed);
    assert_eq!(capture_hash_env_active(), cfg!(windows));
    assert_eq!(extra::fixed(pi_i), cfg!(windows));
}

#[test]
fn every_capture_input_variable_locks_the_menu_row_on_and_names_itself() {
    let pi_i = extra::start("pipeline_inputs").expect("pipeline_inputs in STARTS");
    let pairs = |list: &[(&str, &str)]| -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
        list.iter().map(|&(k, v)| (k.into(), v.into())).collect()
    };
    for (var, value) in [
        ("VSV_CAPTURE_HASH", "cafe0123"),
        ("VSV_MICRO_CAPTURE_HASH", "cafe0123"),
        ("VSV_CAPTURE_INPUTS", "1"),
        ("VSV_CAPTURE_INPUTS", " Yes "),
        ("VSV_CAPTURE_INPUTS", "true"),
        ("VSV_CAPTURE_INPUTS", "on"),
    ] {
        let _guard = CaptureHashEnvGuard::set_pairs(pairs(&[(var, value)]));
        assert!(capture_hash_env_active(), "{var}={value}");
        assert!(extra::fixed(pi_i), "{var}={value}");
        assert_eq!(extra::fixed_by(pi_i), var);
    }
    for (var, value) in [
        ("VSV_MICRO_CAPTURE_HASH", " ,; "),
        ("VSV_CAPTURE_INPUTS", ""),
        ("VSV_CAPTURE_INPUTS", "0"),
        ("VSV_CAPTURE_INPUTS", "off"),
    ] {
        let _guard = CaptureHashEnvGuard::set_pairs(pairs(&[(var, value)]));
        assert!(!capture_hash_env_active(), "{var}={value}");
        assert!(!extra::fixed(pi_i), "{var}={value}");
    }
    let _guard = CaptureHashEnvGuard::set_pairs(pairs(&[("VSV_CAPTURE_INPUTS", "1"), ("VSV_MICRO_CAPTURE_HASH", "ab12")]));
    assert_eq!(extra::fixed_by(pi_i), "VSV_MICRO_CAPTURE_HASH");
}

#[test]
fn pipeline_inputs_in_menu_distinguishes_not_found_from_io_errors() {
    struct ScratchDir(PathBuf);
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = ScratchDir(std::env::temp_dir().join(format!("vesuvite-pi-menu-io-{}-{id}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).expect("scratch dir");
    let settings_path = dir.0.join("settings.ini");
    let menu_path = dir.0.join("menu_style.ini");

    assert_eq!(read_pipeline_inputs_in_menu(&settings_path).expect("NotFound defaults cleanly"), false);
    assert!(!pipeline_inputs_in_menu(&settings_path));

    std::fs::write(&menu_path, "pipeline_inputs = 1\n").expect("write menu_style.ini");
    assert_eq!(read_pipeline_inputs_in_menu(&settings_path).expect("enabled read"), true);
    assert!(pipeline_inputs_in_menu(&settings_path));

    std::fs::remove_file(&menu_path).expect("remove file");
    std::fs::create_dir_all(&menu_path).expect("create dir at menu_style.ini");
    let dir_err = read_pipeline_inputs_in_menu(&settings_path).expect_err("directory must return I/O error");
    assert_ne!(dir_err.kind(), std::io::ErrorKind::NotFound);
    assert!(!pipeline_inputs_in_menu(&settings_path));

    std::fs::remove_dir(&menu_path).expect("remove dir");
    std::fs::write(&menu_path, [0xFFu8, 0xFE, 0xFD]).expect("write invalid utf8");
    let utf8_err = read_pipeline_inputs_in_menu(&settings_path).expect_err("invalid UTF-8 must return I/O error");
    assert_eq!(utf8_err.kind(), std::io::ErrorKind::InvalidData);
    assert!(!pipeline_inputs_in_menu(&settings_path));
}

#[test]
fn the_settings_table_and_the_layer_agree_on_frame_generation() {
    let _alone = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let def = |key: &str| SETTINGS.iter().find(|s| s.key == key).expect("setting");
    let (each, by) = (def("frame_generation"), def("frame_generator"));
    assert_eq!([each.when, by.when], [When::Now; 2]);
    assert_eq!((each.target.layer_default(), by.target.layer_default()), (Some("off"), Some("DLSS")));
    // `2x` is one generated to each frame, in the file and in the variable.
    for (n, choice) in each.choices.iter().enumerate() {
        assert_eq!((choice.value, parse_env_value(each, choice.text)), (n as f64, Some(n as f64)), "{}", choice.text);
        assert_eq!(choice.text, if n == 0 { "off".to_owned() } else { format!("{}x", n + 1) });
    }
    ours(Target::FrameGeneration, Some(1.0));
    assert_eq!(ours_status(Target::FrameGeneration), vesuvite_core::i18n::text("status.fg_no_dlss"), "no DLSS in this process");
    ours(Target::FrameGeneration, None);
    assert_eq!(ours_status(Target::FrameGeneration), "");
}

#[test]
fn a_saved_frame_generation_is_named_in_the_log_at_the_start() {
    let def = SETTINGS.iter().find(|s| s.key == "frame_generation").expect("setting");
    let path = Path::new("/saved/settings.ini");
    let line = |pick, env: Option<(&str, f64)>| {
        let env = env.map(|(text, value)| (text.to_owned(), value));
        super::generation_line(&super::Opt { def, wanted: pick, running: pick, queued: None, title: None, env }, path)
    };
    assert_eq!([line(None, None), line(Some(0), None), line(Some(1), Some(("off", 0.0)))], [None, None, None]);
    assert_eq!(line(Some(3), None).unwrap(), "frame generation: asked by the saved setting frame_generation = 4x in /saved/settings.ini");
    assert_eq!(line(None, Some(("2x", 1.0))).unwrap(), "frame generation: asked by the environment, VSV_FRAME_GENERATION=2x");
}
