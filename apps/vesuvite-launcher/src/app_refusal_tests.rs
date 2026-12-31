//! What a player sees of a start the game refused, from the child's last words to the window.

use std::ffi::OsString;

use super::*;
use crate::model::{EnvProfile, ExitInfo, LogStream, SetupReason};
use crate::ui::fixtures::{Harness, model_fixture, model_with_readiness};
use crate::ui::render_for_test;

const LOG_BUTTON: &str = "Create Redacted Log Bundle";
const KINDS: [&str; 7] = ["addresses", "device", "graphics_heap", "memory", "placed_maps", "switch", "title_memory"];

/// The game's own sentences, from the texts it writes them from.
fn sentence(language: &str, kind: &str) -> &'static str {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    vesuvite_core::i18n::set_language(Some(language));
    vesuvite_core::i18n::lookup(&format!("start.no_records_{kind}")).expect("its sentence")
}

fn ended(code: i32) -> ExitInfo {
    ExitInfo { code: Some(code), success: false, killed_by_launcher: false }
}

fn after(said: Option<&str>, code: i32) -> AppModel {
    let (mut model, mut local) = (model_fixture(), UiLocal::default());
    let mut events = vec![Event::GameStarted { pid: 1, veprof: None }];
    events.extend(said.map(|said| Event::StartRefused(said.into())));
    events.push(Event::GameExited { exit: ended(code) });
    for event in events {
        let _ = apply(&mut model, &mut local, event);
    }
    model
}

fn shown(model: &AppModel) -> String {
    render_for_test(model, &mut UiLocal::default(), egui::vec2(1440.0, 1800.0)).0.join("\n")
}

#[test]
fn the_window_shows_the_games_sentence_in_every_language_and_keeps_the_log_button() {
    let mut languages = 0;
    for (language, _) in vesuvite_core::i18n::languages() {
        languages += 1;
        for kind in KINDS {
            let said = sentence(language, kind);
            let text = shown(&after(Some(said), 78));
            assert!(text.contains(said) && text.contains(LOG_BUTTON), "{language} {kind}:\n{text}");
            assert!(!text.contains("closed unexpectedly"), "{language} {kind}");
        }
    }
    assert_eq!(languages, 10);
}

#[test]
fn the_log_button_leads_to_the_report() {
    let model = after(Some(sentence("en", "memory")), 78);
    let done = Harness::new().click_text(&model, &mut UiLocal::default(), LOG_BUTTON);
    assert!(done.contains(&Action::Navigate(Screen::Report)), "{done:?}");
}

#[test]
fn a_refused_start_without_a_sentence_says_so_and_a_crash_is_still_one() {
    let missing = shown(&after(None, 78));
    assert!(missing.contains(refusal::MISSING) && missing.contains(LOG_BUTTON), "{missing}");
    let crash = shown(&after(None, 1));
    assert!(crash.contains("The game closed unexpectedly.") && !crash.contains(refusal::MISSING), "{crash}");
}

#[test]
fn the_next_start_forgets_the_last_sentence() {
    let mut model = after(Some("old words"), 78);
    let mut local = UiLocal::default();
    let _ = apply(&mut model, &mut local, Event::GameStarted { pid: 2, veprof: None });
    assert!(!shown(&model).contains("old words"));
    let _ = apply(&mut model, &mut local, Event::GameExited { exit: ended(78) });
    let text = shown(&model);
    assert!(text.contains(refusal::MISSING) && !text.contains("old words"), "{text}");
}

#[test]
fn a_refused_preparation_shows_the_sentence_on_home_and_on_its_own_page() {
    let mut model = model_with_readiness(CacheReadiness::NeedsSetup { reason: SetupReason::NeverPrepared });
    let mut local = UiLocal::default();
    let said = sentence("en", "device");
    let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });
    for (level, text) in [(LogLevel::Error, "2026-12-29T07:00:00Z ERROR vesuvite_gpu: start refused"), (LogLevel::Plain, said)] {
        let _ = apply(&mut model, &mut local, Event::PrewarmLine(LogLine { stream: LogStream::Stderr, level, text: text.into() }));
    }
    let _ = apply(&mut model, &mut local, Event::PrewarmExited { exit: ended(78), summary: None });
    for screen in [Screen::Home, Screen::Shaders] {
        model.screen = screen;
        let text = shown(&model);
        assert!(text.contains(said) && !text.contains("You can still play"), "{screen:?}:\n{text}");
    }
}

/// After Play, from the process that prepares to the page: what it wrote as it ends is what is shown, and the game is not started.
#[cfg(unix)]
#[test]
fn a_preparation_that_ends_as_refused_shows_its_sentence_on_the_shader_page() {
    let said = sentence("de", "memory");
    let script = format!("echo 'pipelines      kept in /x'; printf '\\033[2m2026-12-29T07:00:00Z\\033[0m \\033[31mERROR\\033[0m vesuvite_gpu: start refused\\n' >&2; echo \"{said}\" >&2; exit 78");
    let spec = CommandSpec {
        program: PathBuf::from("sh"),
        args: vec![OsString::from("-c"), OsString::from(script)],
        env: EnvProfile::default(),
        cwd: None,
    };
    let (tx, rx) = mpsc::channel::<Event>();
    let _child = runner::spawn(JobKind::Prepare, &spec, None, None, Arc::new(Mutex::new(tx))).expect("spawn");
    let mut model = model_with_readiness(CacheReadiness::NeedsSetup { reason: SetupReason::NeverPrepared });
    let mut local = UiLocal::default();
    loop {
        let event = rx.recv_timeout(Duration::from_secs(20)).expect("its exit");
        let ends = matches!(event, Event::PrewarmExited { .. });
        let _ = apply(&mut model, &mut local, event);
        if ends {
            break;
        }
    }
    model.screen = Screen::Shaders;
    let text = shown(&model);
    assert!(text.contains(said) && !text.contains("You can still play"), "{text}");
    assert!(!model.game_running() && model.pending_launch.is_none());
}

#[cfg(unix)]
#[test]
fn the_last_words_of_a_child_reach_the_launcher() {
    let run = |script: &str| {
        let spec = CommandSpec {
            program: PathBuf::from("sh"),
            args: vec![OsString::from("-c"), OsString::from(script)],
            env: EnvProfile::default(),
            cwd: None,
        };
        let (tx, rx) = mpsc::channel::<Event>();
        let _child = runner::spawn(JobKind::Game, &spec, None, None, Arc::new(Mutex::new(tx))).expect("spawn");
        let mut said = None;
        loop {
            match rx.recv_timeout(Duration::from_secs(20)).expect("its exit") {
                Event::StartRefused(words) => said = Some(words),
                Event::GameExited { exit } => return (said, exit.code),
                _ => {}
            }
        }
    };
    let words = sentence("tr", "graphics_heap");
    let script = |code: u8| format!("echo 'console Series X'; echo '2026-12-29T07:00:00Z ERROR vesuvite: start refused' >&2; echo \"{words}\" >&2; echo late; exit {code}");
    assert_eq!(run(&script(78)), (Some(words.to_owned()), Some(78)));
    assert_eq!(run(&script(1)), (None, Some(1)));
    assert_eq!(run("exit 78"), (None, Some(78)));
}

/// Pictures of the window, drawn on the processor: `W12_PICTURES=<folder> cargo test .. window_pictures -- --ignored`.
#[test]
#[ignore = "writes pictures into the folder W12_PICTURES names"]
fn window_pictures() {
    let folder = PathBuf::from(std::env::var_os("W12_PICTURES").expect("W12_PICTURES"));
    for language in ["en", "de", "tr"] {
        for kind in KINDS {
            let picture = crate::ui::picture::draw(&after(Some(sentence(language, kind)), 78), theme::size::WINDOW.into(), 1.5);
            fs::write(folder.join(format!("{language}-{kind}.ppm")), picture).expect("written");
        }
    }
    fs::write(folder.join("missing.ppm"), crate::ui::picture::draw(&after(None, 78), theme::size::WINDOW.into(), 1.5)).expect("written");
}
