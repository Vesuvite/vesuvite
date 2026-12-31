//! The pictures that prove it ([`crate::dlssfg`]'s proof), from the title's presents to the files.

use std::path::{Path, PathBuf};

use super::*;

const FOLDER: &str = "VSV_FRAMEGEN_PROOF";

/// In the test's own process; the parent clears the folder away.
fn set_up(name: &str, at: &str) -> Option<(Title, PathBuf)> {
    let folder = std::env::temp_dir().join(format!("vesuvite-proof-{name}-{}", std::process::id()));
    let title = Title::set_up(&format!("proof::{name}"), true, &[(FOLDER, folder.to_str().unwrap()), ("VSV_FRAMEGEN_PROOF_AT", at), ("VSV_FRAMEGEN_PROOF_EVERY", "0")]);
    if title.is_none() {
        std::fs::remove_dir_all(&folder).expect("the child made it");
    }
    title.map(|title| (title, std::env::var_os(FOLDER).expect("set above").into()))
}

/// The files of the one run, once its text is there.
fn saved(folder: &Path) -> (PathBuf, Vec<String>) {
    let runs: Vec<_> = std::fs::read_dir(folder).expect("the folder").map(|e| e.unwrap().path()).collect();
    assert_eq!(runs.len(), 1, "{runs:?}");
    let run = runs.into_iter().next().unwrap();
    let there = (0..4_000).any(|_| {
        run.join("triple-1.txt").is_file() || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            false
        }
    });
    assert!(there, "nothing was saved in 20 s");
    let mut names: Vec<_> = std::fs::read_dir(&run).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    (run, names)
}

fn names(before: u32) -> Vec<String> {
    let after = before + 1;
    owned(&[&format!("triple-1-1-real-{before}.png"), &format!("triple-1-2-generated-between-{before}-and-{after}.png"), &format!("triple-1-3-real-{after}.png"), "triple-1.txt"])
}

#[test]
fn three_pictures_that_follow_each_other_are_saved_and_the_titles_thread_waits_for_nothing() {
    let Some((title, folder)) = set_up("three_pictures_that_follow_each_other_are_saved_and_the_titles_thread_waits_for_nothing", "3") else { return };
    title.going();
    let sends = || {
        let before = title.log.stage.submits();
        assert_eq!(title.frame(), PAIR);
        title.log.stage.submits() - before
    };
    let [first, second, after, later] = std::array::from_fn(|_| sends());
    assert_eq!([first, second, later], [after + 1, after + 1, after], "one list more at each of the two frames, and none behind them");
    let (run, there) = saved(&folder);
    assert_eq!(there, names(4));
    let (size, pixels) = crate::dlssfg::read_for_test(&run.join(&there[1]));
    assert_eq!((size, pixels.len()), (SIZE, 64 * 64));
    let text = std::fs::read_to_string(run.join("triple-1.txt")).unwrap();
    assert!(text.contains("generated picture number 3 of the run") && text.contains("title frames 5, generations submitted 3,"), "{text}");
    let waited = title.log.waited.lock().unwrap().clone();
    assert!(!waited.is_empty() && waited.iter().all(|name| name == "framegen proof"), "{waited:?}");
}

#[test]
fn a_gap_behind_the_first_picture_begins_again() {
    let Some((title, folder)) = set_up("a_gap_behind_the_first_picture_begins_again", "3") else { return };
    title.going();
    assert_eq!(title.frame(), PAIR, "the first picture of three is taken");
    assert_eq!(title.present(&[title.shown]), ALONE, "no dispatch");
    assert_eq!([title.frame(), title.frame(), title.frame()], [ANEW, PAIR, PAIR]);
    assert_eq!(saved(&folder).1, names(7), "of frame 4 there is nothing: no picture was generated behind it");
}

#[test]
fn what_is_read_back_stays_until_the_card_is_through() {
    let Some((title, folder)) = set_up("what_is_read_back_stays_until_the_card_is_through", "3") else { return };
    title.going();
    let buffers = || title.log.stage.gone().iter().filter(|gone| gone.starts_with("BufferId")).count();
    let before = buffers();
    // The fences say it is through, the card's own line does not: the slower of the two counts.
    title.log.stage.through(Some(title.log.stage.submits()));
    assert_eq!([title.frame(), title.frame()], [PAIR; 2]);
    saved(&folder);
    lands();
    assert_eq!(buffers(), before, "the card may still write them");
    title.log.stage.through(None);
    let gone = (0..2_000).any(|_| {
        lands();
        std::thread::sleep(std::time::Duration::from_millis(1));
        buffers() >= before + 2
    });
    assert!(gone, "both buffers go in the end");
}

#[test]
fn a_read_back_a_lost_device_may_have_is_never_freed() {
    let Some((title, _)) = set_up("a_read_back_a_lost_device_may_have_is_never_freed", "3") else { return };
    title.going();
    let buffers = || title.log.stage.gone().iter().filter(|gone| gone.starts_with("BufferId")).count();
    let log = title.log;
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    until_reaped();
    // The generating list goes through, the read-back behind it does not.
    title.log.stage.stops_at("submit", move || log.stage.goes_wrong(Wrong { lost_all: true, ..Wrong::default() }));
    title.queue.presents(title.shown);
    assert!(crate::dlssfg::kept_for_test() > 0, "kept for good");
    let before = buffers();
    crate::dlssfg::given_up_for_test("the test says so");
    for _ in 0..50 {
        lands();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(buffers(), before, "the card may still write it");
}
