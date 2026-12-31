//! Prints one block of text about every Vulkan device of this PC: whether its driver gives buffers the addresses vesuvite needs. See README.md.

mod answers;
mod cpu;
mod extras;
mod gpu;
#[cfg(target_os = "linux")]
mod low;
mod needs;
mod os;
mod ranges;
mod report;
mod shared;
mod tries;
mod verdict;
mod words;

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use answers::{Answer, Answers};
use words::Words;

/// Begins a line for the parent alone.
const STEP: char = '\u{2}';
/// Exit code of a child asked for a device behind the last.
const PAST: i32 = 3;
/// Exit code of a child that got no answer about any device, and said why.
const NO_DRIVER: i32 = 4;
/// Exit code of a child whose device has another name than the one asked for.
const OTHER_NAME: i32 = 5;
const DEVICES: usize = 8;
/// A test that says nothing for so long is ended. Longer than a submission may take (`report/full/work.rs`), so that the child says it first.
const SILENCE: Duration = Duration::from_secs(20);

fn main() {
    match Words::read(std::env::args().skip(1)) {
        Some(words) => match words.index {
            Some(index) => std::process::exit(report::device(index, &words)),
            None => parent(&words),
        },
        None => {
            eprintln!("vesuvite-boot-probe: start it as it is and copy what it prints. It takes two words, both explained in README.md: --work, and --device-name with a part of a device's name");
            std::process::exit(2);
        }
    }
}

fn parent(words: &Words) {
    println!("Copy everything between the two lines and paste it back to us.\n");
    println!("========== vesuvite boot probe {} ==========", env!("CARGO_PKG_VERSION"));
    println!("System: {}", os::name());
    let failed = cpu::failures();
    println!("CPU addresses of the title, before any driver: {}", if failed.is_empty() { "yes, all 8 ranges" } else { "NOT all" });
    for line in &failed {
        println!("  {line}");
    }
    if let Some(name) = &words.name {
        println!("Only devices with \"{name}\" in their name, by --device-name");
    }
    let (mut seen, mut silent) = (0, None);
    for index in 0..DEVICES {
        match child(index, words) {
            End::Past | End::NoDriver => break,
            End::Said => seen += 1,
            End::OtherName => {}
            End::Nothing(why) => {
                println!("Device {}: {why}", index + 1);
                silent = Some("this device was not looked at");
                break;
            }
        }
    }
    if let Some(why) = silent.or((seen == 0).then_some("no device was looked at")).filter(|_| words.work) {
        println!("{}", answers::work_line(&Answer::NotTried(why.into())));
    }
    println!("\nDevices looked at: {seen}. Not tried by this program: {}the game itself.", if words.work { "" } else { "work on the card, " });
    println!("========== end ==========");
    os::hold_window();
}

enum End {
    Past,
    NoDriver,
    /// `--device-name` asks for another.
    OtherName,
    Said,
    /// Not a word came: another device will do no better.
    Nothing(String),
}

/// One device in a process of its own: a driver that crashes or hangs takes only that down.
fn child(index: usize, words: &Words) -> End {
    let program = match std::env::current_exe() {
        Ok(program) => program,
        Err(error) => return End::Nothing(format!("this program does not find itself: {:?}", error.kind())),
    };
    let started = Command::new(program).args(words.for_child(index)).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn();
    let mut child = match started {
        Ok(child) => child,
        Err(error) => return End::Nothing(format!("the test did not start: {:?}", error.kind())),
    };
    let (send, lines) = mpsc::channel();
    let out = child.stdout.take().expect("piped");
    std::thread::spawn(move || BufReader::new(out).lines().map_while(Result::ok).try_for_each(|line| send.send(line)));
    let (mut doing, mut said, mut hangs) = (String::from("starting"), false, false);
    loop {
        match lines.recv_timeout(SILENCE) {
            Ok(line) => match line.strip_prefix(STEP) {
                Some(step) => doing = step.to_owned(),
                None => {
                    if !said {
                        println!();
                    }
                    said = true;
                    println!("{line}");
                }
            },
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                hangs = true;
                if let Err(error) = child.kill() {
                    println!("The hanging test could not be ended: {:?}", error.kind());
                }
                break;
            }
        }
    }
    // A driver that hangs in the kernel does not let its process go: it is left behind.
    let code = if hangs { None } else { child.wait().ok().and_then(|status| status.code()) };
    match code {
        Some(PAST) => return End::Past,
        Some(0) => return End::Said,
        Some(NO_DRIVER) => return End::NoDriver,
        Some(OTHER_NAME) => return End::OtherName,
        _ => {}
    }
    let what = match (hangs, code) {
        (true, _) => format!("said nothing for {} seconds and was ended", SILENCE.as_secs()),
        (false, Some(code)) => format!("ended the test (code {code:#x})"),
        (false, None) => "crashed the test".to_owned(),
    };
    let why = format!("the driver {what} at this step: {doing}");
    if !said {
        return End::Nothing(why);
    }
    println!("STOPPED: {why}\nAnswers (what was said above still counts):");
    for line in stopped(words.work, &doing, &why).lines() {
        println!("  {line}");
    }
    End::Said
}

/// The answers of a child that ended while it was `doing` something; `work`: the card was to work.
fn stopped(work: bool, doing: &str, why: &str) -> Answers {
    let open = || Answer::NotTried("the test was stopped".into());
    let work = work.then(|| if doing.starts_with(report::SUBMISSION) { Answer::No(why.into()) } else { open() });
    Answers { work, ..Answers::open("the test was stopped", open()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stopped_test_answers_for_the_work_that_was_asked_for() {
        let line = |work, doing| stopped(work, doing, "why").lines().into_iter().find(|line| line.starts_with("12."));
        assert_eq!(line(false, "submission 2 of 3, x"), None);
        assert!(line(true, "creating the device").unwrap().contains("NOT TRIED (the test was stopped)"));
        assert!(line(true, "submission 2 of 3, x").unwrap().ends_with("NO (why)"));
    }
}
