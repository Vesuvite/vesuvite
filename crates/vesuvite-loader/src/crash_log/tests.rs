use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::*;

const CHILD: &str = "VSV_CRASH_LOG_CHILD";
const NAME: &str = "crash_log::tests::a_pipe_that_stands_still_does_not_swallow_a_report";

/// Fills the log's pipe, which nobody reads, and then crashes in the way asked for.
fn child(file: PathBuf, way: &str) {
    vesuvite_core::log_queue::start().unwrap();
    for _ in 0..2_000 {
        vesuvite_core::note!("{}", "x".repeat(200));
    }
    log_crashes_to(file);
    note_title_output("the title's reason");
    match way {
        "gpu" => log_crash("host GPU failure"),
        "panic" => panic!("host GPU failure"),
        _ => {
            let mut context = crate::linux::seh::Win64Context::default();
            context.rax = 0x1234_5678;
            let mut record = crate::linux::seh::ExceptionRecord::default();
            record.exception_code = crate::linux::signal::EXCEPTION_ILLEGAL_INSTRUCTION;
            record.exception_address = child as *mut _;
            let info = crate::linux::seh::ExceptionPointers { exception_record: &mut record, context_record: &mut context };
            // SAFETY: a record and a context of our own; the code at the address is this function's.
            unsafe { crate::report_unhandled(&info) };
        }
    }
}

#[test]
fn a_pipe_that_stands_still_does_not_swallow_a_report() {
    if let Some(file) = std::env::var_os(CHILD) {
        return child(file.into(), &std::env::var("VSV_CRASH_LOG_WAY").unwrap());
    }
    for (way, wanted) in [("gpu", "host GPU failure"), ("panic", "host GPU failure"), ("fault", "rax 0x12345678")] {
        let file = std::env::temp_dir().join(format!("vesuvite-crash-log-{way}-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(CHILD, &file)
            .env("VSV_CRASH_LOG_WAY", way)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // The child then stands in its print for ever: the file is all there is.
        let (since, mut text) = (Instant::now(), String::new());
        while !text.contains("title said: the title's reason\n\n") && since.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(20));
            text = std::fs::read_to_string(&file).unwrap_or_default();
        }
        let _ = child.kill();
        let _ = child.wait();
        let _ = std::fs::remove_file(&file);
        assert!(text.starts_with("unix time ") && text.contains(wanted), "{way}: {text}");
        assert!(text.ends_with("title said: the title's reason\n\n"), "{way}: {text}");
    }
}
