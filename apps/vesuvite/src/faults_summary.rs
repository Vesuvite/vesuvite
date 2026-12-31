use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static PATH: OnceLock<PathBuf> = OnceLock::new();
static EMITTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn arm(path: PathBuf) {
    let _ = PATH.set(path);
    #[cfg(target_os = "linux")]
    {
        static REGISTER: std::sync::Once = std::sync::Once::new();
        REGISTER.call_once(|| {
            vesuvite_win32_linux::set_pre_exit_hook(hook_emit);
            // SAFETY: `c_emit` is a plain `extern "C"` function that lives for the whole process.
            let _ = unsafe { libc::atexit(c_emit) };
        });
    }
}

#[cfg(target_os = "linux")]
fn hook_emit() {
    emit("pre-exit");
}

#[cfg(target_os = "linux")]
extern "C" fn c_emit() {
    emit("process exit");
}

pub(crate) fn emit(reason: &'static str) {
    emit_with_flag(&EMITTED, PATH.get().map(PathBuf::as_path), reason);
}

fn emit_with_flag(flag: &AtomicBool, path: Option<&Path>, reason: &'static str) {
    if flag.swap(true, Ordering::AcqRel) {
        return;
    }
    // First, so that log lines nobody took by now are in the count.
    vesuvite_core::log_queue::finish();
    let rows = vesuvite_core::faults::snapshot_nonzero();
    let file_text = if rows.is_empty() {
        "none\n".to_owned()
    } else {
        vesuvite_core::faults::format_table(&rows)
    };
    // The file before anything is said: a terminal that stands still must not hold it up.
    let written = path.map_or(Ok(()), |path| std::fs::write(path, file_text).map_err(|e| format!("{}: {e}", path.display())));
    let text = if rows.is_empty() {
        "faults         none".to_owned()
    } else {
        format!(
            "faults at exit ({reason}):\n{}",
            vesuvite_core::faults::format_table(&rows)
        )
    };
    vesuvite_core::say!("{text}");
    if rows.is_empty() {
        tracing::info!("faults: none");
    } else {
        tracing::info!("faults: {}", vesuvite_core::faults::format_compact_line(&rows));
    }
    if let Err(e) = written {
        vesuvite_core::say!("faults         could not write {e}");
    }
    vesuvite_core::log_queue::flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_core::{FaultCounter, FaultKind};

    static COUNTER: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "faults_summary_test", "emit_once");

    #[test]
    fn emit_writes_table_once_even_if_called_twice() {
        COUNTER.hit();
        let path = std::env::temp_dir().join(format!(
            "vesuvite-faults-summary-{}.log",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let flag = AtomicBool::new(false);

        emit_with_flag(&flag, Some(&path), "test");
        let first = std::fs::read_to_string(&path).expect("the summary file");
        assert!(first.contains("faults_summary_test"), "{first}");
        assert!(first.contains("emit_once"), "{first}");

        std::fs::write(&path, "sentinel").expect("overwrite");
        emit_with_flag(&flag, Some(&path), "test");
        let second = std::fs::read_to_string(&path).expect("the summary file");
        let _ = std::fs::remove_file(&path);
        assert_eq!(second, "sentinel");
    }

    /// A run whose log and terminal nobody reads: faults.log is there all the same, with the lines that were lost.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_log_that_stands_still_at_the_end_is_in_the_file() {
        const CHILD: &str = "VSV_FAULTS_SUMMARY_CHILD";
        if let Some(path) = std::env::var_os(CHILD) {
            vesuvite_core::log_queue::start().expect("the log's thread");
            // More than a pipe holds.
            for _ in 0..2_000 {
                vesuvite_core::note!("{}", "x".repeat(200));
            }
            arm(PathBuf::from(path));
            std::process::exit(0);
        }
        let path = std::env::temp_dir().join(format!("vesuvite-faults-standing-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let name = "faults_summary::tests::a_log_that_stands_still_at_the_end_is_in_the_file";
        let mut child = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(CHILD, &path)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("the child");
        let since = std::time::Instant::now();
        let ended = loop {
            if let Some(status) = child.try_wait().expect("the child's end") {
                break Some(status);
            }
            if since.elapsed() > std::time::Duration::from_secs(20) {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_file(&path);
        assert!(ended.is_some_and(|s| s.success()), "{ended:?}: the child waited for its reader");
        let row = text.lines().find(|l| l.contains("lines_lost")).unwrap_or_else(|| panic!("no count in: {text}"));
        let lost: u64 = row.split_whitespace().find_map(|w| w.parse().ok()).expect("a number");
        assert!((1_000..=2_000).contains(&lost), "{row}");
    }
}
