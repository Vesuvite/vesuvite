//! `crashes.log`: every report of a crash goes into this file first and is printed after it, so that a terminal or
//! pipe that stands still cannot swallow it.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

static LOG: OnceLock<PathBuf> = OnceLock::new();

/// The title's last lines of debug output, kept for crash reports.
static SAID: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
const SAID_LINES: usize = 8;

/// Also appends every unhandled-exception report and panic to `file`, so a crash can be read after the console is gone.
pub fn log_crashes_to(file: PathBuf) {
    if LOG.set(file).is_ok() {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let mut report = Report::new(LOG.get().map(PathBuf::as_path));
            report.keep(&format!("vesuvite: panic on thread {:?}: {info}", std::thread::current().name().unwrap_or("?")));
            report.close();
            print(info);
        }));
    }
}

/// Appends a failure that is not an exception (the host GPU's) to the crash log, with the title's last debug output,
/// and prints it.
pub fn log_crash(text: &str) {
    let mut report = Report::start(true);
    report.line(text);
    report.end();
}

/// Remembers a line the title sent to the debugger.
pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

/// The kept lines, one per report line; nothing if another thread holds them (it may be the one that faulted).
fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    said.iter().map(|l| format!("  title said: {l}\n")).collect()
}

/// One report of a crash. A line is in the file as soon as it is found, so a fault while unwinding does not lose the
/// lines before it; the whole is printed at the end. Without a file each line is printed as it is found.
pub(crate) struct Report {
    file: Option<File>,
    text: String,
    /// There is no file: print at once.
    direct: bool,
    /// The title's last output belongs to it.
    fatal: bool,
}

impl Report {
    /// `to_file` is not set for an exception the title may still handle: that one is printed alone.
    pub(crate) fn start(to_file: bool) -> Self {
        let mut report = Self::new(LOG.get().filter(|_| to_file).map(PathBuf::as_path));
        report.fatal = to_file;
        if report.direct {
            // The lines said before the fault come before its report.
            vesuvite_core::log_queue::flush();
        }
        report
    }

    fn new(path: Option<&Path>) -> Self {
        let mut report = Self { file: None, text: String::new(), direct: true, fatal: true };
        let Some(path) = path else { return report };
        match File::options().create(true).append(true).open(path) {
            Ok(file) => (report.file, report.direct) = (Some(file), false),
            Err(e) => print(&format!("vesuvite: {} cannot be written: {e}\n", path.display())),
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        report.write(&format!("unix time {now}, process {}\n", std::process::id()));
        report
    }

    /// Into the file alone.
    fn write(&mut self, text: &str) {
        let Some(file) = &mut self.file else { return };
        if let Err(e) = file.write_all(text.as_bytes()) {
            self.text.push_str(&format!("vesuvite: the crash log cannot be written: {e}\n"));
            self.file = None;
        }
    }

    fn keep(&mut self, line: &str) {
        self.write(&format!("{line}\n"));
    }

    pub(crate) fn line(&mut self, line: &str) {
        if self.direct {
            return print(&format!("{line}\n"));
        }
        self.text.push_str(line);
        self.text.push('\n');
        self.keep(line);
    }

    /// The title's last output and the empty line that ends a report in the file.
    fn close(&mut self) {
        if !self.fatal {
            return;
        }
        let said = title_output();
        self.write(&format!("{said}\n"));
        self.text.push_str(&said);
    }

    pub(crate) fn end(mut self) {
        self.close();
        vesuvite_core::log_queue::flush();
        print(&self.text);
    }
}

/// Straight to the terminal: the process is ending, and there is nowhere left to say that this failed.
fn print(text: &str) {
    let _ = io::stderr().write_all(text.as_bytes());
}

#[cfg(all(test, target_os = "linux"))]
mod tests;
