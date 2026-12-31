//! The log's own thread. A line written straight to a file on a busy disk, or to a pipe whose reader stands still,
//! holds the thread that says it: 3.8 s in one run, in the middle of a frame. So lines wait here in memory and only
//! this thread writes them. Nobody waits for it: what does not fit is counted, and the log says how much is missing.

use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use tracing_subscriber::fmt::MakeWriter;

use crate::faults::{FaultCounter, FaultKind};

/// Bytes that may wait: some minutes of a release build's lines.
const WAITING: usize = 8 << 20;
/// Room beyond that for errors alone.
const FOR_ERRORS: usize = 1 << 20;
/// How long the end of the process waits for the last lines, at the most.
const LAST_LINES: Duration = Duration::from_secs(2);

static LOST: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "log", "lines_lost").what("log lines lost: the log's file or pipe stood still or refused them");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum To {
    Log,
    Terminal,
}

#[derive(Default)]
struct Waiting {
    lines: Vec<(To, Vec<u8>)>,
    bytes: usize,
    lost: u64,
}

struct Queue {
    waiting: Mutex<Waiting>,
    said: Condvar,
    lost: &'static FaultCounter,
    /// Lines taken in and lines written, so the end can wait without a lock (it may come in a signal handler).
    taken: AtomicU64,
    written: AtomicU64,
    /// What `written` was when a flush last gave up; the next one does not wait for the same line again.
    stood_at: AtomicU64,
}

impl Queue {
    const fn new(lost: &'static FaultCounter) -> Self {
        Self {
            waiting: Mutex::new(Waiting { lines: Vec::new(), bytes: 0, lost: 0 }),
            said: Condvar::new(),
            lost,
            taken: AtomicU64::new(0),
            written: AtomicU64::new(0),
            stood_at: AtomicU64::new(u64::MAX),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Never waits for the writer: a line that does not fit is counted as lost.
    fn put(&self, to: To, line: &[u8], error: bool) {
        let room = if error { WAITING + FOR_ERRORS } else { WAITING };
        let line = line.to_vec();
        let mut waiting = self.lock();
        if waiting.bytes + line.len() > room {
            waiting.lost += 1;
            drop(waiting);
            self.lost.hit();
            return;
        }
        waiting.bytes += line.len();
        waiting.lines.push((to, line));
        self.taken.fetch_add(1, Ordering::Release);
        drop(waiting);
        self.said.notify_one();
    }

    /// Writes for ever, everything waiting at a time and outside the lock.
    fn write(&self, log: &mut dyn Write, terminal: &mut dyn Write) -> ! {
        // Lost lines the log does not tell of yet.
        let mut missing = 0;
        loop {
            let (lines, lost) = {
                let mut waiting = self.lock();
                while waiting.lines.is_empty() {
                    waiting = self.said.wait(waiting).unwrap_or_else(|e| e.into_inner());
                }
                waiting.bytes = 0;
                (std::mem::take(&mut waiting.lines), std::mem::take(&mut waiting.lost))
            };
            missing += lost;
            let last = lines.len() - 1;
            for (i, (to, line)) in lines.iter().enumerate() {
                let done = match to {
                    To::Terminal => terminal.write_all(line).and_then(|()| terminal.flush()),
                    To::Log => log.write_all(line),
                };
                // A closed terminal or a full disk ends no run: the count goes into faults.log.
                if done.is_err() {
                    missing += 1;
                    self.lost.hit();
                }
                // The last line counts as written once the notice after it is.
                if i == last && missing > 0 {
                    let notice = format!("vesuvite: the log's file or pipe stood still or refused them: {missing} lines are missing here\n");
                    if log.write_all(notice.as_bytes()).is_ok() {
                        missing = 0;
                    }
                }
                self.written.fetch_add(1, Ordering::Release);
            }
        }
    }

    /// Waits for the lines said so far and returns how many of them are still not written; takes no lock and
    /// allocates nothing.
    fn flush(&self, most: Duration) -> u64 {
        let (upto, start) = (self.taken.load(Ordering::Acquire), Instant::now());
        loop {
            let written = self.written.load(Ordering::Acquire);
            if written >= upto {
                return 0;
            }
            if written == self.stood_at.load(Ordering::Relaxed) {
                return upto - written;
            }
            if start.elapsed() >= most {
                self.stood_at.store(written, Ordering::Relaxed);
                return upto - written;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// [`Queue::flush`] for the last time: what is not written by now is lost.
    fn finish(&self, most: Duration) {
        let unwritten = self.flush(most);
        if unwritten > 0 {
            self.lost.add(unwritten);
        }
    }
}

static QUEUE: Queue = Queue::new(&LOST);
/// The writing thread, once there is one.
static WRITER: OnceLock<u32> = OnceLock::new();

/// The system's number of this thread. `std::thread::current` ends the process on a thread already being torn down.
fn thread_id() -> u32 {
    #[cfg(target_os = "linux")]
    // SAFETY: takes nothing and cannot fail.
    let id = unsafe { libc::syscall(libc::SYS_gettid) as u32 };
    #[cfg(windows)]
    // SAFETY: as above.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    id
}

/// From now on lines go through the log's thread. Without this they are written where they are said.
pub fn start() -> io::Result<()> {
    if WRITER.get().is_some() {
        return Ok(());
    }
    let (tell, told) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("vesuvite-log".into()).spawn(move || {
        let _ = tell.send(thread_id());
        QUEUE.write(&mut io::stderr(), &mut io::stdout())
    })?;
    let _ = WRITER.set(told.recv().map_err(io::Error::other)?);
    Ok(())
}

/// Waits until every line said so far is written, two seconds at the longest. For every end of the process and before
/// a crash report; also from a signal handler.
pub fn flush() {
    if others_write() {
        QUEUE.flush(LAST_LINES);
    }
}

/// [`flush`] for the end of the process: lines that are still not written count as lost, for faults.log.
pub fn finish() {
    if others_write() {
        QUEUE.finish(LAST_LINES);
    }
}

fn others_write() -> bool {
    WRITER.get().is_some_and(|&writer| writer != thread_id())
}

/// A line for the terminal, in order with the log's; see [`say!`](crate::say).
pub fn say(line: &str) {
    put_line(To::Terminal, line);
}

/// A line for the log as it is, without a time and a level; see [`note!`](crate::note).
pub fn note(line: &str) {
    put_line(To::Log, line);
}

fn put_line(to: To, line: &str) {
    let line = format!("{line}\n");
    if WRITER.get().is_some() {
        return QUEUE.put(to, line.as_bytes(), false);
    }
    let done = match to {
        To::Terminal => io::stdout().write_all(line.as_bytes()),
        To::Log => io::stderr().write_all(line.as_bytes()),
    };
    if done.is_err() {
        LOST.hit();
    }
}

/// `println!` for a running title: no thread waits for the terminal.
#[macro_export]
macro_rules! say {
    ($($said:tt)*) => { $crate::log_queue::say(&::std::format!($($said)*)) };
}

/// `eprintln!` for a running title: no thread waits for the log's file or pipe.
#[macro_export]
macro_rules! note {
    ($($said:tt)*) => { $crate::log_queue::note(&::std::format!($($said)*)) };
}

/// Hands the log's formatter its writer.
pub(crate) struct Log;

/// One line of the log; the formatter writes it in one call.
pub(crate) struct Line {
    error: bool,
}

impl MakeWriter<'_> for Log {
    type Writer = Line;

    fn make_writer(&self) -> Line {
        Line { error: false }
    }

    fn make_writer_for(&self, meta: &tracing::Metadata<'_>) -> Line {
        Line { error: *meta.level() == tracing::Level::ERROR }
    }
}

impl Write for Line {
    fn write(&mut self, line: &[u8]) -> io::Result<usize> {
        if WRITER.get().is_none() {
            return io::stderr().write_all(line).map(|()| line.len());
        }
        QUEUE.put(To::Log, line, self.error);
        Ok(line.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
