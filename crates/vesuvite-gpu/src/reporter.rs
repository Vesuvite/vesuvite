//! The thread that says the report's lines, `vesuvite-report`: a window's lines are of no use to the frame, and the title's submit thread stood for them.
//!
//! What a window counts is taken by whoever says its line, each counter by one swap, so nothing is lost between two windows. A line whose own thread is not through with the last one is not begun ([`Lines::free`]): its window goes on, and the next line is of a longer one.
//!
//! A job here takes no lock for longer than a swap or a copy where the title's threads or the helpers take the same one, and none of the places of the view records (`crate::descriptor::cardrec`): a submission leaves out a place that is taken.

use std::panic::AssertUnwindSafe;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

type Job = Box<dyn FnOnce() + Send>;

/// Lines that are said together, one time after the other.
pub(crate) struct Lines {
    under_way: AtomicBool,
}

/// Under way until it is dropped: said, broken off by a panic, or never begun.
struct UnderWay(&'static AtomicBool);

impl Drop for UnderWay {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Lines {
    pub(crate) const fn new() -> Self {
        Self { under_way: AtomicBool::new(false) }
    }

    /// Whether the last of these lines are out. Expects: one thread asks and says.
    pub(crate) fn free(&self) -> bool {
        !self.under_way.load(Ordering::Acquire)
    }

    /// Has `lines` run on the report's thread, behind all that were handed over before.
    pub(crate) fn say(&'static self, lines: impl FnOnce() + Send + 'static) {
        self.under_way.store(true, Ordering::Relaxed);
        let under_way = UnderWay(&self.under_way);
        hand(Box::new(move || {
            let _under_way = under_way;
            lines();
        }));
    }
}

fn hand(job: Job) {
    static THREAD: OnceLock<Option<Sender<Job>>> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (jobs, all) = channel();
        match std::thread::Builder::new().name("vesuvite-report".into()).spawn(move || work(&all)) {
            Ok(_) => Some(jobs),
            Err(error) => {
                tracing::warn!(%error, "report: no thread for the lines; the thread that presents says them itself and stands for them");
                None
            }
        }
    });
    match thread {
        // The thread ends with the process: it catches what a job throws.
        Some(jobs) => jobs.send(job).expect("the report's thread takes jobs as long as there is a sender"),
        None => run(job),
    }
}

fn work(jobs: &Receiver<Job>) {
    let mut placed = false;
    for job in jobs {
        // Started by a thread of the title's, it has that one's processors; the split may be decided later than the first line.
        placed = placed || crate::ccd::pin_worker_thread_to_background_ccd();
        run(job);
    }
}

fn run(job: Job) {
    if std::panic::catch_unwind(AssertUnwindSafe(job)).is_err() {
        tracing::error!("report: a line broke off by a panic; the rest of its window's lines are missing");
    }
}

#[cfg(test)]
#[path = "reporter_tests.rs"]
mod tests;
