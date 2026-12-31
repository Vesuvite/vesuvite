//! Threads that run title lists' packets while the title records on (`VSV_LIST_WORKERS`). On a processor of two halves they run on both, whatever the frame's other threads do: they start with the device, before the thread placement is decided. `VSV_HELPERS_ON` binds them (`crate::ccd::helpers`).
//!
//! Unset there are 8 on 16 processors or more ([`unasked`]). Measured on 24: 6 cost up to 2.6 ms a frame, 12 brought nothing. Smaller processors are not measured: half of them, 2 at least, is a guess. The lists share the caches of views and slots, which speaks for the frame's half; there they take turns with the recording, render and submit threads.
//!
//! A job waits in one line until one thread takes it out, which is the only way to begin it: a worker ([`hand`]), or the submission that needs it now ([`help`]).

mod pool;
#[cfg(test)]
pub(crate) mod tests;

use std::ffi::OsStr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub(crate) use pool::{Counts, Pool, run_here};

/// Threads asked for by the environment.
const ENV: &str = "VSV_LIST_WORKERS";
/// More than any processor half has.
const MOST: usize = 64;
/// The longest [`stop`] waits for jobs that run.
const STOP_LIMIT: Duration = Duration::from_secs(2);
/// The longest that telling jobs of their failure waits for other threads, all jobs given back by a [`stop`] together.
const GIVE_UP_LIMIT: Duration = Duration::from_millis(250);

/// What a job's turn came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ran {
    /// This call did the work.
    Did,
    /// Another thread had done it, or it was dropped.
    Nothing,
}

/// Work for one thread, once.
pub(crate) trait Job: Send + Sync {
    /// Names it for [`first`] and [`help`]: never the same for two jobs that wait.
    fn number(&self) -> u64;
    /// Does the work, or waits for the thread that does; `on_worker`: this is a thread of the pool, not the submission's.
    fn run(&self, on_worker: bool) -> Ran;
    /// [`Job::run`] panicked, or the pool stopped before its turn: whoever waits for it must wake and refuse it. It waits for no other thread past `until`.
    fn failed(&self, why: &str, until: Instant);
    /// What it is, for the log line of a failure.
    fn what(&self) -> String;
}

static POOL: OnceLock<Option<Pool>> = OnceLock::new();

fn pool() -> Option<&'static Pool> {
    POOL.get_or_init(|| {
        let (count, why) = for_the_run(std::env::var_os(ENV).as_deref(), processors());
        let pool = (count > 0).then(|| Pool::start(count));
        tracing::info!(asked = count, threads = pool.as_ref().map_or(0, Pool::count), "list workers ({ENV} {why})");
        pool
    })
    .as_ref()
}

/// The processors, hardware threads, that this process may use.
fn processors() -> usize {
    std::thread::available_parallelism().map_or_else(
        |error| {
            tracing::warn!(%error, "list workers: the system does not say how many processors there are; counted as 4");
            4
        },
        usize::from,
    )
}

/// The threads there are unless [`ENV`] asks for another number.
fn unasked(processors: usize) -> usize {
    (processors / 2).clamp(2, 8)
}

/// The threads a value of [`ENV`] asks for; `None` if it is unset or empty.
fn asked(value: Option<&OsStr>) -> Result<Option<usize>, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else { return Ok(None) };
    let text = value.to_str().map(str::trim).ok_or_else(|| format!("{value:?} is no text"))?;
    let count = text.parse().map_err(|_| format!("{text:?} is no number"))?;
    if count > MOST { Err(format!("{count} threads asked for, and {MOST} are the most")) } else { Ok(Some(count)) }
}

/// The threads the run gets for a value of [`ENV`] on so many processors, and why; a value that is refused is said and counts as unset.
fn for_the_run(value: Option<&OsStr>, processors: usize) -> (usize, String) {
    let count = unasked(processors);
    let not_set = format!("not set: {count} of {processors} processors");
    match asked(value) {
        Ok(Some(count)) => (count, format!("set to {count}")),
        Ok(None) => (count, not_set),
        Err(why) => {
            tracing::error!(why, "list workers: {ENV} is refused and counts as {not_set}");
            (count, format!("refused, so as {not_set}"))
        }
    }
}

/// The workers alive, started if they were not; 0 when switched off or stopped.
pub(crate) fn count() -> usize {
    pool().map_or(0, Pool::count)
}

/// Whether there are workers, or were before [`stop`]; it starts none.
pub(crate) fn on() -> bool {
    POOL.get().is_some_and(Option::is_some)
}

/// Which worker this thread is; none for any other thread.
pub(crate) fn number() -> Option<usize> {
    pool::NUMBER.get()
}

/// Queues `job` behind those that wait; false without workers: then the caller runs it.
pub(crate) fn hand(job: Arc<dyn Job>) -> bool {
    pool().is_some_and(|pool| pool.hand(job))
}

/// The jobs `numbers` that still wait go next, in the given order.
pub(crate) fn first(numbers: &[u64]) {
    if let Some(pool) = pool() {
        pool.first(numbers);
    }
}

/// Runs here, in the given order, those of the jobs `numbers` that nobody has begun; how many. Those begun may still run on return.
pub(crate) fn help(numbers: &[u64]) -> usize {
    pool().map_or(0, |pool| pool.help(numbers))
}

/// What was done since the last call; none without workers.
pub(crate) fn take_counts() -> Option<Counts> {
    POOL.get()?.as_ref().map(Pool::take_counts)
}

/// Ends the workers once they have run everything that waits; from now on [`hand`] answers false. The caller holds no recording and none of the submission's locks.
pub(crate) fn stop() {
    if let Some(pool) = POOL.get_or_init(|| None) {
        pool.stop(STOP_LIMIT);
    }
}
