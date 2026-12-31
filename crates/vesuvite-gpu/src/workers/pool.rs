//! The threads and the line of jobs before them.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use super::{GIVE_UP_LIMIT, Job, Ran};

/// How long a thread looks for a job before it sleeps: about what waking it costs.
const SPIN: Duration = Duration::from_micros(5);

/// A job nobody has begun.
struct Waiting {
    job: Arc<dyn Job>,
    since: Instant,
}

#[derive(Default)]
struct Line {
    /// Taking a job out of here is what begins it.
    jobs: VecDeque<Waiting>,
    asleep: usize,
    alive: usize,
    stopping: bool,
}

impl Line {
    fn place(&self, number: u64) -> Option<usize> {
        self.jobs.iter().position(|waiting| waiting.job.number() == number)
    }
}

#[derive(Default)]
struct Shared {
    line: Mutex<Line>,
    more: Condvar,
    ended: Condvar,
    /// `line.jobs.len()`, to look at without the lock.
    waiting: AtomicUsize,
    /// Threads sure to look into the line before they sleep. Lowered only with `line` locked.
    seeking: AtomicUsize,
    tally: Tally,
}

/// What was done since the last look at it. A job counts when it ends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Jobs that did their work, on any thread.
    pub(crate) jobs: u64,
    /// Jobs whose work another thread had done when their turn came.
    pub(crate) nothing: u64,
    /// Jobs that panicked or were given back.
    pub(crate) failed: u64,
    /// Of `jobs`, those run by a thread that is no worker, and their time.
    pub(crate) helped: u64,
    pub(crate) helped_ns: u64,
    /// From [`Pool::hand`] to the start, over `jobs`.
    pub(crate) wait_ns: u64,
    pub(crate) wait_longest_ns: u64,
    /// The longest of `jobs`.
    pub(crate) longest_ns: u64,
    /// By worker, over all that it began.
    pub(crate) busy_ns: Vec<u64>,
}

#[derive(Default)]
struct Tally {
    jobs: AtomicU64,
    nothing: AtomicU64,
    failed: AtomicU64,
    helped: AtomicU64,
    helped_ns: AtomicU64,
    wait_ns: AtomicU64,
    wait_longest_ns: AtomicU64,
    longest_ns: AtomicU64,
    busy_ns: Vec<AtomicU64>,
}

impl Tally {
    /// `ran` is none for a job that panicked, `worker` for a thread that is none.
    fn ended(&self, ran: Option<Ran>, worker: Option<usize>, waited: Duration, took: Duration) {
        let (waited, took) = (waited.as_nanos() as u64, took.as_nanos() as u64);
        if let Some(worker) = worker {
            self.busy_ns[worker].fetch_add(took, Ordering::Relaxed);
        }
        match ran {
            None => self.failed.fetch_add(1, Ordering::Relaxed),
            Some(Ran::Nothing) => self.nothing.fetch_add(1, Ordering::Relaxed),
            Some(Ran::Did) => {
                if worker.is_none() {
                    self.helped.fetch_add(1, Ordering::Relaxed);
                    self.helped_ns.fetch_add(took, Ordering::Relaxed);
                }
                self.wait_ns.fetch_add(waited, Ordering::Relaxed);
                self.wait_longest_ns.fetch_max(waited, Ordering::Relaxed);
                self.longest_ns.fetch_max(took, Ordering::Relaxed);
                self.jobs.fetch_add(1, Ordering::Relaxed)
            }
        };
    }

    fn take(&self) -> Counts {
        let taken = |count: &AtomicU64| count.swap(0, Ordering::Relaxed);
        Counts {
            jobs: taken(&self.jobs),
            nothing: taken(&self.nothing),
            failed: taken(&self.failed),
            helped: taken(&self.helped),
            helped_ns: taken(&self.helped_ns),
            wait_ns: taken(&self.wait_ns),
            wait_longest_ns: taken(&self.wait_longest_ns),
            longest_ns: taken(&self.longest_ns),
            busy_ns: self.busy_ns.iter().map(taken).collect(),
        }
    }
}

/// `f`, a call into the job that `what` names; what it panicked with is logged and ends here.
fn caught<R>(during: &str, what: impl FnOnce() -> String, f: impl FnOnce() -> R) -> Result<R, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        let why = match (payload.downcast_ref::<&str>(), payload.downcast_ref::<String>()) {
            (Some(text), _) => (*text).to_owned(),
            (_, Some(text)) => text.clone(),
            _ => "a panic without text".to_owned(),
        };
        let thread = std::thread::current();
        tracing::error!(thread = thread.name().unwrap_or("?"), job = what(), why, "list workers: a job panicked while it {during}");
        why
    })
}

/// What `job` says of itself.
fn named(job: &dyn Job) -> String {
    let number = format!("job {}", job.number());
    caught("said what it is", || number.clone(), || job.what()).unwrap_or(number)
}

/// Tells `job` that it failed ([`Job::failed`]).
fn give_up(job: &dyn Job, why: &str, until: Instant) {
    let _logged = caught("took note of its failure", || named(job), || job.failed(why, until));
}

/// `job`'s run; what it panicked with if it did, and then [`give_up`] is due.
fn attempt(job: &dyn Job, on_worker: bool) -> Result<Ran, String> {
    caught("ran", || named(job), || job.run(on_worker))
}

/// Runs `job`, which no line holds, on this thread, that is no worker; nothing unwinds out of it. None if it panicked: then it has been told that it failed.
pub(crate) fn run_here(job: &dyn Job) -> Option<Ran> {
    attempt(job, false).map_err(|why| give_up(job, &why, Instant::now() + GIVE_UP_LIMIT)).ok()
}

impl Shared {
    fn line(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self, line: &mut Line, at: usize) -> Option<Waiting> {
        let taken = line.jobs.remove(at);
        self.waiting.store(line.jobs.len(), Ordering::Relaxed);
        taken
    }

    /// The next job for a worker, waited for; none once the pool stops and nothing waits.
    fn next(&self) -> Option<Waiting> {
        self.seeking.fetch_add(1, Ordering::Relaxed);
        if self.waiting.load(Ordering::Relaxed) == 0 {
            let since = Instant::now();
            while self.waiting.load(Ordering::Relaxed) == 0 && since.elapsed() < SPIN {
                std::hint::spin_loop();
            }
        }
        let mut line = self.line();
        self.seeking.fetch_sub(1, Ordering::Relaxed);
        loop {
            if let Some(waiting) = self.take(&mut line, 0) {
                return Some(waiting);
            }
            if line.stopping {
                return None;
            }
            line.asleep += 1;
            let noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            line = self.more.wait(line).unwrap_or_else(|e| e.into_inner());
            drop(noted);
            line.asleep -= 1;
        }
    }

    /// Runs a job that this thread took out of the line; nothing unwinds out of it.
    fn run(&self, waiting: Waiting, worker: Option<usize>) {
        let Waiting { job, since } = waiting;
        let began = Instant::now();
        let ran = attempt(&*job, worker.is_some());
        let took = began.elapsed();
        self.tally.ended(ran.as_ref().ok().copied(), worker, began.duration_since(since), took);
        if let Err(why) = ran {
            give_up(&*job, &why, Instant::now() + GIVE_UP_LIMIT);
        }
        let _logged = caught("was let go", || "a job that ended".to_owned(), || drop(job));
    }
}

/// Counts a worker out, however it ends.
struct Alive(Arc<Shared>);

impl Drop for Alive {
    fn drop(&mut self) {
        self.0.line().alive -= 1;
        self.0.ended.notify_all();
    }
}

thread_local! {
    pub(super) static NUMBER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn work(shared: Arc<Shared>, me: usize) {
    NUMBER.set(Some(me));
    let alive = Alive(shared);
    let _here = crate::ccd::helpers::begins();
    while let Some(waiting) = alive.0.next() {
        let _zone = vesuvite_tracy::zone!("a list on a worker");
        alive.0.run(waiting, Some(me));
    }
}

/// Threads `vesuvite-list-<i>` and the jobs before them.
pub(crate) struct Pool {
    shared: Arc<Shared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    ids: Vec<ThreadId>,
}

impl Pool {
    /// `count` threads, or as many as the system gives, which is logged.
    pub(crate) fn start(count: usize) -> Self {
        let tally = Tally { busy_ns: (0..count).map(|_| AtomicU64::new(0)).collect(), ..Tally::default() };
        let shared = Arc::new(Shared { tally, ..Shared::default() });
        let mut threads = Vec::with_capacity(count);
        for i in 0..count {
            shared.line().alive += 1;
            let its = Arc::clone(&shared);
            match std::thread::Builder::new().name(format!("vsv-list-{i}")).spawn(move || work(its, i)) {
                Ok(thread) => threads.push(thread),
                Err(error) => {
                    shared.line().alive -= 1;
                    tracing::error!(%error, started = threads.len(), asked = count, "list workers: a thread did not start");
                }
            }
        }
        let ids = threads.iter().map(|thread| thread.thread().id()).collect();
        Self { shared, threads: Mutex::new(threads), ids }
    }

    /// The threads that take jobs; 0 once the pool stops.
    pub(crate) fn count(&self) -> usize {
        let line = self.shared.line();
        if line.stopping { 0 } else { line.alive }
    }

    /// Queues `job` behind those that wait; false if no thread would take it.
    pub(crate) fn hand(&self, job: Arc<dyn Job>) -> bool {
        let shared = &*self.shared;
        let mut line = shared.line();
        if line.stopping || line.alive == 0 {
            return false;
        }
        line.jobs.push_back(Waiting { job, since: Instant::now() });
        shared.waiting.store(line.jobs.len(), Ordering::Relaxed);
        // A seeking thread takes one job each without being woken.
        let wake = line.asleep > 0 && line.jobs.len() > shared.seeking.load(Ordering::Relaxed);
        drop(line);
        if wake {
            shared.more.notify_one();
        }
        true
    }

    /// The jobs `numbers` that still wait go next, in the given order.
    pub(crate) fn first(&self, numbers: &[u64]) {
        let mut line = self.shared.line();
        for &number in numbers.iter().rev() {
            if let Some(waiting) = line.place(number).and_then(|at| line.jobs.remove(at)) {
                line.jobs.push_front(waiting);
            }
        }
    }

    /// Runs here, in the given order, those of the jobs `numbers` that nobody has begun; how many.
    pub(crate) fn help(&self, numbers: &[u64]) -> usize {
        let mut ran = 0;
        for &number in numbers {
            let waiting = {
                let mut line = self.shared.line();
                line.place(number).and_then(|at| self.shared.take(&mut line, at))
            };
            if let Some(waiting) = waiting {
                self.shared.run(waiting, None);
                ran += 1;
            }
        }
        ran
    }

    pub(crate) fn take_counts(&self) -> Counts {
        self.shared.tally.take()
    }

    /// Lets the threads run all that waits and joins them. After `limit` it gives the rest back as failed and leaves threads that still run alone. What is given back waits for other threads for [`GIVE_UP_LIMIT`] at most. Every caller of several waits; a worker may be one.
    pub(crate) fn stop(&self, limit: Duration) {
        let own = usize::from(self.ids.contains(&std::thread::current().id()));
        let until = Instant::now() + limit;
        let mut line = self.shared.line();
        line.stopping = true;
        self.shared.more.notify_all();
        while line.alive > own {
            let Some(left) = until.checked_duration_since(Instant::now()).filter(|left| !left.is_zero()) else { break };
            line = self.shared.ended.wait_timeout(line, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        let stuck = line.alive.saturating_sub(own);
        let back = std::mem::take(&mut line.jobs);
        self.shared.waiting.store(0, Ordering::Relaxed);
        drop(line);
        let threads = std::mem::take(&mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()));
        if stuck > 0 || !back.is_empty() {
            tracing::error!(stuck, given_back = back.len(), "list workers: stopped with threads that still run or jobs that nobody ran");
        }
        let until = Instant::now() + GIVE_UP_LIMIT;
        for Waiting { job, .. } in back {
            self.shared.tally.failed.fetch_add(1, Ordering::Relaxed);
            give_up(&*job, "the list workers stopped before its turn", until);
        }
        if stuck == 0 {
            let me = std::thread::current().id();
            for thread in threads.into_iter().filter(|thread| thread.thread().id() != me) {
                let _ended = thread.join();
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.stop(super::STOP_LIMIT);
    }
}
