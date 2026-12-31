//! The present thread's line of pictures shown for frame generation: it holds the title's own picture back, and nothing else behind it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{PresentPacing, Shows, Unpaced};

use super::PresentPlan;
use super::pace::{Line, Next};
use super::present_thread::PresentWorker;

const WATCH_THREAD_NAME: &str = "vesuvite-present-card";
/// One sleep in the driver: the end of the present thread waits for it at the most.
const WATCH_SLICE: Duration = Duration::from_millis(20);

/// What became of one sleep for the card.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CardSays {
    Through,
    NotYet,
    /// It will never say so: the device is lost or gone, or the driver cannot tell.
    Never,
}

/// The moment the card was through with all up to a number; `None`: it will not be known.
pub(super) type Told = (u64, Option<Instant>);

struct Watch {
    /// Each with whether the line waits for it; the others are only written down.
    marks: Arc<(Mutex<Vec<(u64, bool)>>, Condvar)>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Watch {
    fn start(worker: Arc<dyn PresentWorker>, tell: impl Fn(Told) + Send + 'static) -> std::io::Result<Self> {
        let marks = Arc::new((Mutex::new(Vec::new()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (theirs, stopped) = (Arc::clone(&marks), Arc::clone(&stop));
        let thread = std::thread::Builder::new().name(WATCH_THREAD_NAME.into()).spawn(move || {
            loop {
                let asked = {
                    let marks = theirs.1.wait_while(held(&theirs.0), |m| m.is_empty() && !stopped.load(Ordering::Acquire));
                    std::mem::take(&mut *marks.unwrap_or_else(|e| e.into_inner()))
                };
                if stopped.load(Ordering::Acquire) {
                    return;
                }
                for (mark, waited) in asked {
                    let says = loop {
                        match worker.wait_card(mark, WATCH_SLICE) {
                            CardSays::NotYet if stopped.load(Ordering::Acquire) => return,
                            CardSays::NotYet => {}
                            says => break says,
                        }
                    };
                    let woke = (says == CardSays::Through).then(Instant::now);
                    if waited {
                        tell((mark, woke));
                    }
                    if let (Some(woke), Some(ways)) = (woke, worker.ways()) {
                        let card = worker.card_time(mark);
                        held(ways).through(mark, card, woke);
                    }
                }
            }
        })?;
        Ok(Self { marks, stop, thread: Some(thread) })
    }

    fn look(&self, mark: u64, waited: bool) {
        held(&self.marks.0).push((mark, waited));
        self.marks.1.notify_one();
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        {
            let _marks = held(&self.marks.0);
            self.stop.store(true, Ordering::Release);
        }
        self.marks.1.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(super) struct Paced<'a, T> {
    worker: &'a Arc<dyn PresentWorker>,
    line: Line,
    /// Made at the first picture whose moment is asked for; `Some(None)`: it could not be.
    watch: Option<Option<Watch>>,
    tell: T,
    told: Arc<Mutex<PresentPacing>>,
}

impl<'a, T: Fn(Told) + Clone + Send + 'static> Paced<'a, T> {
    pub(super) fn new(worker: &'a Arc<dyn PresentWorker>, tell: T, told: Arc<Mutex<PresentPacing>>) -> Self {
        Self { worker, line: Line::default(), watch: None, tell, told }
    }

    pub(super) fn holds(&self) -> bool {
        self.line.holds()
    }

    /// Sends the picture's work to the card at once; the picture itself goes when [`Self::go`] says so.
    pub(super) fn add(&mut self, plan: PresentPlan, posted: Instant) {
        let shows = plan.shows;
        let mark = self.line.mark_for(shows);
        let ways = self.worker.ways().filter(|_| plan.present_id > 0);
        let own = mark.or_else(|| ways.map(|_| self.line.own_mark()));
        let sent = self.worker.prepare(&plan, own);
        if let (Some(ways), Some(own)) = (ways, own) {
            held(ways).follows(plan.present_id, shows, own);
        }
        self.line.add(shows, sent.then_some(plan), mark, posted);
        if let Some(own) = own.filter(|_| sent) {
            self.look(own, mark.is_some());
        }
    }

    fn look(&mut self, mark: u64, waited: bool) {
        let (worker, tell) = (self.worker, &self.tell);
        let watch = self.watch.get_or_insert_with(|| {
            let started = Watch::start(Arc::clone(worker), tell.clone());
            started.inspect_err(|error| tracing::error!(%error, "swapchain: no thread to wait for the card, the title's pictures are not spaced behind the generated ones")).ok()
        });
        match watch {
            Some(watch) => watch.look(mark, waited),
            None if waited => (self.tell)((mark, None)),
            None => {}
        }
    }

    pub(super) fn card(&mut self, (mark, at): Told) {
        match at {
            Some(at) => self.line.through(mark, at),
            None => self.drain(Unpaced::CardSilent),
        }
    }

    fn hand_over(&mut self, plan: PresentPlan) {
        let ways = self.worker.ways();
        let (id, shows) = (plan.present_id, plan.shows);
        if let Some(ways) = ways {
            held(ways).handed(id, Instant::now(), self.line.planned);
        }
        let taken = self.worker.hand_over(plan);
        if let Some(ways) = ways {
            held(ways).returned(id, Instant::now(), taken);
        }
        if !taken && shows == Shows::Generated {
            self.line.refused();
        }
    }

    /// Hands over all whose time it is; the time of the next one, if any waits.
    pub(super) fn go(&mut self) -> Option<Instant> {
        let due = loop {
            match self.line.next(Instant::now()) {
                Next::Go(plan) => self.hand_over(plan),
                Next::At(at) => break Some(at),
                Next::Rest => break None,
            }
        };
        self.line.tell(&mut held(&self.told));
        due
    }

    /// A present of a frame shown without frame generation: nothing stays held, and the pace is measured anew when it is on again.
    pub(super) fn off(&mut self) {
        self.drain(Unpaced::Ended);
        if self.line.forgets() {
            self.line.tell(&mut held(&self.told));
        }
    }

    /// Hands over all that waits, in its order, whatever its time.
    pub(super) fn drain(&mut self, why: Unpaced) {
        if !self.holds() {
            return;
        }
        while let Some(plan) = self.line.drain(why, Instant::now()) {
            self.hand_over(plan);
        }
        self.line.tell(&mut held(&self.told));
    }
}
