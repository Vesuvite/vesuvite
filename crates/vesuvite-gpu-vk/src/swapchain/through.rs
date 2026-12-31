//! Which presents the driver says are through (`VK_KHR_present_wait`), and when: asked on a thread of its own, and only for swapchains made for a wish.
//! Vulkan lets a swapchain be used beside `vkWaitForPresentKHR`, but not destroyed, and a retired one may not be asked about: [`Confirms::leave`] ends the wait before either.

use std::collections::VecDeque;
use std::sync::MutexGuard;
use std::thread::JoinHandle;

use vesuvite_gpu_abi::{ConfirmedSteps, PresentPacing, Shows};

use super::lateness::Ways;
use super::pace::GapClock;
use super::*;

/// Presents asked about at most: while a window is hidden none may ever be through.
const MOST: usize = 64;
/// Distances kept for one question at most, some ten seconds of a very fast screen.
const MOST_STEPS: usize = 8192;
const THREAD_NAME: &str = "vesuvite-present-seen";
/// One wait in the driver: a resize and the end wait for it at the most.
const SLICE: Duration = Duration::from_millis(10);

#[derive(Default)]
pub(super) struct Through {
    of: vk::SwapchainKHR,
    /// By id, and what each shows.
    waiting: VecDeque<(u64, Shows)>,
    /// Real and generated.
    count: [u64; 2],
    gaps: GapClock,
    together: u64,
    unconfirmed: u64,
    steps: Vec<Duration>,
    left_out: u64,
    dropped: u64,
    /// What `gaps`, `together` and `steps` were seen on.
    screen: Option<(Duration, String)>,
    screen_by: Option<fn() -> Option<(Duration, String)>>,
    /// What the thread is in the driver with, whatever `of` is meanwhile.
    asking: Option<vk::SwapchainKHR>,
    ends: bool,
}

impl Through {
    #[cfg(test)]
    pub(super) fn count(&self) -> [u64; 2] {
        self.count
    }

    /// On another screen all distances start anew.
    fn on_screen(&mut self) {
        let Some(screen) = self.screen_by.map(|ask| ask()).filter(|now| *now != self.screen) else { return };
        self.screen = screen;
        self.dropped += self.steps.len() as u64 + std::mem::take(&mut self.left_out);
        self.steps.clear();
        self.together = 0;
        self.gaps.take();
        self.gaps.breaks();
    }

    fn keep(&mut self, step: Duration, times: usize) {
        let kept = times.min(MOST_STEPS.saturating_sub(self.steps.len()));
        self.steps.extend(std::iter::repeat_n(step, kept));
        self.left_out += (times - kept) as u64;
    }

    /// `id` was presented on `of`.
    pub(super) fn presented(&mut self, of: vk::SwapchainKHR, id: u64, shows: Shows) {
        if self.of != of {
            self.leaves(of);
        }
        if self.waiting.len() == MOST {
            self.waiting.pop_front();
            self.unconfirmed += 1;
            self.gaps.breaks();
        }
        self.waiting.push_back((id, shows));
    }

    /// Those of the swapchain before can no longer be asked about, and are not counted.
    fn leaves(&mut self, of: vk::SwapchainKHR) {
        self.of = of;
        self.unconfirmed += self.waiting.len() as u64;
        self.waiting.clear();
        self.gaps.breaks();
    }

    /// The driver says that all up to `id` of `of` are through, told at `at`. Ids go through in their order. Of several told together no moment is known: the first was overtaken, or nobody looked in time. The id of a picture told by itself.
    pub(super) fn confirmed(&mut self, of: vk::SwapchainKHR, id: u64, at: Instant) -> Option<u64> {
        let mut last = None;
        self.on_screen();
        let together = if self.of == of { self.waiting.iter().filter(|(first, _)| *first <= id).count() } else { 0 };
        if together > 1 {
            self.together += together as u64;
            self.gaps.breaks();
            self.keep(Duration::ZERO, together - 1);
        }
        while self.of == of
            && let Some((told, shows)) = self.waiting.pop_front_if(|(first, _)| *first <= id)
        {
            last = (shows != Shows::Uncounted).then_some(told);
            match shows {
                Shows::Real => self.count[0] += 1,
                Shows::Generated => self.count[1] += 1,
                Shows::Uncounted => {}
            }
            if together == 1
                && let Some(gap) = self.gaps.note(shows, at)
            {
                self.keep(gap, 1);
            }
        }
        last.filter(|_| together == 1)
    }
}

/// [`Through`] and the thread that asks.
#[derive(Default)]
pub(super) struct Confirms {
    shared: Arc<(Mutex<Through>, Condvar)>,
    ways: Arc<Mutex<Ways>>,
    /// Made at the first present asked about; `Some(None)`: ended, or it could not be made.
    thread: Mutex<Option<Option<JoinHandle<()>>>>,
}

impl Confirms {
    fn lock(&self) -> MutexGuard<'_, Through> {
        self.shared.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn ways(&self) -> &Mutex<Ways> {
        &self.ways
    }

    /// Adds what the driver confirmed since the last call.
    pub(super) fn tell(&self, pacing: PresentPacing) -> (PresentPacing, ConfirmedSteps) {
        let lateness = self.ways.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut through = self.lock();
        // All of one moment: the thread that asks may confirm more behind it.
        through.on_screen();
        let steps = ConfirmedSteps {
            through: Some(through.count),
            screen: through.screen.clone(),
            steps: std::mem::take(&mut through.steps),
            left_out: std::mem::take(&mut through.left_out),
            dropped: std::mem::take(&mut through.dropped),
        };
        let pacing = PresentPacing { lateness, confirmed: through.gaps.take(), confirmed_together: std::mem::take(&mut through.together), unconfirmed: std::mem::take(&mut through.unconfirmed), ..pacing };
        (pacing, steps)
    }

    /// `ask`: whether a present of a swapchain is through, waited for no longer than the time given.
    fn presented(&self, of: vk::SwapchainKHR, id: u64, shows: Shows, ask: impl FnOnce() -> Ask) {
        self.lock().presented(of, id, shows);
        self.shared.1.notify_all();
        let mut thread = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        thread.get_or_insert_with(|| {
            let (shared, ways, ask) = (Arc::clone(&self.shared), Arc::clone(&self.ways), ask());
            let started = std::thread::Builder::new().name(THREAD_NAME.into()).spawn(move || asks(&shared, &ways, ask));
            started.inspect_err(|error| tracing::error!(%error, "swapchain: no thread to ask which presents are through; none is counted")).ok()
        });
    }

    /// Nobody asks about `of` any more when this returns: it may be retired or destroyed.
    pub(super) fn leave(&self, of: vk::SwapchainKHR) {
        let mut through = self.lock();
        if through.of == of {
            through.leaves(vk::SwapchainKHR::null());
        }
        drop(self.shared.1.wait_while(through, |t| t.asking == Some(of)).unwrap_or_else(|e| e.into_inner()));
    }

    pub(super) fn screen_by(&self, ask: fn() -> Option<(Duration, String)>) {
        self.lock().screen_by = Some(ask);
    }

    pub(super) fn end(&self) {
        self.lock().ends = true;
        self.shared.1.notify_all();
        let thread = self.thread.lock().unwrap_or_else(|e| e.into_inner()).replace(None).flatten();
        if let Some(thread) = thread {
            let _ = thread.join();
        }
    }
}

type Ask = Box<dyn Fn(vk::SwapchainKHR, u64, Duration) -> Result<(), vk::Result> + Send>;

fn asks(shared: &(Mutex<Through>, Condvar), ways: &Mutex<Ways>, ask: Ask) {
    let mut through = shared.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        through = shared.1.wait_while(through, |t| t.waiting.is_empty() && !t.ends).unwrap_or_else(|e| e.into_inner());
        if through.ends {
            return;
        }
        let (of, Some(&(id, _))) = (through.of, through.waiting.front()) else { continue };
        through.asking = Some(of);
        drop(through);
        let lock = || shared.0.lock().unwrap_or_else(|e| e.into_inner());
        let said = ask(of, id, SLICE);
        let at = Instant::now();
        let mut upto = id;
        while said.is_ok() {
            let next = Some(lock()).filter(|t| t.of == of).and_then(|t| t.waiting.iter().map(|w| w.0).find(|&next| next > upto));
            let Some(next) = next.filter(|&next| ask(of, next, Duration::ZERO).is_ok()) else { break };
            upto = next;
        }
        through = lock();
        through.asking = None;
        shared.1.notify_all();
        match said {
            Ok(()) => {
                if let Some(id) = through.confirmed(of, upto, at) {
                    ways.lock().unwrap_or_else(|e| e.into_inner()).confirmed(id, at);
                }
            }
            Err(vk::Result::TIMEOUT) => {}
            // Nothing more is told of this swapchain's presents so far; the next one is asked about again.
            Err(error) => {
                tracing::debug!(?error, id, "swapchain: the driver does not say which presents are through");
                if through.of == of {
                    through.leaves(of);
                }
            }
        }
    }
}

impl Core {
    /// Behind a present that the driver accepted.
    pub(super) fn note_through(&self, plan: &PresentPlan) {
        let Some(wait) = self.present_wait.as_ref().filter(|_| plan.present_id > 0) else { return };
        if !self.lock_state().entry_mut(plan.swapchain).is_ok_and(|e| e.pictures.wish > 0 && e.vk_swapchain == Some(plan.vk_swapchain)) {
            return;
        }
        self.through.presented(plan.vk_swapchain, plan.present_id, plan.shows, || {
            let (wait, device) = (wait.clone(), Arc::clone(&self.device));
            Box::new(move |of, id, most| {
                let Some(_alive) = device.try_live_read() else { return Err(vk::Result::ERROR_DEVICE_LOST) };
                unsafe { wait.wait_for_present(of, id, most.as_nanos() as u64) }
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::Shows::{Generated, Real};

    fn of(raw: u64) -> vk::SwapchainKHR {
        vk::SwapchainKHR::from_raw(raw)
    }

    #[test]
    fn a_present_counts_once_and_only_when_the_driver_says_so() {
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        let mut through = Through::default();
        through.presented(of(1), 10, Generated);
        through.presented(of(1), 11, Real);
        assert_eq!(through.count, [0, 0]);
        through.confirmed(of(1), 10, ms(0));
        through.presented(of(1), 13, Generated);
        through.confirmed(of(1), 11, ms(12));
        through.confirmed(of(1), 11, ms(13));
        assert_eq!(through.count, [1, 1]);
        through.confirmed(of(1), 13, ms(25));
        through.presented(of(1), 15, Generated);
        through.presented(of(2), 16, Generated);
        through.confirmed(of(1), 15, ms(30));
        assert_eq!(through.count, [1, 2], "15 is lost with its swapchain");
        through.confirmed(of(2), 16, ms(40));
        assert_eq!(through.count, [1, 3]);
        let gaps = through.gaps.take().map(|g| (g.count, g.sum_us));
        assert_eq!(gaps, [(1, 12_000), (1, 13_000), (0, 0)], "none over the change of swapchain");
        assert_eq!((through.together, through.unconfirmed), (0, 1));
        (17..1000).for_each(|id| through.presented(of(2), id, Real));
        assert_eq!((through.waiting.len(), through.unconfirmed), (MOST, 1 + 983 - MOST as u64));
    }

    #[test]
    fn no_distance_is_built_over_pictures_told_together_or_dropped() {
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        let mut through = Through::default();
        let shows = |id: u64| if id % 2 == 0 { Real } else { Generated };
        (1..=8).for_each(|id| through.presented(of(1), id, shows(id)));
        assert_eq!(through.confirmed(of(1), 1, ms(0)), Some(1));
        assert_eq!(through.confirmed(of(1), 2, ms(10)), Some(2));
        assert_eq!(through.confirmed(of(1), 4, ms(40)), None, "3 and 4 together");
        through.confirmed(of(1), 5, ms(50));
        through.confirmed(of(1), 6, ms(60));
        assert_eq!((through.count, through.together), ([3, 3], 2));
        let gaps = through.gaps.take().map(|g| (g.count, g.sum_us));
        assert_eq!(gaps, [(2, 20_000), (0, 0), (0, 0)], "none to 3 or 4, none from them");
        assert_eq!(std::mem::take(&mut through.steps), [10, 0, 10].map(Duration::from_millis));
        (9..=8 + MOST as u64 - 1).for_each(|id| through.presented(of(1), id, shows(id)));
        assert_eq!(through.unconfirmed, 1, "7 is dropped");
        through.confirmed(of(1), 8, ms(80));
        assert_eq!(through.gaps.take().map(|g| g.count), [0; 3], "8 has nothing before it");
    }

    #[test]
    fn the_table_is_of_one_screen_and_says_what_it_lost() {
        static HZ: AtomicU64 = AtomicU64::new(240);
        let start = Instant::now();
        let confirms = Confirms::default();
        confirms.screen_by(|| Some(HZ.load(Ordering::SeqCst)).filter(|&hz| hz > 0).map(|hz| (Duration::from_secs(1) / hz as u32, format!("{hz}"))));
        let mut id = 0;
        let mut shown = |many: usize, hz: u64| {
            HZ.store(hz, Ordering::SeqCst);
            let mut through = confirms.lock();
            for _ in 0..many {
                id += 1;
                through.presented(of(1), id, if id % 2 == 0 { Real } else { Generated });
                through.confirmed(of(1), id, start + Duration::from_millis(id));
            }
        };
        let told = || {
            let (pacing, steps) = confirms.tell(PresentPacing::default());
            let sums = pacing.confirmed.iter().map(|g| g.count).sum::<u64>();
            assert_eq!(sums, steps.steps.len() as u64 + steps.left_out, "sums and distances are of the same pictures");
            (steps.screen.map_or(0, |s| s.1.parse().unwrap()), steps.steps.len(), steps.left_out, steps.dropped)
        };
        shown(5, 240);
        assert_eq!(told(), (240, 4, 0, 0));
        assert_eq!(told(), (240, 0, 0, 0), "taken once");
        shown(3, 240);
        shown(4, 60);
        assert_eq!(told(), (60, 3, 0, 3), "none across the change");
        shown(2, 60);
        HZ.store(0, Ordering::SeqCst);
        assert_eq!(told(), (0, 0, 0, 2), "the screen changed behind the last picture");
        shown(MOST_STEPS + 11, 60);
        assert_eq!(told(), (60, MOST_STEPS, 10, 0));
        shown(MOST_STEPS + 10, 60);
        shown(1, 240);
        assert_eq!(told(), (240, 0, 0, MOST_STEPS as u64 + 10), "also those that had no room");
    }

    #[test]
    fn a_swapchain_is_left_only_when_its_own_call_ended_whatever_is_queued_meanwhile() {
        let confirms = Arc::new(Confirms::default());
        let (entered, inside) = std::sync::mpsc::channel();
        let (go, gate) = std::sync::mpsc::channel::<()>();
        let ended = Arc::new(AtomicBool::new(false));
        let theirs = Arc::clone(&ended);
        confirms.presented(of(1), 1, Real, || {
            Box::new(move |asked, _, _| {
                if asked == of(1) {
                    entered.send(()).unwrap();
                    let _ = gate.recv_timeout(Duration::from_secs(5));
                    theirs.store(true, Ordering::SeqCst);
                }
                Err(vk::Result::TIMEOUT)
            })
        });
        inside.recv_timeout(Duration::from_secs(5)).expect("the driver is asked about the first");
        confirms.presented(of(2), 2, Real, || panic!("one thread asks"));
        let (left, leaves) = std::sync::mpsc::channel();
        let leaving = {
            let (confirms, ended) = (Arc::clone(&confirms), Arc::clone(&ended));
            std::thread::spawn(move || {
                confirms.leave(of(1));
                left.send(ended.load(Ordering::SeqCst)).unwrap();
            })
        };
        assert!(leaves.recv_timeout(Duration::from_millis(50)).is_err(), "the first is in the driver still");
        go.send(()).unwrap();
        assert_eq!(leaves.recv_timeout(Duration::from_secs(5)), Ok(true));
        leaving.join().unwrap();
        assert_eq!(confirms.lock().of, of(2), "the second is asked about on");
        confirms.end();
    }

    #[test]
    fn nobody_asks_about_a_swapchain_that_was_left_and_the_end_waits_for_one_slice() {
        let confirms = Confirms::default();
        let asked: Arc<Mutex<Vec<vk::SwapchainKHR>>> = Arc::default();
        let inside = Arc::new(AtomicBool::new(false));
        let ask = || -> Ask {
            let (asked, inside) = (Arc::clone(&asked), Arc::clone(&inside));
            Box::new(move |of, id, _| {
                asked.lock().unwrap().push(of);
                inside.store(true, Ordering::SeqCst);
                std::thread::sleep(SLICE);
                inside.store(false, Ordering::SeqCst);
                if id == 1 { Err(vk::Result::TIMEOUT) } else { Ok(()) }
            })
        };
        confirms.presented(of(1), 1, Generated, ask);
        let until = Instant::now() + Duration::from_secs(5);
        while !inside.load(Ordering::SeqCst) && Instant::now() < until {
            std::thread::yield_now();
        }
        confirms.leave(of(1));
        assert!(!inside.load(Ordering::SeqCst), "the driver still has the swapchain that may be destroyed now");
        let before = asked.lock().unwrap().len();
        std::thread::sleep(SLICE * 3);
        assert_eq!(asked.lock().unwrap().len(), before);
        confirms.presented(of(2), 2, Real, || panic!("one thread asks"));
        while confirms.lock().count == [0, 0] && Instant::now() < until {
            std::thread::yield_now();
        }
        assert_eq!(confirms.lock().count, [1, 0]);
        confirms.presented(of(2), 1, Real, || panic!("one thread asks"));
        let asked = Instant::now();
        confirms.end();
        assert!(asked.elapsed() < Duration::from_secs(1));
        confirms.presented(of(2), 3, Real, || panic!("none is made behind the end"));
    }

    #[test]
    fn what_the_driver_confirms_is_written_down_with_the_way_of_the_picture() {
        let confirms = Confirms::default();
        let at = Instant::now();
        for (id, shows) in [(1, Generated), (2, Real)] {
            let mut ways = confirms.ways().lock().unwrap();
            ways.follows(id, shows, id);
            ways.handed(id, at, Some(Duration::ZERO));
            ways.returned(id, at, true);
            ways.through(id, Some(at), at);
        }
        let until = Instant::now() + Duration::from_secs(5);
        for (id, shows) in [(1, Generated), (2, Real)] {
            confirms.presented(of(1), id, shows, || Box::new(|_, _, most| if most.is_zero() { Err(vk::Result::TIMEOUT) } else { Ok(()) }));
            while !confirms.lock().waiting.is_empty() && Instant::now() < until {
                std::thread::yield_now();
            }
        }
        confirms.end();
        assert_eq!(confirms.tell(PresentPacing::default()).0.lateness.measured, 1);
    }
}
