//! The present thread while it holds a picture back: what comes meanwhile, and how long the title waits.

use vesuvite_gpu_abi::{Shows, Unpaced};

use super::paced::CardSays;
use super::present_halves::AtOnce;
use super::present_thread::tests::plan;
use super::present_thread::{PresentThread, PresentWorker};
use super::*;

const PACE: Duration = Duration::from_millis(40);
/// Far less than a held picture stays while the card is silent, far more than a busy machine needs.
const AT_ONCE: Duration = Duration::from_millis(120);

pub(super) struct Worker {
    log: Mutex<Vec<(String, Instant)>>,
    /// Up to which number the card is through; `None`: it will never say.
    card: Mutex<Option<u64>>,
    moved: Condvar,
    /// What an acquire beside a held picture finds.
    beside: fn() -> AtOnce,
    ways: Option<Mutex<super::lateness::Ways>>,
    /// The window takes none of its pictures.
    pub(super) refuses: AtomicBool,
    /// Its pictures are left out ahead of their submit, as behind a fence that never signals.
    pub(super) leaves_out: AtomicBool,
    /// The numbers whose time was asked for.
    pub(super) asked: Mutex<Vec<u64>>,
}

impl Worker {
    fn new(another: bool) -> Arc<Self> {
        Self::finding(if another { || AtOnce::Got((91, ImageId::from_parts(91, 1))) } else { || AtOnce::NoneReady })
    }

    fn finding(beside: fn() -> AtOnce) -> Arc<Self> {
        Arc::new(Self { log: Mutex::default(), card: Mutex::new(Some(0)), moved: Condvar::new(), beside, ways: None, refuses: AtomicBool::new(false), leaves_out: AtomicBool::new(false), asked: Mutex::default() })
    }

    /// Its driver confirms presents, and its card is through 1 ms before anybody hears of it.
    pub(super) fn writing() -> Arc<Self> {
        Arc::new(Self { log: Mutex::default(), card: Mutex::new(Some(0)), moved: Condvar::new(), beside: || AtOnce::NoneReady, ways: Some(Default::default()), refuses: AtomicBool::new(false), leaves_out: AtomicBool::new(false), asked: Mutex::default() })
    }

    fn note(&self, what: String) {
        self.log.lock().unwrap().push((what, Instant::now()));
    }

    fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().iter().map(|(what, _)| what.clone()).collect()
    }

    fn at(&self, what: &str) -> Instant {
        self.log.lock().unwrap().iter().find(|(w, _)| w == what).unwrap_or_else(|| panic!("no {what}")).1
    }

    pub(super) fn card(&self, now: Option<u64>) {
        *self.card.lock().unwrap() = now;
        self.moved.notify_all();
    }
}

impl PresentWorker for Worker {
    fn acquire(&self, _: SwapchainHandle, _: Option<Instant>) -> BackendResult<(u32, ImageId)> {
        self.note("acquire".into());
        Ok((90, ImageId::from_parts(90, 1)))
    }
    fn let_go(&self, _: SwapchainHandle, _: u32) {}
    fn take_up(&self, _: SwapchainHandle, _: u32) -> bool {
        false
    }
    fn present(&self, plan: PresentPlan) {
        self.note(format!("present {}", plan.image_index));
    }
    fn prepare(&self, plan: &PresentPlan, mark: Option<u64>) -> bool {
        self.note(format!("send {}{}", plan.image_index, if mark.is_some() { " told" } else { "" }));
        !self.leaves_out.load(Ordering::SeqCst)
    }
    fn hand_over(&self, plan: PresentPlan) -> bool {
        self.note(format!("show {}", plan.image_index));
        !self.refuses.load(Ordering::SeqCst)
    }
    fn acquire_now(&self, _: SwapchainHandle) -> AtOnce {
        self.note("acquire now".into());
        (self.beside)()
    }
    fn wait_card(&self, mark: u64, at_most: Duration) -> CardSays {
        let behind = |card: &mut Option<u64>| card.is_some_and(|now| now < mark);
        let (card, _) = self.moved.wait_timeout_while(self.card.lock().unwrap(), at_most, behind).unwrap();
        match *card {
            None => CardSays::Never,
            Some(now) if now >= mark => CardSays::Through,
            Some(_) => CardSays::NotYet,
        }
    }
    fn ways(&self) -> Option<&Mutex<super::lateness::Ways>> {
        self.ways.as_ref()
    }
    fn card_time(&self, mark: u64) -> Option<Instant> {
        self.asked.lock().unwrap().push(mark);
        Instant::now().checked_sub(Duration::from_millis(1))
    }
    fn resize(&self, _: SwapchainHandle, _: SwapchainSize) -> BackendResult<()> {
        self.note("resize".into());
        Ok(())
    }
    fn destroy(&self, _: SwapchainHandle) {
        self.note("destroy".into());
    }
    fn reclaim(&self) -> bool {
        false
    }
}

fn sc() -> SwapchainHandle {
    SwapchainHandle::from_parts(0, 1)
}

/// The thread knows the title's pace, picture 8 was shown and picture 9 is held behind it, as the card says nothing.
fn holding(worker: &Arc<Worker>) -> PresentThread {
    let thread = PresentThread::spawn_with(Arc::clone(worker) as Arc<dyn PresentWorker>, Duration::from_secs(5)).unwrap();
    let start = Instant::now().checked_sub(PACE * 5).expect("the machine runs longer");
    for i in 0..5 {
        thread.present_paced(PresentPlan { shows: Shows::Real, ..plan(i) }, start + PACE * i);
    }
    thread.sync().unwrap();
    worker.log.lock().unwrap().clear();
    for (i, shows) in [(8, Shows::Generated), (9, Shows::Real)] {
        thread.present(PresentPlan { shows, ..plan(i) });
    }
    thread
}

const HELD: [&str; 3] = ["send 8 told", "show 8", "send 9"];

fn log_is(worker: &Worker, behind: &[&str]) {
    assert_eq!(worker.log(), [&HELD[..], behind].concat());
}

#[test]
fn the_real_picture_goes_half_an_interval_after_the_card_is_through() {
    let worker = Worker::new(true);
    let thread = holding(&worker);
    let through = Instant::now();
    worker.card(Some(1));
    let deadline = through + Duration::from_secs(5);
    while thread.pacing().on_time == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    log_is(&worker, &["show 9"]);
    assert!(worker.at("show 9") - through >= PACE / 2, "{:?}", worker.at("show 9") - through);
    assert!(thread.pacing().longest.is_zero(), "asked above already");
}

#[test]
fn an_acquire_is_answered_beside_a_held_picture_and_does_not_wait_for_its_time() {
    let worker = Worker::new(true);
    let thread = holding(&worker);
    let asked = Instant::now();
    for _ in 0..2 {
        assert_eq!(thread.acquire(sc(), None).unwrap().0, 91);
    }
    assert!(asked.elapsed() < AT_ONCE, "{:?}", asked.elapsed());
    log_is(&worker, &["acquire now", "acquire now"]);
}

#[test]
fn an_acquire_that_finds_none_sends_the_held_picture_out_first() {
    let worker = Worker::new(false);
    let thread = holding(&worker);
    let asked = Instant::now();
    assert_eq!(thread.acquire(sc(), None).unwrap().0, 90);
    assert!(asked.elapsed() < AT_ONCE, "{:?}", asked.elapsed());
    log_is(&worker, &["acquire now", "show 9", "acquire"]);
    assert_eq!(thread.pacing().unpaced[Unpaced::Acquire as usize], 1);
}

#[test]
fn beside_a_held_picture_a_loss_is_answered_at_once_and_out_of_date_goes_to_the_rebuild() {
    let worker = Worker::finding(|| AtOnce::Never(PresentFault::DeviceLost.error()));
    let thread = holding(&worker);
    assert_eq!(thread.acquire(sc(), None), Err(PresentFault::DeviceLost.error()));
    log_is(&worker, &["acquire now", "show 9"]);

    let worker = Worker::finding(|| AtOnce::Rebuild);
    let thread = holding(&worker);
    assert_eq!(thread.acquire(sc(), None).unwrap().0, 90);
    log_is(&worker, &["acquire now", "show 9", "acquire"]);
    let unpaced = thread.pacing().unpaced;
    assert_eq!((unpaced[Unpaced::Ended as usize], unpaced[Unpaced::Acquire as usize]), (1, 0));
}

#[test]
fn off_and_on_again_begins_with_no_pace() {
    let worker = Worker::new(true);
    let thread = holding(&worker);
    thread.present(plan(3));
    thread.sync().unwrap();
    assert_eq!(thread.pacing().interval, None);
    let pair = |i: u32| [(i, Shows::Generated), (i + 1, Shows::Real)].map(|(i, shows)| thread.present(PresentPlan { shows, ..plan(i) }));
    pair(20);
    thread.sync().unwrap();
    assert_eq!(thread.pacing().unpaced[Unpaced::NoInterval as usize], 1, "the first pair is not held by the pace of before");
}

#[test]
fn whatever_changes_the_swapchain_finds_nothing_held() {
    type Change = fn(&PresentThread);
    let changes: [(Change, &[&str]); 4] = [
        (|t| t.resize(sc(), SwapchainSize { width: 1, height: 1, format: DxgiFormat::R8G8B8A8_UNORM, hdr10: false }).unwrap(), &["show 9", "resize"]),
        (|t| t.destroy(sc()), &["show 9", "destroy"]),
        (|t| t.sync().unwrap(), &["show 9"]),
        // Frame generation was switched off.
        (
            |t| {
                t.present(plan(3));
                t.sync().unwrap();
            },
            &["show 9", "present 3"],
        ),
    ];
    for (change, behind) in changes {
        let worker = Worker::new(true);
        let thread = holding(&worker);
        let asked = Instant::now();
        change(&thread);
        assert!(asked.elapsed() < AT_ONCE, "{:?}", asked.elapsed());
        log_is(&worker, behind);
        assert_eq!(thread.pacing().unpaced[Unpaced::Ended as usize], 1);
    }
}

#[test]
fn the_end_waits_for_no_held_picture_and_a_lost_card_holds_none() {
    let worker = Worker::new(true);
    let thread = holding(&worker);
    let asked = Instant::now();
    drop(thread);
    assert!(asked.elapsed() < AT_ONCE, "{:?}", asked.elapsed());
    log_is(&worker, &["show 9"]);
    assert_eq!(Arc::strong_count(&worker), 1, "both threads ended");

    let worker = Worker::new(true);
    worker.card(None);
    let thread = holding(&worker);
    let deadline = Instant::now() + Duration::from_secs(5);
    while thread.pacing().unpaced[Unpaced::CardSilent as usize] == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    log_is(&worker, &["show 9"]);
}

#[test]
fn with_frame_generation_off_the_calls_and_their_order_are_the_old_ones() {
    let worker = Worker::new(true);
    let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
    for i in 0..3 {
        thread.acquire(sc(), None).unwrap();
        thread.present(plan(i));
    }
    thread.resize(sc(), SwapchainSize { width: 1, height: 1, format: DxgiFormat::R8G8B8A8_UNORM, hdr10: false }).unwrap();
    thread.present(plan(3));
    thread.destroy(sc());
    assert_eq!(thread.pacing(), Default::default());
    assert_eq!(Arc::strong_count(&worker), 2, "no thread waits for the card");
    drop(thread);
    assert_eq!(worker.log(), ["acquire", "present 0", "acquire", "present 1", "acquire", "present 2", "resize", "present 3", "destroy"]);
}
