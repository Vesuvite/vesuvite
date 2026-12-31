//! A driver that is late, against the real present thread, the real books, rebuild admission and retirement.

use std::collections::HashMap;

use vesuvite_gpu_abi::Shows;

use super::paced::CardSays;
use super::parked::{MOST_TRIES, Parked, TRY, Way, given_up, make_way};
use super::present_halves::AtOnce;
use super::present_thread::{PresentThread, PresentWorker, REPLY_TIMEOUT};
use super::rebuild::{Maker, Want, admitted, rebuild_with, resized};
use super::tests::{entry, insert, sem};
use super::*;

const A: u64 = 1;
const B: u64 = 2;
const C: u64 = 3;

struct Rig {
    surface: SurfaceRef,
    state: Mutex<SwapchainState>,
    parked: Mutex<Parked>,
    wish: Wish,
    lost: AtomicBool,
    /// The driver does not come back from a wait.
    stays: AtomicBool,
    /// The window keeps every picture handed over until the test signals.
    keeps: AtomicBool,
    /// Fences of presents that the window has not let go.
    pending: Mutex<Vec<vk::Fence>>,
    timelines: Mutex<HashMap<FenceHandle, u64>>,
    tries: AtomicU64,
    acquired: AtomicU64,
    made: AtomicU64,
    shown: Mutex<Vec<(u64, u32)>>,
    gone: Mutex<Vec<u64>>,
    /// Old swapchains without proof that stood at once, at most.
    most_old: AtomicU64,
}

fn held<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn fence(raw: u64, image: u32) -> vk::Fence {
    vk::Fence::from_raw(raw * 100 + u64::from(image) + 1)
}

fn swapchain(raw: u64, size: Option<SwapchainSize>, wish: u32) -> SwapchainEntry {
    let mut e = SwapchainEntry { vk_swapchain: Some(vk::SwapchainKHR::from_raw(raw)), pictures: Pictures { wish, surface_min: 3 }, ..entry(wish.max(3), true) };
    e.size = size.unwrap_or(e.size);
    for (i, chain) in e.chains.iter_mut().enumerate() {
        chain.present_fence = fence(raw, i as u32);
        chain.timeline = FenceHandle::from_parts((raw * 100) as u32 + i as u32, 1);
    }
    e
}

impl Rig {
    fn new(wish: u32) -> (Arc<Self>, SwapchainHandle) {
        let mut st = SwapchainState::new();
        let surface = SurfaceGen::adopt(vk::SurfaceKHR::from_raw(9), |_| {});
        let sc = insert(&mut st, SwapchainEntry { surface: Some(surface.clone()), ..swapchain(A, None, wish) });
        let rig = Self {
            surface,
            state: Mutex::new(st),
            // The way out is a matter of the tests that wait for it.
            parked: Mutex::new(Parked::patient(Duration::from_secs(3_600))),
            wish: Wish::default(),
            lost: AtomicBool::new(false),
            stays: AtomicBool::new(false),
            keeps: AtomicBool::new(false),
            pending: Mutex::default(),
            timelines: Mutex::default(),
            tries: AtomicU64::new(0),
            acquired: AtomicU64::new(0),
            made: AtomicU64::new(A),
            shown: Mutex::default(),
            gone: Mutex::default(),
            most_old: AtomicU64::new(0),
        };
        rig.wish.set(wish).unwrap();
        (Arc::new(rig), sc)
    }

    fn done(&self, e: &SwapchainEntry) -> bool {
        let pending = held(&self.pending).clone();
        let timelines = held(&self.timelines).clone();
        card_through(e, |t| FenceRead::At(timelines.get(&t).copied().unwrap_or(0)), |f| Ok(!pending.contains(&f)), self.lost.load(Ordering::SeqCst))
    }

    fn retire(&self, old: SwapchainEntry, successor: Option<SwapchainHandle>) {
        let parked = held(&self.parked).take(old.vk_swapchain.unwrap());
        retire_with(&self.state, old, successor, false, |_, timeline, value| {
            held(&self.timelines).insert(timeline, value);
            true
        });
        for plan in parked {
            self.settle(&plan, &given_up());
        }
        let old = held(&self.state).retired.iter().filter(|r| !self.done(&r.entry)).count() as u64;
        self.most_old.fetch_max(old, Ordering::SeqCst);
    }

    fn reclaim_retired(&self) -> bool {
        reclaim_with_notify(
            &self.state,
            None,
            None,
            true,
            |r, _| Blocker::of(self.done(&r.entry), true),
            |drain| {
                held(&self.timelines).insert(drain.timeline, drain.value);
                true
            },
            |_| panic!("no queue is waited for"),
            |e| held(&self.gone).push(e.vk_swapchain.unwrap().as_raw()),
        )
    }

    fn signal(&self, raw: u64) {
        held(&self.pending).retain(|f| f.as_raw() / 100 != raw);
    }

    /// The window has the last picture of `image` still.
    fn late(&self, raw: u64, image: u32) {
        held(&self.pending).push(fence(raw, image));
    }

    fn size(&self, sc: SwapchainHandle) -> (u64, SwapchainSize, usize) {
        let mut st = held(&self.state);
        let e = st.entry_mut(sc).unwrap();
        (e.vk_swapchain.unwrap().as_raw(), e.size, e.chains.len())
    }

    fn eventually(&self, what: &str, is: impl Fn(&Self) -> bool) {
        let until = Instant::now() + Duration::from_secs(20);
        while !is(self) {
            assert!(Instant::now() < until, "never: {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn shown(&self) -> Vec<(u64, u32)> {
        held(&self.shown).clone()
    }

    fn gone(&self) -> Vec<u64> {
        held(&self.gone).clone()
    }

    fn parked(&self) -> usize {
        held(&self.parked).len()
    }

    /// As the manager's present: taken and queued under the lock.
    fn present(&self, thread: &PresentThread, sc: SwapchainHandle, token: u32, shows: Shows) {
        let mut st = held(&self.state);
        let index = st.index_held(sc, token).unwrap();
        let plan = st.take_present(sc, index, 1, true).unwrap().0.unwrap();
        if let Some(plan) = thread.present(PresentPlan { shows, ..plan }) {
            st.note_presented(&plan, &given_up());
        }
    }

    /// The live swapchain has a picture parked behind its image 0, which the window does not let go.
    fn stuck(self: &Arc<Self>, thread: &PresentThread, sc: SwapchainHandle) {
        let (raw, ..) = self.size(sc);
        self.late(raw, 0);
        let (token, _) = thread.acquire(sc, None).unwrap();
        self.present(thread, sc, token, Shows::Uncounted);
        self.eventually("parked", |rig| rig.parked() == 1);
    }
}

impl Way for Rig {
    fn lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }
    fn last_fence(&self, plan: &PresentPlan, at_most: Duration) -> Result<(), vk::Result> {
        if !held(&self.pending).contains(&plan.present_fence) {
            return Ok(());
        }
        if !at_most.is_zero() {
            assert_eq!(at_most, TRY);
            self.tries.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(2));
            self.eventually("the test lets the driver go", |rig| !rig.stays.load(Ordering::SeqCst));
        }
        Err(vk::Result::TIMEOUT)
    }
    fn submit(&self, plan: &PresentPlan, _: Option<(FenceHandle, u64)>) -> BackendResult<()> {
        assert!(!held(&self.gone).contains(&plan.vk_swapchain.as_raw()), "submitted for a swapchain that is gone");
        held(&self.timelines).insert(plan.timeline, plan.signal_value);
        Ok(())
    }
    fn hand_over_now(&self, plan: &PresentPlan) -> Presented {
        let raw = plan.vk_swapchain.as_raw();
        assert!(!held(&self.gone).contains(&raw), "handed over to a swapchain that is gone");
        assert!(!held(&self.pending).contains(&plan.present_fence), "a pending fence is used again");
        held(&self.shown).push((raw, plan.image_index));
        if self.keeps.load(Ordering::SeqCst) {
            held(&self.pending).push(plan.present_fence);
        }
        Presented::Shown(PresentStatus::Ok)
    }
    fn settle(&self, plan: &PresentPlan, presented: &Presented) {
        held(&self.state).note_presented(plan, presented);
    }
    fn lives(&self, plan: &PresentPlan) -> bool {
        held(&self.state).lives(plan)
    }
}

impl PresentWorker for Rig {
    fn acquire(&self, sc: SwapchainHandle, until: Option<Instant>) -> BackendResult<(u32, ImageId)> {
        admitted(&self.state, &self.wish, &mut Making(self), sc, until)?;
        if held(&self.parked).holds() {
            return Err(Core::none_now());
        }
        let mut st = held(&self.state);
        let free = st.live_entry(sc)?.chains.iter().position(|c| c.held.is_none()).expect("a free image");
        let n = self.acquired.fetch_add(1, Ordering::SeqCst);
        st.hold_image(sc, free as u32, sem(5000 + n))
    }
    fn let_go(&self, sc: SwapchainHandle, token: u32) {
        held(&self.state).let_go(sc, token);
    }
    fn take_up(&self, sc: SwapchainHandle, token: u32) -> bool {
        held(&self.state).take_up(sc, token)
    }
    fn present(&self, plan: PresentPlan) {
        if held(&self.parked).send(self, &plan, None) {
            self.hand_over(plan);
        }
    }
    fn prepare(&self, plan: &PresentPlan, _: Option<u64>) -> bool {
        held(&self.parked).send(self, plan, None)
    }
    fn hand_over(&self, plan: PresentPlan) -> bool {
        let presented = self.hand_over_now(&plan);
        self.settle(&plan, &presented);
        true
    }
    fn acquire_now(&self, _: SwapchainHandle) -> AtOnce {
        AtOnce::NoneReady
    }
    fn wait_card(&self, _: u64, _: Duration) -> CardSays {
        CardSays::Through
    }
    fn resize(&self, sc: SwapchainHandle, size: SwapchainSize) -> BackendResult<()> {
        resized(&self.state, sc, rebuild_with(&self.state, &self.wish, &mut Making(self), sc, size))
    }
    fn destroy(&self, sc: SwapchainHandle) {
        let old = held(&self.state).table.remove(sc.index(), sc.generation());
        self.retire(old.expect("live"), None);
    }
    fn reclaim(&self) -> bool {
        let parked = held(&self.parked).go_on(self);
        if parked {
            make_way(&self.parked, &self.state, &self.wish, &mut Making(self));
        }
        self.reclaim_retired() | parked
    }
}

struct Making<'a>(&'a Rig);

impl Maker for Making<'_> {
    type Plan = Want;
    type Alive = ();

    fn alive(&self) -> Option<()> {
        Some(())
    }
    fn has_place(&mut self, sc: SwapchainHandle) -> bool {
        self.0.reclaim_retired();
        held(&self.0.state).has_place(sc, |e| self.0.done(e))
    }
    fn plan(&mut self, want: Want, _: Option<&Predecessor>) -> BackendResult<Want> {
        Ok(want)
    }
    fn create(&mut self, _: &Want, _: Option<vk::SwapchainKHR>) -> BackendResult<vk::SwapchainKHR> {
        Ok(vk::SwapchainKHR::from_raw(self.0.made.fetch_add(1, Ordering::SeqCst) + 1))
    }
    fn images(&mut self, _: vk::SwapchainKHR) -> BackendResult<Vec<vk::Image>> {
        Ok(vec![vk::Image::null(); 3])
    }
    fn abandon(&mut self, _: vk::SwapchainKHR) {}
    fn finish(&mut self, want: Want, created: vk::SwapchainKHR, _: Vec<vk::Image>) -> BackendResult<SwapchainEntry> {
        Ok(SwapchainEntry { surface: Some(self.0.surface.clone()), ..swapchain(created.as_raw(), Some(want.size), want.wish) })
    }
    fn presented_all(&mut self, _: vk::SwapchainKHR, _: u64) -> bool {
        false
    }
    fn retire(&mut self, old: SwapchainEntry, successor: Option<SwapchainHandle>, _: bool) {
        self.0.retire(old, successor);
    }
    fn discard(&mut self, _: SwapchainEntry) {}
}

fn size(width: u32) -> SwapchainSize {
    SwapchainSize { width, height: 64, format: DxgiFormat::R8G8B8A8_UNORM, hdr10: false }
}

fn started(rig: &Arc<Rig>) -> PresentThread {
    PresentThread::spawn_with(rig.clone(), Duration::from_secs(20)).unwrap()
}

#[test]
fn a_parked_present_stops_no_other_job_and_a_resize_is_a_way_out() {
    let (rig, sc) = Rig::new(0);
    let thread = started(&rig);
    rig.stuck(&thread, sc);
    assert_eq!(rig.tries.load(Ordering::SeqCst), u64::from(MOST_TRIES), "tries inside the job, then none that waits");
    assert!(TRY * MOST_TRIES < REPLY_TIMEOUT, "who asks meanwhile is answered");
    for _ in 0..20 {
        assert!(thread.acquire(sc, None).is_err(), "none now");
    }
    assert_eq!((rig.parked(), rig.tries.load(Ordering::SeqCst), rig.shown()), (1, u64::from(MOST_TRIES), vec![]), "nothing grows");
    thread.resize(sc, size(200)).expect("the first old one has a place");
    assert_eq!((rig.size(sc).0, rig.size(sc).1, rig.parked()), (B, size(200), 0));
    let (token, _) = thread.acquire(sc, None).expect("pictures again");
    rig.present(&thread, sc, token, Shows::Uncounted);
    rig.eventually("a picture of the new one", |rig| rig.shown() == [(B, 0)]);
    assert!(rig.gone().is_empty(), "the window has a picture of the old one still");
    rig.signal(A);
    rig.eventually("the old one goes, its reservation is given back", |rig| rig.gone() == [A]);
}

#[test]
fn it_goes_on_by_itself_and_in_order() {
    let (rig, sc) = Rig::new(6);
    let thread = started(&rig);
    rig.late(A, 0);
    let tokens: Vec<u32> = (0..4).map(|_| thread.acquire(sc, None).unwrap().0).collect();
    for (i, token) in tokens.into_iter().enumerate() {
        rig.present(&thread, sc, token, if i % 2 == 0 { Shows::Generated } else { Shows::Real });
    }
    rig.eventually("all four wait", |rig| rig.parked() == 4);
    assert_eq!(rig.shown(), [], "none goes ahead of the first");
    rig.signal(A);
    rig.eventually("all four are shown", |rig| rig.shown().len() == 4);
    assert_eq!(rig.shown(), [(A, 0), (A, 1), (A, 2), (A, 3)]);
    thread.acquire(sc, None).expect("and the title gets pictures again");
    assert_eq!(rig.made.load(Ordering::SeqCst), A, "no swapchain was made for it");
}

#[test]
fn an_older_picture_that_waits_for_its_time_goes_ahead_of_a_parked_one() {
    let (rig, sc) = Rig::new(6);
    let thread = started(&rig);
    let pair = |shows: [Shows; 2]| {
        let tokens = [thread.acquire(sc, None).unwrap().0, thread.acquire(sc, None).unwrap().0];
        for (token, shows) in tokens.into_iter().zip(shows) {
            rig.present(&thread, sc, token, shows);
        }
    };
    let tokens: Vec<u32> = (0..4).map(|_| thread.acquire(sc, None).unwrap().0).collect();
    rig.late(A, 2);
    for (token, shows) in tokens.into_iter().zip([Shows::Generated, Shows::Real, Shows::Generated, Shows::Real]) {
        rig.present(&thread, sc, token, shows);
    }
    rig.eventually("the second pair is parked", |rig| rig.parked() == 2);
    assert_eq!(rig.shown(), [(A, 0), (A, 1)]);
    rig.signal(A);
    rig.eventually("shown", |rig| rig.shown() == [(A, 0), (A, 1), (A, 2), (A, 3)]);
    pair([Shows::Generated, Shows::Real]);
    rig.eventually("frame generation goes on", |rig| rig.shown().len() == 6);
}

#[test]
fn one_old_swapchain_stands_whatever_is_asked_and_the_last_word_is_done_once() {
    let (rig, sc) = Rig::new(0);
    let thread = started(&rig);
    rig.stuck(&thread, sc);
    thread.resize(sc, size(200)).unwrap();
    rig.stuck(&thread, sc);
    let before = rig.size(sc);
    for width in 300..310 {
        thread.resize(sc, size(width)).expect("put off, and the title goes on");
        assert!(thread.acquire(sc, None).is_err());
    }
    rig.wish.set(6).unwrap();
    assert!(thread.acquire(sc, None).is_err());
    assert_eq!((rig.size(sc), rig.made.load(Ordering::SeqCst)), (before, B), "the old size, no third swapchain");
    rig.signal(A);
    rig.eventually("the first is gone", |rig| rig.gone() == [A]);
    thread.acquire(sc, None).expect("a place, and the way out of what is parked");
    assert_eq!((rig.size(sc), rig.made.load(Ordering::SeqCst)), ((C, size(309), 6), C), "one swapchain for all that was asked");
    assert_eq!(rig.most_old.load(Ordering::SeqCst), 1);
    rig.signal(B);
    rig.eventually("the second is gone", |rig| rig.gone() == [A, B]);
}

#[test]
fn the_newer_fence_may_come_first() {
    let (rig, sc) = Rig::new(0);
    let thread = started(&rig);
    rig.stuck(&thread, sc);
    thread.resize(sc, size(200)).unwrap();
    rig.stuck(&thread, sc);
    thread.resize(sc, size(300)).unwrap();
    rig.keeps.store(true, Ordering::SeqCst);
    rig.signal(B);
    rig.eventually("the parked one is shown", |rig| rig.shown() == [(B, 0)]);
    let (token, _) = thread.acquire(sc, None).expect("a picture of B");
    assert_eq!((rig.size(sc).0, rig.size(sc).1), (B, size(200)), "the window has a new picture of B: no place yet");
    rig.late(B, 1);
    rig.present(&thread, sc, token, Shows::Uncounted);
    thread.sync().unwrap();
    rig.signal(B);
    rig.eventually("shown or through", |rig| rig.parked() == 0);
    rig.keeps.store(false, Ordering::SeqCst);
    rig.signal(B);
    thread.acquire(sc, None).expect("a picture");
    assert_eq!(rig.size(sc).0, C, "all of B is through: it goes at once, and beside A stands none");
    rig.eventually("only what is proven", |rig| rig.gone() == [B]);
    assert_eq!(rig.most_old.load(Ordering::SeqCst), 1);
}

#[test]
fn resize_after_resize_with_every_window_late_never_makes_a_heap() {
    let (rig, sc) = Rig::new(0);
    let thread = started(&rig);
    for round in 0..12 {
        let (raw, ..) = rig.size(sc);
        if let Ok((token, _)) = thread.acquire(sc, None) {
            rig.present(&thread, sc, token, Shows::Uncounted);
            thread.sync().unwrap();
            rig.late(raw, 1);
        }
        thread.resize(sc, size(400 + round)).unwrap();
        if round % 4 == 3 {
            rig.signal(rig.size(sc).0 - 1);
        }
    }
    assert_eq!(rig.most_old.load(Ordering::SeqCst), 1);
    assert!(rig.made.load(Ordering::SeqCst) > C, "it did go on");
}

#[test]
fn a_resize_during_the_tries_is_served_behind_them_and_an_acquire_nobody_waits_for_is_not() {
    let (rig, sc) = Rig::new(0);
    let thread = Arc::new(PresentThread::spawn_with(rig.clone(), Duration::from_millis(500)).unwrap());
    let (token, _) = thread.acquire(sc, None).unwrap();
    rig.late(A, 0);
    rig.stays.store(true, Ordering::SeqCst);
    rig.present(&thread, sc, token, Shows::Uncounted);
    rig.eventually("it tries", |rig| rig.tries.load(Ordering::SeqCst) > 0);
    let acquired = rig.acquired.load(Ordering::SeqCst);
    assert!(thread.acquire(sc, None).is_err(), "its caller gave up");
    assert!(thread.resize(sc, size(200)).is_err(), "so did this one");
    rig.stays.store(false, Ordering::SeqCst);
    rig.eventually("the resize is done all the same", |rig| rig.size(sc).1 == size(200));
    rig.eventually("the thread is idle", |_| thread.sync().is_ok());
    assert_eq!(rig.acquired.load(Ordering::SeqCst), acquired, "nobody took the picture");
}

#[test]
fn an_acquire_whose_caller_gave_up_takes_no_picture_when_the_driver_comes_back() {
    let (rig, sc) = Rig::new(0);
    let thread = PresentThread::spawn_with(rig.clone(), Duration::from_millis(500)).unwrap();
    let (token, _) = thread.acquire(sc, None).unwrap();
    rig.late(A, 0);
    rig.stays.store(true, Ordering::SeqCst);
    rig.present(&thread, sc, token, Shows::Uncounted);
    assert!(thread.acquire(sc, None).is_err(), "no answer in time");
    rig.signal(A);
    rig.stays.store(false, Ordering::SeqCst);
    rig.eventually("shown", |rig| rig.shown() == [(A, 0)]);
    rig.eventually("the thread is through its jobs", |_| thread.sync().is_ok());
    assert_eq!(rig.acquired.load(Ordering::SeqCst), 1, "a picture nobody waits for");
}

#[test]
fn the_end_and_a_destroy_wait_for_nothing_that_is_parked() {
    for destroy in [false, true] {
        let (rig, sc) = Rig::new(0);
        let thread = started(&rig);
        rig.stuck(&thread, sc);
        let asked = Instant::now();
        if destroy {
            thread.destroy(sc);
            assert_eq!(rig.parked(), 0);
        }
        thread.stop();
        assert!(asked.elapsed() < Duration::from_secs(5));
        let quiesce = || quiesce_with(&rig.state, |e| rig.retire(e, None), || rig.reclaim_retired(), || ());
        assert!(!quiesce(), "the window has a picture still");
        assert_eq!((rig.gone(), rig.parked()), (vec![], 0));
        rig.signal(A);
        assert!(quiesce());
        assert_eq!((rig.gone(), rig.shown()), (vec![A], vec![]));
    }
}

#[test]
fn a_lost_device_ends_what_is_parked() {
    let (rig, sc) = Rig::new(0);
    let thread = started(&rig);
    rig.stuck(&thread, sc);
    rig.lost.store(true, Ordering::SeqCst);
    rig.eventually("nothing is parked", |rig| rig.parked() == 0);
    assert!(matches!(thread.acquire(sc, None), Err(BackendError::DeviceLost(_))));
    assert_eq!(rig.shown(), []);
}

/// A resize is queued ahead of two pictures that are taken before the worker comes to it.
#[test]
fn pictures_taken_before_a_resize_that_is_ahead_of_them_neither_outlive_nor_pin_their_swapchain() {
    for late in [false, true] {
        let (rig, sc) = Rig::new(6);
        let thread = Arc::new(started(&rig));
        let tokens: Vec<u32> = (0..3).map(|_| thread.acquire(sc, None).unwrap().0).collect();
        rig.late(A, 0);
        rig.stays.store(true, Ordering::SeqCst);
        rig.present(&thread, sc, tokens[0], Shows::Uncounted);
        rig.eventually("the thread is busy", |rig| rig.tries.load(Ordering::SeqCst) > 0);
        let resize = {
            let thread = Arc::clone(&thread);
            std::thread::spawn(move || thread.resize(sc, size(200)))
        };
        rig.eventually("the resize is queued", |_| thread.queued() == 1);
        if late {
            rig.late(A, 1);
            rig.late(A, 2);
        }
        rig.present(&thread, sc, tokens[1], Shows::Generated);
        rig.present(&thread, sc, tokens[2], Shows::Real);
        rig.stays.store(false, Ordering::SeqCst);
        resize.join().unwrap().expect("no picture is held any more as the worker comes to it");
        thread.sync().unwrap();
        assert_eq!((rig.size(sc).0, rig.parked()), (B, 0));
        assert_eq!(rig.shown(), if late { vec![] } else { vec![(A, 1), (A, 2)] });
        assert!(rig.gone().is_empty());
        rig.signal(A);
        rig.eventually("no reservation pins it", |rig| rig.gone() == [A]);
    }
}

#[test]
fn one_that_showed_nothing_may_go_though_an_older_one_waits() {
    let (rig, sc) = Rig::new(0);
    let thread = started(&rig);
    rig.stuck(&thread, sc);
    thread.resize(sc, size(200)).unwrap();
    thread.resize(sc, size(300)).unwrap();
    assert_eq!((rig.size(sc).0, rig.size(sc).1), (C, size(300)), "the window may let go of A only at the first picture behind it");
    assert_eq!(rig.most_old.load(Ordering::SeqCst), 1);
}

#[test]
fn a_resize_that_is_put_off_under_a_held_picture_says_so() {
    let (rig, sc) = Rig::new(0);
    let thread = started(&rig);
    rig.stuck(&thread, sc);
    thread.resize(sc, size(200)).unwrap();
    rig.late(B, 1);
    let (token, _) = thread.acquire(sc, None).unwrap();
    assert!(thread.resize(sc, size(300)).is_err(), "or its picture would never be presented");
    rig.present(&thread, sc, token, Shows::Uncounted);
    rig.eventually("shown", |rig| rig.shown() == [(B, 0)]);
}

#[test]
fn a_present_behind_the_end_leaves_no_plan_in_the_inbox() {
    let (rig, sc) = Rig::new(6);
    let thread = started(&rig);
    let tokens = [thread.acquire(sc, None).unwrap().0, thread.acquire(sc, None).unwrap().0];
    thread.stop();
    for (token, shows) in tokens.into_iter().zip([Shows::Uncounted, Shows::Real]) {
        rig.present(&thread, sc, token, shows);
    }
    assert!(!held(&rig.state).entry_mut(sc).unwrap().awaits_hand_over());
    let asked = Instant::now();
    assert!(thread.acquire(sc, None).is_err() && thread.resize(sc, size(200)).is_err());
    assert!(asked.elapsed() < Duration::from_secs(10), "nobody waits for an answer that cannot come");
    assert!(quiesce_with(&rig.state, |e| rig.retire(e, None), || rig.reclaim_retired(), || ()), "and the reservations are given back");
    assert_eq!((rig.gone(), rig.shown()), (vec![A], vec![]));
}

const PATIENCE: Duration = Duration::from_millis(200);

#[test]
fn a_picture_that_stands_still_gets_a_new_swapchain_by_itself_once() {
    let (rig, sc) = Rig::new(0);
    *held(&rig.parked) = Parked::patient(PATIENCE);
    let thread = started(&rig);
    rig.stuck(&thread, sc);
    // Nobody asks for a size, and no acquire could tell of a window that changed.
    rig.eventually("a new swapchain", |rig| rig.size(sc).0 == B);
    assert_eq!(rig.parked(), 0);
    rig.stuck(&thread, sc);
    std::thread::sleep(PATIENCE * 3);
    thread.sync().unwrap();
    assert_eq!((rig.size(sc).0, rig.parked(), rig.made.load(Ordering::SeqCst)), (B, 1, B), "the one place is taken: it waits");
    rig.signal(A);
    rig.eventually("the place is free, and it is used", |rig| rig.size(sc).0 == C);
    rig.eventually("the first is gone", |rig| rig.gone() == [A]);
    let (token, _) = thread.acquire(sc, None).expect("a picture");
    rig.present(&thread, sc, token, Shows::Uncounted);
    rig.eventually("shown", |rig| rig.shown() == [(C, 0)]);
    assert_eq!(rig.most_old.load(Ordering::SeqCst), 1);
}

#[test]
fn no_picture_the_title_holds_is_taken_from_it_for_the_way_out() {
    for wish in [0, 6] {
        let (rig, sc) = Rig::new(wish);
        *held(&rig.parked) = Parked::patient(PATIENCE);
        let thread = started(&rig);
        let tokens = [thread.acquire(sc, None).unwrap().0, thread.acquire(sc, None).unwrap().0];
        rig.late(A, 0);
        rig.present(&thread, sc, tokens[0], Shows::Uncounted);
        rig.eventually("parked", |rig| rig.parked() == 1);
        std::thread::sleep(PATIENCE * 3);
        thread.sync().unwrap();
        assert_eq!(rig.size(sc).0, A, "wish {wish}: the title draws into the other one");
        rig.present(&thread, sc, tokens[1], Shows::Uncounted);
        rig.eventually("a new swapchain behind it", |rig| rig.size(sc).0 == B);
    }
}
