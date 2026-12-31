use super::rebuild::{Maker, NotAsWanted, Want, admitted, rebuild_with};
use super::tests::{entry, insert, sem};
use super::wish::Admission;
use super::*;

const OLD: u64 = 1;
const STEPS: [&str; 4] = ["plan", "create", "images", "finish"];

fn oom() -> BackendError {
    helpers::vk_err("step", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
}

fn surface_lost() -> BackendError {
    helpers::vk_err("step", vk::Result::ERROR_SURFACE_LOST_KHR)
}

/// Fails the named step of each attempt, and follows Vulkan's rule of which swapchain is retired.
pub(super) struct Driver<'a> {
    state: &'a Mutex<SwapchainState>,
    pub(super) fail: Vec<(usize, &'static str, fn() -> BackendError)>,
    attempts: Vec<(Want, Option<u64>)>,
    retired: Vec<u64>,
    put_away: Vec<(u64, Option<SwapchainHandle>)>,
    abandoned: Vec<u64>,
    discarded: usize,
    /// Shutdown closes admission while the last step of this attempt runs.
    closes_at: usize,
    grants: usize,
    /// Guards of the device held, and whether it is gone.
    guards: Arc<AtomicU64>,
    gone: bool,
}

pub(super) struct Alive(Arc<AtomicU64>);

impl Drop for Alive {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl<'a> Driver<'a> {
    pub(super) fn new(state: &'a Mutex<SwapchainState>, fail: &[(usize, &'static str, fn() -> BackendError)]) -> Self {
        Self { state, fail: fail.to_vec(), attempts: Vec::new(), retired: Vec::new(), put_away: Vec::new(), abandoned: Vec::new(), discarded: 0, closes_at: 0, grants: 3, guards: Arc::default(), gone: false }
    }

    fn guarded(&self) {
        assert_eq!(self.guards.load(Ordering::SeqCst), 1, "the device may be destroyed under this step");
    }

    fn step(&self, step: &str) -> BackendResult<()> {
        self.guarded();
        let attempt = self.attempts.len();
        match self.fail.iter().find(|f| f.0 == attempt && f.1 == step) {
            Some((_, _, error)) => Err(error()),
            None => Ok(()),
        }
    }
}

impl Maker for Driver<'_> {
    type Plan = Want;
    type Alive = Alive;

    fn alive(&self) -> Option<Alive> {
        if self.gone {
            return None;
        }
        self.guards.fetch_add(1, Ordering::SeqCst);
        Some(Alive(self.guards.clone()))
    }

    fn has_place(&mut self, _: SwapchainHandle) -> bool {
        true
    }

    fn plan(&mut self, want: Want, old: Option<&Predecessor>) -> BackendResult<Want> {
        self.attempts.push((want, old.map(|p| p.vk_swapchain.as_raw())));
        if old.is_none() {
            let live = self.state.lock().unwrap().table.values().next().unwrap().vk_swapchain;
            assert_eq!(live, None, "a swapchain without a predecessor beside a live one");
        }
        self.step("plan")?;
        Ok(want)
    }

    fn create(&mut self, _: &Want, old: Option<vk::SwapchainKHR>) -> BackendResult<vk::SwapchainKHR> {
        if let Some(old) = old {
            assert!(!self.retired.contains(&old.as_raw()), "oldSwapchain is retired already");
            self.retired.push(old.as_raw());
        }
        self.step("create")?;
        Ok(vk::SwapchainKHR::from_raw(100 + self.attempts.len() as u64))
    }

    fn images(&mut self, _: vk::SwapchainKHR) -> BackendResult<Vec<vk::Image>> {
        self.step("images").map(|()| vec![vk::Image::null(); self.grants])
    }

    fn abandon(&mut self, created: vk::SwapchainKHR) {
        self.abandoned.push(created.as_raw());
    }

    fn finish(&mut self, want: Want, created: vk::SwapchainKHR, _: Vec<vk::Image>) -> BackendResult<SwapchainEntry> {
        self.step("finish")?;
        if self.closes_at == self.attempts.len() {
            self.state.lock().unwrap().shutting_down = true;
        }
        let pictures = Pictures { wish: want.wish, surface_min: 3 };
        Ok(SwapchainEntry { vk_swapchain: Some(created), size: want.size, pictures, ..entry(want.wish.max(3), true) })
    }

    fn presented_all(&mut self, _: vk::SwapchainKHR, _: u64) -> bool {
        true
    }

    fn retire(&mut self, old: SwapchainEntry, successor: Option<SwapchainHandle>, _: bool) {
        self.guarded();
        self.put_away.push((old.vk_swapchain.unwrap().as_raw(), successor));
    }

    fn discard(&mut self, _: SwapchainEntry) {
        self.guarded();
        self.discarded += 1;
    }
}

pub(super) fn live(wish: u32) -> (Mutex<SwapchainState>, SwapchainHandle, SwapchainSize) {
    let mut st = SwapchainState::new();
    let old = entry(wish.max(3), true);
    let size = old.size;
    let surface = SurfaceGen::adopt(vk::SurfaceKHR::from_raw(9), |_| {});
    let sc = insert(&mut st, SwapchainEntry { surface: Some(surface), pictures: Pictures { wish, surface_min: 3 }, ..old });
    (Mutex::new(st), sc, size)
}

pub(super) fn wishing(images: u32) -> Wish {
    let wish = Wish::default();
    wish.set(images).unwrap();
    wish
}

/// The raw swapchain of the live handle and its fault; never one the driver holds for retired.
fn stands(state: &Mutex<SwapchainState>, sc: SwapchainHandle, driver: &Driver) -> (Option<u64>, Option<PresentFault>) {
    let mut st = state.lock().unwrap();
    let e = st.entry_mut(sc).unwrap();
    let raw = e.vk_swapchain.map(|s| s.as_raw());
    assert!(raw.is_none_or(|raw| !driver.retired.contains(&raw)), "the live handle points to a retired swapchain");
    (raw, e.fault)
}

#[test]
fn a_failed_wish_leaves_a_working_swapchain_like_the_old_whichever_step_failed() {
    for step in STEPS {
        let (state, sc, size) = live(0);
        let wish = wishing(6);
        let mut driver = Driver::new(&state, &[(1, step, oom)]);
        let NotAsWanted { works, .. } = rebuild_with(&state, &wish, &mut driver, sc, size).expect_err(step);
        assert!(works, "{step}");
        let (raw, fault) = stands(&state, sc, &driver);
        assert_eq!(fault, None, "{step}");
        assert_eq!(driver.attempts[0], (Want { size, wish: 6 }, Some(OLD)));
        if step == "plan" {
            assert_eq!((raw, driver.attempts.len()), (Some(OLD), 1), "nothing was retired yet");
        } else {
            assert_eq!(raw, Some(102), "{step}");
            assert_eq!(driver.attempts[1..], [(Want { size, wish: 0 }, None)], "{step}: as before, oldSwapchain null");
            assert_eq!(driver.put_away, [(OLD, None)], "{step}");
        }
        assert_eq!(wish.get().images, 0, "{step}: the wish is dropped");
        assert!(matches!(state.lock().unwrap().admit_acquire(sc, wish.get().images), Ok(Admission::Within(_))), "{step}: the next acquire tries nothing again");
        assert!(wish.set(6).is_err(), "{step}: wishing the same again is refused aloud");
        assert!(!wish.set(0).unwrap());
        assert!(wish.set(6).unwrap(), "{step}: after another wish it may be tried anew");
    }
}

#[test]
fn a_failed_resize_is_an_error_and_keeps_the_size_from_before() {
    for step in &STEPS[1..] {
        let (state, sc, size) = live(6);
        let wish = wishing(6);
        let wide = SwapchainSize { width: 999, ..size };
        let mut driver = Driver::new(&state, &[(1, step, oom)]);
        let failed = rebuild_with(&state, &wish, &mut driver, sc, wide).expect_err(step);
        assert!(failed.works && failed.error.to_string().contains("step"), "{step}: {failed:?}");
        assert_eq!(stands(&state, sc, &driver), (Some(102), None), "{step}");
        assert_eq!(state.lock().unwrap().entry_mut(sc).unwrap().size, size);
        assert_eq!(wish.get().images, 6, "{step}: the wish was not what failed");
    }
}

#[test]
fn an_out_of_date_rebuild_that_works_at_the_second_attempt_is_what_was_wanted() {
    let (state, sc, size) = live(0);
    let mut driver = Driver::new(&state, &[(1, "create", oom)]);
    rebuild_with(&state, &Wish::default(), &mut driver, sc, size).unwrap();
    assert_eq!(stands(&state, sc, &driver), (Some(102), None));
}

#[test]
fn two_failures_end_in_an_error_until_a_resize_works() {
    for first in &STEPS[1..] {
        for second in STEPS {
            let (state, sc, size) = live(0);
            let wish = wishing(6);
            let mut driver = Driver::new(&state, &[(1, first, oom), (2, second, oom)]);
            let failed = rebuild_with(&state, &wish, &mut driver, sc, size).expect_err(second);
            assert!(!failed.works, "{first} {second}");
            assert_eq!(PresentFault::of_error(&failed.error), None, "it may pass: not said like a lost surface");
            assert_eq!(driver.attempts.len(), 2, "no third attempt");
            assert_eq!(stands(&state, sc, &driver), (None, Some(PresentFault::Unbuilt)));
            {
                let mut st = state.lock().unwrap();
                assert!(st.live_entry(sc).is_err() && st.acquire_headless(sc).is_err() && st.take_present(sc, 0, 1, true).is_err());
            }
            rebuild_with(&state, &wish, &mut driver, sc, size).unwrap();
            assert_eq!(stands(&state, sc, &driver), (Some(103), None), "{first} {second}");
        }
    }
}

#[test]
fn a_lost_surface_is_not_built_on_again() {
    let (state, sc, size) = live(0);
    let mut driver = Driver::new(&state, &[(1, "create", surface_lost)]);
    let failed = rebuild_with(&state, &Wish::default(), &mut driver, sc, size).unwrap_err();
    assert!(!failed.works);
    assert_eq!(stands(&state, sc, &driver), (None, Some(PresentFault::SurfaceLost)));
    assert!(rebuild_with(&state, &Wish::default(), &mut driver, sc, size).is_err());
    assert_eq!(driver.attempts.len(), 1);
}

#[test]
fn held_pictures_are_presented_before_a_rebuild() {
    let (state, sc, size) = live(6);
    let wish = wishing(6);
    let [a, b] = [0, 1].map(|i| state.lock().unwrap().hold_image(sc, i, sem(10 + u64::from(i))).unwrap().0);
    let mut driver = Driver::new(&state, &[]);
    for token in [a, b] {
        assert!(rebuild_with(&state, &wish, &mut driver, sc, size).is_err());
        assert!(driver.attempts.is_empty(), "the driver is not asked while a picture is held");
        let mut st = state.lock().unwrap();
        let index = st.index_held(sc, token).expect("still the title's");
        st.take_present(sc, index, 1, true).unwrap();
    }
    rebuild_with(&state, &wish, &mut driver, sc, size).unwrap();
    assert_eq!(driver.put_away, [(OLD, Some(sc))]);
    let mut st = state.lock().unwrap();
    let anew = st.hold_image(sc, 0, sem(20)).unwrap().0;
    assert_ne!(anew, a);
    let refused = st.index_held(sc, a).unwrap_err().to_string();
    assert!(refused.contains("not held"), "{refused}");
    assert_eq!(st.index_held(sc, anew).unwrap(), 0);
}

#[test]
fn a_rebuild_without_a_wish_takes_held_pictures_as_before_and_their_tokens_die() {
    let (state, sc, size) = live(0);
    let old = state.lock().unwrap().hold_image(sc, 0, sem(10)).unwrap().0;
    let mut driver = Driver::new(&state, &[]);
    rebuild_with(&state, &Wish::default(), &mut driver, sc, size).unwrap();
    let mut st = state.lock().unwrap();
    st.hold_image(sc, 0, sem(20)).unwrap();
    assert!(st.index_held(sc, old).is_err(), "the new swapchain's picture 0 is not the old one's");
}

/// What the present thread does for one acquire of the title, up to the driver's own; the host calls nothing else after an error.
fn frame(state: &Mutex<SwapchainState>, wish: &Wish, driver: &mut Driver, sc: SwapchainHandle) -> BackendResult<u32> {
    admitted(state, wish, driver, sc, None)?;
    state.lock().unwrap().hold_image(sc, 0, sem(30)).map(|(token, _)| token)
}

#[test]
fn acquires_alone_bring_the_picture_back_at_the_same_size() {
    for wish in [0, 6] {
        let (state, sc, size) = live(wish);
        let wish = wishing(wish);
        let mut driver = Driver::new(&state, &[]);
        driver.fail = (1..=6).map(|attempt| (attempt, "create", oom as fn() -> BackendError)).collect();
        assert!(rebuild_with(&state, &wish, &mut driver, sc, size).is_err(), "out of date, and both attempts fail");
        for missed in 3..=6 {
            let error = frame(&state, &wish, &mut driver, sc).expect_err("the window is away").to_string();
            assert_eq!(driver.attempts.len(), missed, "one try an acquire");
            assert!(error.contains(&format!("{} times", missed - 1)) && error.contains("step"), "{error}");
        }
        let token = frame(&state, &wish, &mut driver, sc).expect("the window is back");
        assert_eq!(driver.attempts[6], (Want { size, wish: wish.get().images }, None), "the size and number it had");
        let mut st = state.lock().unwrap();
        let index = st.index_held(sc, token).unwrap();
        assert!(st.take_present(sc, index, 1, true).unwrap().0.is_some());
        assert_eq!((st.unbuilt, st.entry_mut(sc).unwrap().fault), (0, None));
        drop(st);
        frame(&state, &wish, &mut driver, sc).unwrap();
        assert_eq!(driver.attempts.len(), 7, "then nothing is rebuilt");
    }
}

#[test]
fn a_lost_surface_is_latched_where_a_rebuild_learns_it() {
    for (first, second) in [("plan", None), ("create", None), ("create", Some("plan"))] {
        let (state, sc, size) = live(0);
        let mut driver = Driver::new(&state, &[(1, first, if second.is_some() { oom } else { surface_lost })]);
        driver.fail.extend(second.map(|step| (2, step, surface_lost as fn() -> BackendError)));
        rebuild_with(&state, &Wish::default(), &mut driver, sc, size).unwrap_err();
        assert_eq!(state.lock().unwrap().entry_mut(sc).unwrap().fault, Some(PresentFault::SurfaceLost), "{first} {second:?}");
        let tried = driver.attempts.len();
        for _ in 0..3 {
            let error = frame(&state, &Wish::default(), &mut driver, sc).unwrap_err();
            assert_eq!(PresentFault::of_error(&error), Some(PresentFault::SurfaceLost));
        }
        assert_eq!(driver.attempts.len(), tried, "a lasting fault is not tried again");
    }
    let (state, sc, size) = live(0);
    let mut driver = Driver::new(&state, &[(1, "create", oom), (2, "create", oom), (3, "create", surface_lost)]);
    rebuild_with(&state, &Wish::default(), &mut driver, sc, size).unwrap_err();
    frame(&state, &Wish::default(), &mut driver, sc).unwrap_err();
    assert_eq!(state.lock().unwrap().entry_mut(sc).unwrap().fault, Some(PresentFault::SurfaceLost), "also learnt by a later try");
}

#[test]
fn too_many_pictures_are_refused_before_any_is_acquired() {
    let (state, sc, size) = live(0);
    let mut driver = Driver::new(&state, &[]);
    driver.grants = 257;
    assert!(rebuild_with(&state, &Wish::default(), &mut driver, sc, size).is_err());
    assert_eq!(driver.abandoned, [101, 102], "each swapchain made is destroyed again");
    driver.grants = 256;
    frame(&state, &Wish::default(), &mut driver, sc).unwrap();
    assert!(Wish::default().set(257).is_err());
}

#[test]
fn an_acquire_with_a_deadline_never_rebuilds() {
    let (state, sc, _) = live(0);
    let mut driver = Driver::new(&state, &[]);
    let soon = Some(Instant::now() + Duration::from_secs(60));
    assert!(admitted(&state, &wishing(6), &mut driver, sc, soon).is_err());
    assert!(admitted(&state, &Wish::default(), &mut driver, sc, Some(Instant::now())).is_err(), "over");
    assert!(admitted(&state, &Wish::default(), &mut driver, sc, soon).is_ok());
    assert!(driver.attempts.is_empty());
}

#[test]
fn an_acquire_that_rebuilds_holds_the_device_as_a_resize_does() {
    // Each step of the driver above asks for the guard; here the wish changes while nothing is held, as headless.
    let (state, sc, _) = live(0);
    let mut driver = Driver::new(&state, &[]);
    driver.gone = true;
    assert!(frame(&state, &wishing(6), &mut driver, sc).is_err(), "the device is gone");
    assert!(driver.attempts.is_empty() && driver.put_away.is_empty(), "and nothing is asked of it");
    assert_eq!(state.lock().unwrap().entry_mut(sc).unwrap().fault, None);

    let (state, sc, _) = live(0);
    let mut driver = Driver::new(&state, &[]);
    driver.closes_at = 1;
    assert!(frame(&state, &wishing(6), &mut driver, sc).is_err(), "shutdown begins behind its first look");
    assert_eq!((driver.attempts.len(), driver.discarded), (1, 1), "the new swapchain is destroyed under the guard, not put into the table");
    assert_eq!(driver.guards.load(Ordering::SeqCst), 0);
}

#[test]
fn a_surface_that_says_it_is_lost_at_any_question_is_latched() {
    use super::build::surface_says;
    const LOST: vk::Result = vk::Result::ERROR_SURFACE_LOST_KHR;
    fn at(question: usize) -> BackendError {
        let lost = |n: usize| if n == question { Err(LOST) } else { Ok(()) };
        surface_says(|| lost(0).map(|()| Default::default()), || lost(1).map(|()| Vec::new()), || lost(2).map(|()| Vec::new()))
            .err()
            .expect("an error, no empty list")
    }
    for error in [(|| at(0)) as fn() -> BackendError, || at(1), || at(2)] {
        let (state, sc, size) = live(0);
        let mut driver = Driver::new(&state, &[(1, "plan", error)]);
        rebuild_with(&state, &Wish::default(), &mut driver, sc, size).unwrap_err();
        assert_eq!(state.lock().unwrap().entry_mut(sc).unwrap().fault, Some(PresentFault::SurfaceLost));
        assert!(frame(&state, &Wish::default(), &mut driver, sc).is_err());
        assert_eq!(driver.attempts.len(), 1, "no later call asks again");
    }
}

#[test]
fn a_card_that_shows_nothing_in_the_window_is_a_clear_no_and_an_error_is_none() {
    use super::build::shows_pictures;
    use crate::vk_backend::StartError;
    assert!(shows_pictures(|| Ok(true), "card", 1));
    assert!(!shows_pictures(|| Ok(false), "card", 1));
    for error in [vk::Result::ERROR_SURFACE_LOST_KHR, vk::Result::ERROR_OUT_OF_HOST_MEMORY] {
        assert!(shows_pictures(|| Err(error), "card", 1), "{error:?}: the questions behind it tell more");
    }
    fn cannot() -> BackendError {
        StartError::NoWindow { card: "THE CARD".into() }.into_backend()
    }
    let (state, sc, size) = live(0);
    let mut driver = Driver::new(&state, &[(1, "plan", cannot)]);
    let error = rebuild_with(&state, &Wish::default(), &mut driver, sc, size).unwrap_err().error;
    assert!(matches!(&error, BackendError::Unsupported(why) if why.contains("THE CARD") && why.contains("window")), "{error}");
    assert_eq!((driver.attempts.len(), driver.retired.len()), (1, 0), "no swapchain is asked for");
}
