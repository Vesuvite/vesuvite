//! Who owns a present's fence and semaphore behind each answer of the driver, until the swapchain is gone.

use std::cell::{Cell, RefCell};

use super::retire::UNPROVEN_TOLD;
use super::submits::hand_over_in_order;
use super::tests::{entry, insert, sem};
use super::*;

const FENCE: u64 = 500;
const OLD: u64 = 1;
const TIMING_QUEUE_FULL: vk::Result = vk::Result::from_raw(-1000208000);
const OUT_OF_MEMORY: vk::Result = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
/// The specification keeps the queue operations of these enqueued.
const REFUSED: [vk::Result; 3] = [vk::Result::ERROR_OUT_OF_DATE_KHR, vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT, TIMING_QUEUE_FULL];
/// Nothing was enqueued, and what was named is as before.
const NOT_SENT: [vk::Result; 2] = [OUT_OF_MEMORY, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY];
/// The specification says nothing about these.
const UNCLEAR: [vk::Result; 2] = [vk::Result::ERROR_UNKNOWN, vk::Result::ERROR_VALIDATION_FAILED_EXT];

/// The real state and retirement, with fences and queues of the test's.
struct World {
    state: Mutex<SwapchainState>,
    sc: SwapchainHandle,
    maint1: bool,
    unsignalled: RefCell<Vec<vk::Fence>>,
    card_reached: Cell<u64>,
    lost: Cell<bool>,
    gone: RefCell<Vec<u64>>,
    waited: RefCell<Vec<QueueKind>>,
    queue_says: Cell<Result<(), vk::Result>>,
}

fn swapchain(raw: u64, maint1: bool, queue: QueueKind) -> SwapchainEntry {
    let mut e = SwapchainEntry { vk_swapchain: Some(vk::SwapchainKHR::from_raw(raw)), present_queue: queue, ..entry(3, true) };
    for (i, chain) in e.chains.iter_mut().enumerate().filter(|_| maint1) {
        chain.present_fence = vk::Fence::from_raw(raw * FENCE + i as u64);
    }
    e
}

impl World {
    fn new(maint1: bool) -> Self {
        let mut st = SwapchainState::new();
        let queue = if maint1 { QueueKind::Compute } else { QueueKind::Graphics };
        let sc = insert(&mut st, swapchain(OLD, maint1, queue));
        Self {
            state: Mutex::new(st),
            sc,
            maint1,
            unsignalled: RefCell::default(),
            card_reached: Cell::new(u64::MAX),
            lost: Cell::new(false),
            gone: RefCell::default(),
            waited: RefCell::default(),
            queue_says: Cell::new(Ok(())),
        }
    }

    fn with<T>(&self, see: impl FnOnce(&mut SwapchainEntry) -> T) -> T {
        see(self.state.lock().unwrap().entry_mut(self.sc).unwrap())
    }

    /// A picture acquired, submitted and handed to a driver that gives `answer`; its fence stays unsignalled.
    fn present(&self, image: u32, answer: Result<bool, vk::Result>) {
        let mut st = self.state.lock().unwrap();
        st.hold_image(self.sc, image, sem(10 + u64::from(image))).unwrap();
        let plan = st.take_present(self.sc, image, 1, true).unwrap().0.unwrap();
        let reset = || {
            self.unsignalled.borrow_mut().extend((plan.present_fence != vk::Fence::null()).then_some(plan.present_fence));
            Ok(())
        };
        let presented = hand_over_in_order(reset, || answer);
        st.note_presented(&plan, &presented);
    }

    fn signal_all(&self) {
        self.unsignalled.borrow_mut().clear();
    }

    fn resize(&self) {
        let queue = self.with(|e| e.present_queue);
        let raw = self.with(|e| e.vk_swapchain.unwrap().as_raw());
        let old = self.state.lock().unwrap().replace_entry(self.sc, swapchain(raw + 1, self.maint1, queue)).ok().unwrap();
        self.retire(old, Some(self.sc));
    }

    fn retire(&self, mut old: SwapchainEntry, successor: Option<SwapchainHandle>) {
        old.put_down_held(|_, _, _| true);
        self.state.lock().unwrap().push_retired(old, successor, false);
    }

    /// One reclaim as the manager's; true while something is still pending.
    fn reclaim(&self) -> bool {
        let reached = |_| FenceRead::At(self.card_reached.get());
        let fence = |fence| Ok(!self.unsignalled.borrow().contains(&fence));
        reclaim_with_notify(
            &self.state,
            None,
            None,
            true,
            |r, successor| judge(r, successor, reached, fence, self.maint1, self.lost.get()),
            |_| panic!("every acquire was waited for"),
            |queue| {
                assert!(!self.maint1, "a queue that never gets idle stops the present thread here, and every submit to it");
                self.waited.borrow_mut().push(queue);
                self.queue_says.get()
            },
            |entry| self.gone.borrow_mut().push(entry.vk_swapchain.unwrap().as_raw()),
        )
    }

    fn shutdown(&self) -> (bool, usize) {
        let idles = Cell::new(0);
        let settled = quiesce_with(&self.state, |entry| self.retire(entry, None), || self.reclaim(), || idles.set(idles.get() + 1));
        (settled, idles.get())
    }

    fn gone(&self) -> Vec<u64> {
        self.gone.borrow().clone()
    }
}

#[test]
fn after_every_answer_the_fence_stays_with_its_image() {
    for answer in [Ok(false), Ok(true), Err(vk::Result::ERROR_SURFACE_LOST_KHR), Err(vk::Result::ERROR_DEVICE_LOST)].into_iter().chain(REFUSED.map(Err)).chain(NOT_SENT.map(Err)).chain(UNCLEAR.map(Err)) {
        let w = World::new(true);
        w.present(0, answer);
        assert_eq!(w.with(|e| e.chains[0].present_fence), vk::Fence::from_raw(FENCE), "{answer:?}");
    }
}

#[test]
fn a_refused_picture_is_the_windows_again_and_one_of_a_failed_present_stays_acquired() {
    for answer in REFUSED {
        let w = World::new(true);
        w.present(0, Err(answer));
        w.with(|e| {
            assert!(e.chains[0].held.is_none(), "{answer:?}: the present let go of it");
            assert_eq!((e.status, e.fault, e.acquire_pool.len()), (PresentStatus::OutOfDate, None, 1), "{answer:?}");
        });
    }
    for answer in NOT_SENT.into_iter().chain(UNCLEAR) {
        let w = World::new(true);
        w.present(0, Err(answer));
        w.with(|e| {
            let held = e.chains[0].held.as_ref().unwrap_or_else(|| panic!("{answer:?}: still acquired"));
            assert!(!held.owned && held.acquire_waited, "{answer:?}");
            assert_eq!((e.status, e.fault, e.acquire_pool.len()), (PresentStatus::OutOfDate, None, 0), "{answer:?}");
        });
    }
}

#[test]
fn only_a_picture_the_window_took_counts_as_shown() {
    for (answer, shown) in [(Ok(false), 1), (Ok(true), 1)].into_iter().chain(REFUSED.map(|r| (Err(r), 0))).chain(NOT_SENT.map(|r| (Err(r), 0))).chain(UNCLEAR.map(|r| (Err(r), 0))) {
        let w = World::new(true);
        w.present(0, answer);
        assert_eq!(w.with(|e| e.presents), shown, "{answer:?}");
    }
    let w = World::new(false);
    w.resize();
    for image in 0..3 {
        w.present(image, Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
    }
    w.reclaim();
    assert!(w.gone().is_empty(), "three refused pictures of the new swapchain say nothing about the old one's");
    for image in 0..3 {
        w.present(image, Ok(false));
    }
    w.reclaim();
    assert_eq!(w.gone(), [OLD]);
}

#[test]
fn a_resize_behind_a_refused_present_waits_for_its_late_fence_and_for_nothing_else() {
    for answer in REFUSED {
        let w = World::new(true);
        w.present(0, Err(answer));
        w.resize();
        for _ in 0..3 {
            assert!(w.reclaim(), "{answer:?}: it is asked again");
        }
        assert_eq!((w.gone(), w.waited.borrow().len()), (vec![], 0), "{answer:?}: an idle queue proves nothing about a present that is enqueued");
        w.signal_all();
        assert!(!w.reclaim());
        assert_eq!((w.gone(), w.waited.borrow().len()), (vec![OLD], 0), "{answer:?}");
    }
}

#[test]
fn a_present_that_was_never_enqueued_ends_with_its_batch_and_no_queue_is_waited_for() {
    for answer in NOT_SENT {
        let w = World::new(true);
        w.present(0, Err(answer));
        w.resize();
        w.card_reached.set(0);
        assert!(w.reclaim());
        assert!(w.gone().is_empty(), "{answer:?}: its batch still signals the semaphore");
        w.card_reached.set(u64::MAX);
        assert!(!w.reclaim());
        assert_eq!(w.gone(), [OLD], "{answer:?}: nobody will ever signal its fence");
    }
}

#[test]
fn what_is_kept_without_a_proof_is_said_once_and_only_for_an_unclear_present() {
    for (answer, said) in [(vk::Result::ERROR_UNKNOWN, true), (vk::Result::ERROR_OUT_OF_DATE_KHR, false)] {
        let w = World::new(true);
        w.present(0, Err(answer));
        w.resize();
        let told = |w: &World| w.state.lock().unwrap().retired[0].told;
        w.reclaim();
        assert!(!told(&w), "{answer:?}: not at once");
        w.state.lock().unwrap().retired[0].since -= UNPROVEN_TOLD;
        w.reclaim();
        assert_eq!(told(&w), said, "{answer:?}");
        assert!(w.gone().is_empty());
    }
}

#[test]
fn an_unclear_present_ends_with_its_fence_alone() {
    for answer in UNCLEAR {
        let w = World::new(true);
        w.present(0, Err(answer));
        w.resize();
        for _ in 0..3 {
            assert!(w.reclaim(), "{answer:?}: it is asked again");
        }
        assert!(w.gone().is_empty(), "{answer:?}: the driver may have taken it");
        w.signal_all();
        assert!(!w.reclaim());
        assert_eq!(w.gone(), [OLD], "{answer:?}");
    }
}

#[test]
fn a_present_never_enqueued_does_not_excuse_a_pending_one_beside_it() {
    let w = World::new(true);
    w.present(0, Err(OUT_OF_MEMORY));
    w.present(1, Ok(false));
    w.resize();
    assert!(w.reclaim());
    assert!(w.gone().is_empty());
    w.unsignalled.borrow_mut().retain(|&f| f == vk::Fence::from_raw(FENCE));
    assert!(!w.reclaim());
    assert_eq!(w.gone(), [OLD]);
}

#[test]
fn a_shutdown_behind_any_answer_ends_and_frees_only_what_is_proven() {
    for answer in REFUSED.into_iter().chain(UNCLEAR).chain([vk::Result::ERROR_SURFACE_LOST_KHR]) {
        let w = World::new(true);
        w.present(0, Err(answer));
        assert_eq!(w.shutdown(), (false, QUIESCE_ROUNDS), "{answer:?}: a fence that never signals ends the rounds, not the program");
        assert!(w.gone().is_empty(), "{answer:?}");
        assert!(w.state.lock().unwrap().take_for_teardown(false).is_none(), "{answer:?}: the device is left with its children");
        w.signal_all();
        assert_eq!(w.shutdown(), (true, 0), "{answer:?}");
        assert_eq!(w.gone(), [OLD], "{answer:?}");
    }
    for answer in NOT_SENT {
        let w = World::new(true);
        w.present(0, Err(answer));
        assert_eq!(w.shutdown(), (true, 0), "{answer:?}");
        assert_eq!(w.gone(), [OLD], "{answer:?}");
    }
}

#[test]
fn a_lost_device_ends_every_wait() {
    for answer in REFUSED.into_iter().chain(NOT_SENT).chain(UNCLEAR).chain([vk::Result::ERROR_DEVICE_LOST]) {
        let w = World::new(true);
        w.present(0, Err(answer));
        w.card_reached.set(0);
        w.lost.set(true);
        w.queue_says.set(Err(vk::Result::ERROR_DEVICE_LOST));
        w.resize();
        assert!(!w.reclaim(), "{answer:?}");
        assert_eq!(w.gone(), [OLD], "{answer:?}");
    }
}

#[test]
fn without_present_fences_an_unclear_present_is_never_proven() {
    let shown = |answer| {
        let w = World::new(false);
        w.present(0, Err(answer));
        w.resize();
        (0..3).for_each(|image| w.present(image, Ok(false)));
        w.reclaim();
        w
    };
    assert_eq!(shown(OUT_OF_MEMORY).gone(), [OLD], "newer pictures are shown, and this one was never sent");
    for answer in UNCLEAR {
        let w = shown(answer);
        assert!(w.gone().is_empty(), "{answer:?}");
        assert_eq!(w.shutdown(), (false, QUIESCE_ROUNDS), "{answer:?}: it ends all the same");
        assert_eq!(w.gone(), [OLD + 1], "{answer:?}");
    }
}

#[test]
fn an_idle_queue_says_nothing_about_a_swapchain_of_the_other_queue() {
    let w = World::new(false);
    w.retire(swapchain(7, false, QueueKind::Compute), None);
    w.retire(swapchain(8, false, QueueKind::Graphics), None);
    assert!(!w.reclaim());
    assert_eq!((w.gone(), w.waited.take()), (vec![7, 8], vec![QueueKind::Compute, QueueKind::Graphics]));
}

#[test]
fn a_fence_that_could_not_be_reset_never_went_to_the_driver_and_still_ends() {
    let w = World::new(true);
    {
        let mut st = w.state.lock().unwrap();
        st.hold_image(w.sc, 0, sem(10)).unwrap();
        let plan = st.take_present(w.sc, 0, 1, true).unwrap().0.unwrap();
        w.unsignalled.borrow_mut().push(plan.present_fence);
        let presented = hand_over_in_order(|| Err(OUT_OF_MEMORY), || panic!("nothing is presented without its fence"));
        st.note_presented(&plan, &presented);
    }
    w.resize();
    assert!(!w.reclaim());
    assert_eq!(w.gone(), [OLD]);
}

/// Held back for its time, or queued behind the rebuild: the card is through with its batch and every fence is signalled, and the window has not got it yet.
#[test]
fn a_picture_on_its_way_to_the_window_keeps_its_retired_swapchain() {
    let taken = |world: &World| {
        let mut st = world.state.lock().unwrap();
        st.hold_image(world.sc, 1, sem(11)).unwrap();
        st.take_present(world.sc, 1, 1, true).unwrap().0.unwrap()
    };
    let world = World::new(true);
    let plan = taken(&world);
    world.resize();
    assert!(world.reclaim() && world.gone.borrow().is_empty(), "the plan names its handles still");
    world.lost.set(true);
    assert!(world.reclaim() && world.gone.borrow().is_empty(), "its thread may be in the driver with it");
    world.lost.set(false);

    // Handed over after all: the present's own fence holds it from then on.
    world.unsignalled.borrow_mut().push(plan.present_fence);
    world.state.lock().unwrap().note_presented(&plan, &Presented::of_present(Ok(true)));
    drop(plan);
    assert!(world.reclaim() && world.gone.borrow().is_empty(), "the window has it");
    world.signal_all();
    assert!(!world.reclaim());
    assert_eq!(*world.gone.borrow(), [OLD]);

    // One that is given up holds nothing.
    let world = World::new(true);
    let plan = taken(&world);
    world.resize();
    drop(plan);
    assert!(!world.reclaim());
    assert_eq!(*world.gone.borrow(), [OLD]);
}

#[test]
fn a_new_swapchain_does_not_wait_for_the_pictures_of_the_one_before() {
    let world = World::new(true);
    world.state.lock().unwrap().hold_image(world.sc, 0, sem(10)).unwrap();
    let plan = world.state.lock().unwrap().take_present(world.sc, 0, 1, true).unwrap().0.unwrap();
    assert!(world.with(|e| e.awaits_hand_over()));
    world.resize();
    assert!(!world.with(|e| e.awaits_hand_over()));
    drop(plan);
}

/// A picture taken before a resize and handed over behind it: what the driver answers is written down with the old swapchain.
#[test]
fn the_answer_to_a_picture_of_a_retired_swapchain_counts_there() {
    let answered = |maint1, answer: vk::Result| {
        let w = World::new(maint1);
        let plan = {
            let mut st = w.state.lock().unwrap();
            st.hold_image(w.sc, 0, sem(10)).unwrap();
            st.take_present(w.sc, 0, 1, true).unwrap().0.unwrap()
        };
        w.resize();
        // Its fence is reset by now, and signalled only if the driver took the present.
        w.unsignalled.borrow_mut().extend(maint1.then_some(plan.present_fence));
        w.state.lock().unwrap().note_presented(&plan, &Presented::of_present(Err(answer)));
        drop(plan);
        (0..3).for_each(|image| w.present(image, Ok(false)));
        w.reclaim();
        w
    };
    for maint1 in [true, false] {
        for answer in NOT_SENT {
            assert_eq!(answered(maint1, answer).gone(), [OLD], "{answer:?}: nobody will signal its fence, and nothing is pending");
        }
        for answer in UNCLEAR {
            let w = answered(maint1, answer);
            assert!(w.gone().is_empty(), "{answer:?}, fences {maint1}: no proof");
            w.with(|e| assert_eq!((e.status, e.presents), (PresentStatus::Ok, 3), "the live one has nothing to do with it"));
        }
    }
}
