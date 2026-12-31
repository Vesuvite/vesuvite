//! The present thread over the real state: pictures that come too late for their caller.

use super::paced::CardSays;
use super::present_halves::AtOnce;
use super::present_thread::PresentWorker;
use super::rebuild::rebuild_with;
use super::rebuild_tests::{Driver, live, wishing};
use super::tests::sem;
use super::*;

struct Worker {
    state: Mutex<SwapchainState>,
    wish: Wish,
    slow: AtomicBool,
    acquired: AtomicU64,
}

impl PresentWorker for Worker {
    fn acquire(&self, sc: SwapchainHandle, _: Option<Instant>) -> BackendResult<(u32, ImageId)> {
        if self.slow.swap(false, Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(60));
        }
        let mut st = self.state.lock().unwrap();
        let free = st.live_entry(sc)?.chains.iter().position(|c| c.held.is_none()).expect("a free picture");
        let n = self.acquired.fetch_add(1, Ordering::SeqCst);
        st.hold_image(sc, free as u32, sem(1000 + n))
    }
    fn let_go(&self, sc: SwapchainHandle, token: u32) {
        self.state.lock().unwrap().let_go(sc, token);
    }
    fn take_up(&self, sc: SwapchainHandle, token: u32) -> bool {
        self.state.lock().unwrap().take_up(sc, token)
    }
    fn present(&self, _: PresentPlan) {}
    fn prepare(&self, _: &PresentPlan, _: Option<u64>) -> bool {
        panic!("nothing is presented here")
    }
    fn hand_over(&self, _: PresentPlan) -> bool {
        panic!("nothing is presented here")
    }
    fn acquire_now(&self, _: SwapchainHandle) -> AtOnce {
        panic!("nothing is held here")
    }
    fn wait_card(&self, _: u64, _: Duration) -> CardSays {
        panic!("nobody asks the card here")
    }
    fn resize(&self, sc: SwapchainHandle, size: SwapchainSize) -> BackendResult<()> {
        rebuild_with(&self.state, &self.wish, &mut Driver::new(&self.state, &[]), sc, size).map_err(|e| e.error)
    }
    fn destroy(&self, _: SwapchainHandle) {}
    fn reclaim(&self) -> bool {
        false
    }
}

#[test]
fn a_late_picture_outlives_every_refused_resize_and_none_is_lost() {
    let (state, sc, size) = live(6);
    let worker = Arc::new(Worker { state, wish: wishing(6), slow: AtomicBool::new(false), acquired: AtomicU64::new(0) });
    let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
    let present = |token: u32| {
        let mut st = worker.state.lock().unwrap();
        let index = st.index_held(sc, token).expect("the title's own picture");
        st.take_present(sc, index, 1, true).unwrap();
    };
    for round in 1..=20u64 {
        let (a, _) = thread.acquire(sc, None).unwrap();
        worker.slow.store(true, Ordering::SeqCst);
        assert!(thread.acquire(sc, Some(Duration::from_millis(15))).is_err(), "B comes too late");
        assert!(thread.resize(sc, size).is_err(), "A is held");
        let (b, _) = thread.acquire(sc, None).unwrap();
        assert_eq!(worker.acquired.load(Ordering::SeqCst), 2 * round, "round {round}: the late picture is handed out, no third is acquired");
        present(a);
        present(b);
        let held = worker.state.lock().unwrap().entry_mut(sc).unwrap().chains.iter().filter(|c| c.held.is_some()).count();
        assert_eq!(held, 0, "round {round}");
    }
    worker.slow.store(true, Ordering::SeqCst);
    assert!(thread.acquire(sc, Some(Duration::from_millis(15))).is_err());
    thread.resize(sc, size).expect("nobody holds the late picture");
    let (fresh, _) = thread.acquire(sc, None).unwrap();
    assert_eq!(worker.acquired.load(Ordering::SeqCst), 42, "the old swapchain's picture is not handed out");
    present(fresh);
}
