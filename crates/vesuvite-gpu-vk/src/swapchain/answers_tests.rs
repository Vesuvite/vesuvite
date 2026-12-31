use vesuvite_gpu_abi::{PresentAnswers, Shows};

use super::answers::Answers;
use super::paced::CardSays;
use super::present_halves::AtOnce;
use super::present_thread::PresentThread;
use super::submits::hand_over_in_order;
use super::tests::{entry, insert, sem};
use super::through::Through;
use super::*;

type Driver = fn(u32) -> Result<bool, vk::Result>;

/// The present thread's worker over the real state and counters, with a driver of the test's.
struct Worker {
    state: Mutex<SwapchainState>,
    answers: Answers,
    through: Mutex<Through>,
    driver: Driver,
}

impl PresentWorker for Worker {
    fn acquire(&self, _: SwapchainHandle, _: Option<Instant>) -> BackendResult<(u32, ImageId)> {
        Err(BackendError::Unsupported("mock".into()))
    }
    fn let_go(&self, _: SwapchainHandle, _: u32) {}
    fn take_up(&self, _: SwapchainHandle, _: u32) -> bool {
        false
    }
    fn present(&self, plan: PresentPlan) {
        let presented = hand_over_in_order(|| Ok(()), || (self.driver)(plan.image_index));
        self.settle(&plan, &presented);
    }
    fn prepare(&self, _: &PresentPlan, _: Option<u64>) -> bool {
        true
    }
    fn hand_over(&self, plan: PresentPlan) -> bool {
        let presented = hand_over_in_order(|| Ok(()), || (self.driver)(plan.image_index));
        self.settle(&plan, &presented);
        matches!(presented, Presented::Shown(PresentStatus::Ok | PresentStatus::Suboptimal))
    }
    fn acquire_now(&self, _: SwapchainHandle) -> AtOnce {
        AtOnce::NoneReady
    }
    fn wait_card(&self, _: u64, _: Duration) -> CardSays {
        CardSays::Through
    }
    fn resize(&self, _: SwapchainHandle, _: SwapchainSize) -> BackendResult<()> {
        Ok(())
    }
    fn destroy(&self, _: SwapchainHandle) {}
    fn reclaim(&self) -> bool {
        false
    }
}

impl Worker {
    fn settle(&self, plan: &PresentPlan, presented: &Presented) {
        self.answers.settle(plan, presented, |plan| {
            let mut through = self.through.lock().unwrap();
            through.presented(plan.vk_swapchain, plan.present_id, plan.shows);
            through.confirmed(plan.vk_swapchain, plan.present_id, Instant::now());
        });
        self.state.lock().unwrap().note_presented(plan, presented);
    }
}

/// A generated picture and the title's own, both queued before the driver answers: what the caller was told, the counts, and the presents through.
fn a_pair(driver: Driver) -> ([PresentStatus; 2], PresentAnswers, [u64; 2]) {
    let mut st = SwapchainState::new();
    let sc = insert(&mut st, entry(6, true));
    let plans = [(0, Shows::Generated), (1, Shows::Real)].map(|(i, shows)| {
        st.hold_image(sc, i, sem(10 + u64::from(i))).unwrap();
        let (plan, status) = st.take_present(sc, i, 1, true).unwrap();
        (PresentPlan { shows, ..plan.expect("a window") }, status)
    });
    let worker = Arc::new(Worker { state: Mutex::new(st), answers: Answers::default(), through: Mutex::default(), driver });
    let thread = PresentThread::spawn_with(worker.clone(), Duration::from_secs(5)).unwrap();
    let told = plans.map(|(plan, status)| {
        thread.present(plan);
        status
    });
    thread.sync().unwrap();
    (told, worker.answers.get(), worker.through.lock().unwrap().count())
}

const BOTH_OK: [PresentStatus; 2] = [PresentStatus::Ok; 2];

#[test]
fn a_present_the_driver_refuses_behind_the_callers_ok_is_not_accepted_and_not_waited_for() {
    for refusal in [vk::Result::ERROR_OUT_OF_DATE_KHR, vk::Result::ERROR_OUT_OF_HOST_MEMORY, vk::Result::ERROR_SURFACE_LOST_KHR] {
        let driver: Driver = match refusal {
            vk::Result::ERROR_OUT_OF_DATE_KHR => |_| Err(vk::Result::ERROR_OUT_OF_DATE_KHR),
            vk::Result::ERROR_SURFACE_LOST_KHR => |_| Err(vk::Result::ERROR_SURFACE_LOST_KHR),
            _ => |_| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        };
        let (told, answers, through) = a_pair(driver);
        assert_eq!(told, BOTH_OK, "{refusal:?}: known only behind it");
        assert_eq!(answers, PresentAnswers { real_refused: 1, generated_refused: 1, ..Default::default() }, "{refusal:?}");
        assert_eq!(through, [0, 0], "{refusal:?}");
    }
}

#[test]
fn the_answer_of_each_present_counts_for_what_that_one_shows() {
    let (told, answers, through) = a_pair(|image| if image == 0 { Err(vk::Result::ERROR_OUT_OF_DATE_KHR) } else { Ok(true) });
    assert_eq!((told, through), (BOTH_OK, [1, 0]));
    assert_eq!(answers, PresentAnswers { real: 1, generated_refused: 1, ..Default::default() });
    let (_, answers, through) = a_pair(|_| Ok(false));
    assert_eq!((answers, through), (PresentAnswers { real: 1, generated: 1, ..Default::default() }, [1, 1]));
}
