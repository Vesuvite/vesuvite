use super::helpers::vk_err;
use super::parked::{Parked, Way};
use super::submits::{PresentSubmit, hand_over_in_order};
use super::*;

fn plan(transition: Option<vk::CommandBuffer>, acquire: Option<vk::Semaphore>, wait_value: u64) -> PresentPlan {
    PresentPlan {
        swapchain: SwapchainHandle::from_parts(0, 1),
        vk_swapchain: vk::SwapchainKHR::from_raw(1),
        image_index: 0,
        acquire_wait: acquire,
        timeline: FenceHandle::from_parts(7, 1),
        wait_value,
        signal_value: wait_value + 1,
        present_sem: vk::Semaphore::from_raw(5),
        present_fence: vk::Fence::null(),
        present_id: 0,
        transition,
        shows: vesuvite_gpu_abi::Shows::Uncounted,
        queue: QueueKind::Graphics,
        on_its_way: Default::default(),
    }
}

#[test]
fn a_present_batch_is_tracked_by_its_own_timeline_signal() {
    let cb = vk::CommandBuffer::from_raw(9);
    let acquire = vk::Semaphore::from_raw(3);
    let submit = PresentSubmit::of(&plan(Some(cb), Some(acquire), 2));
    let batch = submit.batch();
    let timeline = FenceHandle::from_parts(7, 1);
    assert_eq!(batch.cmd_bufs, &[cb]);
    assert_eq!(batch.waits, &[(timeline, 2)]);
    assert_eq!(batch.signals, &[(timeline, 3)]);
    assert_eq!(batch.bin_waits, &[(acquire, vk::PipelineStageFlags2::ALL_COMMANDS)]);
    assert_eq!(batch.bin_signals, &[vk::Semaphore::from_raw(5)]);
    assert!(batch.signals.contains(&submit.signal), "the ticket's tracked signal is one of the batch's");

    let stamp = vk::CommandBuffer::from_raw(11);
    assert_eq!(submit.stamped(Some(stamp)).batch().cmd_bufs, &[cb, stamp], "the time is written last");
    assert_eq!(PresentSubmit::of(&plan(None, None, 0)).stamped(Some(stamp)).batch().cmd_bufs, &[stamp]);

    let bare = PresentSubmit::of(&plan(None, None, 0));
    let batch = bare.batch();
    assert!(batch.cmd_bufs.is_empty() && batch.waits.is_empty() && batch.bin_waits.is_empty());
    assert_eq!(batch.signals, &[(timeline, 1)]);
}

/// Notes each step, and fails at one of them.
struct Steps {
    fail: Option<&'static str>,
    log: std::cell::RefCell<Vec<&'static str>>,
    said: std::cell::RefCell<Vec<Presented>>,
}

impl Steps {
    fn step(&self, name: &'static str) -> Result<(), vk::Result> {
        self.log.borrow_mut().push(name);
        if self.fail == Some(name) { Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) } else { Ok(()) }
    }
}

impl Way for Steps {
    fn lost(&self) -> bool {
        false
    }
    fn last_fence(&self, _: &PresentPlan, _: Duration) -> Result<(), vk::Result> {
        self.step("await")
    }
    fn submit(&self, _: &PresentPlan, _: Option<(FenceHandle, u64)>) -> BackendResult<()> {
        self.step("submit").map_err(|e| vk_err("submit", e))
    }
    fn hand_over_now(&self, _: &PresentPlan) -> Presented {
        hand_over_in_order(|| self.step("reset"), || self.step("present").map(|()| false))
    }
    fn settle(&self, _: &PresentPlan, presented: &Presented) {
        self.said.borrow_mut().push(presented.clone());
    }
    fn lives(&self, _: &PresentPlan) -> bool {
        true
    }
}

#[test]
fn a_present_goes_out_only_after_its_batch_and_stops_at_the_first_failure() {
    const STEPS: [&str; 4] = ["await", "submit", "reset", "present"];
    let run = |fail: Option<&'static str>| {
        let steps = Steps { fail, log: Default::default(), said: Default::default() };
        let plan = plan(None, None, 0);
        if Parked::default().send(&steps, &plan, None) {
            steps.settle(&plan, &steps.hand_over_now(&plan));
        }
        (steps.log.into_inner(), steps.said.into_inner())
    };
    assert_eq!(run(None), (STEPS.to_vec(), vec![Presented::Shown(PresentStatus::Ok)]));
    for (i, step) in STEPS.into_iter().enumerate() {
        let (log, said) = run(Some(step));
        assert_eq!(log, STEPS[..=i], "nothing runs after a failed {step}");
        let [Presented::Stranded { submitted, .. }] = said[..] else { panic!("{step}: {said:?}") };
        assert_eq!(submitted, i >= 2, "{step}: whether the batch went out");
    }
}
