//! When the card was through with a picture shown for frame generation, by the card's own clock: a time it writes at the end of the picture's batch. Our threads only hear of it when they wake.

use ash::vk;

use super::helpers::vk_err;
use super::*;
use crate::timing::{QueueQueries, TimingManager};

/// Batches under way at most; a further one goes without its time.
const SLOTS: u32 = 16;
/// A reading of the card's clock that took longer says too little of when it was.
const SHARP: Duration = Duration::from_micros(200);
const TRIES: usize = 3;
/// A time further back than this is none.
const OLDEST: Duration = Duration::from_secs(10);

struct Stamps {
    clock: TimingManager,
    times: vk::QueryPool,
    commands: vk::CommandPool,
    /// One list for each slot, which writes its time.
    lists: Vec<vk::CommandBuffer>,
    slots: Slots,
    /// Times the card wrote and the driver did not give us.
    unread: u64,
}

/// The number of our timeline that ends the batch each slot is under way with. A slot, and all there is of them, is free by that alone, whatever became of the present or of its swapchain.
#[derive(Default)]
struct Slots([Option<u64>; SLOTS as usize]);

impl Slots {
    fn take(&mut self, mark: u64) -> Option<usize> {
        let slot = self.0.iter().position(Option::is_none)?;
        self.0[slot] = Some(mark);
        Some(slot)
    }

    fn of(&self, mark: u64) -> Option<usize> {
        self.0.iter().position(|&busy| busy == Some(mark))
    }

    /// The submit of the batch failed. Behind a lost device nothing says that it is not with the card.
    fn refused(&mut self, mark: u64, error: &BackendError) {
        if let Some(slot) = self.of(mark).filter(|_| !matches!(error, BackendError::DeviceLost(_))) {
            self.0[slot] = None;
        }
    }

    /// The driver was asked for the time of `slot`: `Ok(true)`, it is there. The slot is free once its batch is over, with its time or without: `timeline`, the value it stands at, is asked only where the time itself is not the proof.
    fn settle(&mut self, slot: usize, read: Result<bool, vk::Result>, timeline: impl FnOnce() -> FenceRead) -> Asked {
        let error = match read {
            Ok(true) => {
                self.0[slot] = None;
                return Asked::Read;
            }
            Ok(false) => vk::Result::NOT_READY,
            Err(error) => error,
        };
        // A lost device, whoever says so, has not passed anything.
        if error == vk::Result::ERROR_DEVICE_LOST || !self.0[slot].is_some_and(|mark| timeline().passed(mark)) {
            return Asked::Kept;
        }
        self.0[slot] = None;
        Asked::Unread(error)
    }

    fn over(&self, reached: impl Fn(u64) -> bool) -> bool {
        self.0.iter().flatten().all(|&mark| reached(mark))
    }
}

#[derive(Debug, PartialEq)]
enum Asked {
    Read,
    /// Free again, its time is not known.
    Unread(vk::Result),
    /// Nothing says that its batch is over.
    Kept,
}

/// `vkCmdWriteTimestamp2` is only for a queue family that has bits for a time.
fn writes_times(family: Option<&vk::QueueFamilyProperties>) -> Result<(), &'static str> {
    family.is_some_and(|family| QueueQueries::of(family).timestamps).then_some(()).ok_or("the graphics queue writes no times")
}

/// Made with the first picture that asks for it; `Err`: why there is none.
#[derive(Default)]
pub(super) struct CardClock(Mutex<Option<Result<Stamps, &'static str>>>);

impl CardClock {
    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Result<Stamps, &'static str>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Why the card's own time is not known, once that is so.
    pub(super) fn missing(&self) -> Option<&'static str> {
        self.lock().as_ref()?.as_ref().err().copied()
    }
}

impl Core {
    fn make_stamps(&self) -> Result<Stamps, &'static str> {
        let device = &self.device;
        if !device.has_host_query_reset {
            return Err("the driver resets no times without a list");
        }
        let families = unsafe { device.instance.instance.get_physical_device_queue_family_properties(device.instance.physical_device) };
        writes_times(families.get(device.queue(QueueKind::Graphics).family as usize))?;
        let clock = TimingManager::new(Arc::clone(device));
        if clock.queue_clock(QueueKind::Graphics).is_none() {
            return Err("the driver does not let us read the card's clock");
        }
        let failed = |what: &'static str| move |error: vk::Result| {
            tracing::error!(error = %vk_err(what, error), "swapchain: the card's own times of the pictures are not measured");
            "what writes the card's times could not be made"
        };
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(SLOTS);
        let times = unsafe { device.raw.create_query_pool(&info, None) }.map_err(failed("vkCreateQueryPool(card clock)"))?;
        unsafe { device.raw.reset_query_pool(times, 0, SLOTS) };
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(device.queue(QueueKind::Graphics).family);
        let commands = unsafe { device.raw.create_command_pool(&info, None) }.map_err(|error| {
            unsafe { device.raw.destroy_query_pool(times, None) };
            failed("vkCreateCommandPool(card clock)")(error)
        })?;
        let mut stamps = Stamps { clock, times, commands, lists: Vec::new(), slots: Slots::default(), unread: 0 };
        match self.record_stamps(&stamps) {
            Ok(lists) => stamps.lists = lists,
            Err(error) => {
                self.destroy_stamps(&stamps);
                return Err(failed("recording the card's times")(error));
            }
        }
        Ok(stamps)
    }

    fn record_stamps(&self, stamps: &Stamps) -> Result<Vec<vk::CommandBuffer>, vk::Result> {
        let raw = &self.device.raw;
        let info = vk::CommandBufferAllocateInfo::default().command_pool(stamps.commands).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(SLOTS);
        let lists = unsafe { raw.allocate_command_buffers(&info) }?;
        for (slot, &list) in (0..).zip(&lists) {
            unsafe {
                raw.begin_command_buffer(list, &vk::CommandBufferBeginInfo::default())?;
                raw.cmd_write_timestamp2(list, vk::PipelineStageFlags2::ALL_COMMANDS, stamps.times, slot);
                raw.end_command_buffer(list)?;
            }
        }
        Ok(lists)
    }

    fn destroy_stamps(&self, stamps: &Stamps) {
        unsafe {
            self.device.raw.destroy_command_pool(stamps.commands, None);
            self.device.raw.destroy_query_pool(stamps.times, None);
        }
    }

    /// The list that writes when the card is through, for the batch that signals `mark`; `None`: its time will not be known.
    pub(super) fn stamp(&self, mark: u64) -> Option<vk::CommandBuffer> {
        let mut clock = self.card_clock.lock();
        let stamps = clock.get_or_insert_with(|| self.make_stamps().inspect_err(|why| tracing::warn!(why, "swapchain: it is not measured where a held picture becomes late"))).as_mut().ok()?;
        stamps.slots.take(mark).map(|slot| stamps.lists[slot])
    }

    /// The submit of the batch with `mark` failed with `error`.
    pub(super) fn unstamp(&self, mark: u64, error: &BackendError) {
        if let Some(Ok(stamps)) = self.card_clock.lock().as_mut() {
            stamps.slots.refused(mark, error);
        }
    }

    /// Whether the card is through with every batch that writes a time. An error of the question is never "through".
    pub(super) fn stamps_over(&self) -> bool {
        let lost = self.device.diag.is_device_lost();
        let clock = self.card_clock.lock();
        let Some(Ok(stamps)) = clock.as_ref() else { return true };
        let done = self.card_done.get().copied().flatten();
        stamps.slots.over(|mark| lost || done.is_some_and(|done| self.device.read_fence(done).over(mark, lost)))
    }

    /// When the card was through with the batch of `mark`, which it has said it is.
    pub(super) fn card_time(&self, mark: u64) -> Option<Instant> {
        let _alive = self.device.try_live_read()?;
        let mut clock = self.card_clock.lock();
        let stamps = clock.as_mut()?.as_mut().ok()?;
        let slot = stamps.slots.of(mark)?;
        let mut time = [[0u64; 2]];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
        let read = unsafe { self.device.raw.get_query_pool_results(stamps.times, slot as u32, &mut time, flags) };
        let [[time, there]] = time;
        let timeline = || self.card_done.get().copied().flatten().map_or(FenceRead::Gone, |done| self.device.read_fence(done));
        let asked = stamps.slots.settle(slot, read.map(|()| there != 0), timeline);
        if asked == Asked::Kept {
            return None;
        }
        unsafe { self.device.raw.reset_query_pool(stamps.times, slot as u32, 1) };
        if let Asked::Unread(error) = asked {
            stamps.unread += 1;
            if stamps.unread.is_power_of_two() {
                tracing::warn!(?error, count = stamps.unread, "swapchain: the driver does not give a time the card wrote; that picture is not measured (said at each count that doubles)");
            }
            return None;
        }
        let read = || {
            let before = Instant::now();
            let (now, _) = stamps.clock.queue_clock(QueueKind::Graphics)?;
            Some((before, before.elapsed(), now))
        };
        let (before, took, now) = std::iter::repeat_with(read).take(TRIES).flatten().find(|(_, took, _)| *took <= SHARP)?;
        back(before + took / 2, now, time, self.device.caps.timestamp_period_ns)
    }

    /// Only once [`Self::stamps_over`].
    pub(super) fn destroy_card_clock(&self) {
        if let Some(Ok(stamps)) = self.card_clock.lock().replace(Err("the swapchains are gone")) {
            self.destroy_stamps(&stamps);
        }
    }
}

/// The moment the card wrote `time`, as its clock stood at `now` at `at`.
fn back(at: Instant, now: u64, time: u64, period_ns: f32) -> Option<Instant> {
    let ago = Duration::from_nanos((now.checked_sub(time)? as f64 * f64::from(period_ns)) as u64);
    (ago < OLDEST).then(|| at.checked_sub(ago)).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_is_free_by_its_batch_alone_whatever_the_present_was_answered() {
        for answer in [vk::Result::ERROR_OUT_OF_DATE_KHR, vk::Result::ERROR_OUT_OF_HOST_MEMORY, vk::Result::ERROR_SURFACE_LOST_KHR] {
            let mut slots = Slots::default();
            assert_eq!(slots.take(5), Some(0));
            let mut st = SwapchainState::new();
            let sc = super::super::tests::insert(&mut st, super::super::tests::entry(3, true));
            st.hold_image(sc, 0, super::super::tests::sem(1)).unwrap();
            let plan = st.take_present(sc, 0, 1, true).unwrap().0.unwrap();
            st.note_presented(&plan, &Presented::of_present(Err(answer)));
            assert_eq!(slots.take(6), Some(1), "{answer:?}: the batch of 5 is under way still");
            assert!(!slots.over(|mark| mark <= 5) && slots.over(|mark| mark <= 6));
        }
    }

    #[test]
    fn a_batch_that_was_refused_gives_its_slot_back_unless_the_device_is_lost() {
        let mut slots = Slots::default();
        (1..=16).for_each(|mark| assert!(slots.take(mark).is_some()));
        assert_eq!(slots.take(17), None);
        slots.refused(3, &BackendError::DeviceLost(String::new()));
        assert_eq!(slots.take(17), None, "nothing says that it is not with the card");
        slots.refused(3, &BackendError::OutOfMemory(String::new()));
        assert_eq!(slots.take(17), Some(2));
        assert!(!slots.over(|mark| mark != 17));
    }

    #[test]
    fn a_time_that_cannot_be_read_gives_its_slot_back_once_the_batch_is_over() {
        let mut slots = Slots::default();
        for mark in 1..=40 {
            let slot = slots.take(mark).expect("every slot before it came back");
            let (read, error) = if mark % 2 == 0 { (Ok(false), vk::Result::NOT_READY) } else { (Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY), vk::Result::ERROR_OUT_OF_HOST_MEMORY) };
            assert_eq!(slots.settle(slot, read, || FenceRead::At(mark)), Asked::Unread(error));
        }
        let slot = slots.take(41).unwrap();
        for no_proof in [FenceRead::At(40), FenceRead::Lost, FenceRead::Gone, FenceRead::Buried(None), FenceRead::Failed(vk::Result::ERROR_UNKNOWN)] {
            assert_eq!(slots.settle(slot, Ok(false), || no_proof), Asked::Kept, "{no_proof:?}");
            assert_eq!(slots.settle(slot, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY), || no_proof), Asked::Kept, "{no_proof:?}");
        }
        assert_eq!(slots.settle(slot, Err(vk::Result::ERROR_DEVICE_LOST), || FenceRead::At(41)), Asked::Kept);
        assert_eq!(slots.of(41), Some(slot));
        assert_eq!(slots.settle(slot, Ok(true), || unreachable!("the time is the proof")), Asked::Read);
        assert_eq!(slots.of(41), None);
    }

    #[test]
    fn no_time_is_written_by_a_queue_that_has_no_bits_for_it() {
        let family = |bits| vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::GRAPHICS, timestamp_valid_bits: bits, ..Default::default() };
        assert!(writes_times(Some(&family(64))).is_ok() && writes_times(Some(&family(36))).is_ok());
        assert!(writes_times(Some(&family(0))).is_err() && writes_times(None).is_err());
    }

    #[test]
    fn a_time_of_the_card_is_counted_back_from_its_clock() {
        let at = Instant::now();
        assert_eq!(back(at, 5_000_000, 3_000_000, 1.0), Some(at - Duration::from_millis(2)));
        assert_eq!(back(at, 5_000, 3_000, 10.0), Some(at - Duration::from_micros(20)));
        assert_eq!(back(at, 3_000, 5_000, 1.0), None, "a clock that ran over");
        assert_eq!(back(at, 20_000_000_000, 0, 1.0), None);
    }
}
