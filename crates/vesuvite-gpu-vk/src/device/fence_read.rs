//! What a timeline answers when the processor reads it. "No value" has four causes, and none of them says that the card is through.

use ash::vk;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::FenceHandle;

use super::VkDevice;

static QUERY_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.sync", "query_failed").what("the driver could not say how far the card is; what waits for it stays");

/// Told at the first failure and then at powers of two.
pub(crate) fn tell_failed_query(what: &'static str, error: vk::Result) {
    let times = QUERY_FAILED.hit();
    if should_warn_pow2(times) {
        tracing::warn!(what, ?error, times, "the driver could not say how far the card is; nothing is reused or freed because of it");
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FenceRead {
    At(u64),
    /// No fence by that handle any more, and the value it was destroyed at where that is known.
    Buried(Option<u64>),
    /// The device is destroyed or being torn down.
    Gone,
    /// The query itself said that the device is lost.
    Lost,
    Failed(vk::Result),
}

impl FenceRead {
    fn of(query: Result<u64, vk::Result>) -> Self {
        match query {
            Ok(value) => Self::At(value),
            Err(vk::Result::ERROR_DEVICE_LOST) => Self::Lost,
            Err(e) => Self::Failed(e),
        }
    }

    /// Whether the card is proven to have reached `value`: only then may what waited for it be used again.
    pub(crate) fn passed(self, value: u64) -> bool {
        matches!(self, Self::At(now) | Self::Buried(Some(now)) if now >= value)
    }

    /// Whether nothing on the card can still hold what waited for `value`: passed, or the device is lost, where the value may never come.
    pub(crate) fn over(self, value: u64, device_lost: bool) -> bool {
        device_lost || self == Self::Lost || self.passed(value)
    }
}

impl VkDevice {
    pub(crate) fn read_fence(&self, fence: FenceHandle) -> FenceRead {
        let Some(_alive) = self.try_live_read() else {
            return FenceRead::Gone;
        };
        let Some(sem) = self.fence_semaphore(fence) else {
            return FenceRead::Buried(self.book.tombs().value(fence));
        };
        let read = FenceRead::of(unsafe { self.raw.get_semaphore_counter_value(sem) });
        if let FenceRead::Failed(error) = read {
            tell_failed_query("vkGetSemaphoreCounterValue", error);
        }
        read
    }

    /// The live counter; `None` is never "reached": see [`FenceRead`] for what it may be.
    pub fn fence_value_raw(&self, fence: FenceHandle) -> Option<u64> {
        match self.read_fence(fence) {
            FenceRead::At(value) => Some(value),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_value_read_proves_that_the_card_is_through() {
        let failed = FenceRead::of(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(failed, FenceRead::Failed(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        for unproven in [failed, FenceRead::Gone, FenceRead::Buried(None), FenceRead::of(Ok(4)), FenceRead::Buried(Some(4))] {
            assert!(!unproven.passed(5) && !unproven.over(5, false), "{unproven:?}");
            assert!(unproven.over(5, true), "a lost device ends every wait: {unproven:?}");
        }
        for proven in [FenceRead::of(Ok(5)), FenceRead::Buried(Some(6))] {
            assert!(proven.passed(5) && proven.over(5, false), "{proven:?}");
        }
        let lost = FenceRead::of(Err(vk::Result::ERROR_DEVICE_LOST));
        assert!(!lost.passed(5) && lost.over(5, false), "over, but no reason to use anything again");
    }
}
