//! One acquire on the driver, within a time.

use super::helpers::vk_err;
use super::present_thread::ACQUIRE_SLICE_NS;
use super::*;

pub(super) enum AcquireOutcome {
    Got(u32),
    OutOfDate,
    Faulted(PresentFault),
}

/// Asks at least once, in slices that never reach past `end`.
pub(super) fn acquire_until(end: Instant, mut ask: impl FnMut(u64) -> Result<(u32, bool), vk::Result>) -> BackendResult<AcquireOutcome> {
    let started = Instant::now();
    loop {
        let left = end.saturating_duration_since(Instant::now());
        match ask(ACQUIRE_SLICE_NS.min(left.as_nanos() as u64)) {
            Ok((index, _suboptimal)) => return Ok(AcquireOutcome::Got(index)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(AcquireOutcome::OutOfDate),
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) if Instant::now() < end => {}
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                return Err(BackendError::Other(format!("vkAcquireNextImageKHR: no image within {:?}", started.elapsed())));
            }
            Err(e) => {
                return match PresentFault::of(e) {
                    Some(fault) => Ok(AcquireOutcome::Faulted(fault)),
                    None => Err(vk_err("vkAcquireNextImageKHR", e)),
                };
            }
        }
    }
}
