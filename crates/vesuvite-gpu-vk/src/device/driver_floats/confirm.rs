//! When the check at the start is through, and what becomes of its objects until then.

use std::mem::ManuallyDrop;

use ash::vk;
use vesuvite_gpu_abi::{BackendError, BackendResult};

use super::super::helpers::vk_err;

/// One wait. The check itself takes a few milliseconds; a card that others keep busy may let it wait.
const SLICE_NS: u64 = 5_000_000_000;
const SLICES: u32 = 12;
/// Longer than any queue of a busy computer, and than the driver needs to end a hanging card, which then says "lost".
pub(super) const BOUND_S: u64 = SLICE_NS / 1_000_000_000 * SLICES as u64;

/// Why the check brought no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Failed {
    /// Nothing of it is on the card: it never got there, or it finished and its counts are wrong.
    Again(String),
    /// The device is lost, or nobody knows whether the card still works on it: the start ends.
    End(BackendError),
}

impl From<BackendError> for Failed {
    /// For everything ahead of the submit.
    fn from(error: BackendError) -> Self {
        match error {
            lost @ BackendError::DeviceLost(_) => Self::End(lost),
            other => Self::Again(other.to_string()),
        }
    }
}

/// Ok once the card has finished the submit. A wait that runs out is no error before the bound; `late` hears of the first.
pub(super) fn confirmed(
    submitted: Result<(), vk::Result>,
    mut wait: impl FnMut(u64) -> Result<(), vk::Result>,
    lost: impl Fn() -> bool,
    mut late: impl FnMut(),
) -> BackendResult<()> {
    submitted.map_err(|e| vk_err("the check of float conversions: vkQueueSubmit2", e))?;
    for slice in 0..SLICES {
        let waited = match wait(SLICE_NS) {
            Err(vk::Result::TIMEOUT) if lost() => Err(vk::Result::ERROR_DEVICE_LOST),
            Err(vk::Result::TIMEOUT) => {
                if slice == 0 {
                    late();
                }
                continue;
            }
            done => done,
        };
        return waited.map_err(|e| vk_err("the check of float conversions: vkWaitForFences", e));
    }
    Err(BackendError::Other(format!("the check of float conversions: the card did not finish it within {BOUND_S} s")))
}

/// Gives `things` back once `confirm` says the card is through; on an error or a panic they are never dropped.
pub(super) fn held_until<T>(things: T, confirm: impl FnOnce(&T) -> BackendResult<()>) -> BackendResult<T> {
    let held = ManuallyDrop::new(things);
    confirm(&held)?;
    Ok(ManuallyDrop::into_inner(held))
}

#[cfg(test)]
mod tests {
    use super::super::kept::{Answer, settle};
    use super::*;
    use vesuvite_gpu_abi::DriverFloats;
    use std::cell::Cell;
    use std::rc::Rc;

    const LATE: Result<(), vk::Result> = Err(vk::Result::TIMEOUT);

    struct Seen {
        answer: Result<Answer, BackendError>,
        asked: u32,
        waits: u32,
        told: u32,
        freed: bool,
    }

    /// A start whose waits answer `waits` in turn, the last one for ever, and whose check then counts `answer`.
    fn start(submitted: Result<(), vk::Result>, waits: &[Result<(), vk::Result>], lost: bool, answer: Result<DriverFloats, String>) -> Seen {
        let objects = Rc::new(());
        let (asked, waited, told) = (Cell::new(0), Cell::new(0), Cell::new(0));
        let answer = settle(None, || {
            asked.set(asked.get() + 1);
            let wait = |ns| {
                assert_eq!(ns, SLICE_NS);
                waited.set(waited.get() + 1);
                waits[(waited.get() as usize).min(waits.len()) - 1]
            };
            held_until(Rc::clone(&objects), |_| confirmed(submitted, wait, || lost, || told.set(told.get() + 1))).map_err(Failed::End)?;
            answer.clone().map_err(Failed::Again)
        });
        Seen { answer, asked: asked.get(), waits: waited.get(), told: told.get(), freed: Rc::strong_count(&objects) == 1 }
    }

    #[test]
    fn a_failed_submit_ends_the_start_and_keeps_the_objects() {
        for error in [vk::Result::ERROR_DEVICE_LOST, vk::Result::ERROR_OUT_OF_HOST_MEMORY, vk::Result::ERROR_UNKNOWN] {
            let seen = start(Err(error), &[Ok(())], false, Ok(DriverFloats::ALL));
            let why = seen.answer.expect_err("no answer").to_string();
            assert!(why.contains("vkQueueSubmit2") && why.contains(&format!("{error:?}")), "{why}");
            assert_eq!((seen.asked, seen.waits, seen.freed), (1, 0, false), "{error:?}");
        }
    }

    #[test]
    fn a_lost_device_or_a_failed_wait_ends_the_start_and_keeps_the_objects() {
        for (waits, lost) in [(Err(vk::Result::ERROR_DEVICE_LOST), false), (LATE, true)] {
            let seen = start(Ok(()), &[waits], lost, Ok(DriverFloats::ALL));
            assert!(matches!(seen.answer, Err(BackendError::DeviceLost(_))), "{:?}", seen.answer);
            assert_eq!((seen.asked, seen.waits, seen.freed), (1, 1, false));
        }
        let seen = start(Ok(()), &[LATE, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)], false, Ok(DriverFloats::ALL));
        assert!(matches!(seen.answer, Err(BackendError::OutOfMemory(_))), "{:?}", seen.answer);
        assert_eq!((seen.asked, seen.waits, seen.freed), (1, 2, false));
    }

    #[test]
    fn a_late_check_is_waited_for_and_told_once() {
        let mut waits = vec![LATE; SLICES as usize - 1];
        waits.push(Ok(()));
        let seen = start(Ok(()), &waits, false, Ok(DriverFloats::ALL));
        assert_eq!(seen.answer, Ok(Answer::Given(DriverFloats::ALL)));
        assert_eq!((seen.asked, seen.waits, seen.told, seen.freed), (1, SLICES, 1, true));
    }

    #[test]
    fn the_bound_ends_the_start_without_a_second_check_beside_the_first() {
        let seen = start(Ok(()), &[LATE], false, Ok(DriverFloats::ALL));
        assert!(seen.answer.expect_err("no answer").to_string().contains("within 60 s"));
        assert_eq!((seen.asked, seen.waits, seen.told, seen.freed), (1, SLICES, 1, false));
    }

    #[test]
    fn a_wrong_count_of_a_finished_check_is_asked_again() {
        let seen = start(Ok(()), &[Ok(())], false, Err("1 of 2 groups".into()));
        assert_eq!(seen.answer, Ok(Answer::Open(vec!["1 of 2 groups".into(); 2])));
        assert_eq!((seen.asked, seen.freed), (2, true));
    }

    #[test]
    fn ahead_of_the_submit_only_a_lost_device_ends_the_start() {
        let lost = BackendError::DeviceLost("gone".into());
        assert_eq!(Failed::from(lost.clone()), Failed::End(lost));
        assert_eq!(Failed::from(BackendError::OutOfMemory("full".into())), Failed::Again("out of memory: full".into()));
    }

    #[test]
    fn a_panic_before_the_confirmation_keeps_the_objects() {
        let objects = std::sync::Arc::new(());
        let inside = std::sync::Arc::clone(&objects);
        assert!(std::panic::catch_unwind(move || held_until(inside, |_| panic!("on purpose"))).is_err());
        assert_eq!(std::sync::Arc::strong_count(&objects), 2);
    }
}
