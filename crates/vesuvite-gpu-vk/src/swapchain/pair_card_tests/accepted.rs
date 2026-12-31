//! Whether the driver took every present of a test: a present only reports what was known before it, its own answer comes later on the present thread.

use super::*;

/// What a swapchain says of its presents when the present thread has nothing left to do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Said {
    pub(super) of: Option<vk::SwapchainKHR>,
    pub(super) presents: u64,
    pub(super) status: PresentStatus,
    pub(super) fault: Option<PresentFault>,
    /// A picture the driver neither took nor refused: it is held, and by nobody.
    pub(super) stranded: bool,
}

impl Said {
    pub(super) fn by(entry: &SwapchainEntry) -> Self {
        Self { of: entry.vk_swapchain, presents: entry.presents, status: entry.status, fault: entry.fault, stranded: entry.chains.iter().any(|c| c.held.as_ref().is_some_and(|h| !h.owned)) }
    }

    /// What became of `posted` presents since `self`: how many were taken, or, of a single one, that it was refused because the swapchain was out of date: such a one is not counted among the presents.
    pub(super) fn then(self, posted: u64, now: Self) -> Result<(u64, u64), String> {
        let same = now.of == self.of && now.of.is_some() && now.fault.is_none();
        let taken = now.presents.checked_sub(self.presents);
        match now.status {
            _ if !same => {}
            PresentStatus::Ok | PresentStatus::Suboptimal if taken == Some(posted) => return Ok((posted, 0)),
            PresentStatus::OutOfDate if posted == 1 && taken == Some(0) && !now.stranded && self.status != PresentStatus::OutOfDate => return Ok((0, 1)),
            _ => {}
        }
        Err(format!("the driver did not take all of {posted} presents: {self:?}, then {now:?}"))
    }
}

/// The answer to the question whether the last present is through; `Ok` is what to print.
pub(super) fn confirmed(answer: Option<Result<(), vk::Result>>, id: u64, software: bool) -> Result<String, String> {
    match answer {
        Some(Ok(())) if id > 0 => Ok(format!("SHOWN the driver confirms id {id}, the last one")),
        None if software => Ok("NOT CONFIRMABLE HERE: the software driver has no present ids, so none is confirmed".into()),
        other => Err(format!("NOT CONFIRMABLE HERE: id {id}, the driver says {other:?}")),
    }
}

#[test]
fn a_present_that_was_refused_or_never_answered_is_no_accepted_one() {
    let of = |raw| Some(vk::SwapchainKHR::from_raw(raw));
    let before = Said { of: of(1), presents: 5, status: PresentStatus::Ok, fault: None, stranded: false };
    let good = Said { presents: 7, ..before };
    assert_eq!(before.then(2, good), Ok((2, 0)));
    assert_eq!(before.then(2, Said { status: PresentStatus::Suboptimal, ..good }), Ok((2, 0)));
    let refused = Said { status: PresentStatus::OutOfDate, ..before };
    assert_eq!(before.then(1, refused), Ok((0, 1)));
    assert!(before.then(1, Said { stranded: true, ..refused }).is_err(), "nobody knows whether it was presented");
    assert!(before.then(1, Said { presents: 6, ..refused }).is_err(), "taken, and out of date by something else");
    assert!(before.then(2, refused).is_err(), "one of two is not told from the other");
    for bad in [
        Said { presents: 6, ..good },
        Said { status: PresentStatus::OutOfDate, ..good },
        Said { fault: Some(PresentFault::SurfaceLost), ..good },
        Said { of: of(2), ..good },
        Said { of: None, ..good },
    ] {
        assert!(before.then(2, bad).is_err(), "{bad:?}");
    }
    assert!(refused.then(1, refused).is_err(), "out of date from before: nothing is known of this one");
}

#[test]
fn only_the_software_driver_may_leave_the_last_present_unconfirmed() {
    assert!(confirmed(Some(Ok(())), 48, false).is_ok());
    assert!(confirmed(None, 0, true).is_ok_and(|said| said.starts_with("NOT CONFIRMABLE HERE")));
    let timeout = Some(Err(vk::Result::TIMEOUT));
    for (answer, id, software) in [(None, 0, false), (Some(Ok(())), 0, false), (timeout, 48, false), (timeout, 48, true)] {
        assert!(confirmed(answer, id, software).is_err_and(|said| said.starts_with("NOT CONFIRMABLE HERE")));
    }
}
