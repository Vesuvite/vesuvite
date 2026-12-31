use vesuvite_gpu_abi::FenceHandle;

pub(super) type Signal = (FenceHandle, u64);

/// A command list's lifecycle. Recordings are reusable: an executable list may be submitted again once its last submit is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CbState {
    Idle,
    Recording,
    Executable,
    Submitting(Option<Signal>),
    Pending(Signal),
    Retired(Signal),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CbError {
    NotRecorded,
    StillRecording,
    StillPending(Signal),
    AlreadySubmitting,
}

impl CbError {
    pub(super) fn message(self) -> String {
        match self {
            Self::NotRecorded => "submit of a command list that was never recorded".to_owned(),
            Self::StillRecording => "submit of a command list that is still open".to_owned(),
            Self::StillPending((fence, value)) => {
                format!("command list resubmitted while its submit {fence:?}={value} is still pending")
            }
            Self::AlreadySubmitting => {
                "command list submitted concurrently while another submit is in progress".to_owned()
            }
        }
    }
}

impl CbState {
    pub(super) fn is_recording(self) -> bool {
        self == Self::Recording
    }

    pub(super) fn is_submitting(self) -> bool {
        matches!(self, Self::Submitting(_))
    }

    /// The submit the recording's resources must outlive, if it may still run.
    pub(super) fn pending(self) -> Option<Signal> {
        match self {
            Self::Pending(sig) => Some(sig),
            _ => None,
        }
    }

    /// The last submit of the recording, done or not.
    pub(super) fn last_submit(self) -> Option<Signal> {
        match self {
            Self::Pending(sig) | Self::Retired(sig) => Some(sig),
            Self::Submitting(prev) => prev,
            _ => None,
        }
    }

    /// Begin recording: the caller resets the buffer in place unless it is pending, which it swaps for a fresh one.
    pub(super) fn begin(self) -> Self {
        debug_assert!(!self.is_submitting());
        Self::Recording
    }

    pub(super) fn end(self) -> Self {
        match self {
            Self::Recording => Self::Executable,
            other => other,
        }
    }

    /// Whether the recording may be handed to a queue now; `done` says whether a signal was reached.
    pub(super) fn check_submit(self, done: impl FnOnce(Signal) -> bool) -> Result<(), CbError> {
        match self {
            Self::Idle => Err(CbError::NotRecorded),
            Self::Recording => Err(CbError::StillRecording),
            Self::Submitting(_) => Err(CbError::AlreadySubmitting),
            Self::Executable | Self::Retired(_) => Ok(()),
            Self::Pending(sig) if done(sig) => Ok(()),
            Self::Pending(sig) => Err(CbError::StillPending(sig)),
        }
    }

    /// Validates and atomically reserves this recording for an in-progress queue submit.
    pub(super) fn reserve_submit(self, done: impl FnOnce(Signal) -> bool) -> Result<Self, CbError> {
        self.check_submit(done)?;
        let prev = match self.complete() {
            Self::Retired(sig) => Some(sig),
            _ => None,
        };
        Ok(Self::Submitting(prev))
    }

    /// Commits a reserved submit to `Pending(sig)` or preserves the prior bound if unsignalled.
    pub(super) fn commit_submit(self, sig: Option<Signal>) -> Self {
        match (self, sig) {
            (_, Some(sig)) => Self::Pending(sig),
            (Self::Submitting(Some(prev)) | Self::Pending(prev) | Self::Retired(prev), None) => {
                Self::Pending(prev)
            }
            (Self::Submitting(None), None) => Self::Executable,
            (other, None) => other,
        }
    }

    /// Rolls back a reserved submit after a pre-submit or driver failure.
    pub(super) fn abort_submit(self) -> Self {
        match self {
            Self::Submitting(Some(prev)) => Self::Retired(prev),
            Self::Submitting(None) => Self::Executable,
            other => other,
        }
    }

    /// A submit signalling `sig` took the recording; without a signal the previous one still bounds it.
    #[cfg(test)]
    pub(super) fn submit(self, sig: Option<Signal>) -> Self {
        self.commit_submit(sig)
    }

    /// The pending submit was observed done.
    pub(super) fn complete(self) -> Self {
        match self {
            Self::Pending(sig) => Self::Retired(sig),
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CbError, CbState};
    use vesuvite_gpu_abi::FenceHandle;

    fn sig(v: u64) -> (FenceHandle, u64) {
        (FenceHandle::from_parts(2, 1), v)
    }

    #[test]
    fn full_lifecycle_runs_idle_to_retired_and_back() {
        let s = CbState::Idle;
        assert_eq!(s.check_submit(|_| true), Err(CbError::NotRecorded));
        let s = s.begin();
        assert!(s.is_recording());
        assert_eq!(s.check_submit(|_| true), Err(CbError::StillRecording));
        let s = s.end();
        assert_eq!(s, CbState::Executable);
        assert_eq!(s.check_submit(|_| false), Ok(()));
        let s = s.submit(Some(sig(4)));
        assert_eq!(s.pending(), Some(sig(4)));
        let s = s.complete();
        assert_eq!(s, CbState::Retired(sig(4)));
        assert_eq!(s.pending(), None);
        assert_eq!(s.last_submit(), Some(sig(4)));
        assert!(s.begin().is_recording());
    }

    #[test]
    fn resubmit_waits_for_the_prior_submit() {
        let s = CbState::Executable.submit(Some(sig(7)));
        assert_eq!(s.check_submit(|(_, v)| v < 7), Err(CbError::StillPending(sig(7))));
        assert_eq!(s.check_submit(|(_, v)| v <= 7), Ok(()));
        assert_eq!(s.submit(Some(sig(9))).pending(), Some(sig(9)));
        assert_eq!(s.complete().submit(Some(sig(11))).pending(), Some(sig(11)));
    }

    #[test]
    fn unsignalled_submit_keeps_the_last_bound() {
        assert_eq!(CbState::Executable.submit(None), CbState::Executable);
        assert_eq!(CbState::Executable.submit(Some(sig(3))).submit(None).pending(), Some(sig(3)));
        assert_eq!(CbState::Retired(sig(3)).submit(None).pending(), Some(sig(3)));
    }

    #[test]
    fn end_and_complete_ignore_other_states() {
        assert_eq!(CbState::Idle.end(), CbState::Idle);
        assert_eq!(CbState::Executable.complete(), CbState::Executable);
        assert_eq!(CbState::Retired(sig(1)).end(), CbState::Retired(sig(1)));
    }
}
