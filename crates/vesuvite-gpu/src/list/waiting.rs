//! The packets of a title list that wait for their run, and the job of the list workers that is about for them.

use crate::packets::kinds::Kind;
use crate::packets::{Stream, Taken};

/// The packets an open list gathers before a worker goes after them: at some 3 us each about 1.5 ms of work, ten times what waking a worker costs (60-140 us).
pub(super) const FOLLOW_AT: u32 = 512;
/// The packets a job runs of an open list before it looks whether another thread wants the recording: some 0.2 ms.
pub(super) const PART: usize = 64;

/// The job of a recording: there is never more than one, open or closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Job {
    #[default]
    None,
    /// It waits in the line or runs, and ends only once nothing waits or, on an open list, by saying so here.
    About,
    /// The workers take none, or the recording failed: the list's Close and its submission do without.
    Refused,
}

/// Packets that nobody has taken.
#[derive(Default)]
pub(super) struct Waiting {
    pub(super) stream: Stream,
    /// The name the last `Phase` packet gave.
    pub(super) phase: Option<&'static str>,
    /// The number the last `Epoch` packet gave.
    pub(super) epoch: Option<u64>,
    /// The recording is noted with the frame it belongs to (`crate::areas::list_names`).
    pub(super) named: bool,
    /// The calls that wait: those appended since a thread last took all, and of those a job put back up to [`FOLLOW_AT`].
    pub(super) fresh: u32,
    pub(super) job: Job,
    /// The calls taken so far, of all the list's recordings.
    pub(super) taken: u64,
    /// The words of `stream` that were taken before and put back.
    pub(super) again: usize,
}

impl Waiting {
    /// A call was appended to an open or closed list; whether a job is due for it, which then counts as about. None is while a thread other than a job waits for the recording or has it (`wanted`): the job would find it taken.
    #[inline]
    pub(super) fn appended(&mut self, wanted: impl FnOnce() -> bool) -> bool {
        self.fresh += 1;
        let due = self.fresh >= FOLLOW_AT && self.job == Job::None && !wanted();
        if due {
            self.job = Job::About;
        }
        due
    }
}

/// The calls among the packets of `left`, counted up to [`FOLLOW_AT`]: more make a job no more due.
pub(super) fn calls(left: &Taken) -> u32 {
    left.ahead().filter(|kind| !matches!(kind, Kind::Phase | Kind::Epoch)).take(FOLLOW_AT as usize).count() as u32
}
