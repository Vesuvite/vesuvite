//! `vk.card.*`: the draws and dispatches that were recorded for the card, the title's apart from our own passes.
//!
//! Read them with `vesuvite_core::faults::snapshot`, which walks the blocks of all threads: not in every frame.

use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_core::thread_counts::{Mine, ThreadCounts};
use vesuvite_gpu_abi::{DrawCall, IndirectKind};

pub const SUBSYSTEM: &str = "vk.card";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Work {
    TitleDraws,
    TitleDispatches,
    OurDraws,
    OurDispatches,
}

impl Work {
    pub const ALL: [Self; 4] = [Self::TitleDraws, Self::TitleDispatches, Self::OurDraws, Self::OurDispatches];

    pub const fn name(self) -> &'static str {
        match self {
            Self::TitleDraws => "title_draws",
            Self::TitleDispatches => "title_dispatches",
            Self::OurDraws => "our_own_draws",
            Self::OurDispatches => "our_own_dispatches",
        }
    }

    const fn what(self) -> &'static str {
        match self {
            Self::TitleDraws => "draws of the title recorded for the card, an indirect call as one",
            Self::TitleDispatches => "dispatches of the title recorded for the card, an indirect call as one",
            Self::OurDraws => "draws of the layer's own passes recorded for the card",
            Self::OurDispatches => "dispatches of the layer's own passes recorded for the card",
        }
    }

    /// What a call of the title is; none for a record without one.
    pub(crate) const fn of_call(call: &DrawCall) -> Option<Self> {
        match call {
            DrawCall::None => None,
            DrawCall::Dispatch { .. } => Some(Self::TitleDispatches),
            DrawCall::Draw { .. } | DrawCall::DrawIndexed { .. } | DrawCall::DispatchMesh { .. } => Some(Self::TitleDraws),
        }
    }

    pub(crate) const fn of_indirect(kind: IndirectKind) -> Self {
        match kind {
            IndirectKind::Dispatch => Self::TitleDispatches,
            IndirectKind::Draw | IndirectKind::DrawIndexed | IndirectKind::DispatchMesh => Self::TitleDraws,
        }
    }
}

static COUNTS: ThreadCounts<{ Work::ALL.len() }> = ThreadCounts::new(|| Work::ALL.map(|work| FaultCounter::new(FaultKind::Count, SUBSYSTEM, work.name()).what(work.what())));

thread_local! {
    static MINE: Mine<{ Work::ALL.len() }> = COUNTS.mine();
}

/// Has a snapshot show the counts at 0 too: a backend that refuses everything still says so.
pub(crate) fn register() {
    MINE.with(|_| ());
}

/// Counts one `work` that is recorded.
#[inline]
pub(crate) fn recorded(work: Work) {
    COUNTS.hit(&MINE, work as usize);
}

/// What this thread's block holds, so that tests beside this one do not matter.
#[cfg(test)]
pub(crate) fn of_this_thread() -> [u64; Work::ALL.len()] {
    MINE.with(Mine::held)
}

#[cfg(test)]
#[path = "card_counts_tests.rs"]
mod tests;
