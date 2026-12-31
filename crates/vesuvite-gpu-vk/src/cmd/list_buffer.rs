//! A list's command buffer, and whether anything was recorded in it since it was opened.

use std::panic::Location;

use super::*;

/// A list left out though it holds commands loses draws with no other sign.
pub(super) static UNNOTED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.cmd", "unnoted_commands")
    .what("lists with work for the card whose command buffer said it holds nothing: a command was recorded past ListBuffer::work (sent all the same)");

/// What a recording holds for the card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Holds {
    /// No command at all.
    #[default]
    Nothing,
    /// Barrier commands, with the card-time watch's timestamps at them, and nothing else.
    Barriers,
    Work,
}

/// The command buffer is given out for recording only by a call that notes it, so one that [`Holds::Nothing`] has no command of anybody's in it. A caller that takes it and then records nothing counts as one that did.
///
/// Whoever records in it past those calls is met by a second witness: [`CmdManager::begin_work`] stands ahead of every command that gives the card work and tells it here. Work that was told and no command noted is a fault, and the list is sent.
pub(super) struct ListBuffer {
    raw: vk::CommandBuffer,
    holds: Cell<Holds>,
    /// Where work for the card was told of last.
    told: Cell<Option<&'static Location<'static>>>,
}

impl ListBuffer {
    pub(super) fn new(raw: vk::CommandBuffer) -> Self {
        Self { raw, holds: Cell::default(), told: Cell::default() }
    }

    /// To record any command: a draw or dispatch, a state, a query or its reset, a timestamp, a marker.
    #[inline]
    pub(super) fn work(&self) -> vk::CommandBuffer {
        self.holds.set(Holds::Work);
        self.raw
    }

    /// To record a barrier command, or a timestamp of the watch, which stands beside a command that is noted for itself.
    #[inline]
    pub(super) fn barriers(&self) -> vk::CommandBuffer {
        self.holds.set(self.holds.get().max(Holds::Barriers));
        self.raw
    }

    /// Its name, to begin, end, send or look it up; never to record in.
    #[inline]
    pub(super) fn id(&self) -> vk::CommandBuffer {
        self.raw
    }

    /// The command that comes next, told of at `at`, gives the card work.
    #[inline]
    pub(super) fn told(&self, at: &'static Location<'static>) {
        self.told.set(Some(at));
    }

    /// [`Holds::Work`] too where only [`Self::told`] says so.
    pub(super) fn holds(&self) -> Holds {
        match self.holds.get() {
            Holds::Nothing if self.told.get().is_some() => Holds::Work,
            holds => holds,
        }
    }

    /// Where work was told of in a recording that noted no command.
    pub(super) fn unnoted(&self) -> Option<&'static Location<'static>> {
        self.told.get().filter(|_| self.holds.get() == Holds::Nothing)
    }

    /// The recording ends: [`Self::unnoted`] is counted and said.
    pub(super) fn ends(&self) {
        if let Some(at) = self.unnoted() {
            let count = UNNOTED.hit();
            if should_warn_pow2(count) {
                tracing::error!(target: "vesuvite_gpu_vk::cmd", work = %at, count, "a list has work for the card and its command buffer says it holds nothing: a command was recorded past ListBuffer::work; the list is sent (counted; said at each count that doubles)");
            }
        }
    }

    /// It was reset or begun: nothing is in it.
    pub(super) fn emptied(&self) {
        self.holds.set(Holds::Nothing);
        self.told.set(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn here() -> &'static Location<'static> {
        Location::caller()
    }

    #[test]
    fn a_buffer_holds_what_was_recorded_or_told_of_since_it_was_emptied() {
        let buf = ListBuffer::new(vk::CommandBuffer::null());
        let faults = |buf: &ListBuffer| buf.unnoted().map_or(0, |_| 1);
        assert_eq!((buf.holds(), faults(&buf)), (Holds::Nothing, 0));
        // Its name records nothing.
        let _ = buf.id();
        assert_eq!(buf.holds(), Holds::Nothing);
        let _ = buf.barriers();
        assert_eq!((buf.holds(), faults(&buf)), (Holds::Barriers, 0));
        let _ = (buf.work(), buf.barriers());
        assert_eq!((buf.holds(), faults(&buf)), (Holds::Work, 0));
        buf.emptied();
        assert_eq!(buf.holds(), Holds::Nothing);

        buf.told(here());
        assert_eq!((buf.holds(), faults(&buf)), (Holds::Work, 1), "a command past the calls that note it");
        let before = UNNOTED.get();
        buf.ends();
        assert!(UNNOTED.get() > before);
        let _ = buf.work();
        assert_eq!((buf.holds(), faults(&buf)), (Holds::Work, 0));
        buf.emptied();
        assert_eq!((buf.holds(), faults(&buf)), (Holds::Nothing, 0), "a new recording");
    }
}
