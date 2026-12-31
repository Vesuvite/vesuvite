#[allow(unused_imports)]
use super::*;

const MAX_POOLED_PER_QUEUE: usize = 32;

/// Closed helper lists whose last submission has completed, per queue, kept to be reopened instead of created and destroyed every submit.
///
/// Graphics ones are opened ahead of their use ([`open_ahead`]): resetting and beginning one took the title's submit thread about 14 us, some 16 times a frame. An open list with nothing in it names nothing.
#[derive(Default)]
pub(super) struct HelperPool {
    free: [Vec<CmdListHandle>; 2],
    /// Graphics lists that stand open: at most as many as a frame takes.
    open: Vec<CmdListHandle>,
    /// No list is opened ahead any more: the game ends, or the device does.
    ended: bool,
    /// The frame of the last take, and how many were taken in it and in the one before.
    frame: u64,
    taken: [usize; 2],
}

impl HelperPool {
    fn index(queue: QueueKind) -> Option<usize> {
        match queue {
            QueueKind::Graphics => Some(0),
            QueueKind::Copy => Some(1),
            QueueKind::Compute => None,
        }
    }

    pub(super) fn take(&mut self, queue: QueueKind) -> Option<CmdListHandle> {
        self.free[Self::index(queue)?].pop()
    }

    /// Keeps `cmd` for reuse; a list the pool cannot hold comes back to be destroyed.
    pub(super) fn give(&mut self, queue: QueueKind, cmd: CmdListHandle) -> Option<CmdListHandle> {
        let Some(at) = Self::index(queue) else {
            return Some(cmd);
        };
        let open = if queue == QueueKind::Graphics { self.open.len() } else { 0 };
        if self.free[at].len() + open >= MAX_POOLED_PER_QUEUE {
            return Some(cmd);
        }
        self.free[at].push(cmd);
        None
    }

    /// For a graphics list taken in frame `frame`: one that stands open, if any does.
    fn take_open(&mut self, frame: u64) -> Option<CmdListHandle> {
        if frame != self.frame {
            self.taken = [0, if frame == self.frame + 1 { self.taken[0] } else { 0 }];
            self.frame = frame;
        }
        self.taken[0] += 1;
        self.open.pop()
    }

    /// The next one to open ahead; none while as many stand open as a frame takes.
    fn next_to_open(&mut self) -> Option<CmdListHandle> {
        let wanted = self.taken[0].max(self.taken[1]);
        if self.ended || self.open.len() >= wanted {
            return None;
        }
        self.take(QueueKind::Graphics)
    }

    /// `cmd` stands open now; back if none may any more.
    fn opened(&mut self, cmd: CmdListHandle) -> Option<CmdListHandle> {
        if self.ended {
            return Some(cmd);
        }
        self.open.push(cmd);
        None
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.free.iter().map(Vec::len).sum()
    }
}

fn locked(pool: &Mutex<HelperPool>) -> std::sync::MutexGuard<'_, HelperPool> {
    pool.lock().unwrap_or_else(|e| e.into_inner())
}

/// Opens pooled graphics lists for the submissions to come, as long as `idle` says that nothing else waits for this thread: the submit worker's, behind a send.
pub(super) fn open_ahead(pool: &Mutex<HelperPool>, backend: &dyn HostBackend, idle: &dyn Fn() -> bool) {
    while idle() {
        let Some(cmd) = locked(pool).next_to_open() else { return };
        if let Err(e) = backend.open_helper_cmd_list(cmd) {
            tracing::warn!(error = %e, "host: a pooled helper list would not reopen ahead of its use; destroyed, and from now on each is opened as it is needed");
            backend.destroy_cmd_list(cmd);
            return end_ahead(pool, backend);
        }
        let refused = locked(pool).opened(cmd);
        if let Some(cmd) = refused {
            close_unused(pool, backend, cmd);
        }
    }
}

/// Closes the lists that stand open; none is opened ahead from now on.
pub(super) fn end_ahead(pool: &Mutex<HelperPool>, backend: &dyn HostBackend) {
    let open = {
        let mut pool = locked(pool);
        pool.ended = true;
        std::mem::take(&mut pool.open)
    };
    open.into_iter().for_each(|cmd| close_unused(pool, backend, cmd));
}

fn close_unused(pool: &Mutex<HelperPool>, backend: &dyn HostBackend, cmd: CmdListHandle) {
    match backend.close_cmd_list(cmd) {
        Ok(()) => {
            backend.discard_cmd_list(cmd);
            let spare = locked(pool).give(QueueKind::Graphics, cmd);
            if let Some(cmd) = spare {
                backend.destroy_cmd_list(cmd);
            }
        }
        Err(e) => {
            tracing::warn!(error = %e, "host: a helper list opened ahead would not close; destroyed");
            backend.destroy_cmd_list(cmd);
        }
    }
}

impl Host {
    /// An open helper list on `queue`: one opened ahead, a pooled one reopened, else a new one.
    pub(super) fn acquire_helper_list(&self, queue: QueueKind) -> BackendResult<CmdListHandle> {
        let pooled = {
            let mut pool = locked(&self.helper_pool);
            if queue == QueueKind::Graphics {
                let open = pool.take_open(crate::queue::presented());
                super::execute::helper_taken(open.is_some());
                if let Some(cmd) = open {
                    return Ok(cmd);
                }
            }
            pool.take(queue)
        };
        if let Some(cmd) = pooled {
            match self.backend.open_helper_cmd_list(cmd) {
                Ok(()) => return Ok(cmd),
                Err(e) => {
                    tracing::warn!(error = %e, "host: a pooled helper list would not reopen; destroyed, a new one made");
                    self.backend.destroy_cmd_list(cmd);
                }
            }
        }
        self.backend.create_helper_cmd_list(queue)
    }

    /// Gives back a helper list that never went out, or whose last submission has completed; never one still in flight.
    pub(super) fn release_helper_list(&self, queue: QueueKind, cmd: CmdListHandle) {
        let spare = self.helper_pool.lock().unwrap_or_else(|e| e.into_inner()).give(queue, cmd);
        if let Some(cmd) = spare {
            self.backend.destroy_cmd_list(cmd);
        }
    }

    /// Closes, discards and pools an open helper list that recorded nothing sendable; one that will not close is destroyed instead.
    pub(super) fn give_back_unsent_helper(&self, queue: QueueKind, cmd: CmdListHandle) {
        match self.backend.close_cmd_list(cmd) {
            Ok(()) => self.discard_closed_unsent(queue, cmd),
            Err(e) => {
                tracing::warn!(error = %e, "host: an unsent helper list would not close; destroyed");
                self.backend.destroy_cmd_list(cmd);
            }
        }
    }

    /// Records a list of the layer's own behind a submission's lists, closed and fit to be sent; none when there is no list, it would not close or a recording call on it was refused.
    pub(crate) fn record_behind(&self, record: impl FnOnce(CmdListHandle)) -> Option<CmdListHandle> {
        let cmd = match self.acquire_helper_list(QueueKind::Graphics) {
            Ok(cmd) => cmd,
            Err(e) => {
                FAILED_SUBMITS.fetch_add(1, Ordering::Relaxed);
                tracing::error!(error = %e, "host: no list for the copies back; this submission's copies are not made");
                return None;
            }
        };
        record(cmd);
        if admit_helper(self.backend, cmd, "copy back").is_err() {
            self.backend.destroy_cmd_list(cmd);
            return None;
        }
        Some(cmd)
    }

    /// Discards and pools a closed helper list whose submission was planned away.
    pub(super) fn discard_closed_unsent(&self, queue: QueueKind, cmd: CmdListHandle) {
        self.backend.discard_cmd_list(cmd);
        self.release_helper_list(queue, cmd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::linux::present::fault_latch_tests::LatchBackend;

    fn cmd(n: u32) -> CmdListHandle {
        CmdListHandle::from_parts(n, 1)
    }

    #[test]
    fn an_unsent_helper_is_discarded_then_pooled() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let list = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        host.give_back_unsent_helper(QueueKind::Copy, list);
        assert_eq!(b.discarded(), vec![list]);
        assert!(b.submitted().is_empty());
        let again = host.acquire_helper_list(QueueKind::Copy).expect("pooled helper list");
        assert_eq!(again, list, "the discarded list is reused, not recreated");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_helper_that_will_not_close_is_destroyed_not_pooled() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let list = host.acquire_helper_list(QueueKind::Copy).expect("helper list");
        b.set_fail_close(true);
        host.give_back_unsent_helper(QueueKind::Copy, list);
        assert_eq!(b.destroyed(), vec![list]);
        assert!(b.discarded().is_empty());
        let again = host.acquire_helper_list(QueueKind::Copy).expect("fresh helper list");
        assert_ne!(again, list, "the list that failed to close is not pooled");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn copy_send_of_only_empty_copies_discards_its_list() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let empty = CopyUp {
            class: CopyClass::Pieces,
            to: BufferId::from_parts(0x7710, 1),
            from: OwnedBuffer::new(BufferId::from_parts(0x7711, 1)),
            offset: 0,
            at: 0,
            len: 0,
        };
        host.copy_send(0x7700_0001, &[empty]);
        assert_eq!(b.discarded().len(), 1, "the list that recorded nothing is discarded");
        assert!(b.submitted().is_empty());
        host.quiesce_for_shutdown();
    }

    #[test]
    fn a_given_list_is_taken_back_on_its_own_queue() {
        let mut pool = HelperPool::default();
        assert_eq!(pool.give(QueueKind::Graphics, cmd(1)), None);
        assert_eq!(pool.give(QueueKind::Copy, cmd(2)), None);
        assert_eq!(pool.take(QueueKind::Copy), Some(cmd(2)));
        assert_eq!(pool.take(QueueKind::Copy), None);
        assert_eq!(pool.take(QueueKind::Graphics), Some(cmd(1)));
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn the_newest_list_is_reused_first() {
        let mut pool = HelperPool::default();
        pool.give(QueueKind::Graphics, cmd(1));
        pool.give(QueueKind::Graphics, cmd(2));
        assert_eq!(pool.take(QueueKind::Graphics), Some(cmd(2)));
        assert_eq!(pool.take(QueueKind::Graphics), Some(cmd(1)));
    }

    #[test]
    fn a_full_pool_hands_the_list_back_to_be_destroyed() {
        let mut pool = HelperPool::default();
        for n in 0..MAX_POOLED_PER_QUEUE as u32 {
            assert_eq!(pool.give(QueueKind::Graphics, cmd(n)), None);
        }
        assert_eq!(pool.give(QueueKind::Graphics, cmd(99)), Some(cmd(99)));
        assert_eq!(pool.give(QueueKind::Copy, cmd(100)), None, "the other queue has room");
        assert_eq!(pool.len(), MAX_POOLED_PER_QUEUE + 1);
    }

    #[test]
    fn a_compute_list_is_never_pooled() {
        let mut pool = HelperPool::default();
        assert_eq!(pool.give(QueueKind::Compute, cmd(1)), Some(cmd(1)));
        assert_eq!(pool.take(QueueKind::Compute), None);
    }

    #[test]
    fn only_completed_retirements_reach_the_pool() {
        let mut retired: VecDeque<(u64, CmdListHandle, Vec<u8>)> = VecDeque::new();
        retired.push_back((3, cmd(1), Vec::new()));
        retired.push_back((5, cmd(2), Vec::new()));
        retired.push_back((9, cmd(3), Vec::new()));
        let mut pool = HelperPool::default();
        let (done, _) = super::super::pop_retired_cmds(&mut retired, 5);
        for c in done {
            assert_eq!(pool.give(QueueKind::Graphics, c), None);
        }
        assert_eq!(pool.len(), 2);
        assert_eq!(retired.len(), 1, "the list of fence value 9 is still in flight");
        assert_eq!(pool.take(QueueKind::Graphics), Some(cmd(2)));
        assert_eq!(pool.take(QueueKind::Graphics), Some(cmd(1)));
        assert_eq!(pool.take(QueueKind::Graphics), None, "an in-flight list is never handed out");
    }
}

#[cfg(test)]
mod behind_tests {
    use super::*;
    use crate::host::linux::present::fault_latch_tests::{LatchBackend, Poison};

    fn poisoned_helper_row() -> u64 {
        vesuvite_core::faults::snapshot()
            .iter()
            .find(|r| r.subsystem == "gpu.list" && r.name == "poisoned_helper")
            .map_or(0, |r| r.count)
    }

    #[test]
    fn a_poisoned_copy_back_list_is_discarded_and_not_handed_back_as_recorded() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let clean = host.record_behind(|_| {}).expect("control: a clean copy-back list is handed back");
        assert!(b.discarded().is_empty());
        host.release_helper_list(QueueKind::Graphics, clean);
        let again = host.record_behind(|_| {}).expect("a second clean list");
        assert_eq!(again, clean, "a finished copy-back list is opened again, not made anew");

        b.poison(Poison::Every);
        let failed = FAILED_SUBMITS.load(Ordering::Relaxed);
        let poisoned = POISONED_HELPER.get();
        let mut recorded = None;
        let list = host.record_behind(|cmd| recorded = Some(cmd));
        let recorded = recorded.expect("the copies were recorded into a list");
        assert_eq!(list, None, "copyback sees no recorded list, so it publishes no copy back");
        assert_eq!(b.discarded(), vec![recorded], "the poisoned copy-back list is discarded");
        assert!(b.submitted().is_empty(), "the poisoned copy-back list never reaches queue_submit");
        assert!(FAILED_SUBMITS.load(Ordering::Relaxed) > failed);
        assert!(POISONED_HELPER.get() > poisoned);
        assert!(poisoned_helper_row() > 0, "the X1 gpu.list/poisoned_helper row is registered");

        b.poison(Poison::None);
        let retry = host.record_behind(|_| {}).expect("a clean retry is handed back");
        assert_eq!(b.discarded(), vec![recorded], "the clean retry is not discarded");
        host.release_helper_list(QueueKind::Graphics, retry);
        host.quiesce_for_shutdown();
    }
}

#[cfg(test)]
mod ahead_tests {
    use super::*;
    use crate::host::linux::present::fault_latch_tests::LatchBackend;

    fn cmd(n: u32) -> CmdListHandle {
        CmdListHandle::from_parts(n, 1)
    }

    #[test]
    fn as_many_lists_stand_open_as_a_frame_takes_and_no_more() {
        let mut pool = HelperPool::default();
        assert_eq!([1, 2, 3].map(|_| pool.take_open(7)), [None; 3]);
        (0..9).for_each(|n| assert_eq!(pool.give(QueueKind::Graphics, cmd(n)), None));
        let fill = |pool: &mut HelperPool| {
            while let Some(cmd) = pool.next_to_open() {
                assert_eq!(pool.opened(cmd), None);
            }
            pool.open.len()
        };
        assert_eq!(fill(&mut pool), 3);
        assert!(pool.take_open(8).is_some());
        assert_eq!((pool.open.len(), fill(&mut pool)), (2, 3), "this frame may take as many as the last");
        assert!(pool.take_open(9).is_some());
        assert_eq!(fill(&mut pool), 2, "two frames took one each: none is opened for more");
        assert!(pool.take_open(10).is_some() && pool.take_open(20).is_some());
        assert_eq!(fill(&mut pool), 1, "what a frame long ago took does not count");
        assert_eq!(pool.len() + pool.open.len(), 9 - 4, "a list is in one place");
    }

    #[test]
    fn a_submission_takes_the_lists_that_stand_open_and_opens_one_itself_where_none_does() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let take = || host.acquire_helper_list(QueueKind::Graphics).expect("helper list");
        let made = [take(), take()];
        made.into_iter().for_each(|cmd| host.give_back_unsent_helper(QueueKind::Graphics, cmd));
        open_ahead(&host.helper_pool, b, &|| false);
        assert!(b.opened().is_empty(), "a job waits for the thread");
        let looks = std::cell::Cell::new(0);
        open_ahead(&host.helper_pool, b, &|| looks.replace(looks.get() + 1) == 0);
        assert_eq!(b.opened().len(), 1, "it asks before each");
        assert_eq!(take(), b.opened()[0]);
        assert_eq!(b.opened().len(), 1, "it stood open");
        take();
        assert_eq!(b.opened().len(), 2, "none did");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn all_that_stand_open_are_closed_at_the_end_and_none_is_opened_after_it() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let made = [0; 3].map(|_| host.acquire_helper_list(QueueKind::Graphics).expect("helper list"));
        made.into_iter().for_each(|cmd| host.give_back_unsent_helper(QueueKind::Graphics, cmd));
        open_ahead(&host.helper_pool, b, &|| true);
        let (opened, discarded) = (b.opened(), b.discarded().len());
        assert_eq!(opened.len(), 3);
        host.quiesce_for_shutdown();
        assert_eq!(b.discarded()[discarded..], opened, "closed and let go");
        assert!(host.helper_pool.lock().unwrap().open.is_empty() && b.submitted().is_empty());
        open_ahead(&host.helper_pool, b, &|| true);
        assert_eq!(b.opened(), opened);
        assert_eq!(host.helper_pool.lock().unwrap().opened(cmd(1)), Some(cmd(1)), "one that was being opened meanwhile");
    }

    #[test]
    fn a_device_that_opens_no_list_is_not_asked_again_ahead() {
        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        let made = [0; 3].map(|_| host.acquire_helper_list(QueueKind::Graphics).expect("helper list"));
        made.into_iter().for_each(|cmd| host.give_back_unsent_helper(QueueKind::Graphics, cmd));
        let looks = std::cell::Cell::new(0);
        // The device goes after the first.
        open_ahead(&host.helper_pool, b, &|| {
            b.set_fail_open(looks.replace(looks.get() + 1) == 1);
            true
        });
        assert_eq!((b.opened().len(), b.destroyed().len()), (1, 1));
        assert_eq!(b.discarded().last(), b.opened().first(), "the one that stood open is closed");
        b.set_fail_open(false);
        open_ahead(&host.helper_pool, b, &|| true);
        assert_eq!(b.opened().len(), 1);
        host.quiesce_for_shutdown();
    }
}
