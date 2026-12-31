//! A host over a mock card, for tests outside this module that ask whether lists reach it.

use std::sync::atomic::AtomicU64;

use super::*;

pub(crate) struct Card {
    mock: &'static MockDomainBackend,
    host: Host,
}

impl Card {
    pub(crate) fn new() -> Self {
        let mock = MockDomainBackend::new([0, 1, 2], true, false);
        Self { mock, host: Host::create_with_backend(mock).expect("mock host") }
    }

    /// Whether `lists` reached the card.
    pub(crate) fn runs(&self, lists: &[&HostList]) -> bool {
        let submits = || self.mock.submitted_values().iter().sum::<u64>();
        let before = submits();
        assert!(self.host.execute_inner(ExecBatch::Borrowed(lists), 0, crate::queues::GRAPHICS, Sender::Title).is_ok());
        self.host.flush_submit_worker();
        submits() != before
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        self.host.quiesce_for_shutdown();
    }
}

/// `list` will be refused at its submission: a fill's read of title memory is.
pub(crate) fn refused(list: HostList) -> HostList {
    static SCRATCH: AtomicU64 = AtomicU64::new(0);
    list.deferred.lock().unwrap().steps.push(LinuxStep::Fill(SCRATCH.as_ptr() as usize, 0x100, 8));
    list
}
