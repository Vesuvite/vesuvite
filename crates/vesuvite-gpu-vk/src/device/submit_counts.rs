use vesuvite_gpu_abi::SubmitCounts;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What went to a device's queues ([`SubmitCounts`]).
#[derive(Default)]
pub struct SubmitCounters {
    submissions: AtomicU64,
    semaphore_waits: AtomicU64,
    lists: AtomicU64,
    lists_left_out: AtomicU64,
    lists_only_barriers: AtomicU64,
    list_end_barriers: AtomicU64,
}

impl SubmitCounters {
    pub(crate) fn submitted(&self, waits: usize) {
        self.submissions.fetch_add(1, Relaxed);
        self.semaphore_waits.fetch_add(waits as u64, Relaxed);
    }

    pub(crate) fn lists(&self, sent: usize, left_out: usize, only_barriers: usize) {
        for (count, n) in [(&self.lists, sent), (&self.lists_left_out, left_out), (&self.lists_only_barriers, only_barriers)] {
            count.fetch_add(n as u64, Relaxed);
        }
    }

    pub(crate) fn list_end_barrier(&self) {
        self.list_end_barriers.fetch_add(1, Relaxed);
    }

    pub(crate) fn read(&self) -> SubmitCounts {
        SubmitCounts {
            submissions: self.submissions.load(Relaxed),
            semaphore_waits: self.semaphore_waits.load(Relaxed),
            lists: self.lists.load(Relaxed),
            lists_left_out: self.lists_left_out.load(Relaxed),
            lists_only_barriers: self.lists_only_barriers.load(Relaxed),
            list_end_barriers: self.list_end_barriers.load(Relaxed),
            ..SubmitCounts::default()
        }
    }
}
