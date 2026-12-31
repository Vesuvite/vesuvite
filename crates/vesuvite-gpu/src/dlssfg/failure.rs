//! One attempt to generate that failed: what is counted towards giving up, and what the menu says of it.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Failure {
    /// For the log.
    pub(super) why: String,
    /// The card had no memory for it.
    pub(super) memory: bool,
}

impl From<String> for Failure {
    fn from(why: String) -> Self {
        Self { why, memory: false }
    }
}

impl Failure {
    pub(super) fn of(what: &str, error: &vesuvite_gpu_abi::BackendError) -> Self {
        const NGX_OUT_OF_GPU_MEMORY: i64 = 0xBAD0_000D;
        use vesuvite_gpu_abi::BackendError::{Driver, OutOfMemory};
        Self { why: format!("{what}: {error}"), memory: matches!(error, OutOfMemory(_) | Driver { code: NGX_OUT_OF_GPU_MEMORY, .. }) }
    }
}

/// Whether the last attempt failed for want of card memory; the next one, whatever becomes of it, says anew.
static SHORT_OF_MEMORY: AtomicBool = AtomicBool::new(false);

pub(super) fn last_attempt(failure: Option<&Failure>) {
    SHORT_OF_MEMORY.store(failure.is_some_and(|failure| failure.memory), Relaxed);
}

pub(super) fn short_of_memory() -> bool {
    SHORT_OF_MEMORY.load(Relaxed)
}
