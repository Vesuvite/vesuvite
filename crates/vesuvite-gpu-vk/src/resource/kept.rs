//! The one buffer that ends with the store and not before: the title's graphics heap. A descriptor of it may stay in a slot nobody clears (`descriptors/final_set/plain.rs`), so what would end it, or its memory, is refused and said.

use std::sync::atomic::Ordering;

use ash::vk;
use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::BufferId;

use super::ResourceStore;

pub(crate) static KEPT_ENDED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.resource", "kept_buffer_was_to_end").what("ends asked for of the graphics heap's buffer or memory, which are kept for the run: they stay");

/// Says that `what` was to end, and does not.
pub(crate) fn refuse_the_end(what: &str) {
    let asked = KEPT_ENDED.hit();
    tracing::error!(asked, "graphics heap: its {what} was to end within the run; it stays, as descriptors that nobody clears still show it");
}

impl ResourceStore {
    /// `id`, a buffer of this store's, ends with the store.
    pub(crate) fn keep_for_the_run(&self, id: BufferId) {
        self.keep_for_the_run_with(id, None);
    }

    /// Keeps `primary` (exposed as [`Self::kept_for_the_run`]) and its `alias` for the whole run.
    pub(crate) fn keep_for_the_run_pair(&self, primary: BufferId, alias: BufferId) {
        self.keep_for_the_run_with(primary, Some(alias));
    }

    fn keep_for_the_run_with(&self, primary: BufferId, alias: Option<BufferId>) {
        KEPT_ENDED.register();
        let buffer = self.get_buffer(primary).expect("a buffer of this store").buffer;
        if self.kept.set((primary, alias, buffer)).is_err() {
            tracing::error!(?primary, ?alias, "a second buffer was to be kept for the run; it can end as any other");
        }
    }

    /// The buffer [`Self::keep_for_the_run`] was told of.
    pub(crate) fn kept_for_the_run(&self) -> Option<vk::Buffer> {
        self.kept.get().map(|kept| kept.2)
    }

    /// Whether `id` may not end now.
    pub(super) fn is_kept(&self, id: BufferId) -> bool {
        self.kept.get().is_some_and(|kept| kept.0 == id || kept.1 == Some(id)) && !self.torn_down.load(Ordering::Acquire)
    }
}
