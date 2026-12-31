//! Counts the pixels a listed draw leaves, so that the capture keeps a draw one can see.

use std::sync::Arc;

use vesuvite_gpu_abi::{BufferId, CmdListHandle, HostBackend, QueryKind, QueryPoolHandle};

use super::super::HostList;
use super::PendingMicroCapture;

/// The list that names it holds it too, until the card is done with the list.
struct Pool {
    backend: &'static dyn HostBackend,
    handle: QueryPoolHandle,
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.backend.destroy_query_pool(self.handle);
    }
}

/// One occlusion query and where its answer lands in the capture's staging buffer.
pub(crate) struct PixelCount {
    pool: Arc<Pool>,
    at: u64,
}

/// Bytes the answer takes in the staging buffer.
pub(super) const ANSWER_BYTES: u64 = 8;

impl PixelCount {
    /// `None` if the card has no query to spare; the draw is then kept unseen, and the log says so.
    pub(super) fn new(backend: &'static dyn HostBackend, at: u64) -> Option<Self> {
        match backend.create_query_pool(QueryKind::Occlusion, 1) {
            Ok(handle) => Some(Self { pool: Arc::new(Pool { backend, handle }), at }),
            Err(error) => {
                tracing::warn!(%error, "draw list: no query for a draw's pixels, it is kept whether it shows or not");
                None
            }
        }
    }

    pub(super) fn read(&self, cap: &PendingMicroCapture) -> Option<u64> {
        let lease = cap.staging.as_ref()?;
        let ptr = self.pool.backend.buffer_mapped_ptr(lease.buffer())?;
        (self.at + ANSWER_BYTES <= lease.size_bytes())
            // SAFETY: the answer lies in the mapped staging buffer, which the lease keeps alive.
            .then(|| u64::from_le_bytes(unsafe { ptr.add(self.at as usize).cast::<[u8; 8]>().read_unaligned() }))
    }
}

/// A query open around the draw being recorded.
pub(crate) struct Counting {
    pool: Arc<Pool>,
    staging: BufferId,
    at: u64,
}

/// Opens the query of the draw saved for `op_token`, if it has one.
pub(crate) fn begin(backend: &dyn HostBackend, list: &HostList, cmd: CmdListHandle, op_token: u64) -> Option<Counting> {
    let title_query = list.queries().open();
    let counting = {
        let mut deferred = list.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let cap = deferred.micro_captures.iter_mut().rev().find(|c| c.op_token == op_token)?;
        if title_query && cap.pixels.take().is_some() {
            tracing::warn!(pipeline = %cap.pipeline_name, "draw list: the title counts this draw itself, so its pixels are not known");
        }
        let count = cap.pixels.as_ref()?;
        Counting { pool: Arc::clone(&count.pool), staging: cap.staging.as_ref()?.buffer(), at: count.at }
    };
    list.retain_arc(&counting.pool);
    backend.cmd_begin_query(cmd, counting.pool.handle, QueryKind::Occlusion, 0);
    Some(counting)
}

/// Closes it and has its answer copied. What the backend drops by that the caller must forget: only `State::end_pixel_count` calls this.
pub(crate) fn end(backend: &dyn HostBackend, cmd: CmdListHandle, c: Counting) {
    backend.cmd_end_query(cmd, c.pool.handle, QueryKind::Occlusion, 0);
    backend.cmd_resolve_query_data(cmd, c.pool.handle, QueryKind::Occlusion, 0, 1, c.staging, c.at);
}
