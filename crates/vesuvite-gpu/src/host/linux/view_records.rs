//! The view records' part of a submission's side list (`crate::descriptor::cardrec::patch`), and their check at the end of a run.

use super::*;
use crate::descriptor::cardrec::patch::{self, Patches, Step};

/// The upload memory `patches` reads on the card, for the check of `VSV_DIAG_WAR`.
pub(super) fn war_reads(patches: &Patches) -> impl Iterator<Item = war_diag::WarRange> + '_ {
    let copies = patches.steps().iter().flat_map(|step| match step {
        Step::Copy { src, regions, .. } => regions.iter().map(|region| (*src, region)).collect::<Vec<_>>(),
        Step::Wait | Step::ReadBack { .. } => Vec::new(),
    });
    copies.map(|(src, region)| war_diag::WarRange {
        space: WarSpace::Buffer(src),
        lo: region.src_offset,
        hi: region.src_offset + region.size,
        kind: WarKind::StagingCut,
    })
}

#[cfg(test)]
#[path = "view_records_tests.rs"]
pub(super) mod view_records_tests;

impl Host {
    /// Records what `patches` copies into the open side list `cmd`: behind a barrier for all that ran before, ahead of the one that lets every stage read. Returns the bytes.
    pub(super) fn record_view_records(&self, cmd: CmdListHandle, patches: &Patches) -> u64 {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        let mut bytes = 0;
        for step in patches.steps() {
            match step {
                Step::Copy { dst, src, regions } => {
                    self.backend.cmd_copy_buffer_regions(cmd, *dst, *src, regions);
                    bytes += regions.iter().map(|region| region.size).sum::<u64>();
                }
                Step::Wait => {
                    let wait = GlobalBarrier { sync: [BarrierSync::COPY.0; 2], access: [BarrierAccess::COPY_DEST.0; 2] };
                    self.backend.cmd_barrier(cmd, &[wait], &[], &[]);
                }
                Step::ReadBack { dst, src, region } => {
                    let written = GlobalBarrier { sync: [BarrierSync::COPY.0; 2], access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0] };
                    self.backend.cmd_barrier(cmd, &[written], &[], &[]);
                    self.backend.cmd_copy_buffer_regions(cmd, *dst, *src, std::slice::from_ref(region));
                    let read = GlobalBarrier { sync: [BarrierSync::COPY.0, BarrierSync::HOST.0], access: [BarrierAccess::COPY_DEST.0, BarrierAccess::HOST_READ.0] };
                    self.backend.cmd_barrier(cmd, &[read], &[], &[]);
                }
            }
        }
        bytes
    }

    /// Compares the card's view records with RAM ([`patch::check`]), with no submission in between.
    pub(crate) fn check_view_records(&self) -> Option<patch::Compared> {
        let _no_submission = self.lock_execute();
        patch::check(|ranges| self.read_card(ranges))
    }

    /// The bytes at `ranges` (buffer, offset, bytes), one behind the other, behind every submission so far; `None` (said) if the card does not answer in time.
    pub(super) fn read_card(&self, ranges: &[(BufferId, u64, u64)]) -> Option<Vec<u8>> {
        use vesuvite_gpu_abi::{BackendError, BarrierAccess, BarrierSync, GlobalBarrier};
        const LIMIT_NS: u64 = 5_000_000_000;
        let bytes = ranges.iter().map(|range| range.2).sum();
        let back = OwnedBuffer::new(self.read_back_buffer(MemoryPool::Diagnostics, bytes)?);
        let data = self.backend.buffer_mapped_ptr(back.id())?;
        let cmd = self.acquire_helper_list(QueueKind::Graphics).ok()?;
        let before = GlobalBarrier { sync: [BarrierSync::ALL.0, BarrierSync::COPY.0], access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0] };
        let after = GlobalBarrier { sync: [BarrierSync::COPY.0, BarrierSync::HOST.0], access: [BarrierAccess::COPY_DEST.0, BarrierAccess::HOST_READ.0] };
        self.backend.cmd_barrier(cmd, &[before], &[], &[]);
        let mut at = 0;
        for &(buffer, from, len) in ranges {
            self.backend.cmd_copy_buffer_region(cmd, back.id(), at, buffer, from, len);
            at += len;
        }
        self.backend.cmd_barrier(cmd, &[after], &[], &[]);
        let sent = self.backend.close_cmd_list(cmd).and_then(|()| match self.backend.cmd_fault(cmd) {
            Some(fault) => Err(BackendError::Other(format!("poisoned: {fault:?}"))),
            None => self.submit(QueueKind::Graphics, &[cmd]),
        });
        let value = match sent {
            Ok(value) => value,
            Err(error) => {
                tracing::error!(%error, "host: a read back of card memory was not sent");
                self.backend.discard_cmd_list(cmd);
                self.release_helper_list(QueueKind::Graphics, cmd);
                return None;
            }
        };
        let done = self.flush_submit_gfx_upto(value).and_then(|()| self.backend.fence_wait_cpu(self.fence, value, LIMIT_NS));
        if !matches!(done, Ok(true)) {
            tracing::error!(value, ?done, "host: a read back of card memory did not end in time");
            // The card may still write there.
            std::mem::forget(back);
            return None;
        }
        self.release_helper_list(QueueKind::Graphics, cmd);
        // SAFETY: a mapping of `bytes` bytes the card has written and nobody writes any more.
        Some(unsafe { std::slice::from_raw_parts(data, bytes as usize) }.to_vec())
    }
}
