//! The memory samples are copied into: rooms of equal size, each a sample's until it was compared. One that finds none free is dropped, and nobody waits.

use std::sync::Mutex;

use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, BufferId, CmdListHandle, CopyBufferRegion, GlobalBarrier, HostBackend, MemoryPool};

use crate::host::OwnedBuffer;

/// Bytes copied of one place at most.
pub(super) const CELL: usize = 256;
/// Places of one sample.
pub(super) const CELLS: usize = 64;
const ROOM: usize = CELL * CELLS;
pub(super) const BYTES: usize = 32 << 20;
const ROOMS: usize = BYTES / ROOM;
/// What a room holds until the card writes it.
const BLANK: u8 = 0xa7;

pub(super) struct Ring {
    buffer: OwnedBuffer,
    data: *mut u8,
    free: Mutex<Vec<u32>>,
}

// SAFETY: a room's bytes belong to whoever took it, and to the card while its list runs.
unsafe impl Send for Ring {}
// SAFETY: as above.
unsafe impl Sync for Ring {}

impl Ring {
    pub(super) fn make() -> Option<Self> {
        let host = crate::host::host()?;
        let buffer = OwnedBuffer::new(host.read_back_buffer(MemoryPool::Diagnostics, BYTES as u64)?);
        let data = crate::backend::backend()?.buffer_mapped_ptr(buffer.id())?;
        Some(Self { buffer, data, free: Mutex::new((0..ROOMS as u32).rev().collect()) })
    }

    fn free(&self) -> std::sync::MutexGuard<'_, Vec<u32>> {
        self.free.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn at(&self, room: u32, cell: usize) -> usize {
        room as usize * ROOM + cell * CELL
    }

    /// A blank room.
    pub(super) fn take(&self) -> Option<u32> {
        let room = self.free().pop()?;
        // SAFETY: inside the mapping; the room is nobody else's.
        unsafe { std::ptr::write_bytes(self.data.add(self.at(room, 0)), BLANK, ROOM) };
        Some(room)
    }

    pub(super) fn give(&self, room: u32) {
        self.free().push(room);
    }

    /// Records on `cmd` the copies of `parts` (buffer, offset, bytes) into the cells of `room`. `barrier`: behind all that ran before.
    pub(super) fn record(&self, backend: &dyn HostBackend, cmd: CmdListHandle, room: u32, barrier: bool, parts: impl Iterator<Item = (BufferId, u64, usize)>) {
        if barrier {
            let before = GlobalBarrier { sync: [BarrierSync::ALL.0, BarrierSync::COPY.0], access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0] };
            backend.cmd_barrier(cmd, &[before], &[], &[]);
        }
        for (cell, (buffer, offset, len)) in parts.enumerate() {
            let region = CopyBufferRegion { dst_offset: self.at(room, cell) as u64, src_offset: offset, size: len as u64 };
            backend.cmd_copy_buffer_regions(cmd, self.buffer.id(), buffer, &[region]);
        }
        let after = GlobalBarrier { sync: [BarrierSync::COPY.0, BarrierSync::HOST.0], access: [BarrierAccess::COPY_DEST.0, BarrierAccess::HOST_READ.0] };
        backend.cmd_barrier(cmd, &[after], &[], &[]);
    }

    /// Whether the card has written `room`. Expects: its list has left the card, or never went.
    pub(super) fn has(&self, room: u32) -> bool {
        (0..CELLS).any(|cell| self.cell(room, cell).iter().any(|&byte| byte != BLANK))
    }

    /// Expects: as [`Self::has`], and the room not given back.
    pub(super) fn cell(&self, room: u32, cell: usize) -> &[u8; CELL] {
        // SAFETY: inside the mapping, and nobody writes the room now.
        unsafe { &*self.data.add(self.at(room, cell)).cast::<[u8; CELL]>() }
    }
}
