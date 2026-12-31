//! Levels of textures copied back from the card, and whether they hold anything.

use vesuvite_gpu_abi::{
    BarrierAccess, BarrierSync, Box3d, BufferId, CmdListHandle, GlobalBarrier, HostBackend, ImageId, MemoryKind, MemoryPool, PlacedSubresourceFootprint, QueueKind, ResourceDesc,
    TextureCopyLocation,
};

/// The most bytes and copies of one list.
const LIST_BYTES: u64 = 64 << 20;
const LIST_COPIES: usize = 8192;
/// A level of more bytes than this gives a strip of its middle.
const WHOLE_BYTES: u64 = 16 << 10;
const STRIP_ROWS: u32 = 16;
const PLACEMENT: u64 = 512;
const WAIT_NS: u64 = 10_000_000_000;

/// A texture to read, in the state shaders and copies read it in, its writes finished.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    pub image: ImageId,
    pub desc: ResourceDesc,
    /// Every level, or the smallest alone.
    pub all_levels: bool,
}

/// What the card held of a texture's first slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    /// Bit n: level n read as nothing but zeros (a strip of the middle for a large level).
    pub zero_levels: u32,
    /// Bit n: level n was read.
    pub read_levels: u32,
    /// The smallest level whole, its rows without padding.
    pub smallest: Vec<u8>,
}

struct Piece {
    ask: usize,
    level: u32,
    footprint: PlacedSubresourceFootprint,
    part: Option<Box3d>,
    rows: usize,
    row_bytes: usize,
}

/// The copy of `level` of `ask`, its footprint from offset 0, and the bytes it takes.
fn piece(backend: &dyn HostBackend, ask: usize, of: &Ask, level: u32) -> Option<(Piece, u64)> {
    let mips = u32::from(of.desc.mip_levels).max(1);
    let mut fps = [PlacedSubresourceFootprint::default()];
    let bytes = backend.copyable_footprints(&of.desc, level, 1, 0, &mut fps);
    if bytes == u64::MAX || bytes == 0 {
        return None;
    }
    let mut footprint = fps[0];
    let mut part = None;
    let f = &mut footprint.footprint;
    if bytes > WHOLE_BYTES && level + 1 < mips && f.height >= 2 * STRIP_ROWS {
        let (top, front) = ((f.height / 2) & !(STRIP_ROWS - 1), f.depth / 2);
        let right = (u32::try_from(of.desc.width).ok()? >> level).max(1);
        part = Some(Box3d { left: 0, top, front, right, bottom: top + STRIP_ROWS, back: front + 1 });
        (f.height, f.depth) = (STRIP_ROWS, 1);
    }
    let (rows, row_bytes) = crate::mips::linux_rows_and_row_bytes(f.format, f.width, f.height, f.row_pitch);
    let rows = rows as usize * f.depth as usize;
    let len = rows as u64 * u64::from(f.row_pitch);
    Some((Piece { ask, level, footprint, part, rows, row_bytes: row_bytes as usize }, len))
}

/// Reads `asks` back, in as many lists as they take; `None` for one the card gave nothing for (said).
pub fn read(backend: &dyn HostBackend, asks: &[Ask]) -> Vec<Option<Read>> {
    let mut out: Vec<Option<Read>> = asks.iter().map(|_| None).collect();
    let mut list: Vec<Piece> = Vec::new();
    let mut total = 0u64;
    for (i, ask) in asks.iter().enumerate() {
        let mips = u32::from(ask.desc.mip_levels).max(1);
        for level in if ask.all_levels { 0 } else { mips - 1 }..mips {
            let Some((mut p, len)) = piece(backend, i, ask, level) else {
                tracing::warn!(image = ?ask.image, level, "texture probe: a level with no footprint is not read");
                continue;
            };
            total = total.next_multiple_of(PLACEMENT);
            if !list.is_empty() && (total + len > LIST_BYTES || list.len() == LIST_COPIES) {
                read_list(backend, asks, &std::mem::take(&mut list), total, &mut out);
                total = 0;
            }
            p.footprint.offset = total;
            total += len;
            list.push(p);
        }
    }
    if !list.is_empty() {
        read_list(backend, asks, &list, total, &mut out);
    }
    out
}

fn read_list(backend: &dyn HostBackend, asks: &[Ask], list: &[Piece], total: u64, out: &mut [Option<Read>]) {
    let bytes = with_buffer(backend, total, |cmd, buffer| {
        let written = GlobalBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
        };
        backend.cmd_barrier(cmd, &[written], &[], &[]);
        for p in list {
            let dst = TextureCopyLocation::PlacedFootprint { buffer, footprint: p.footprint };
            let src = TextureCopyLocation::SubresourceIndex { image: asks[p.ask].image, subresource: p.level };
            backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, p.part);
        }
    });
    if let Some(bytes) = bytes {
        look(asks, list, &bytes, out);
    }
}

/// The `total` bytes `record` has a list copy into a read-back buffer, once the card did; `None` (said) if it did not.
pub(super) fn with_buffer(backend: &dyn HostBackend, total: u64, record: impl FnOnce(CmdListHandle, BufferId)) -> Option<Vec<u8>> {
    let buffer = match backend.create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, total, false, false) {
        Ok(buffer) => buffer,
        Err(e) => {
            tracing::warn!(error = %e, total, "texture probe: no buffer to read back into; nothing of this list is read");
            return None;
        }
    };
    let bytes = match run(backend, |cmd| record(cmd, buffer)) {
        // The card may still read and write what the list names, so none of it is freed.
        Ok(false) => {
            tracing::warn!(total, "texture probe: the card did not finish a read-back list in 10 s; it is left alone and nothing of it is read");
            return None;
        }
        Ok(true) => {
            let at = backend.buffer_mapped_ptr(buffer);
            if at.is_none() {
                tracing::warn!("texture probe: the read-back buffer is not mapped; nothing of its list is read");
            }
            // SAFETY: the copies finished and the buffer is mapped for its whole length.
            at.map(|at| unsafe { std::slice::from_raw_parts(at, total as usize) }.to_vec())
        }
        Err(e) => {
            tracing::warn!(error = %e, total, "texture probe: a read-back list failed; nothing of it is read");
            None
        }
    };
    backend.destroy_buffer(buffer);
    bytes
}

/// Whether the card finished the list `record` fills, in time.
fn run(backend: &dyn HostBackend, record: impl FnOnce(CmdListHandle)) -> vesuvite_gpu_abi::BackendResult<bool> {
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true)?;
    record(cmd);
    let sent = backend.close_cmd_list(cmd).and_then(|()| {
        let fence = backend.create_fence(0)?;
        let ran = backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).and_then(|()| backend.fence_wait_cpu(fence, 1, WAIT_NS));
        if !matches!(ran, Ok(false)) {
            backend.destroy_fence(fence);
        }
        ran
    });
    if !matches!(sent, Ok(false)) {
        backend.destroy_cmd_list(cmd);
    }
    sent
}

fn look(asks: &[Ask], list: &[Piece], bytes: &[u8], out: &mut [Option<Read>]) {
    for p in list {
        let (at, pitch) = (p.footprint.offset as usize, p.footprint.footprint.row_pitch as usize);
        let rows = (0..p.rows).map(|r| &bytes[at + r * pitch..at + r * pitch + p.row_bytes]);
        let read = out[p.ask].get_or_insert(Read { zero_levels: 0, read_levels: 0, smallest: Vec::new() });
        read.read_levels |= 1 << p.level;
        if rows.clone().all(crate::texevents::losses::all_zero) {
            read.zero_levels |= 1 << p.level;
        }
        if p.level + 1 == u32::from(asks[p.ask].desc.mip_levels).max(1) {
            read.smallest = rows.flatten().copied().collect();
        }
    }
}
