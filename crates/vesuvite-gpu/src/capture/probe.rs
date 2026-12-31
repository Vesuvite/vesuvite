#[allow(unused_imports)]
use super::*;

#[cfg(feature = "diagnostics")]
/// Pixels per side of the grid [`probe`] reads.
pub(super) const GRID: u32 = 4;
#[cfg(feature = "diagnostics")]
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
pub(super) const SLOT: u64 = 512;

#[cfg(feature = "diagnostics")]
pub(crate) fn probe(cmd: vesuvite_gpu_abi::CmdListHandle, image: vesuvite_gpu_abi::ImageId) -> Option<vesuvite_gpu_abi::BufferId> {
    use vesuvite_gpu_abi::{
        Box3d, MemoryKind, MemoryPool, PlacedSubresourceFootprint, SubresourceFootprint, TextureCopyLocation,
    };
    let backend = crate::backend::backend()?;
    let d = backend.image_desc(image);
    if !matches!(d.format.0, 27..=29 | 87 | 90 | 91) {
        return None;
    }
    let buffer = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, SLOT * u64::from(GRID * GRID), false, false)
        .ok()?;
    for i in 0..GRID * GRID {
        let (x, y) = (
            (2 * (i % GRID) + 1) * d.width as u32 / (2 * GRID),
            (2 * (i / GRID) + 1) * d.height / (2 * GRID),
        );
        let to = TextureCopyLocation::PlacedFootprint {
            buffer,
            footprint: PlacedSubresourceFootprint {
                offset: SLOT * u64::from(i),
                footprint: SubresourceFootprint { format: d.format, width: 1, height: 1, depth: 1, row_pitch: 256 },
            },
        };
        let from = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
        let pixel = Box3d { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
        backend.cmd_copy_texture_region(cmd, &to, [0, 0, 0], &from, Some(pixel));
    }
    Some(buffer)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn black(buffer: vesuvite_gpu_abi::BufferId) -> bool {
    let Some(backend) = crate::backend::backend() else { return false };
    let Some(data) = backend.buffer_mapped_ptr(buffer) else { return false };
    // SAFETY: probe copies finished and mapped buffer holds SLOT * GRID * GRID bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data, (SLOT * u64::from(GRID * GRID)) as usize) };
    let level = bytes
        .chunks(SLOT as usize)
        .flat_map(|pixel| pixel[..3].iter().copied())
        .max()
        .unwrap_or(0);
    let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    if levels.len() == 12 {
        levels.pop_front();
    }
    levels.push_back(level);
    level < 8
}

#[cfg(feature = "diagnostics")]
/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
pub(super) static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

#[cfg(feature = "diagnostics")]
pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}
