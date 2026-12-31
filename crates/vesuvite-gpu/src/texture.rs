//! Host copies of the title's textures beside the statements that fill
//! them (`crate::texevents`, `crate::mips`): what the host GPU writes into
//! them by a copy or resolve ([`host_written`]), the copy that brings a
//! view the title placed in another format up to date with the texture the
//! host writes in its memory ([`alias`]), and the detiling the statements
//! use ([`detile_into`]).
//!
//! A texture the title fills gets its bytes only at a statement of the
//! title's or a copy on the card; until the first, its host copy holds
//! zeros. Nothing reads title memory at a use. Diagnostics count a use of
//! such a texture that neither has reached ([`used`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[cfg(feature = "diagnostics")]
use vesuvite_gpu_abi::ImageId;
use vesuvite_gpu_abi::{
    LegacyBarrier, MemoryKind, MemoryPool, PlacedSubresourceFootprint, ResourceDesc, ResourceState,
    TextureCopyLocation,
};

use crate::host::HostList;
use crate::object::This;
use crate::resource::HostTexture;

pub(crate) type HostFootprint = PlacedSubresourceFootprint;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: crate::host::OwnedBuffer,
    parts: Vec<(HostFootprint, HostFootprint)>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it).
/// False if the copy cannot be made: the view shows what `placed`'s own
/// host copy holds.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    let (Some(to), Some(from)) = (crate::resource::host_copy(placed), crate::resource::host_copy(source)) else {
        return false;
    };
    alias_between(list, (placed, &to), (source, &from))
}

/// [`alias`] with the host copies of both, which the caller holds: the textures are names alone, and may have ended.
pub(crate) fn alias_between(list: &HostList, (placed, to_copy): (This, &Arc<HostTexture>), (source, from_copy): (This, &Arc<HostTexture>)) -> bool {
    const COPY_DEST: u32 = 0x400;
    let rec = list.recording();
    let (to, from) = (to_copy.image, from_copy.image);
    let Some(backend) = crate::backend::backend() else {
        return false;
    };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                let (of_from, of_to) = (backend.image_desc(from), backend.image_desc(to));
                let count = |d: &ResourceDesc| {
                    let layers = if d.dimension == 4 { 1 } else { u32::from(d.depth_or_array_size) };
                    u32::from(d.mip_levels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2].map(|()| vec![PlacedSubresourceFootprint::default(); parts as usize]);
                let bytes = [
                    backend.copyable_footprints(&of_from, 0, parts, 0, &mut rows[0]),
                    backend.copyable_footprints(&of_to, 0, parts, 0, &mut rows[1]),
                ];
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.footprint, b.footprint);
                    a.offset == b.offset && (fa.width, fa.height, fa.depth, fa.row_pitch) == (fb.width, fb.height, fb.depth, fb.row_pitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Ok(buffer) = backend.create_buffer(MemoryKind::Card, MemoryPool::Textures, bytes[0], true, false) else {
                    return false;
                };
                backend.set_buffer_debug_name(
                    buffer,
                    &format!("alias copy {}x{} f{} to f{}", of_from.width, of_from.height, of_from.format.0, of_to.format.0),
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer: crate::host::OwnedBuffer::new(buffer),
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    if !list.alias_refresh(to_copy, from_copy) {
        return true;
    }
    list.uses(placed, to_copy, COPY_DEST);
    crate::formatviews::add(crate::formatviews::N::Copies, 1);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    let (common, read, written_st) = (ResourceState::COMMON.0, ResourceState::COPY_SOURCE.0, ResourceState::COPY_DEST.0);
    let buffer = through.buffer.id();
    let _asker = crate::frameorder::asking("alias copy");
    crate::frameorder::ours(list, "ours: alias copy", || {
        use crate::frameorder::{Images, Touch, Via, image_place};
        let side = |r: This, writes: bool| image_place(r, Images::WHOLE).map(|place| Touch::new(place, Via::Copy, !writes, writes));
        [side(source, false), side(placed, true)].into_iter().flatten().collect()
    });
    backend.cmd_legacy_barriers(rec.cmd(), &[LegacyBarrier::BufferTransition { buffer, before: common, after: written_st }]);
    for (index, (of_written, _)) in through.parts.iter().enumerate() {
        let dst = TextureCopyLocation::PlacedFootprint { buffer, footprint: *of_written };
        let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: index as u32 };
        backend.cmd_copy_texture_region_host(rec.cmd(), &dst, [0, 0, 0], &src, None);
    }
    backend.cmd_legacy_barriers(rec.cmd(), &[LegacyBarrier::BufferTransition { buffer, before: written_st, after: read }]);
    for (index, (_, of_read)) in through.parts.iter().enumerate() {
        let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: index as u32 };
        let src = TextureCopyLocation::PlacedFootprint { buffer, footprint: *of_read };
        backend.cmd_copy_texture_region_host(rec.cmd(), &dst, [0, 0, 0], &src, None);
    }
    backend.cmd_legacy_barriers(rec.cmd(), &[LegacyBarrier::BufferTransition { buffer, before: read, after: common }]);
    hold_through(list, &through);
    true
}

fn hold_through(list: &HostList, through: &Through) {
    list.hold(Box::new(through.buffer.clone()));
}

/// A host copy or resolve writes `resource`: its contents are on the host,
/// not in title memory, which stays as it was (a flag on the resource,
/// `crate::resource::host_wrote`).
pub(crate) fn host_written(resource: This) {
    let new = crate::resource::note_host_written(resource);
    // Diagnostics: where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so (the first 200) if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is not where the copy
/// wrote: the copied texels are on the card in the other texture, and only
/// [`alias`] brings them to this view.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::debug!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "placed textures: a view lies in the memory of a texture the host copied into: its own host copy holds none of what the copy wrote (the first 200)"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory. `resource` is a live resource.
pub(crate) fn host_wrote(resource: usize) -> bool {
    crate::resource::host_wrote(resource as This)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    // Its memory may be given to other textures now (one run: most of the
    // lines of `placed_in_host_written` were views in memory a released
    // texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let gone = THROUGH.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|map| map.remove(&resource));
    drop(gone);
}

/// Diagnostics, since the last line and since the start: uses of a texture
/// the title fills whose host copy no statement fed and no list wrote
/// ([`used`]).
#[cfg(feature = "diagnostics")]
static UNFED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Diagnostics: a use of title texture `resource`, one the title fills
/// ([`title_written`]): a table's read, a copy's source, the upscaler's
/// input (not the making of a slot). A host copy the title's events feed is
/// counted by them (`crate::texevents::serves`, with its check); one no
/// statement fed and no list wrote holds zeros, and is counted here and
/// named once per description (the first 64): what it is, how it came to
/// be and whether the title's events reach it
/// (`crate::resource::describe_at`). A kind named here in the world is a
/// kind of texture with no statement.
#[cfg(feature = "diagnostics")]
pub(crate) fn used(resource: This) {
    if crate::texevents::serves(resource) || crate::resource::host_wrote(resource) {
        return;
    }
    for n in &UNFED {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let (width, height, slices, levels, format) = desc.brief();
    let shape = format!("{width}x{height}x{slices}, {levels} levels, format {format}");
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 64 || seen.contains(&shape) {
            return;
        }
        seen.push(shape.clone());
    }
    tracing::debug!(
        frame = crate::frame::current(),
        address = format_args!("{:#x}", memory as usize),
        texture = %crate::resource::describe_at(memory as u64, Some(resource)),
        "a texture used before any statement of the title's or copy on the card reached it, of a description not \
         named yet: {shape}"
    );
}

/// Diagnostics: the line of [`used`], per frame since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn unfed_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "  textures used before any statement of the title's or copy on the card reached them (a table's read, a \
         copy's source, the upscaler's input; their host copies hold zeros) per frame: {:.2}, since the start {}",
        UNFED[0].swap(0, Relaxed) as f64 / frames,
        UNFED[1].load(Relaxed),
    );
}

/// Whether a host texture's contents are the title's to state (it fills
/// them itself): a texture the host GPU does not render to or write.
#[cfg(feature = "diagnostics")]
pub(crate) fn title_written(texture: ImageId) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    crate::backend::backend().is_some_and(|b| b.image_desc(texture).flags & TARGET_DEPTH_UNORDERED == 0)
}

/// One subresource to detile into upload memory: the title's level and
/// array slice, and where its rows go (the footprint's offset is from
/// `data`) with their count.
pub(crate) struct Part {
    pub(crate) mip: u32,
    pub(crate) slice: u32,
    pub(crate) footprint: HostFootprint,
    pub(crate) rows: u32,
}

/// Detiles the subresources `parts` of a texture laid out as `layout` from
/// `tiled` (its memory from the start, at least as far as the levels named
/// reach) into upload memory at `data`. False if one could not be detiled
/// (said once).
pub(crate) fn detile_into(layout: &vesuvite_formats::texture::Layout, tiled: &[u8], data: *mut u8, parts: &[Part]) -> bool {
    let _zone = vesuvite_tracy::zone!("texture: detile");
    for p in parts {
        let (offset, pitch, depth) = (p.footprint.offset as usize, p.footprint.footprint.row_pitch as usize, p.footprint.footprint.depth as usize);
        let len = pitch * p.rows as usize * depth;
        // SAFETY: the caller's upload memory holds every part's footprint.
        let linear = unsafe { std::slice::from_raw_parts_mut(data.add(offset), len) };
        if let Err(e) = layout.detile(tiled, p.mip, p.slice, linear, pitch, pitch * p.rows as usize) {
            once!(?e, mip = p.mip, slice = p.slice, desc = ?layout.desc, "texture of a title event not detiled");
            return false;
        }
    }
    true
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// How many bytes from `at` on can be read one after another, in whole pages of the kernel's, up to `len`.
pub(crate) fn readable_from(at: usize, len: usize) -> usize {
    readable(at, len, true).0 * 4096
}

// The two questions above and below are not put to `VirtualQuery`, which
// answers with the length of the run of pages in the same state, found by
// walking the page tables to the run's end: 8.8 ms for one question in the
// title's 1.1 GB block (round 6). Asked three or more times for each of
// 3,000 textures a frame, the walks took 208-264 ms a frame, and
// the submitting thread's write-watch askings waited behind them (one run:
// 8-22 askings a frame of 6-21 ms each, 46-172 ms).

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    for page in first..=last {
        let mut byte = [0u8];
        if crate::host::read_into((page * KERNEL_PAGE) as *const u8, &mut byte) {
            there += 1;
        } else if all {
            return (there, of);
        }
    }
    (there, of)
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries).
#[cfg(feature = "diagnostics")]
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    const BLOCK: usize = 64 << 10;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (start / BLOCK, start.saturating_add(len - 1) / BLOCK);
    let mut there = 0u64;
    for block in first..=last {
        let base = block * BLOCK;
        let lo = base.max(start);
        let hi = base.saturating_add(BLOCK).min(end);
        let probe = (lo & !(KERNEL_PAGE - 1)) as *const u8;
        let mut byte = [0u8];
        if crate::host::read_into(probe, &mut byte) {
            there += (hi - lo) as u64;
        }
    }
    there
}

#[cfg(test)]
mod through_tests {
    use super::*;
    use crate::host::OwnedBuffer;
    use vesuvite_gpu_abi::{BufferId, CmdListHandle};

    #[test]
    fn forget_keeps_the_copy_buffer_alive_while_a_list_holds_it() {
        const KEY: usize = 0x7e57_a11a;
        let probe = OwnedBuffer::new(BufferId::from_parts(0x7e57, 1));
        let through = Arc::new(Through { buffer: probe.clone(), parts: Vec::new() });
        THROUGH.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(KEY, through.clone());
        let list = HostList::new(CmdListHandle::from_parts(0x7e57, 1));
        hold_through(&list, &through);
        let weak = Arc::downgrade(&through);
        drop(through);
        assert_eq!(probe.strong_count(), 3, "probe, the map's Through and the list's hold");

        forget(KEY);
        let left = THROUGH.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&KEY));
        assert!(!left, "forget removes the entry");
        assert!(weak.upgrade().is_none(), "the map held the last Through");
        assert_eq!(probe.strong_count(), 2, "the list's hold and the probe keep the guard: no retirement yet");

        drop(list);
        assert_eq!(probe.strong_count(), 1, "releasing the list drops its hold; only the probe is left");
        drop(probe);
    }
}
