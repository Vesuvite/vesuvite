#[allow(unused_imports)]
use super::*;
use crate::host::RecordFault;
use crate::packets::check::N;
use crate::packets::check::views::{self as check, Use};
use crate::packets::kinds as packet;
use crate::resource::stencil_home::CopyFor;

pub(super) const COPY_DEST: u32 = 0x400;
pub(super) const COPY_SOURCE: u32 = 0x800;

/// Why a copy is dropped: the resource the host cannot resolve, or the range it cannot honor.
type Dropped = (RecordFault, &'static str);

/// `len` bytes at `offset` of a title buffer, if they are inside it; the fault to poison the list with otherwise.
pub(super) fn buffer_range(buffer: This, offset: u64, len: u64) -> Result<*mut u8, RecordFault> {
    let (data, size) = crate::resource::buffer_bytes(buffer).ok_or(RecordFault::MissingResource)?;
    let end = offset.checked_add(len).ok_or(RecordFault::CopyRange)?;
    if end > size {
        tracing::warn!(offset, len, size, "copies: a range reaches outside its buffer");
        return Err(RecordFault::CopyRange);
    }
    // SAFETY: inside the buffer, checked above.
    Ok(unsafe { data.add(offset as usize) })
}

/// A title copy a side of which the GPU owns (`crate::regions::owned`), or whose source lies in a `crate::bufobj` object, recorded on the card ([`card_copy`]); false otherwise ([`place_title_copy`] places it).
pub(super) fn copy_owned(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> bool {
    let n = len as usize;
    // A buffer object of the class as the destination leaves it first: the
    // copy then finds its mirrored copy.
    crate::bufobj::destination(dst as usize, n);
    // The fed heap (`crate::heapfeed`) as either side: its card buffer holds
    // what the card wrote there, and a copy into it made in title memory
    // would not reach it.
    // A piece (`crate::pieces`) as either side: its bytes are on the card
    // only. Memory at its own address (`crate::fixed`): the card copies it
    // in the list's order, the CPU would read it over the bus.
    let owned_side = crate::regions::owned(dst as usize, n)
        || crate::regions::owned(src as usize, n)
        || crate::heapfeed::holds(dst, len)
        || crate::heapfeed::holds(src, len)
        || crate::pieces::holds(dst, len)
        || crate::pieces::holds(src, len)
        || crate::fixed::holds(dst, len)
        || crate::fixed::holds(src, len);
    if len == 0 || !(owned_side || crate::bufobj::in_one(src as usize, n)) {
        // Partly over a taken buffer (`crate::wcheap`): made in title
        // memory, whose bytes there are not the GPU's (counted).
        if len > 0 && (crate::regions::touches_taken(dst as usize, n) || crate::regions::touches_taken(src as usize, n)) {
            crate::regions::refused(crate::regions::Refused::CopyPart, dst as usize, n);
        }
        return false;
    }
    match card_copy(list, dst, src, len, owned_side) {
        Ok(()) => true,
        Err(dropped) if owned_side => {
            card_copy_dropped(list, dropped, dst, src, len);
            true
        }
        // Only a buffer object's source: title memory holds its bytes.
        Err(_) => false,
    }
}

/// Whether two ranges of `len` bytes of one buffer share a byte.
fn overlap(a: u64, b: u64, len: u64) -> bool {
    a.abs_diff(b) < len
}

static CARD_COPY_DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A copy whose side is memory the GPU owns could not be recorded on the card, and title memory cannot stand in: dropped, counted and said, and the list poisoned.
fn card_copy_dropped(list: &crate::host::HostList, (fault, why): Dropped, dst: u64, src: u64, len: u64) {
    list.fail(fault);
    crate::regions::refused(crate::regions::Refused::Copy, dst as usize, len as usize);
    let n = CARD_COPY_DROPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 16 || n.is_multiple_of(1024) {
        tracing::error!(
            why,
            dst = format_args!("{dst:#x}"),
            src = format_args!("{src:#x}"),
            len,
            dropped = n,
            "copies: a title copy over memory the GPU owns was dropped (counted)"
        );
    }
}

/// Records the copy of `len` bytes from title address `src` to `dst` on the card, in the list's order, from the source's host copy into the destination's: a side the GPU does not own is handled as a shader's read or write of its copy (the source brought up to date from title memory before the lists, the destination declared written and put back into title memory after the submission). A buffer object's copy holds the object's bytes as they were at the recording. Why not, if it could not be recorded.
pub(super) fn card_copy(
    list: &crate::host::HostList,
    dst: u64,
    src: u64,
    len: u64,
    owned_side: bool,
) -> Result<(), Dropped> {
    let n = len as usize;
    let (Some(from), Some(to), Some(host)) =
        (crate::shadow::find(src, len), crate::shadow::find(dst, len), crate::host::host())
    else {
        return Err((RecordFault::MissingResource, "no host copy of a side"));
    };
    check::viewed(Use::Copy, src, Some(&from));
    check::viewed(Use::Copy, dst, Some(&to));
    if from.left(src) < len || to.left(dst) < len {
        return Err((RecordFault::CopyRange, "a side reaches past its host copy"));
    }
    let Some(backend) = crate::backend::backend() else {
        return Err((RecordFault::MissingResource, "no backend"));
    };
    from.refresh(list, src, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, len));
    to.refresh(list, dst, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, len));
    to.gpu_writes(list, dst, len);
    #[cfg(feature = "diagnostics")]
    crate::copystat::l0_note_gpu_read(list.id(), src, len);
    #[cfg(feature = "diagnostics")]
    crate::copystat::l0_note_gpu_write(list.id(), dst, len);
    let (at, into) = (from.offset(src), to.offset(dst));
    #[cfg(feature = "diagnostics")]
    if owned_side {
        crate::regions::on_card(dst as usize, src as usize, n);
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, memory the GPU owns"));
    } else {
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, from a host copy"));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (owned_side, n);
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    {
        let _ = host;
        let rec = list.recording();
        // One buffer holds both sides where many title buffers share it (`crate::fixed`, pieces, the fed heap): only ranges that overlap go through another.
        if std::sync::Arc::ptr_eq(&from, &to) && overlap(at, into, len) {
            let Ok(through) = backend.create_buffer(
                vesuvite_gpu_abi::MemoryKind::Card,
                vesuvite_gpu_abi::MemoryPool::Bind,
                len,
                true,
                false,
            ) else {
                return Err((RecordFault::MissingResource, "no buffer to copy through"));
            };
            backend.cmd_copy_buffer_region(rec.cmd(), through, 0, from.buffer, at, len);
            backend.cmd_legacy_barriers(
                rec.cmd(),
                &[vesuvite_gpu_abi::LegacyBarrier::BufferTransition {
                    buffer: through,
                    before: COPY_DEST,
                    after: COPY_SOURCE,
                }],
            );
            crate::barriers::wait(list, crate::barriers::Wait::CopyBetween);
            backend.cmd_copy_buffer_region(rec.cmd(), to.buffer, into, through, 0, len);
            list.hold(Box::new(crate::host::OwnedBuffer::new(through)));
        } else {
            backend.cmd_copy_buffer_region(rec.cmd(), to.buffer, into, from.buffer, at, len);
        }
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    Ok(())
}

/// A title copy no side of which the GPU owns: in title memory at submission (P1), or on the card in the list's order where it follows GPU work of the list over its ranges, or is a `CopyMemoryToMemoryX` (P2, Linux).
pub(crate) fn place_title_copy(
    list: &crate::host::HostList,
    dst: *mut u8,
    src: *const u8,
    len: u64,
    from: crate::host::StepFrom,
    mem_to_mem: bool,
) {
    crate::descriptor::before_title_copy(list);
    {
        let (d, s) = (dst as u64, src as u64);
        let hazard = list.copy_place(d, s, len) == crate::host::Placement::Card;
        if hazard || mem_to_mem {
            match card_copy(list, d, s, len, false) {
                Ok(()) => {
                    l0_placed(mem_to_mem, len, hazard, true);
                    return;
                }
                Err((_, why)) if hazard => {
                    l0_placed(mem_to_mem, len, hazard, false);
                    crate::host::hazard_copy_refused(list, "copy", why, d, s, len);
                    return;
                }
                Err(_) => {}
            }
        }
        l0_placed(mem_to_mem, len, hazard, false);
        // One made on the card has asked there ([`card_copy`]).
        [d, s].into_iter().for_each(|side| check::asked(N::AskedMemory, side));
    }
    list.defer_copy(dst, src, len as usize, from);
}

fn l0_placed(mem_to_mem: bool, len: u64, hazard: bool, on_card: bool) {
    #[cfg(feature = "diagnostics")]
    {
        let op = if mem_to_mem { crate::copystat::L0Op::MemToMem } else { crate::copystat::L0Op::Copy };
        crate::copystat::l0_placed(op, len, hazard, on_card);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (mem_to_mem, len, hazard, on_card);
}

/// Buffer to buffer: on the card where a side is memory the GPU owns ([`copy_owned`]), else as [`place_title_copy`] places it.
pub(super) extern "win64" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    match (buffer_range(dst, dst_offset, len), buffer_range(src, src_offset, len)) {
        (Ok(to), Ok(from)) => {
            checked(this, |sheet| sheet.views(Use::Copy, [(from as u64, len), (to as u64, len)]));
            push(this, packet::CopyBuffer { to: to as u64, from: from as u64, bytes: len });
        }
        (Err(fault), _) | (_, Err(fault)) => push(this, packet::Fail { fault }),
    }
}

pub(super) fn run_copy_buffer(rec: &Recording, copy: packet::CopyBuffer) {
    let _zone = vesuvite_tracy::zone_fine!("list: copy buffer region");
    let packet::CopyBuffer { to, from, bytes: len } = copy;
    [to, from].into_iter().for_each(|side| check::asked(N::AskedCopies, side));
    let Some(list) = rec.recording_list() else { return };
    order::memory(list, to, from, len);
    let (to, from) = (to as *mut u8, from as *const u8);
    if !crate::rt::size_copied(list, to as usize, from as usize, len, rec.epoch) && !copy_owned(list, to as u64, from as u64, len) {
        place_title_copy(list, to, from, len, crate::host::StepFrom::CopyRegion, false);
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
pub(super) fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copies: a copy between a stand-in target and title-format texels skipped (said once)")
        });
    }
    unlike
}

/// What a copy or resolve reads.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    Texture,
    Buffer,
}

/// Marks texture `dst` as written by a copy or resolve of the title's, if that will be recorded: in its call, for the title's locks and unlocks that follow. Both host copies are made first, as one made after the mark is not filled from title memory.
pub(super) fn mark_host_written(dst: This, src: This, source: Source) {
    if crate::backend::backend().is_none() {
        return;
    }
    let there = |texture| crate::resource::host_resource(texture).is_some();
    if there(dst) && (source == Source::Buffer || there(src)) && !unlike(dst, src) {
        crate::texture::host_written(dst);
    }
}

pub(super) extern "win64" fn copy_resource(this: This, dst: This, src: This) {
    mark_host_written(dst, src, Source::Texture);
    push(this, packet::CopyResource { to: dst, from: src });
}

pub(super) fn run_copy_resource(rec: &Recording, copy: packet::CopyResource) {
    let _zone = vesuvite_tracy::zone_fine!("list: copy resource");
    let packet::CopyResource { to: dst, from: src } = copy;
    let Some(list) = rec.recording_list() else { return };
    order::whole(list, dst, src);
    if let (Some(to), Some(from)) = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    ) {
        if unlike(dst, src) {
            return;
        }
        // A source the title fills holds what its statements put there
        // (diagnostics: a use before any, counted).
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        uses(list, dst, COPY_DEST);
        uses(list, src, COPY_SOURCE);
        list.stencil_taken(src, "resource copy");
        list.stencil_filled(dst, true, CopyFor::Copy, "resource copy");
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
        if let Some(backend) = crate::backend::backend() {
            let rec = list.recording();
            backend.cmd_copy_image_whole(rec.cmd(), to, from);
        }
    } else if let (Some((to, a)), Some((from, b))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) {
        if !copy_owned(list, to as u64, from as u64, a.min(b)) {
            place_title_copy(list, to, from, a.min(b), crate::host::StepFrom::CopyResource, false);
        }
    } else {
        list.fail(RecordFault::MissingResource);
    }
}

pub(super) extern "win64" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    pub(super) resource: This,
    pub(super) kind: u32,
    pub(super) footprint: crate::resource::PlacedFootprint,
}

impl CopyLocation {
    /// The resource, and the offset of a footprint in it.
    pub(crate) fn names(&self) -> (This, u64) {
        (self.resource, if self.kind == FOOTPRINT { self.footprint.offset } else { 0 })
    }
}

pub(super) fn to_abi_footprint(f: crate::resource::PlacedFootprint, offset: u64) -> vesuvite_gpu_abi::PlacedSubresourceFootprint {
    let raw = unsafe { std::mem::transmute_copy::<crate::resource::PlacedFootprint, vesuvite_gpu_abi::PlacedSubresourceFootprint>(&f) };
    vesuvite_gpu_abi::PlacedSubresourceFootprint { offset, footprint: raw.footprint }
}

/// Width, height and depth of subresource `sub` of an image described by `desc`: its mip level's extent.
fn subresource_extent(desc: &vesuvite_gpu_abi::ResourceDesc, sub: u32) -> [u32; 3] {
    const TEXTURE_3D: u32 = 4;
    let shape = vesuvite_gpu_abi::ImageShape::of(desc, false);
    let mip = vesuvite_gpu_abi::ResolvedRange::resolve_raw([sub, 0, 0, 0, 0, 0], &shape).mips.start;
    let level = |n: u64| u32::try_from(n.checked_shr(mip).unwrap_or(0).max(1)).unwrap_or(u32::MAX);
    let depth = if desc.dimension == TEXTURE_3D { level(u64::from(desc.depth_or_array_size)) } else { 1 };
    [level(desc.width), level(u64::from(desc.height)), depth]
}

/// The texels a copy of `src_box` takes from a source subresource of extent `source` (all of it if no box).
fn copy_extent(src_box: Option<vesuvite_gpu_abi::Box3d>, source: [u32; 3]) -> [u32; 3] {
    match src_box {
        Some(b) => [b.right.saturating_sub(b.left), b.bottom.saturating_sub(b.top), b.back.saturating_sub(b.front)],
        None => source,
    }
}

/// The rows a copy of `extent` texels put at `at` in placed footprint `footprint` covers, staged at the footprint's pitch and landing at the title's `title_pitch`; poisons the list with `CopyRange` if it reaches outside the footprint.
fn readback_rows(
    list: &crate::host::HostList,
    footprint: &vesuvite_gpu_abi::SubresourceFootprint,
    title_pitch: u64,
    at: [u32; 3],
    extent: [u32; 3],
) -> Option<crate::host::BackRows> {
    let inside = [footprint.width, footprint.height, footprint.depth.max(1)]
        .into_iter()
        .zip(at.into_iter().zip(extent))
        .all(|(limit, (origin, size))| origin.checked_add(size).is_some_and(|end| end <= limit));
    let block = vesuvite_gpu_abi::format_geometry(footprint.format).element;
    let (Some(block), true) = (block, inside) else {
        list.fail(RecordFault::CopyRange);
        return None;
    };
    let (bytes, dim) = (block.bytes as usize, block.dim.max(1) as usize);
    let [x, y, z] = at.map(|n| n as usize);
    let [w, h, d] = extent.map(|n| n as usize);
    Some(crate::host::BackRows {
        x_bytes: x / dim * bytes,
        row_bytes: w.div_ceil(dim) * bytes,
        y_start: y / dim,
        y_rows: h.div_ceil(dim),
        z_start: z,
        z_slices: d,
        slice_rows: (footprint.height as usize).div_ceil(dim),
        src_pitch: footprint.row_pitch as usize,
        dst_pitch: title_pitch as usize,
    })
}

/// The buffer copies that take only `rows` from a staging buffer laid out as their footprint into the footprint's host copy at `into`.
fn staged_regions(rows: &crate::host::BackRows, into: u64) -> Vec<vesuvite_gpu_abi::CopyBufferRegion> {
    let mut regions = Vec::new();
    rows.runs(|src, dst, len| {
        regions.push(vesuvite_gpu_abi::CopyBufferRegion { dst_offset: into + dst as u64, src_offset: src as u64, size: len as u64 })
    });
    regions
}

/// Texture-to-texture on the GPU, or buffer-to-texture via an upload buffer filled at submission.
pub(super) extern "win64" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    // SAFETY: the title passes two locations and a box, each of them or null.
    let (to, from, source_box) = unsafe { (dst.as_ref().copied(), src.as_ref().copied(), source_box.as_ref().copied()) };
    if let (Some(to), Some(from)) = (&to, &from) {
        let source = if from_buffer(from) { Source::Buffer } else { Source::Texture };
        mark_host_written(to.resource, from.resource, source);
    }
    push(this, packet::CopyTexture { to, at: [x, y, z], from, source_box });
}

pub(super) fn run_copy_texture(rec: &Recording, copy: packet::CopyTexture) {
    let _zone = vesuvite_tracy::zone_fine!("list: copy texture region");
    let packet::CopyTexture { to, at: [x, y, z], from, source_box } = copy;
    let Some(backend) = crate::backend::backend() else { return };
    let Some(list) = rec.recording_list() else { return };
    let rec = list.recording();
    let (Some(dst), Some(src)) = (to, from) else {
        rec.fail(RecordFault::MissingResource);
        return;
    };
    let src_box = source_box.map(|b| vesuvite_gpu_abi::Box3d { left: b[0], top: b[1], front: b[2], right: b[3], bottom: b[4], back: b[5] });
    order::texture(list, &dst, &src, src_box.is_some() || [x, y, z] != [0; 3]);
    let Some(to) = crate::resource::host_resource(dst.resource) else {
        let Some(from_img) = crate::resource::host_resource(src.resource) else {
            rec.fail(RecordFault::MissingResource);
            return;
        };
        if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
            rec.fail(RecordFault::CopyRange);
            return;
        }
        let Some((footprint, [size, row, lines, pitch])) = dst.footprint.host_rows() else {
            rec.fail(RecordFault::CopyRange);
            return;
        };
        let source = subresource_extent(&backend.image_desc(from_img), src.footprint.offset as u32);
        let at = [x, y, z];
        let host_footprint = to_abi_footprint(footprint, 0).footprint;
        let Some(rows) = readback_rows(list, &host_footprint, pitch, at, copy_extent(src_box, source)) else {
            return;
        };
        let bytes = pitch * (lines - 1) + row;
        let data = match buffer_range(dst.resource, dst.footprint.offset, bytes) {
            Ok(data) => data,
            Err(fault) => {
                rec.fail(fault);
                return;
            }
        };
        crate::bufobj::destination(data as usize, bytes as usize);
        if let Some(shadow) = crate::shadow::find(data as u64, size).filter(|s| s.owned()) {
            let off = shadow.offset(data as u64);
            uses(list, src.resource, COPY_SOURCE);
            takes_stencil(list, &src);
            let src_loc = vesuvite_gpu_abi::TextureCopyLocation::SubresourceIndex {
                image: from_img,
                subresource: src.footprint.offset as u32,
            };
            list.hold_copy(&shadow);
            crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
            if off.is_multiple_of(512) && rows.src_pitch == rows.dst_pitch {
                let dst_loc = vesuvite_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: shadow.buffer,
                    footprint: to_abi_footprint(footprint, off),
                };
                backend.cmd_copy_texture_region(rec.cmd(), &dst_loc, at, &src_loc, src_box);
            } else if let Ok(tmp) = backend.create_buffer(
                vesuvite_gpu_abi::MemoryKind::Card,
                vesuvite_gpu_abi::MemoryPool::Copies,
                size,
                false,
                false,
            ) {
                let dst_loc = vesuvite_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: tmp,
                    footprint: to_abi_footprint(footprint, 0),
                };
                backend.cmd_copy_texture_region(rec.cmd(), &dst_loc, at, &src_loc, src_box);
                let barrier = vesuvite_gpu_abi::GlobalBarrier {
                    sync: [vesuvite_gpu_abi::BarrierSync::COPY.0, vesuvite_gpu_abi::BarrierSync::COPY.0],
                    access: [vesuvite_gpu_abi::BarrierAccess::COPY_DEST.0, vesuvite_gpu_abi::BarrierAccess::COPY_SOURCE.0],
                };
                backend.cmd_barrier(rec.cmd(), &[barrier], &[], &[]);
                backend.cmd_copy_buffer_regions(rec.cmd(), shadow.buffer, tmp, &staged_regions(&rows, off));
                list.hold(Box::new(crate::host::OwnedBuffer::new(tmp)));
            } else {
                rec.fail(RecordFault::MissingResource);
            }
            crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
            let (lo, hi) = rows.title_range(data as usize);
            if lo < hi {
                shadow.gpu_writes(list, lo as u64, (hi - lo) as u64);
                #[cfg(feature = "diagnostics")]
                crate::copystat::l0_note_gpu_write(list.id(), lo as u64, (hi - lo) as u64);
            }
            return;
        }
        let Ok(buf) = backend.create_buffer(
            vesuvite_gpu_abi::MemoryKind::ReadBack,
            vesuvite_gpu_abi::MemoryPool::ReadBack,
            size,
            false,
            false,
        ) else {
            rec.fail(RecordFault::MissingResource);
            return;
        };
        uses(list, src.resource, COPY_SOURCE);
        takes_stencil(list, &src);
        let dst_loc = vesuvite_gpu_abi::TextureCopyLocation::PlacedFootprint {
            buffer: buf,
            footprint: to_abi_footprint(footprint, 0),
        };
        let src_loc = vesuvite_gpu_abi::TextureCopyLocation::SubresourceIndex {
            image: from_img,
            subresource: src.footprint.offset as u32,
        };
        backend.cmd_copy_texture_region(rec.cmd(), &dst_loc, at, &src_loc, src_box);
        list.defer_read_back(buf, data, rows);
        return;
    };
    if unlike(dst.resource, src.resource) {
        return;
    }
    let src_loc = if src.kind == FOOTPRINT {
        let Some(bytes) = src.footprint.bytes() else {
            rec.fail(RecordFault::CopyRange);
            return;
        };
        let data = match buffer_range(src.resource, src.footprint.offset, bytes) {
            Ok(data) => data,
            Err(fault) => {
                rec.fail(fault);
                return;
            }
        };
        let hazard = list.fill_place(data as u64, bytes) == crate::host::Placement::Card;
        let on_card = crate::shadow::find(data as u64, bytes)
            .filter(|s| s.owned() || (hazard && s.left(data as u64) >= bytes));
        if let Some(shadow) = on_card {
            let off = shadow.offset(data as u64);
            shadow.refresh(list, data as u64, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, bytes));
            #[cfg(feature = "diagnostics")]
            crate::copystat::l0_note_gpu_read(list.id(), data as u64, bytes);
            #[cfg(feature = "diagnostics")]
            if hazard {
                crate::copystat::l0_placed(crate::copystat::L0Op::Fill, bytes, true, true);
            }
            crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
            if off.is_multiple_of(512) {
                vesuvite_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: shadow.buffer,
                    footprint: to_abi_footprint(src.footprint, off),
                }
            } else {
                let Ok(tmp) = backend.create_buffer(
                    vesuvite_gpu_abi::MemoryKind::Card,
                    vesuvite_gpu_abi::MemoryPool::Copies,
                    bytes,
                    false,
                    false,
                ) else {
                    rec.fail(RecordFault::MissingResource);
                    return;
                };
                backend.cmd_copy_buffer_region(rec.cmd(), tmp, 0, shadow.buffer, off, bytes);
                let barrier = vesuvite_gpu_abi::GlobalBarrier {
                    sync: [vesuvite_gpu_abi::BarrierSync::COPY.0, vesuvite_gpu_abi::BarrierSync::COPY.0],
                    access: [vesuvite_gpu_abi::BarrierAccess::COPY_DEST.0, vesuvite_gpu_abi::BarrierAccess::COPY_SOURCE.0],
                };
                backend.cmd_barrier(rec.cmd(), &[barrier], &[], &[]);
                list.hold(Box::new(crate::host::OwnedBuffer::new(tmp)));
                vesuvite_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: tmp,
                    footprint: to_abi_footprint(src.footprint, 0),
                }
            }
        } else {
            let Ok(buf) = backend.create_buffer(
                vesuvite_gpu_abi::MemoryKind::Upload,
                vesuvite_gpu_abi::MemoryPool::Upload,
                bytes,
                false,
                false,
            ) else {
                rec.fail(RecordFault::MissingResource);
                return;
            };
            crate::uploadheld::grew(backend);
            let Some(staging) = backend.buffer_mapped_ptr(buf) else {
                backend.destroy_buffer(buf);
                rec.fail(RecordFault::MissingResource);
                return;
            };
            list.defer_fill_card((buf, 0), staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            list.hold(Box::new(crate::host::OwnedBuffer::new(buf)));
            vesuvite_gpu_abi::TextureCopyLocation::PlacedFootprint {
                buffer: buf,
                footprint: to_abi_footprint(src.footprint, 0),
            }
        }
    } else {
        let Some(from_img) = crate::resource::host_resource(src.resource) else {
            rec.fail(RecordFault::MissingResource);
            return;
        };
        uses(list, src.resource, COPY_SOURCE);
        takes_stencil(list, &src);
        vesuvite_gpu_abi::TextureCopyLocation::SubresourceIndex {
            image: from_img,
            subresource: src.footprint.offset as u32,
        }
    };
    uses(list, dst.resource, COPY_DEST);
    if dst.footprint.offset as u32 == STENCIL_PLANE {
        list.stencil_filled(dst.resource, false, CopyFor::Copy, "texture region copy");
    }
    let dst_loc = vesuvite_gpu_abi::TextureCopyLocation::SubresourceIndex {
        image: to,
        subresource: dst.footprint.offset as u32,
    };
    backend.cmd_copy_texture_region(rec.cmd(), &dst_loc, [x, y, z], &src_loc, src_box);
}

/// The kind of a [`CopyLocation`] that is a placed footprint in a buffer.
const FOOTPRINT: u32 = 1;

/// Whether `location` is a place in a buffer.
fn from_buffer(location: &CopyLocation) -> bool {
    location.kind == FOOTPRINT
}

/// The subresource of a depth texture of one level and slice that is its stencil.
const STENCIL_PLANE: u32 = 1;

/// A copy out of `src`, a subresource of a texture, reads the stencil if that is what it names.
fn takes_stencil(list: &crate::host::HostList, src: &CopyLocation) {
    if src.footprint.offset as u32 == STENCIL_PLANE {
        list.stencil_taken(src.resource, "texture region copy");
    }
}

/// The copy of a texture's level into a buffer of the layer's, recorded into the title's list `this` behind what the title recorded so far; whether it was.
pub(crate) fn copy_into_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: vesuvite_gpu_abi::BufferId,
    footprint: vesuvite_gpu_abi::PlacedSubresourceFootprint,
) -> bool {
    settle_for(this, Cause::ReadBack);
    let Some(backend) = crate::backend::backend() else { return false };
    let Some(mut held) = locked(this) else { return false };
    let Some(list) = held.recording_list() else { return false };
    let rec = list.recording();
    let Some(texture) = crate::resource::host_resource(resource) else {
        return false;
    };
    order::taken(list, resource, subresource);
    uses(list, resource, COPY_SOURCE);
    if subresource == STENCIL_PLANE {
        list.stencil_taken(resource, "block copy");
    }
    let dst_loc = vesuvite_gpu_abi::TextureCopyLocation::PlacedFootprint { buffer, footprint };
    let src_loc = vesuvite_gpu_abi::TextureCopyLocation::SubresourceIndex { image: texture, subresource };
    backend.cmd_copy_texture_region(rec.cmd(), &dst_loc, [0, 0, 0], &src_loc, None);
    true
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(super) extern "win64" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::HostList;
    use vesuvite_gpu_abi::CmdListHandle;

    fn list(id: u32) -> HostList {
        HostList::new(CmdListHandle::from_parts(id, 1))
    }

    #[test]
    fn a_null_buffer_has_no_range() {
        assert_eq!(buffer_range(std::ptr::null_mut(), 0, 16).err(), Some(RecordFault::MissingResource));
        assert_eq!(buffer_range(std::ptr::null_mut(), 0, 0).err(), Some(RecordFault::MissingResource));
    }

    #[test]
    fn a_dropped_card_copy_poisons_the_list_with_its_fault() {
        let list = list(240);
        card_copy_dropped(&list, (RecordFault::CopyRange, "a side reaches past its host copy"), 0x1000, 0x2000, 16);
        assert_eq!(list.fault(), Some(RecordFault::CopyRange));
    }

    #[test]
    fn a_card_copy_without_host_copies_reports_a_missing_resource() {
        let list = list(241);
        assert!(!overlap(0, 64, 64) && !overlap(64, 0, 64) && overlap(0, 63, 64) && overlap(64, 1, 64) && overlap(8, 8, 1));
        let dropped = card_copy(&list, 0x1000, 0x2000, 16, true).expect_err("no host copy of either side");
        assert_eq!(dropped.0, RecordFault::MissingResource);
        assert_eq!(list.fault(), None, "the caller decides whether a refused card copy drops the copy");
    }

    const RGBA8: vesuvite_gpu_abi::DxgiFormat = vesuvite_gpu_abi::DxgiFormat(28);
    const BC1: vesuvite_gpu_abi::DxgiFormat = vesuvite_gpu_abi::DxgiFormat(71);

    fn footprint(width: u32, height: u32, depth: u32) -> vesuvite_gpu_abi::SubresourceFootprint {
        vesuvite_gpu_abi::SubresourceFootprint { format: RGBA8, width, height, depth, row_pitch: 256 }
    }

    fn window(left: u32, top: u32, front: u32, right: u32, bottom: u32, back: u32) -> Option<vesuvite_gpu_abi::Box3d> {
        Some(vesuvite_gpu_abi::Box3d { left, top, front, right, bottom, back })
    }

    fn texture(dimension: u32, width: u64, height: u32, depth_or_array_size: u16, mip_levels: u16) -> vesuvite_gpu_abi::ResourceDesc {
        vesuvite_gpu_abi::ResourceDesc { dimension, width, height, depth_or_array_size, mip_levels, format: RGBA8, ..Default::default() }
    }

    fn fits(list: &HostList, placed: &vesuvite_gpu_abi::SubresourceFootprint, at: [u32; 3], copy: Option<vesuvite_gpu_abi::Box3d>) -> bool {
        let whole = [placed.width, placed.height, placed.depth.max(1)];
        readback_rows(list, placed, 256, at, copy_extent(copy, whole)).is_some()
    }

    #[test]
    fn an_in_bounds_partial_readback_at_a_nonzero_origin_is_kept_and_does_not_poison() {
        let list = list(243);
        let placed = footprint(64, 32, 4);
        assert!(fits(&list, &placed, [16, 8, 2], window(4, 4, 0, 36, 20, 2)));
        assert!(fits(&list, &placed, [32, 16, 3], window(0, 0, 0, 32, 16, 1)));
        assert!(fits(&list, &placed, [0, 0, 0], None));
        assert_eq!(list.fault(), None);
    }

    #[test]
    fn an_out_of_bounds_readback_origin_poisons_the_list_with_copy_range() {
        for (at, copy) in [
            ([33, 0, 0], window(0, 0, 0, 32, 16, 1)),
            ([0, 17, 0], window(0, 0, 0, 32, 16, 1)),
            ([0, 0, 4], window(0, 0, 0, 32, 16, 1)),
            ([16, 0, 0], None),
            ([u32::MAX, 0, 0], window(0, 0, 0, 2, 2, 1)),
        ] {
            let list = list(244);
            assert!(!fits(&list, &footprint(64, 32, 4), at, copy), "{at:?} {copy:?}");
            assert_eq!(list.fault(), Some(RecordFault::CopyRange), "{at:?} {copy:?}");
        }
    }

    #[test]
    fn a_two_dimensional_footprint_takes_origin_zero_depth() {
        let list = list(245);
        assert!(fits(&list, &footprint(8, 8, 0), [2, 2, 0], window(0, 0, 0, 4, 4, 1)));
        assert!(!fits(&list, &footprint(8, 8, 1), [0, 0, 1], window(0, 0, 0, 4, 4, 1)));
        assert_eq!(list.fault(), Some(RecordFault::CopyRange));
    }

    #[test]
    fn a_footprint_format_without_texel_blocks_poisons_with_copy_range() {
        let list = list(246);
        let placed = vesuvite_gpu_abi::SubresourceFootprint { format: vesuvite_gpu_abi::DxgiFormat(0), ..footprint(8, 8, 1) };
        assert_eq!(readback_rows(&list, &placed, 256, [0, 0, 0], [4, 4, 1]), None);
        assert_eq!(list.fault(), Some(RecordFault::CopyRange));
    }

    #[test]
    fn a_subresource_extent_is_its_mip_level_of_the_source() {
        assert_eq!(subresource_extent(&texture(3, 4, 4, 1, 1), 0), [4, 4, 1]);
        assert_eq!(subresource_extent(&texture(4, 64, 32, 8, 4), 2), [16, 8, 2]);
        assert_eq!(subresource_extent(&texture(4, 64, 32, 8, 4), 3), [8, 4, 1]);
        assert_eq!(subresource_extent(&texture(3, 64, 32, 6, 3), 4), [32, 16, 1], "array slice 1, mip 1");
        assert_eq!(subresource_extent(&texture(3, 5, 3, 1, 3), 2), [1, 1, 1], "a level never shrinks below one texel");
    }

    #[test]
    fn a_whole_smaller_source_lands_at_a_nonzero_origin_of_a_larger_footprint() {
        let source = subresource_extent(&texture(3, 4, 4, 1, 1), 0);
        let placed = footprint(16, 16, 1);
        let list = list(247);
        let rows = readback_rows(&list, &placed, 256, [8, 8, 0], copy_extent(None, source)).expect("4x4 at (8, 8) fits 16x16");
        assert_eq!(list.fault(), None, "no false CopyRange for a smaller source at a nonzero origin");
        assert_eq!((rows.x_bytes, rows.row_bytes, rows.y_start, rows.y_rows, rows.z_slices), (32, 16, 8, 4, 1));
        let list = self::list(248);
        assert_eq!(readback_rows(&list, &placed, 256, [14, 8, 0], copy_extent(None, source)), None);
        assert_eq!(list.fault(), Some(RecordFault::CopyRange), "4 texels from x=14 reach past 16");
    }

    #[test]
    fn block_compressed_rows_are_counted_in_blocks() {
        let placed = vesuvite_gpu_abi::SubresourceFootprint { format: BC1, ..footprint(32, 16, 1) };
        let rows = readback_rows(&list(249), &placed, 512, [8, 4, 0], [8, 8, 1]).expect("in bounds");
        assert_eq!((rows.x_bytes, rows.row_bytes, rows.y_start, rows.y_rows, rows.slice_rows), (16, 16, 1, 2, 4));
        assert_eq!((rows.src_pitch, rows.dst_pitch), (256, 512));
    }

    #[test]
    fn staged_regions_write_only_the_copied_rectangle_into_the_host_copy() {
        const INTO: usize = 512;
        let placed = footprint(16, 8, 3);
        let (at, extent, title_pitch) = ([3, 2, 1], [5, 3, 2], 128usize);
        let rows = readback_rows(&list(250), &placed, title_pitch as u64, at, extent).expect("in bounds");
        let inside = |z: usize, y: usize, x: usize| {
            (at[2] as usize..(at[2] + extent[2]) as usize).contains(&z)
                && (at[1] as usize..(at[1] + extent[1]) as usize).contains(&y)
                && (at[0] as usize * 4..(at[0] + extent[0]) as usize * 4).contains(&x)
        };
        let pattern = |z: usize, y: usize, x: usize| (0x10 + z * 7 + y * 3 + x) as u8;
        let mut staging = vec![0xBBu8; 3 * 8 * 256];
        for (i, b) in staging.iter_mut().enumerate() {
            let (z, y, x) = (i / (8 * 256), i / 256 % 8, i % 256);
            if inside(z, y, x) {
                *b = pattern(z, y, x);
            }
        }
        let mut host = vec![0xAAu8; INTO + 3 * 8 * title_pitch + 64];
        let regions = staged_regions(&rows, INTO as u64);
        assert_eq!(regions.len(), 6, "one region per copied row: x is not 0, so no row joins the next");
        for r in &regions {
            let (src, dst, n) = (r.src_offset as usize, r.dst_offset as usize, r.size as usize);
            host[dst..dst + n].copy_from_slice(&staging[src..src + n]);
        }
        for (i, &b) in host.iter().enumerate() {
            let Some(off) = i.checked_sub(INTO).filter(|&o| o < 3 * 8 * title_pitch) else {
                assert_eq!(b, 0xAA, "byte {i} outside the footprint was written");
                continue;
            };
            let (z, y, x) = (off / (8 * title_pitch), off / title_pitch % 8, off % title_pitch);
            let want = if inside(z, y, x) { pattern(z, y, x) } else { 0xAA };
            assert_eq!(b, want, "byte at slice {z}, row {y}, offset {x}");
        }
    }

    #[test]
    fn staged_regions_join_whole_rows_when_both_pitches_match() {
        let placed = footprint(64, 4, 1);
        let rows = readback_rows(&list(251), &placed, 256, [0, 1, 0], [64, 2, 1]).expect("in bounds");
        let regions = staged_regions(&rows, 1024);
        assert_eq!(regions, vec![vesuvite_gpu_abi::CopyBufferRegion { dst_offset: 1024 + 256, src_offset: 256, size: 512 }]);
    }

    #[test]
    fn an_empty_title_copy_is_a_no_op_that_leaves_the_list_clean() {
        let list = list(242);
        assert!(!copy_owned(&list, 0x1000, 0x2000, 0));
        assert_eq!(list.fault(), None);
    }

    #[test]
    fn hazardous_place_title_copy_failure_poisons_list_without_deferring_to_cpu() {
        let list = list(252);
        let src: usize = 0xdead_0001_0000;
        let dst: usize = 0xdead_0002_0000;
        let sh = crate::shadow::window_for_test(src as u64, 0x1000);
        list.defer_gpu_write(&sh, src, 0x40);
        assert_eq!(list.copy_place(dst as u64, src as u64, 0x40), crate::host::Placement::Card);
        let before = crate::host::hazard_copy_refused_count_for_test();
        place_title_copy(&list, dst as *mut u8, src as *const u8, 0x40, crate::host::StepFrom::CopyRegion, false);
        assert_eq!(list.fault_with(None), Some(RecordFault::CopyRange));
        assert!(crate::host::deferred_copies_for_test(&list).is_empty());
        assert!(crate::host::hazard_copy_refused_count_for_test() > before);
        assert!(
            vesuvite_core::faults::snapshot()
                .iter()
                .any(|r| r.subsystem == "gpu.copy" && r.name == "hazard_card_copy_failed" && r.count > 0)
        );
    }

    #[test]
    fn non_hazardous_mem_to_mem_copy_failure_still_defers_to_cpu() {
        let list = list(253);
        let src: usize = 0xdead_0003_0000;
        let dst: usize = 0xdead_0004_0000;
        assert_eq!(list.copy_place(dst as u64, src as u64, 0x40), crate::host::Placement::Cpu);
        place_title_copy(&list, dst as *mut u8, src as *const u8, 0x40, crate::host::StepFrom::CopyRegion, true);
        assert_eq!(list.fault_with(None), None);
        assert_eq!(crate::host::deferred_copies_for_test(&list), vec![(dst, src, 0x40)]);
    }
}
