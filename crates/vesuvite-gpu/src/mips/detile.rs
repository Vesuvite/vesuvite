#[allow(unused_imports)]
use super::*;

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
pub(super) const PLACEMENT: u64 = 512;

/// Minimum total footprint bytes before offloading detiling to the GPU compute path.
pub(super) const MIN_GPU_DETILE_BYTES: u64 = 16 * 1024;

/// Reason a mip upload detiles on the CPU instead of the GPU compute path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GpuDetileFallback {
    Disabled,
    HashesRequired,
    LoadedBytes,
    CpuRead,
    BelowThreshold,
    UnsupportedElementBytes,
    UnaddressableLayout,
    Radv3dBlockCompressed,
}

fn parse_gpu_detile_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

fn gpu_detile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_gpu_detile_enabled(std::env::var("VSV_GPU_DETILE").ok().as_deref()))
}

/// Checks whether a detile batch is eligible for GPU detiling or must fall back to CPU detiling.
pub(super) fn gpu_detile_eligibility(
    layout: &vesuvite_formats::texture::Layout,
    total: u64,
    hashes: bool,
    loaded_bytes: bool,
    cpu_read: bool,
    is_amd: bool,
    enabled: bool,
) -> Result<(), GpuDetileFallback> {
    if !enabled {
        return Err(GpuDetileFallback::Disabled);
    }
    if hashes {
        return Err(GpuDetileFallback::HashesRequired);
    }
    if loaded_bytes {
        return Err(GpuDetileFallback::LoadedBytes);
    }
    if cpu_read {
        return Err(GpuDetileFallback::CpuRead);
    }
    if total < MIN_GPU_DETILE_BYTES {
        return Err(GpuDetileFallback::BelowThreshold);
    }
    if !matches!(layout.desc.element_bytes, 1 | 2 | 4 | 8 | 16) {
        return Err(GpuDetileFallback::UnsupportedElementBytes);
    }
    if !layout.addressable() {
        return Err(GpuDetileFallback::UnaddressableLayout);
    }
    if is_amd && layout.desc.dimension == vesuvite_formats::texture::Dimension::Tex3d && layout.desc.block > 1 {
        return Err(GpuDetileFallback::Radv3dBlockCompressed);
    }
    Ok(())
}

/// Builds a [`vesuvite_gpu_abi::DetilePassDesc`] from console layout parameters and buffer addresses.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn build_detile_pass_desc(
    params: &vesuvite_formats::texture::RetileParams,
    src_va: u64,
    dst_va: u64,
    lut_va: u64,
    base_offset: u32,
    row_pitch: u32,
    depth_pitch: u32,
) -> vesuvite_gpu_abi::DetilePassDesc {
    vesuvite_gpu_abi::DetilePassDesc {
        src_va,
        dst_va,
        lut_va: if params.linear { 0 } else { lut_va },
        element_bytes: params.element_bytes,
        width: params.width,
        height: params.height,
        depth: params.depth,
        row_pitch,
        depth_pitch,
        base: base_offset,
        slab_bytes: params.slab_bytes,
        pitch_blocks: params.pitch_blocks,
        align_log2: params.align_log2,
        block_log2: params.block_log2,
        tail: params.tail,
        thick: u32::from(params.thick),
        linear: u32::from(params.linear),
    }
}

/// What a buffer's detiling made.
pub(super) struct Detiled {
    pub(super) upload: Option<Op>,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    pub(super) base: *const u8,
    /// The pieces detiled, (level, slice).
    pub(super) done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    pub(super) misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    pub(super) cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    pub(super) hashes: Vec<((u32, u32), u64)>,
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
pub(super) unsafe fn piece_hash(data: *const u8, f: &HostFootprint, rows: u32, row_bytes: u64) -> u64 {
    let mut h = blake3::Hasher::new();
    let (offset, pitch, depth) = (f.offset as usize, f.footprint.row_pitch as usize, f.footprint.depth as usize);
    let rows = rows as usize;
    for row in 0..depth * rows {
        // SAFETY: the caller's.
        h.update(unsafe { std::slice::from_raw_parts(data.add(offset + row * pitch), row_bytes as usize) });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6: the width and the height shifted right by `first`, `first`
/// levels fewer).
pub(super) fn shifted_layout(key: &[u32; 14], first: u32) -> Option<vesuvite_formats::texture::Layout> {
    let raw_mips = key[7] >> 16;
    let mips = if raw_mips != 0 {
        raw_mips
    } else {
        crate::resource::placed_layout(key)?.desc.mips
    };
    if mips == 0 || first >= mips {
        return None;
    }
    let k = crate::resource::placed_desc_from(key, first, mips);
    crate::resource::placed_layout(&k)
}

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
pub(super) fn place(layout: &vesuvite_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
pub(super) fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    let (mips, slices) = (
        u32::from(d.mip_levels).max(1),
        if d.dimension == 4 { 1 } else { u32::from(d.depth_or_array_size).max(1) },
    );
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
pub(super) fn footprint(d: &ResourceDesc, sub: u32) -> Option<(PlacedSubresourceFootprint, u32, u64, u64)> {
    let backend = crate::backend::backend()?;
    let mut fps = [PlacedSubresourceFootprint::default()];
    let bytes = backend.copyable_footprints(d, sub, 1, 0, &mut fps);
    if bytes == u64::MAX || bytes == 0 {
        return None;
    }
    let f = fps[0];
    let (rows, row_bytes) = linux_rows_and_row_bytes(f.footprint.format, f.footprint.width, f.footprint.height, f.footprint.row_pitch);
    Some((f, rows, row_bytes, bytes))
}

/// `layout` with the levels `pieces` names of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
pub(super) fn relocated(
    layout: &vesuvite_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> vesuvite_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) { place(layout, level as u32, slice).0 - offset } else { 0 };
    }
    r
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(vesuvite_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
) -> Detiled {
    let _zone = vesuvite_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == vesuvite_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    if pieces.is_empty() {
        d.misplaced = true;
        return d;
    }
    // Each piece's footprint in the upload memory, from its start.
    let mut parts = Vec::with_capacity(pieces.len());
    let mut total = 0u64;
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            d.misplaced = true;
            continue;
        };
        let Some((mut f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            d.misplaced = true;
            continue;
        };
        total = total.next_multiple_of(PLACEMENT);
        f.offset = total;
        total += n;
        parts.push((level, slice, sub, f, rows, row_bytes));
    }
    if parts.is_empty() {
        return d;
    }
    crate::texevents::source_seen(hosted, bytes);
    // (The title's slice in the layout as it is; the one slice of a relocated one. Whole reads use the full layout, borrowed.)
    let slices: BTreeSet<u32> = parts.iter().map(|p| p.1).collect();
    let sliced: Vec<Sliced> = slices
        .into_iter()
        .map(|slice| {
            let relocated_layout = (!whole).then(|| relocated(layout, slice, offset, len, &pieces, shift));
            let in_layout = if whole { slice } else { 0 };
            let detile_parts = parts
                .iter()
                .filter(|p| p.1 == slice)
                .map(|&(mip, _, _, footprint, rows, _)| crate::texture::Part { mip: mip - shift, slice: in_layout, footprint, rows })
                .collect();
            Sliced { slice, relocated: relocated_layout, in_layout, parts: detile_parts }
        })
        .collect();
    let is_amd = crate::host::host().is_some_and(|h| h.is_amd());
    let gpu_ok = gpu_detile_eligibility(
        layout,
        total,
        hashes,
        count == LOADED_BYTES,
        cpu,
        is_amd,
        gpu_detile_enabled(),
    )
    .is_ok();
    let on_card = if gpu_ok && crate::retile::wanted(total) {
        let groups: Vec<crate::retile::RetileGroup> = sliced
            .iter()
            .map(|s| crate::retile::RetileGroup { layout: s.relocated.as_ref().unwrap_or(layout), parts: &s.parts })
            .collect();
        crate::retile::prepare_groups(bytes, total, &groups)
    } else {
        None
    };
    let mut retile = None;
    let (buffer, at, data) = match on_card {
        Some(r) => {
            retile = Some(r.job);
            (r.buffer, r.at, None)
        }
        None => {
            let Some((buffer, at, data)) = crate::texevents::upload_memory(total) else {
                add(NO_UPLOAD, 1);
                lost(Loss::NoUploadMemory, || format!("{}: {total} bytes of levels {}..{}", hosted.said(), new.0, new.1));
                return d;
            };
            (buffer, at, Some(data))
        }
    };
    let mut copies = Vec::with_capacity(parts.len());
    for s in &sliced {
        let (slice, in_layout) = (s.slice, s.in_layout);
        let r = s.relocated.as_ref().unwrap_or(layout);
        let these: Vec<&(u32, u32, u32, HostFootprint, u32, u64)> =
            parts.iter().filter(|p| p.1 == slice).collect();
        if let Some(data) = data
            && !crate::texture::detile_into(r, bytes, data, &s.parts)
        {
            add(NOT_DETILED, 1);
            lost(Loss::NotDetiled, || format!("{}: slice {slice} of levels {}..{}", hosted.said(), new.0, new.1));
            continue;
        }
        if slice == 0
            && crate::texprobe::on()
            && let Some(level) = these.iter().map(|p| p.0).max()
            && let Some(sample) = crate::texevents::sample_of(r, bytes, level - shift, level, in_layout)
        {
            hosted.book().sampled(sample);
        }
        for &&(level, slice, sub, f, rows, row_bytes) in &these {
            d.done.push((level, slice));
            if hashes && let Some(data) = data {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                d.hashes.push(((level, slice), unsafe { piece_hash(data, &f, rows, row_bytes) }));
            }
            add(count, u64::from(f.footprint.row_pitch) * u64::from(rows) * u64::from(f.footprint.depth));
            let mut f = f;
            f.offset += at;
            copies.push((sub, f));
        }
        // The title's CPU reads level 0: a plain image of it, tight rows.
        if cpu && these.iter().any(|p| p.0 == 0) {
            let m = &layout.mips[0];
            let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
            let mut image = vec![0u8; row_bytes * m.height as usize];
            let slice_bytes = image.len();
            if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes).is_ok() {
                d.cpu.push((slice, image));
            }
        }
    }
    if !copies.is_empty() {
        d.upload = Some(Op::Upload {
            into: hosted.clone(),
            buffer,
            copies,
            retile,
        });
        if let Some(data) = data {
            d.base = data.wrapping_sub(at as usize).cast_const();
        }
    }
    d
}

/// One array slice's pieces: its layout where that is not the full one, its slice in the layout used, and the parts to detile.
struct Sliced {
    slice: u32,
    relocated: Option<vesuvite_formats::texture::Layout>,
    in_layout: u32,
    parts: Vec<crate::texture::Part>,
}

/// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
/// slices was detiled.
pub(super) fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_formats::texture::{Desc, Dimension, Layout, Swizzle};

    fn pattern(seed: u64, len: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut out = Vec::with_capacity(len + 8);
        while out.len() < len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    fn simulate_detile_shader(desc: &vesuvite_gpu_abi::DetilePassDesc, src: &[u8], lut: &[u32], dst: &mut [u8]) {
        let elem_log2 = desc.element_bytes.trailing_zeros();
        let thick = desc.thick != 0;
        let linear = desc.linear != 0;
        let dst_vec16 =
            desc.dst_va % 16 == 0 && desc.row_pitch % 16 == 0 && (desc.depth <= 1 || desc.depth_pitch % 16 == 0);
        let units_x = if dst_vec16 {
            (u64::from(desc.width) * u64::from(desc.element_bytes)).div_ceil(16) as u32
        } else if desc.element_bytes >= 4 {
            desc.width
        } else {
            (u64::from(desc.width) * u64::from(desc.element_bytes)).div_ceil(4) as u32
        };
        let total_rows = desc.height * desc.depth;
        let total_units = units_x * total_rows;
        let bl0 = desc.block_log2[0];
        let bl1 = desc.block_log2[1];
        let bl2 = desc.block_log2[2];
        let bw = 1usize << bl0;
        let bh = 1usize << bl1;
        let read_u32 = |byte_off: usize| -> u32 {
            let aligned = byte_off & !3;
            let mut b = [0u8; 4];
            for i in 0..4 {
                b[i] = src.get(aligned + i).copied().unwrap_or(0);
            }
            u32::from_le_bytes(b)
        };
        for unit in 0..total_units {
            let row_idx = unit / units_x;
            let ux = unit - row_idx * units_x;
            let z = if desc.depth > 1 { row_idx / desc.height } else { 0 };
            let y = if desc.depth > 1 { row_idx - z * desc.height } else { row_idx };
            let slab = if thick { z >> bl2 } else { z };
            let zi = if thick { z & ((1u32 << bl2) - 1) } else { 0 };
            let sub = u64::from(desc.base) + u64::from(slab) * u64::from(desc.slab_bytes);
            let row_base = if linear {
                sub + ((u64::from(y) * u64::from(desc.pitch_blocks)) << desc.align_log2)
            } else {
                let yp = y + desc.tail[1];
                let zp = zi + desc.tail[2];
                let macro_row = (u64::from(yp >> bl1) * u64::from(desc.pitch_blocks)) << desc.align_log2;
                let yz_micro = lut[bw + (yp as usize & (bh - 1))] | lut[bw + bh + zp as usize];
                sub + macro_row + u64::from(yz_micro)
            };
            let elem_off = |x: u32| -> usize {
                if linear {
                    (row_base + (u64::from(x) << elem_log2)) as usize
                } else {
                    let xp = x + desc.tail[0];
                    let macro_col = u64::from(xp >> bl0) << desc.align_log2;
                    (row_base + macro_col + u64::from(lut[xp as usize & (bw - 1)])) as usize
                }
            };
            let dst_row = z as usize * desc.depth_pitch as usize + y as usize * desc.row_pitch as usize;
            if dst_vec16 {
                let per_unit = 16u32 >> elem_log2;
                let x0 = ux * per_unit;
                let mut words = [0u32; 4];
                if elem_log2 == 4 {
                    let s = elem_off(x0);
                    for (w_idx, slot) in words.iter_mut().enumerate() {
                        *slot = read_u32(s + w_idx * 4);
                    }
                } else if elem_log2 == 3 {
                    let s0 = elem_off(x0);
                    words[0] = read_u32(s0);
                    words[1] = read_u32(s0 + 4);
                    if x0 + 1 < desc.width {
                        let s1 = elem_off(x0 + 1);
                        words[2] = read_u32(s1);
                        words[3] = read_u32(s1 + 4);
                    }
                } else {
                    let bpe = 1u32 << elem_log2;
                    let mask = if bpe == 4 { u32::MAX } else { (1u32 << (bpe * 8)) - 1 };
                    let count = per_unit.min(desc.width - x0);
                    for k in 0..count {
                        let s = elem_off(x0 + k);
                        let word = read_u32(s);
                        let val = (word >> ((s & 3) * 8)) & mask;
                        let byte_pos = (k << elem_log2) as usize;
                        words[byte_pos >> 2] |= val << ((byte_pos & 3) * 8);
                    }
                }
                let out_at = dst_row + ((ux as usize) << 4);
                for (w_idx, word) in words.into_iter().enumerate() {
                    dst[out_at + w_idx * 4..out_at + w_idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
            } else if elem_log2 >= 2 {
                let s = elem_off(ux);
                let words = (desc.element_bytes >> 2) as usize;
                let out_at = dst_row + ux as usize * desc.element_bytes as usize;
                for w_idx in 0..words {
                    let word = read_u32(s + w_idx * 4);
                    dst[out_at + w_idx * 4..out_at + w_idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
            } else {
                let per_word = 4u32 >> elem_log2;
                let bpe = 1u32 << elem_log2;
                let mask = (1u32 << (bpe * 8)) - 1;
                let x0 = ux * per_word;
                let count = per_word.min(desc.width - x0);
                let mut packed = 0u32;
                for k in 0..count {
                    let s = elem_off(x0 + k);
                    let word = read_u32(s);
                    let val = (word >> ((s & 3) * 8)) & mask;
                    packed |= val << ((k << elem_log2) * 8);
                }
                let out_at = dst_row + ux as usize * 4;
                dst[out_at..out_at + 4].copy_from_slice(&packed.to_le_bytes());
            }
        }
    }

    fn verify_detile_parity(desc: Desc) {
        let layout = Layout::new(&desc).expect("valid layout");
        let d3 = desc.dimension == Dimension::Tex3d;
        let slices = if d3 { 1 } else { layout.slices };
        let bpe = desc.element_bytes as usize;
        let mut tiled = vec![0u8; layout.size as usize];
        let mut expected = Vec::new();
        for mip in 0..desc.mips {
            for slice in 0..slices {
                let m = &layout.mips[mip as usize];
                let depth = if d3 { m.depth as usize } else { 1 };
                let row_bytes = m.width as usize * bpe;
                let want = pattern(u64::from(mip) << 16 | u64::from(slice) << 8 | u64::from(bpe as u32), row_bytes * m.height as usize * depth);
                layout.tile(&mut tiled, mip, slice, &want, row_bytes, row_bytes * m.height as usize).unwrap();
                expected.push((mip, slice, want));
            }
        }
        for (idx, (mip, slice, want)) in expected.into_iter().enumerate() {
            let m = &layout.mips[mip as usize];
            let depth = if d3 { m.depth } else { 1 };
            let row_bytes = m.width as usize * bpe;
            let mut cpu = vec![0u8; want.len()];
            layout.detile(&tiled, mip, slice, &mut cpu, row_bytes, row_bytes * m.height as usize).unwrap();
            assert_eq!(cpu, want, "{desc:?} mip={mip} slice={slice} cpu round-trip");

            let (params, lut) = layout.retile_params(mip, slice).unwrap();
            let lo = (params.base & !3) as usize;
            let hi = (params.base + params.src_len).min(tiled.len() as u64) as usize;
            let src_slice = &tiled[lo..hi];
            for tight in [false, true] {
                let row_pitch = if tight {
                    (params.width * params.element_bytes).next_multiple_of(4)
                } else {
                    (params.width * params.element_bytes).next_multiple_of(256)
                };
                let depth_pitch = row_pitch * params.height;
                let dst_va = if tight && (idx % 2 == 1) { 0x4004 } else { 0x4000 };
                let pass = build_detile_pass_desc(
                    &params,
                    0x2000,
                    dst_va,
                    0x8000,
                    (params.base - lo as u64) as u32,
                    row_pitch,
                    depth_pitch,
                );
                let mut gpu = vec![0xCCu8; depth_pitch as usize * depth as usize];
                simulate_detile_shader(&pass, src_slice, &lut, &mut gpu);
                for z in 0..depth as usize {
                    for y in 0..params.height as usize {
                        let g_at = z * depth_pitch as usize + y * row_pitch as usize;
                        let c_at = (z * params.height as usize + y) * row_bytes;
                        assert_eq!(
                            &gpu[g_at..g_at + row_bytes],
                            &cpu[c_at..c_at + row_bytes],
                            "{desc:?} mip={mip} slice={slice} tight={tight} z={z} y={y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn detile_dispatch_plan_matches_cpu_across_2d_array_bc_and_tails() {
        let swizzles = [Swizzle::LINEAR, Swizzle::SW_256B_S, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D];
        let formats = [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (8, 4), (16, 4)];
        for swizzle in swizzles {
            for (bpe, block) in formats {
                let d = Desc {
                    dimension: Dimension::Tex2d,
                    width: 73,
                    height: 51,
                    depth: 3,
                    mips: 7,
                    element_bytes: bpe,
                    block,
                    samples: 1,
                    swizzle,
                };
                verify_detile_parity(d);
            }
        }
    }

    #[test]
    fn detile_dispatch_plan_matches_cpu_across_3d_thin_thick_and_bc() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for (bpe, block) in [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (8, 4), (16, 4)] {
                let d = Desc {
                    dimension: Dimension::Tex3d,
                    width: 35,
                    height: 19,
                    depth: 13,
                    mips: 5,
                    element_bytes: bpe,
                    block,
                    samples: 1,
                    swizzle,
                };
                verify_detile_parity(d);
            }
        }
    }

    #[test]
    fn gpu_detile_eligibility_enforces_fallbacks_and_radv_3d_bc_guard() {
        let make = |dimension, element_bytes, block, swizzle| {
            Layout::new(&Desc {
                dimension,
                width: 64,
                height: 64,
                depth: if dimension == Dimension::Tex3d { 16 } else { 1 },
                mips: 1,
                element_bytes,
                block,
                samples: 1,
                swizzle,
            })
            .unwrap()
        };
        let bc7_2d = make(Dimension::Tex2d, 16, 4, Swizzle::SW_64KB_S);
        let bc7_3d = make(Dimension::Tex3d, 16, 4, Swizzle::SW_64KB_S);
        let rgba8_3d = make(Dimension::Tex3d, 4, 1, Swizzle::SW_64KB_S);
        let xor_2d = make(Dimension::Tex2d, 4, 1, Swizzle::SW_64KB_S_X);
        let big = MIN_GPU_DETILE_BYTES;

        assert_eq!(gpu_detile_eligibility(&bc7_2d, big, false, false, false, false, true), Ok(()));
        assert_eq!(gpu_detile_eligibility(&bc7_2d, big, false, false, false, true, true), Ok(()));
        assert_eq!(gpu_detile_eligibility(&bc7_3d, big, false, false, false, false, true), Ok(()));
        assert_eq!(
            gpu_detile_eligibility(&bc7_3d, big, false, false, false, true, true),
            Err(GpuDetileFallback::Radv3dBlockCompressed)
        );
        assert_eq!(gpu_detile_eligibility(&rgba8_3d, big, false, false, false, true, true), Ok(()));
        assert_eq!(
            gpu_detile_eligibility(&bc7_2d, MIN_GPU_DETILE_BYTES - 1, false, false, false, false, true),
            Err(GpuDetileFallback::BelowThreshold)
        );
        assert_eq!(
            gpu_detile_eligibility(&bc7_2d, big, true, false, false, false, true),
            Err(GpuDetileFallback::HashesRequired)
        );
        assert_eq!(
            gpu_detile_eligibility(&bc7_2d, big, false, true, false, false, true),
            Err(GpuDetileFallback::LoadedBytes)
        );
        assert_eq!(
            gpu_detile_eligibility(&bc7_2d, big, false, false, true, false, true),
            Err(GpuDetileFallback::CpuRead)
        );
        assert_eq!(
            gpu_detile_eligibility(&bc7_2d, big, false, false, false, false, false),
            Err(GpuDetileFallback::Disabled)
        );
        assert_eq!(
            gpu_detile_eligibility(&xor_2d, big, false, false, false, false, true),
            Err(GpuDetileFallback::UnaddressableLayout)
        );

        let mut bad_bpe = bc7_2d.clone();
        bad_bpe.desc.element_bytes = 3;
        assert_eq!(
            gpu_detile_eligibility(&bad_bpe, big, false, false, false, false, true),
            Err(GpuDetileFallback::UnsupportedElementBytes)
        );

        assert!(parse_gpu_detile_enabled(None));
        assert!(parse_gpu_detile_enabled(Some("1")));
        assert!(!parse_gpu_detile_enabled(Some("0")));
        assert!(!parse_gpu_detile_enabled(Some("false")));
        assert!(!parse_gpu_detile_enabled(Some("OFF")));
        assert!(!parse_gpu_detile_enabled(Some("no")));
    }

    #[test]
    fn shifted_layout_rebases_3d_depth_preserves_2d_array_and_guards_oob() {
        let make_key = |dimension: u32, width: u32, height: u32, depth_or_array: u16, mips: u16| {
            let mut desc = [0u32; 14];
            desc[0] = dimension;
            desc[4] = width;
            desc[6] = height;
            desc[7] = (u32::from(mips) << 16) | u32::from(depth_or_array);
            desc[8] = 28;
            desc[9] = 1;
            crate::resource::placed_desc_key(&desc)
        };

        let key_3d = make_key(4, 64, 32, 16, 6);
        let shifted_3d = shifted_layout(&key_3d, 2).expect("shifted 3d layout");
        let expected_3d = crate::resource::placed_layout(&crate::resource::placed_desc_from(&key_3d, 2, 6))
            .expect("expected 3d layout");
        assert_eq!(shifted_3d.desc.dimension, Dimension::Tex3d);
        assert_eq!(shifted_3d.desc.width, 16);
        assert_eq!(shifted_3d.desc.height, 8);
        assert_eq!(shifted_3d.desc.depth, 4);
        assert_eq!(shifted_3d.desc.mips, 4);
        assert_eq!(shifted_3d.size, expected_3d.size);
        assert_eq!(shifted_3d.slice_size, expected_3d.slice_size);
        assert_eq!(shifted_3d.mips.len(), expected_3d.mips.len());
        for (a, b) in shifted_3d.mips.iter().zip(expected_3d.mips.iter()) {
            assert_eq!(a.offset, b.offset);
            assert_eq!(a.width, b.width);
            assert_eq!(a.height, b.height);
            assert_eq!(a.depth, b.depth);
            assert_eq!(a.pitch, b.pitch);
            assert_eq!(a.rows, b.rows);
        }

        let shifted_3d_tail = shifted_layout(&key_3d, 5).expect("shifted 3d layout first=5");
        assert_eq!(shifted_3d_tail.desc.depth, 1);
        assert_eq!(shifted_3d_tail.desc.mips, 1);

        let key_3d_auto = make_key(4, 64, 32, 16, 0);
        let shifted_3d_auto = shifted_layout(&key_3d_auto, 2).expect("shifted 3d auto-mips layout");
        assert_eq!(shifted_3d_auto.desc.depth, 4);

        let key_2d_array = make_key(3, 64, 32, 6, 5);
        let shifted_2d = shifted_layout(&key_2d_array, 2).expect("shifted 2d array layout");
        assert_eq!(shifted_2d.desc.dimension, Dimension::Tex2d);
        assert_eq!(shifted_2d.desc.width, 16);
        assert_eq!(shifted_2d.desc.height, 8);
        assert_eq!(shifted_2d.slices, 6);
        assert_eq!(shifted_2d.desc.mips, 3);

        assert!(shifted_layout(&key_3d, 6).is_none());
        assert!(shifted_layout(&key_3d, 32).is_none());
        assert!(shifted_layout(&key_2d_array, 5).is_none());
    }
}
