#[allow(unused_imports)]
use super::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(super) format: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(lcm_u64(256, element));
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

pub(super) const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

fn abi_desc(desc: &ResourceDesc) -> vesuvite_gpu_abi::ResourceDesc {
    vesuvite_gpu_abi::ResourceDesc {
        dimension: desc.dimension,
        alignment: desc.alignment,
        width: desc.width,
        height: desc.height,
        depth_or_array_size: desc.depth_or_array_size,
        mip_levels: desc.mip_levels,
        format: vesuvite_gpu_abi::DxgiFormat(desc.format),
        sample_desc: vesuvite_gpu_abi::SampleDesc {
            count: desc.sample_count,
            quality: desc.sample_quality,
        },
        layout: desc.layout,
        flags: desc.flags,
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd_u64(a, b)) * b
}

#[cfg(test)]
pub(super) fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    subresource_with_element(desc, index).map(|(fp, rows, row_size, _)| (fp, rows, row_size))
}

/// One subresource's upload-buffer footprint (at offset 0), row count, row byte size, and element byte size.
fn subresource_with_element(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width, 1));
    }
    let abi = abi_desc(desc);
    let shape = vesuvite_gpu_abi::ImageShape::of(&abi, false);
    let per_plane = shape.mips.checked_mul(shape.layers)?;
    let plane = index / per_plane;
    if plane >= shape.guest_planes {
        return None;
    }
    let rem = index % per_plane;
    let mip = rem % shape.mips;
    let geom = vesuvite_gpu_abi::format_geometry(abi.format);
    let gp = (*geom.guest_plane.get(plane as usize)?)?;
    let element = u64::from(gp.block.bytes);
    let block = u64::from(gp.block.dim);
    let width = desc
        .width
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .next_multiple_of(block);
    let height = u64::from(desc.height)
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        u32::from(desc.depth_or_array_size)
            .checked_shr(mip)
            .unwrap_or(0)
            .max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let pitch_align = lcm_u64(PITCH, element);
    let footprint = PlacedFootprint {
        offset: 0,
        format: gp.copy_format.0,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_align)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size, element))
}

/// Device method: where each subresource goes in an upload buffer, rows
/// 256-byte and subresources 512-byte aligned, as on PC. Unknown sizes give
/// the documented all-ones values.
pub(crate) extern "win64" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| first.checked_add(i).and_then(|idx| subresource_with_element(d, idx)));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size, element)) => {
                let placement_align = lcm_u64(PLACEMENT, element);
                footprint.offset = end.next_multiple_of(placement_align);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "win64" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    pub(super) desc: ResourceDesc,
    pub(super) mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    pub(super) offset: u64,
    pub(super) alignment: u64,
    pub(super) size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "win64" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
pub(super) fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::trace!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex_desc(
        dimension: u32,
        width: u64,
        height: u32,
        depth_or_array_size: u16,
        mip_levels: u16,
        format: u32,
    ) -> ResourceDesc {
        ResourceDesc {
            dimension,
            alignment: 0,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    fn call_footprints(
        desc: &ResourceDesc,
        first: u32,
        count: u32,
        base: u64,
    ) -> (Vec<PlacedFootprint>, Vec<u32>, Vec<u64>, u64) {
        let mut layouts = vec![NO_FOOTPRINT; count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut row_sizes = vec![0u64; count as usize];
        let mut total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            desc,
            first,
            count,
            base,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            row_sizes.as_mut_ptr(),
            &mut total,
        );
        (layouts, rows, row_sizes, total)
    }

    #[test]
    fn t4a_5a_guest_planar_footprints_golden() {
        let expected_d32_or_d24: [(u64, u32, u32, u32, u32, u32, u32, u64); 12] = [
            (0, 39, 37, 19, 1, 256, 19, 148),
            (5120, 39, 18, 9, 1, 256, 9, 72),
            (7680, 39, 9, 4, 1, 256, 4, 36),
            (8704, 39, 37, 19, 1, 256, 19, 148),
            (13824, 39, 18, 9, 1, 256, 9, 72),
            (16384, 39, 9, 4, 1, 256, 4, 36),
            (17408, 60, 37, 19, 1, 256, 19, 37),
            (22528, 60, 18, 9, 1, 256, 9, 18),
            (25088, 60, 9, 4, 1, 256, 4, 9),
            (26112, 60, 37, 19, 1, 256, 19, 37),
            (31232, 60, 18, 9, 1, 256, 9, 18),
            (33792, 60, 9, 4, 1, 256, 4, 9),
        ];
        for fmt in (19..=22).chain(44..=47) {
            let desc = tex_desc(3, 37, 19, 2, 3, fmt);
            let (layouts, rows, row_sizes, total) = call_footprints(&desc, 0, 12, 0);
            assert_eq!(total, 34569, "fmt {fmt} total");
            for (i, &(offset, copy_fmt, width, height, depth, row_pitch, want_rows, want_row_size))
                in expected_d32_or_d24.iter().enumerate()
            {
                assert_eq!(
                    layouts[i],
                    PlacedFootprint {
                        offset,
                        format: copy_fmt,
                        width,
                        height,
                        depth,
                        row_pitch,
                    },
                    "fmt {fmt} sub {i}"
                );
                assert_eq!(rows[i], want_rows, "fmt {fmt} sub {i} rows");
                assert_eq!(row_sizes[i], want_row_size, "fmt {fmt} sub {i} row_size");
            }
            assert_eq!(subresource(&desc, 12), None, "fmt {fmt} oob");
        }

        let expected_d16: [(u64, u32, u32, u32, u32, u32, u32, u64); 12] = [
            (0, 53, 37, 19, 1, 256, 19, 74),
            (5120, 53, 18, 9, 1, 256, 9, 36),
            (7680, 53, 9, 4, 1, 256, 4, 18),
            (8704, 53, 37, 19, 1, 256, 19, 74),
            (13824, 53, 18, 9, 1, 256, 9, 36),
            (16384, 53, 9, 4, 1, 256, 4, 18),
            (17408, 60, 37, 19, 1, 256, 19, 37),
            (22528, 60, 18, 9, 1, 256, 9, 18),
            (25088, 60, 9, 4, 1, 256, 4, 9),
            (26112, 60, 37, 19, 1, 256, 19, 37),
            (31232, 60, 18, 9, 1, 256, 9, 18),
            (33792, 60, 9, 4, 1, 256, 4, 9),
        ];
        for fmt in 118..=120 {
            let desc = tex_desc(3, 37, 19, 2, 3, fmt);
            let (layouts, rows, row_sizes, total) = call_footprints(&desc, 0, 12, 0);
            assert_eq!(total, 34569, "fmt {fmt} total");
            for (i, &(offset, copy_fmt, width, height, depth, row_pitch, want_rows, want_row_size))
                in expected_d16.iter().enumerate()
            {
                assert_eq!(
                    layouts[i],
                    PlacedFootprint {
                        offset,
                        format: copy_fmt,
                        width,
                        height,
                        depth,
                        row_pitch,
                    },
                    "fmt {fmt} sub {i}"
                );
                assert_eq!(rows[i], want_rows, "fmt {fmt} sub {i} rows");
                assert_eq!(row_sizes[i], want_row_size, "fmt {fmt} sub {i} row_size");
            }
            assert_eq!(subresource(&desc, 12), None, "fmt {fmt} oob");
        }

        let wide_d32 = tex_desc(3, 100, 2, 1, 1, 20);
        let (layouts, rows, row_sizes, total) = call_footprints(&wide_d32, 0, 2, 0);
        assert_eq!(
            layouts[0],
            PlacedFootprint { offset: 0, format: 39, width: 100, height: 2, depth: 1, row_pitch: 512 }
        );
        assert_eq!(
            layouts[1],
            PlacedFootprint { offset: 1024, format: 60, width: 100, height: 2, depth: 1, row_pitch: 256 }
        );
        assert_eq!(rows, vec![2, 2]);
        assert_eq!(row_sizes, vec![400, 100]);
        assert_eq!(total, 1380);

        let wide_d16 = tex_desc(3, 100, 2, 1, 1, 119);
        let (layouts, rows, row_sizes, total) = call_footprints(&wide_d16, 0, 2, 0);
        assert_eq!(
            layouts[0],
            PlacedFootprint { offset: 0, format: 53, width: 100, height: 2, depth: 1, row_pitch: 256 }
        );
        assert_eq!(
            layouts[1],
            PlacedFootprint { offset: 512, format: 60, width: 100, height: 2, depth: 1, row_pitch: 256 }
        );
        assert_eq!(rows, vec![2, 2]);
        assert_eq!(row_sizes, vec![200, 100]);
        assert_eq!(total, 868);
    }

    #[test]
    fn non_planar_and_oob_footprints() {
        let rgba = tex_desc(3, 37, 19, 2, 3, 28);
        let (layouts, rows, row_sizes, total) = call_footprints(&rgba, 0, 6, 0);
        assert_eq!(total, 17188);
        assert_eq!(
            layouts[0],
            PlacedFootprint { offset: 0, format: 28, width: 37, height: 19, depth: 1, row_pitch: 256 }
        );
        assert_eq!(
            layouts[5],
            PlacedFootprint { offset: 16384, format: 28, width: 9, height: 4, depth: 1, row_pitch: 256 }
        );
        assert_eq!(rows, vec![19, 9, 4, 19, 9, 4]);
        assert_eq!(row_sizes, vec![148, 72, 36, 148, 72, 36]);
        assert_eq!(subresource(&rgba, 6), None);

        let bc1 = tex_desc(3, 37, 19, 1, 3, 71);
        let (layouts, rows, row_sizes, total) = call_footprints(&bc1, 0, 3, 0);
        assert_eq!(
            layouts,
            vec![
                PlacedFootprint { offset: 0, format: 71, width: 40, height: 20, depth: 1, row_pitch: 256 },
                PlacedFootprint { offset: 1536, format: 71, width: 20, height: 12, depth: 1, row_pitch: 256 },
                PlacedFootprint { offset: 2560, format: 71, width: 12, height: 4, depth: 1, row_pitch: 256 },
            ]
        );
        assert_eq!(rows, vec![5, 3, 1]);
        assert_eq!(row_sizes, vec![80, 40, 24]);
        assert_eq!(total, 2584);
        assert_eq!(subresource(&bc1, 3), None);

        let bc7 = tex_desc(3, 100, 20, 1, 1, 98);
        let (layouts, rows, row_sizes, total) = call_footprints(&bc7, 0, 1, 0);
        assert_eq!(
            layouts[0],
            PlacedFootprint { offset: 0, format: 98, width: 100, height: 20, depth: 1, row_pitch: 512 }
        );
        assert_eq!(rows, vec![5]);
        assert_eq!(row_sizes, vec![400]);
        assert_eq!(total, 2448);

        let f191 = tex_desc(3, 37, 19, 2, 3, 191);
        let (layouts, rows, row_sizes, total) = call_footprints(&f191, 0, 6, 0);
        assert_eq!(total, 17188);
        assert_eq!(
            layouts[0],
            PlacedFootprint { offset: 0, format: 191, width: 37, height: 19, depth: 1, row_pitch: 256 }
        );
        assert_eq!(rows, vec![19, 9, 4, 19, 9, 4]);
        assert_eq!(row_sizes, vec![148, 72, 36, 148, 72, 36]);
        assert_eq!(subresource(&f191, 6), None);

        let f190 = tex_desc(3, 37, 19, 1, 1, 190);
        let (layouts, rows, row_sizes, total) = call_footprints(&f190, 0, 1, 0);
        assert_eq!(
            layouts[0],
            PlacedFootprint { offset: 0, format: 190, width: 37, height: 19, depth: 1, row_pitch: 256 }
        );
        assert_eq!(rows, vec![19]);
        assert_eq!(row_sizes, vec![37]);
        assert_eq!(total, 4645);
        assert_eq!(subresource(&f190, 1), None);

        let tex3d = tex_desc(TEXTURE_3D, 16, 8, 4, 0, 28);
        let (layouts, rows, row_sizes, total) = call_footprints(&tex3d, 0, 5, 0);
        assert_eq!(
            layouts,
            vec![
                PlacedFootprint { offset: 0, format: 28, width: 16, height: 8, depth: 4, row_pitch: 256 },
                PlacedFootprint { offset: 8192, format: 28, width: 8, height: 4, depth: 2, row_pitch: 256 },
                PlacedFootprint { offset: 10240, format: 28, width: 4, height: 2, depth: 1, row_pitch: 256 },
                PlacedFootprint { offset: 10752, format: 28, width: 2, height: 1, depth: 1, row_pitch: 256 },
                PlacedFootprint { offset: 11264, format: 28, width: 1, height: 1, depth: 1, row_pitch: 256 },
            ]
        );
        assert_eq!(rows, vec![8, 4, 2, 1, 1]);
        assert_eq!(row_sizes, vec![64, 32, 16, 8, 4]);
        assert_eq!(total, 11268);
        assert_eq!(subresource(&tex3d, 5), None);

        let (layouts, rows, row_sizes, total) = call_footprints(&rgba, 6, 1, 0);
        assert_eq!(layouts, vec![NO_FOOTPRINT]);
        assert_eq!(rows, vec![u32::MAX]);
        assert_eq!(row_sizes, vec![u64::MAX]);
        assert_eq!(total, u64::MAX);

        let unk = tex_desc(3, 16, 16, 1, 1, 0);
        assert_eq!(subresource(&unk, 0), None);
    }

    #[test]
    fn r32g32b32_12byte_pitch_and_placement_alignment() {
        for fmt in 5..=8 {
            let desc = tex_desc(3, 16, 4, 1, 2, fmt);
            let (layouts, rows, row_sizes, total) = call_footprints(&desc, 0, 2, 0);
            assert_eq!(layouts[0].row_pitch, 768, "fmt {fmt} mip 0 pitch");
            assert_eq!(layouts[0].row_pitch % 256, 0);
            assert_eq!(layouts[0].row_pitch % 12, 0);
            assert_eq!(layouts[0].offset, 0);
            assert_eq!(layouts[1].row_pitch, 768, "fmt {fmt} mip 1 pitch");
            assert_eq!(layouts[1].row_pitch % 256, 0);
            assert_eq!(layouts[1].row_pitch % 12, 0);
            assert_eq!(layouts[1].offset, 3072, "fmt {fmt} mip 1 offset");
            assert_eq!(layouts[1].offset % 512, 0);
            assert_eq!(layouts[1].offset % 12, 0);
            assert_eq!(rows, vec![4, 2]);
            assert_eq!(row_sizes, vec![192, 96]);
            assert_eq!(total, 3936);

            let (nz_layouts, _, _, nz_total) = call_footprints(&desc, 0, 1, 512);
            assert_eq!(nz_layouts[0].offset, 1536, "fmt {fmt} base=512 must align to lcm(512, 12)");
            assert_eq!(nz_layouts[0].offset % 512, 0);
            assert_eq!(nz_layouts[0].offset % 12, 0);
            assert_eq!(nz_total, 1536 + 768 * 3 + 192 - 512);

            let one_row = tex_desc(3, 16, 1, 2, 1, fmt);
            let (s0, _, _, b0) = call_footprints(&one_row, 0, 1, 0);
            assert_eq!(s0[0].offset, 0);
            assert_eq!(s0[0].row_pitch, 768);
            let next_base = b0.next_multiple_of(512);
            let (s1, _, _, _) = call_footprints(&one_row, 1, 1, next_base);
            assert_eq!(s1[0].offset, 1536);
            assert_eq!(s1[0].offset % 512, 0);
            assert_eq!(s1[0].offset % 12, 0);
        }
    }
}
