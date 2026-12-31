use super::*;

/// `Gfx10Lib::ComputeSurfaceAddrFromCoordMacroTiled` for a thick mip, from hand-worked slab and mip offsets and the raw swizzle pattern rather than `Layout`'s own fields.
struct Expected {
    desc: Desc,
    block: [u32; 3],
    /// Bytes of one depth slab: `sliceSize * blockSlices`.
    slab: u64,
    slabs: u32,
    first_tail_mip: u32,
    /// `macroBlockOffset` and padded pitch in elements of each mip before the tail.
    mips: &'static [(u64, u32)],
}

fn check(e: &Expected) {
    let l = Layout::new(&e.desc).unwrap();
    assert!(l.thick);
    assert_eq!(l.block, e.block);
    assert_eq!((l.slice_size, l.slices), (e.slab, e.slabs));
    assert_eq!(l.size, e.slab * u64::from(e.slabs));
    assert_eq!(l.first_tail_mip, e.first_tail_mip);
    let block_log2 = e.desc.swizzle.block_log2().unwrap();
    let axes = pattern(2, e.desc.element_bytes.trailing_zeros(), block_log2).map(|bits| spread(&bits));
    let [bw, bh, bd] = e.block;
    let n = e.desc.element_bytes as usize;
    let mut owner = vec![false; l.size as usize / n];
    for (mip, m) in l.mips.iter().enumerate() {
        let (offset, pitch) = e.mips.get(mip).copied().unwrap_or((0, bw));
        let [tx, ty] = m.tail.map_or([0; 2], |t| [t.x, t.y]);
        assert_eq!(m.tail.is_some(), mip as u32 >= e.first_tail_mip);
        for z in 0..m.depth {
            for y in 0..m.height {
                for x in 0..m.width {
                    let block = u64::from(y / bh * (pitch / bw) + x / bw) << block_log2;
                    let inner = axes[0][((x + tx) % bw) as usize]
                        | axes[1][((y + ty) % bh) as usize]
                        | axes[2][(z % bd) as usize];
                    let want = u64::from(z / bd) * e.slab + offset + block + u64::from(inner);
                    let got = l.offset(mip as u32, x, y, z).unwrap();
                    assert_eq!(got, want, "mip {mip} ({x},{y},{z})");
                    let taken = std::mem::replace(&mut owner[got as usize / n], true);
                    assert!(!taken, "mip {mip} ({x},{y},{z}) overlaps another element");
                }
            }
        }
    }
    // CPU copies and the GPU parameters must follow the same addresses.
    verify_layout(e.desc, 0);
    check_retile_params(e.desc);
}

/// The texture a gfx1036 texture unit sampled: it reads mip 0 at 24576, not behind all of mip 1's slabs.
#[test]
fn thick_3d_bc5_4kb_matches_gfx1036_hardware() {
    let tex = Texture::new(&TextureDesc {
        dimension: Dimension::Tex3d,
        width: 68,
        height: 36,
        depth_or_array: 20,
        mips: 7,
        format: 83,
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    })
    .unwrap();
    assert_eq!(tex.size, 196_608);
    check(&Expected {
        desc: tex.planes[0].layout.desc,
        block: [4, 8, 8],
        slab: 65_536,
        slabs: 3,
        first_tail_mip: 3,
        mips: &[(24_576, 20), (12_288, 12), (4_096, 8)],
    });
}

#[test]
fn thick_3d_64kb_slabs_each_hold_the_whole_mip_chain() {
    check(&Expected {
        desc: desc(Dimension::Tex3d, [128, 128, 64], 8, 4, 1, Swizzle::SW_64KB_S),
        block: [32, 32, 16],
        slab: 1408 * 1024,
        slabs: 4,
        first_tail_mip: 3,
        mips: &[(384 * 1024, 128), (128 * 1024, 64), (64 * 1024, 32)],
    });
}

/// Depth does not keep a mip out of the tail: each slab has its own tail block.
#[test]
fn thick_3d_deep_mips_enter_the_tail_in_every_slab() {
    check(&Expected {
        desc: desc(Dimension::Tex3d, [16, 16, 64], 7, 4, 1, Swizzle::SW_64KB_S),
        block: [32, 32, 16],
        slab: 65_536,
        slabs: 4,
        first_tail_mip: 0,
        mips: &[],
    });
}

#[test]
fn thick_3d_single_mip_slabs_are_contiguous() {
    check(&Expected {
        desc: desc(Dimension::Tex3d, [35, 19, 19], 1, 4, 1, Swizzle::SW_64KB_S),
        block: [32, 32, 16],
        slab: 131_072,
        slabs: 2,
        first_tail_mip: 1,
        mips: &[(0, 64)],
    });
}
