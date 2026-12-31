use vesuvite_formats::texture::{Desc, Dimension, Layout, Swizzle};

use super::resources::invalid;
use super::types::*;

pub fn canonical_texel_u32(mip: u32, z: u32, y: u32, x: u32) -> u32 {
    0x4000_0000 | (mip << 24) | (z << 16) | (y << 8) | x
}

pub fn cube_sample_texel_f32(mip: u32, face: u32, y: u32, x: u32) -> f32 {
    let shift = 4u32.saturating_sub(mip);
    let tile_x = (x >> shift) & 3;
    let tile_y = (y >> shift) & 3;
    (1.0 + 64.0 * face as f32 + 16.0 * mip as f32 + 4.0 * tile_y as f32 + tile_x as f32) / 512.0
}

fn layout(spec: &ImageSpec) -> Result<Layout, Failure> {
    use ImageShape::*;
    let dimension = match spec.shape {
        Dim1D | Dim1DArray => Dimension::Tex1d,
        Dim2D | Dim2DArray | Cube => Dimension::Tex2d,
        Dim3D => Dimension::Tex3d,
    };
    let extent = spec.width.max(spec.height).max(if spec.shape == Dim3D {
        spec.depth_or_layers
    } else {
        1
    });
    if !(1..=8192).contains(&spec.depth_or_layers)
        || matches!(spec.shape, Dim1D | Dim2D) && spec.depth_or_layers != 1
        || spec.shape == Cube && (spec.width != spec.height || spec.depth_or_layers != 6)
        || spec.mips > u32::BITS - extent.leading_zeros()
    {
        return Err(invalid(format!(
            "invalid mip chain or layers for {:?}",
            spec.id
        )));
    }
    Layout::new(&Desc {
        dimension,
        width: spec.width,
        height: spec.height,
        depth: spec.depth_or_layers,
        mips: spec.mips,
        element_bytes: match spec.format {
            ImageFormat::R32Uint | ImageFormat::R32Sfloat | ImageFormat::D32Sfloat => 4,
            ImageFormat::R64Uint | ImageFormat::Rgba16Sfloat => 8,
            ImageFormat::Rgba32Sfloat | ImageFormat::Rgba32Uint => 16,
        },
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .map_err(|e| invalid(format!("linear layout for {:?}: {e:?}", spec.id)))
}

pub fn linear_image_byte_size(spec: &ImageSpec) -> Result<usize, Failure> {
    Ok(layout(spec)?.size as usize)
}

fn slices(layout: &Layout) -> u32 {
    if layout.desc.dimension == Dimension::Tex3d {
        1
    } else {
        layout.desc.depth
    }
}

fn tight_size(layout: &Layout) -> usize {
    layout
        .mips
        .iter()
        .map(|m| m.width as usize * m.height as usize * m.depth as usize)
        .sum::<usize>()
        * slices(layout) as usize
        * layout.desc.element_bytes as usize
}

pub(super) fn validate_texels(spec: &ImageSpec) -> Result<(), Failure> {
    check_size(spec, &layout(spec)?)
}

fn check_size(spec: &ImageSpec, layout: &Layout) -> Result<(), Failure> {
    let expected = tight_size(layout);
    if spec.canonical_texels.len() != expected {
        return Err(invalid(format!(
            "{:?}: expected {expected} canonical bytes, got {}",
            spec.id,
            spec.canonical_texels.len()
        )));
    }
    Ok(())
}

fn copy_mips(
    layout: &Layout,
    mut copy: impl FnMut(
        u32,
        u32,
        std::ops::Range<usize>,
        usize,
        usize,
    ) -> Result<(), vesuvite_formats::texture::Error>,
) -> Result<(), Failure> {
    let mut at = 0;
    for (level, mip) in layout.mips.iter().enumerate() {
        let row = mip.width as usize * layout.desc.element_bytes as usize;
        let plane = row * mip.height as usize;
        for slice in 0..slices(layout) {
            let end = at + plane * mip.depth as usize;
            copy(level as u32, slice, at..end, row, plane)
                .map_err(|e| invalid(format!("linear mip {level} slice {slice}: {e:?}")))?;
            at = end;
        }
    }
    Ok(())
}

pub fn pack_linear_image(spec: &ImageSpec) -> Result<Vec<u8>, Failure> {
    let layout = layout(spec)?;
    check_size(spec, &layout)?;
    let mut packed = vec![0; layout.size as usize];
    copy_mips(&layout, |m, s, range, row, plane| {
        layout.tile(&mut packed, m, s, &spec.canonical_texels[range], row, plane)
    })?;
    Ok(packed)
}

pub fn unpack_linear_image(spec: &ImageSpec, raw_bytes: &[u8]) -> Result<Vec<u8>, Failure> {
    let layout = layout(spec)?;
    if raw_bytes.len() < layout.size as usize {
        return Err(invalid(format!("short linear readback for {:?}", spec.id)));
    }
    let mut tight = vec![0; tight_size(&layout)];
    copy_mips(&layout, |m, s, range, row, plane| {
        layout.detile(raw_bytes, m, s, &mut tight[range], row, plane)
    })?;
    Ok(tight)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ImageShape::*;

    #[test]
    fn mip_major_texels_land_at_smallest_first_offsets_in_each_slice() {
        for (shape, height, layers) in [
            (Dim1D, 1, 1),
            (Dim2D, 5, 1),
            (Dim3D, 5, 5),
            (Cube, 65, 6),
            (Dim1DArray, 1, 3),
            (Dim2DArray, 5, 3),
        ] {
            let mut spec = ImageSpec {
                id: ImageId(0),
                name: String::new(),
                shape,
                format: ImageFormat::R32Uint,
                width: 65,
                height,
                depth_or_layers: layers,
                mips: 3,
                storage: false,
                canonical_texels: Vec::new(),
                readback: true,
            };
            let mut offsets = Vec::new();
            let rows = [height, height.div_ceil(2), height.div_ceil(4)];
            let slice_size = (2 * rows[0] + rows[1] + rows[2]) * 256;
            for mip in 0..3 {
                let depth = if shape == Dim3D {
                    (layers >> mip).max(1)
                } else {
                    layers
                };
                let start = [(rows[1] + rows[2]) * 256, rows[2] * 256, 0][mip as usize];
                for z in 0..depth {
                    for y in 0..(height >> mip).max(1) {
                        for x in 0..(65 >> mip) {
                            let texel = canonical_texel_u32(mip, z, y, x).to_le_bytes();
                            spec.canonical_texels.extend_from_slice(&texel);
                            let offset = z * slice_size
                                + start
                                + y * if mip == 0 { 512 } else { 256 }
                                + x * 4;
                            offsets.push((offset as usize, texel));
                        }
                    }
                }
            }
            let raw = pack_linear_image(&spec).unwrap();
            assert_eq!(raw.len(), (layers * slice_size) as usize);
            assert_eq!(raw.len(), linear_image_byte_size(&spec).unwrap());
            for (at, texel) in offsets {
                assert_eq!(raw[at..at + 4], texel, "{shape:?} at {at}");
            }
            assert_eq!(
                unpack_linear_image(&spec, &raw).unwrap(),
                spec.canonical_texels
            );
            assert!(unpack_linear_image(&spec, &raw[1..]).is_err());
            spec.canonical_texels.pop();
            assert!(pack_linear_image(&spec).is_err());
        }
    }

    #[test]
    fn texel_patterns_distinguish_mips_slices_and_tiles() {
        assert_eq!(canonical_texel_u32(2, 3, 4, 5), 0x4203_0405);
        assert_eq!(cube_sample_texel_f32(2, 5, 8, 4), 362.0 / 512.0);
        for mip in 0..3 {
            let w = 64u32 >> mip;
            for (x, y) in [(0, w - 1), (w / 4, w / 2), (w - 1, w / 4)] {
                assert_ne!(
                    cube_sample_texel_f32(mip, 0, y, x).to_bits(),
                    cube_sample_texel_f32(mip, 0, x, y).to_bits()
                );
            }
        }
    }
}
