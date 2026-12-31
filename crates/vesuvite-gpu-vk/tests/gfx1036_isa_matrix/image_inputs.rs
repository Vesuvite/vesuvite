use super::buffer::invalid;
use super::inputs::{MAX_LANES, pack_f16};
use super::linear_image::{canonical_texel_u32, cube_sample_texel_f32};
use super::types::*;

pub(super) fn sampler(id: SamplerId, variant: VariantId, compare: bool) -> SamplerSpec {
    let linear_filter = variant == VariantId::Directed && !compare;
    let mut words = if linear_filter {
        SAMPLER_LINEAR_POINT_CLAMP
    } else {
        SAMPLER_POINT_POINT_CLAMP
    };
    if compare {
        let func = if variant == VariantId::Directed { 3 } else { 1 };
        words[0] |= func << 12;
    }
    SamplerSpec {
        id,
        words,
        is_ps: false,
        linear_filter,
        compare,
    }
}

pub(super) fn fixture(
    id: CaseId,
    image: ImageId,
    name: &str,
    dim: u8,
    dmask: u8,
    d16: bool,
) -> Result<ImageSpec, Failure> {
    use ImageFormat::*;
    use ImageShape::*;
    let shape = match dim {
        0 => Dim1D,
        1 => Dim2D,
        2 => Dim3D,
        3 => Cube,
        4 => Dim1DArray,
        5 => Dim2DArray,
        _ => return Err(invalid(id, format!("unexpected image dimension {dim}"))),
    };
    let atomic = name.starts_with("image_atomic_");
    let storage = atomic || name.starts_with("image_store");
    let sampled = name.starts_with("image_sample") || name.starts_with("image_gather4");
    let format = if name == "image_atomic_umax" && dmask == 3 {
        R64Uint
    } else if atomic {
        R32Uint
    } else if name.contains("_c_") {
        D32Sfloat
    } else if sampled || name == "image_get_resinfo" {
        if dmask == 1 || name == "image_get_resinfo" {
            R32Sfloat
        } else {
            Rgba32Sfloat
        }
    } else if d16 {
        Rgba16Sfloat
    } else if dmask == 1 {
        R32Uint
    } else {
        Rgba32Uint
    };
    let (width, height, depth_or_layers) = match shape {
        Dim1D => (64, 1, 1),
        Dim1DArray => (64, 1, 4),
        Dim2D if storage => (8, 8, 1),
        Dim2D => (16, 16, 1),
        Dim2DArray | Dim3D if storage => (4, 4, 4),
        Dim2DArray | Dim3D => (16, 16, 4),
        Cube => (32, 32, 6),
    };
    let mips = if name == "image_sample_l" && shape == Dim2D && dmask == 1 {
        if id.variant == VariantId::Directed {
            3
        } else {
            1
        }
    } else if name.ends_with("_mip")
        || name == "image_get_resinfo"
        || name.starts_with("image_gather4_l_")
        || name == "image_gather4_l"
        || name == "image_sample_l"
    {
        2
    } else {
        1
    };
    let mut spec = ImageSpec {
        id: image,
        name: name.to_owned(),
        shape,
        format,
        width,
        height,
        depth_or_layers,
        mips,
        storage,
        readback: storage,
        canonical_texels: Vec::new(),
    };
    for mip in 0..mips {
        let [w, h, depth] = extent(&spec, mip);
        for z in 0..depth {
            for y in 0..h {
                for x in 0..w {
                    let word = canonical_texel_u32(mip, z, y, x);
                    let bytes = &mut spec.canonical_texels;
                    match format {
                        R32Uint => bytes.extend(word.to_le_bytes()),
                        R64Uint => {
                            bytes.extend(word.to_le_bytes());
                            bytes.extend((0x1010_0000 | y << 8 | x).to_le_bytes());
                        }
                        Rgba32Uint => {
                            for c in 0..4u32 {
                                bytes.extend((word ^ (c << 28)).to_le_bytes());
                            }
                        }
                        Rgba16Sfloat => {
                            for c in 0..4u16 {
                                let half = 0x3000 + c * 0x400 + (x + 16 * y + 256 * z) as u16;
                                bytes.extend(half.to_le_bytes());
                            }
                        }
                        D32Sfloat | R32Sfloat | Rgba32Sfloat => {
                            let t = if shape == Cube {
                                cube_sample_texel_f32(mip, z, y, x)
                            } else {
                                (x + 16 * y + 256 * z + 1024 * mip) as f32 / 256.0
                            };
                            let channels = if format == Rgba32Sfloat { 4 } else { 1 };
                            for c in 0..channels {
                                let value = if format == D32Sfloat {
                                    t / depth as f32
                                } else {
                                    t + 8.0 * c as f32
                                };
                                bytes.extend(value.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(spec)
}

fn extent(image: &ImageSpec, mip: u32) -> [u32; 3] {
    let depth = if image.shape == ImageShape::Dim3D {
        (image.depth_or_layers >> mip).max(1)
    } else {
        image.depth_or_layers
    };
    [
        (image.width >> mip).max(1),
        (image.height >> mip).max(1),
        depth,
    ]
}

fn position(spec: &ImageSpec, lane: u32, mip: u32, directed: bool) -> [u32; 3] {
    let [w, h, d] = extent(spec, mip);
    let z = if spec.storage {
        lane / (w * h)
    } else {
        (lane / 4) % d
    };
    let xyz = [lane % w, (lane / w) % h, z];
    if directed {
        [w - 1 - xyz[0], h - 1 - xyz[1], d - 1 - xyz[2]]
    } else {
        xyz
    }
}

// These dyadic sample coordinates are all zero or exactly representable normal binary16 numbers.
fn exact_half(x: f32) -> u16 {
    if x == 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    assert!((0x3880_0000..=0x477f_e000).contains(&bits) && bits & 0x1fff == 0);
    ((bits - 0x3800_0000) >> 13) as u16
}

fn lane_address(spec: &ImageSpec, lane: u32, directed: bool, a16: bool, unorm: bool) -> Vec<u32> {
    use ImageShape::*;
    let name = spec.name.as_str();
    let sampled = name.starts_with("image_sample") || name.starts_with("image_gather4");
    let mip = if directed {
        if spec.mips > 2 { 1 } else { spec.mips - 1 }
    } else {
        0
    };
    if name == "image_get_resinfo" {
        return vec![mip];
    }
    let mut words = Vec::new();
    if name.ends_with("_o") {
        words.push(if directed { 0x013f } else { 0x3f01 });
    }
    if name.contains("_c_") {
        let depth = spec.depth_or_layers;
        let z = (lane / 16) % depth;
        let x = 4 + lane % 4;
        let y = 5 + (lane / 4) % 4;
        let reference = (x + 16 * y + 256 * z) as f32 / (256 * depth) as f32;
        let delta = [-1.0f32, 0.0, 1.0, 0.0][(lane % 4) as usize] / 4096.0;
        words.push((reference + delta).to_bits());
    }
    let [x, y, z] = position(spec, lane, mip, directed);
    let mut coords = if sampled {
        let fx = (lane % 4) as f32;
        let fy = (lane / 4 % 4) as f32;
        let scale = if directed && !name.contains("_c_") {
            0.25
        } else {
            1.0
        };
        let u = (4.5 + fx * scale) / if unorm { 1.0 } else { 16.0 };
        let v = (5.5 + fy * scale) / if unorm { 1.0 } else { 16.0 };
        let layer = ((lane / 16) % spec.depth_or_layers) as f32;
        let values = match spec.shape {
            Dim1D => vec![u],
            Dim2D => vec![u, v],
            Dim3D => vec![u, v, (layer + 0.5) / spec.depth_or_layers as f32],
            Cube => vec![1.0 + u, 1.0 + v, (lane % 6) as f32],
            Dim1DArray => vec![u, layer],
            Dim2DArray => vec![u, v, layer],
        };
        values.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    } else {
        match spec.shape {
            Dim1D => vec![x],
            Dim2D => vec![x, y],
            Dim1DArray => vec![x, z],
            Dim3D | Dim2DArray | Cube => vec![x, y, z],
        }
    };
    if name.ends_with("_mip") {
        coords.push(mip);
    } else if name.trim_end_matches("_o").ends_with("_l") {
        coords.push((mip as f32).to_bits());
    }
    if a16 {
        let half = |x: u32| {
            if sampled {
                exact_half(f32::from_bits(x))
            } else {
                x as u16
            }
        };
        words.extend(
            coords
                .chunks(2)
                .map(|p| pack_f16(half(p[0]), p.get(1).copied().map_or(0, half))),
        );
    } else {
        words.extend(coords);
    }
    words
}

pub(super) fn address_columns(
    spec: &ImageSpec,
    variant: VariantId,
    a16: bool,
    unorm: bool,
) -> Vec<[u32; MAX_LANES]> {
    let rows: [_; MAX_LANES] = std::array::from_fn(|lane| {
        lane_address(
            spec,
            lane as u32,
            variant == VariantId::Directed,
            a16,
            unorm,
        )
    });
    (0..rows[0].len())
        .map(|j| std::array::from_fn(|lane| rows[lane][j]))
        .collect()
}

pub(super) fn write_column(spec: &ImageSpec, variant: VariantId, word: u8) -> [u32; MAX_LANES] {
    std::array::from_fn(|i| {
        let lane = i as u32;
        let [x, y, z] = position(spec, lane, 0, variant == VariantId::Directed);
        let current = canonical_texel_u32(0, z, y, x);
        match spec.name.as_str() {
            "image_atomic_cmpswap" if word == 1 => current ^ (lane & 1),
            "image_atomic_add" => 0x81 + lane,
            "image_atomic_or" => 0x0800_0000 | lane,
            "image_atomic_umin" => 0x1234_0000 + lane,
            "image_atomic_umax" if word == 1 => 0x2020_0000 + lane,
            "image_atomic_umax" => 0x8100_0000 + lane,
            _ => 0xa500_0000 | (u32::from(word) << 16) | lane,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::super::linear_image::{pack_linear_image, unpack_linear_image};
    use super::*;
    use std::collections::BTreeSet;

    const ID: CaseId = CaseId {
        cell: CellId(0),
        guest: Wave::W32,
        variant: VariantId::Directed,
    };

    #[test]
    fn analytical_linear_fixture_and_packed_coordinates_are_exact() {
        let frozen = frozen_vectors().sampler;
        let frozen_bytes: Vec<u8> = frozen
            .texels
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let base_id = CaseId {
            variant: VariantId::Baseline,
            ..ID
        };
        let base_spec = fixture(base_id, ImageId(0), "image_sample_l", 1, 1, false).unwrap();
        assert_eq!(base_spec.format, ImageFormat::R32Sfloat);
        assert_eq!(base_spec.mips, 1);
        assert_eq!(base_spec.canonical_texels, frozen_bytes);
        let base_addr = address_columns(&base_spec, base_id.variant, false, false);
        let base_packed = address_columns(&base_spec, base_id.variant, true, false);
        assert_eq!((base_addr.len(), base_packed.len()), (3, 2));
        for i in 0..64 {
            let [u, v] = frozen.uv((i % 4) as f32, (i / 4 % 4) as f32);
            assert_eq!(
                [base_addr[0][i], base_addr[1][i], base_addr[2][i]],
                [u.to_bits(), v.to_bits(), 0]
            );
            assert_eq!(base_packed[1][i], 0);
        }

        let dir_spec = fixture(ID, ImageId(0), "image_sample_l", 1, 1, false).unwrap();
        assert_eq!(dir_spec.format, ImageFormat::R32Sfloat);
        assert_eq!(dir_spec.mips, 3);
        assert_eq!(dir_spec.canonical_texels.len(), (256 + 64 + 16) * 4);
        assert_eq!(&dir_spec.canonical_texels[..1024], frozen_bytes.as_slice());
        assert_eq!(
            unpack_linear_image(&dir_spec, &pack_linear_image(&dir_spec).unwrap()).unwrap(),
            dir_spec.canonical_texels
        );
        let mip_values = |start: usize, count: usize| -> BTreeSet<u32> {
            dir_spec.canonical_texels[start..start + count * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mip0 = mip_values(0, 256);
        let mip1 = mip_values(256 * 4, 64);
        let mip2 = mip_values((256 + 64) * 4, 16);
        assert!(mip0.is_disjoint(&mip1));
        assert!(mip1.is_disjoint(&mip2));
        assert!(mip0.is_disjoint(&mip2));

        let addr = address_columns(&dir_spec, ID.variant, false, false);
        let packed = address_columns(&dir_spec, ID.variant, true, false);
        assert_eq!((addr.len(), packed.len()), (3, 2));
        for i in 0..64 {
            let [u, v] = frozen.uv((i % 4) as f32 / 4.0, (i / 4 % 4) as f32 / 4.0);
            assert_eq!(
                [addr[0][i], addr[1][i], addr[2][i]],
                [u.to_bits(), v.to_bits(), 1.0f32.to_bits()]
            );
            assert_eq!(
                packed[0][i],
                pack_f16(
                    0x3480 + (i % 4) as u16 * 64,
                    0x3580 + (i / 4 % 4) as u16 * 64
                )
            );
            assert_eq!(packed[1][i], pack_f16(0x3c00, 0));
        }
    }

    #[test]
    fn storage_texels_are_in_bounds_unique_and_round_trip_in_linear_layout() {
        for (dim, name, mask) in [
            (0, "image_store", 15),
            (1, "image_atomic_umax", 3),
            (2, "image_atomic_cmpswap", 3),
            (5, "image_store", 15),
        ] {
            let spec = fixture(ID, ImageId(0), name, dim, mask, false).unwrap();
            assert_eq!(
                unpack_linear_image(&spec, &pack_linear_image(&spec).unwrap()).unwrap(),
                spec.canonical_texels
            );
            for variant in [VariantId::Baseline, VariantId::Directed] {
                let addr = address_columns(&spec, variant, false, true);
                let touched: BTreeSet<_> = (0..64)
                    .map(|lane| {
                        let mut index = 0;
                        for (axis, limit) in addr.iter().zip(extent(&spec, 0)) {
                            assert!(axis[lane] < limit);
                            index = index * limit + axis[lane];
                        }
                        index
                    })
                    .collect();
                assert_eq!(touched.len(), 64);
            }
        }
    }
}
