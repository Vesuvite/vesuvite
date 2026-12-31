use crate::barrier::SubresourceRange;
use crate::desc::ResourceDesc;
use crate::format_geometry::{HostAspects, format_geometry, host_aspects};

const DIM_TEXTURE3D: u32 = 4;
const FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;

pub const fn effective_mip_levels(desc: &ResourceDesc) -> u32 {
    if desc.mip_levels > 0 {
        return desc.mip_levels as u32;
    }
    let w = desc.width;
    let h = desc.height as u64;
    let d = if desc.dimension == DIM_TEXTURE3D {
        desc.depth_or_array_size as u64
    } else {
        1
    };
    let mut max_dim = if w > h { w } else { h };
    if d > max_dim {
        max_dim = d;
    }
    if max_dim < 1 {
        max_dim = 1;
    }
    u64::BITS - max_dim.leading_zeros()
}

pub const fn subresource_range(sub: [u32; 6]) -> SubresourceRange {
    SubresourceRange {
        index_or_first_mip_level: sub[0],
        num_mip_levels: sub[1],
        first_array_slice: sub[2],
        num_array_slices: sub[3],
        first_plane: sub[4],
        num_planes: sub[5],
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImageShape {
    pub mips: u32,
    pub layers: u32,
    pub guest_planes: u32,
    pub host_aspects: HostAspects,
    pub split_ds_layouts: bool,
}

impl ImageShape {
    pub const fn of(desc: &ResourceDesc, split_ds_layouts: bool) -> ImageShape {
        let mips = effective_mip_levels(desc);
        let layers = if desc.dimension == DIM_TEXTURE3D || desc.depth_or_array_size == 0 {
            1
        } else {
            desc.depth_or_array_size as u32
        };
        let geom = format_geometry(desc.format);
        let aspects = host_aspects(desc.format, (desc.flags & FLAG_ALLOW_DEPTH_STENCIL) != 0);
        ImageShape {
            mips,
            layers,
            guest_planes: geom.guest_planes as u32,
            host_aspects: aspects,
            split_ds_layouts,
        }
    }

    pub const fn subresources(&self) -> u32 {
        let mips = if self.mips == 0 { 1 } else { self.mips };
        let layers = if self.layers == 0 { 1 } else { self.layers };
        let planes = if self.guest_planes == 0 { 1 } else { self.guest_planes };
        mips.saturating_mul(layers).saturating_mul(planes)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AspectSel {
    All,
    Depth,
    Stencil,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Range32 {
    pub start: u32,
    pub end: u32,
}

impl Range32 {
    pub const fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ResolvedRange {
    pub mips: Range32,
    pub layers: Range32,
    pub guest_planes: Range32,
    pub aspects: AspectSel,
}

const fn clamp_span(first: u32, count: u32, limit: u32, zero_means_remaining: bool) -> Range32 {
    let lim = if limit == 0 { 1 } else { limit };
    let max_start = lim - 1;
    let start = if first > max_start { max_start } else { first };
    let remaining = lim - start;
    let len = if (zero_means_remaining && count == 0) || count == u32::MAX {
        remaining
    } else if count == 0 {
        1
    } else if count > remaining {
        remaining
    } else {
        count
    };
    Range32 {
        start,
        end: start + len,
    }
}

const fn resolve_planes(shape: &ImageShape, first_plane: u32, num_planes: u32) -> (Range32, AspectSel) {
    let planes = if shape.guest_planes == 0 {
        1
    } else {
        shape.guest_planes
    };
    match shape.host_aspects {
        HostAspects::Color | HostAspects::Depth => (Range32 { start: 0, end: 1 }, AspectSel::All),
        HostAspects::DepthStencil => {
            if planes == 2 && num_planes == 1 && shape.split_ds_layouts {
                if first_plane == 0 {
                    (Range32 { start: 0, end: 1 }, AspectSel::Depth)
                } else {
                    (Range32 { start: 1, end: 2 }, AspectSel::Stencil)
                }
            } else {
                (Range32 { start: 0, end: planes }, AspectSel::All)
            }
        }
    }
}

impl ResolvedRange {
    pub const fn whole(shape: &ImageShape) -> ResolvedRange {
        let mips = if shape.mips == 0 { 1 } else { shape.mips };
        let layers = if shape.layers == 0 { 1 } else { shape.layers };
        let planes = match shape.host_aspects {
            HostAspects::Color | HostAspects::Depth => 1,
            HostAspects::DepthStencil => {
                if shape.guest_planes == 0 {
                    1
                } else {
                    shape.guest_planes
                }
            }
        };
        ResolvedRange {
            mips: Range32 { start: 0, end: mips },
            layers: Range32 { start: 0, end: layers },
            guest_planes: Range32 { start: 0, end: planes },
            aspects: AspectSel::All,
        }
    }

    pub const fn resolve(sub: &SubresourceRange, shape: &ImageShape) -> ResolvedRange {
        let mips = if shape.mips == 0 { 1 } else { shape.mips };
        let layers = if shape.layers == 0 { 1 } else { shape.layers };
        if sub.num_mip_levels == 0 {
            let idx = sub.index_or_first_mip_level;
            if idx == u32::MAX {
                return Self::whole(shape);
            }
            let per_plane = mips.saturating_mul(layers);
            let plane = idx / per_plane;
            let rem = idx % per_plane;
            let raw_layer = rem / mips;
            let layer = if raw_layer >= layers { layers - 1 } else { raw_layer };
            let mip = rem % mips;
            let (guest_planes, aspects) = resolve_planes(shape, plane, 1);
            return ResolvedRange {
                mips: Range32 {
                    start: mip,
                    end: mip + 1,
                },
                layers: Range32 {
                    start: layer,
                    end: layer + 1,
                },
                guest_planes,
                aspects,
            };
        }
        let mip_range = clamp_span(sub.index_or_first_mip_level, sub.num_mip_levels, mips, false);
        let layer_range = clamp_span(sub.first_array_slice, sub.num_array_slices, layers, true);
        let (guest_planes, aspects) = resolve_planes(shape, sub.first_plane, sub.num_planes);
        ResolvedRange {
            mips: mip_range,
            layers: layer_range,
            guest_planes,
            aspects,
        }
    }

    pub const fn resolve_raw(sub: [u32; 6], shape: &ImageShape) -> ResolvedRange {
        let range = subresource_range(sub);
        Self::resolve(&range, shape)
    }

    pub fn indices(&self, shape: &ImageShape) -> impl Iterator<Item = u32> {
        let mips = shape.mips.max(1);
        let layers = shape.layers.max(1);
        let per_plane = mips.saturating_mul(layers);
        let plane_range = self.guest_planes.start..self.guest_planes.end;
        let layer_range = self.layers.start..self.layers.end;
        let mip_range = self.mips.start..self.mips.end;
        plane_range.flat_map(move |plane| {
            let p_off = plane.saturating_mul(per_plane);
            let mip_range = mip_range.clone();
            layer_range.clone().flat_map(move |layer| {
                let base = p_off.saturating_add(layer.saturating_mul(mips));
                mip_range.clone().map(move |mip| base.saturating_add(mip))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::DxgiFormat;

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn tex_desc(dim: u32, w: u64, h: u32, d: u16, mips: u16, fmt: DxgiFormat, flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: dim,
            width: w,
            height: h,
            depth_or_array_size: d,
            mip_levels: mips,
            format: fmt,
            flags,
            ..ResourceDesc::default()
        }
    }

    fn r(start: u32, end: u32) -> Range32 {
        Range32 { start, end }
    }

    #[test]
    fn effective_mip_levels_and_image_shape() {
        let d2d_auto = tex_desc(3, 256, 128, 6, 0, DxgiFormat::R8G8B8A8_UNORM, 0);
        assert_eq!(effective_mip_levels(&d2d_auto), 9);
        let s2d = ImageShape::of(&d2d_auto, true);
        assert_eq!(
            s2d,
            ImageShape {
                mips: 9,
                layers: 6,
                guest_planes: 1,
                host_aspects: HostAspects::Color,
                split_ds_layouts: true,
            }
        );
        assert_eq!(s2d.subresources(), 54);

        let d3d_auto = tex_desc(4, 16, 32, 64, 0, DxgiFormat::R16G16B16A16_FLOAT, 0);
        assert_eq!(effective_mip_levels(&d3d_auto), 7);
        let s3d = ImageShape::of(&d3d_auto, false);
        assert_eq!(s3d.mips, 7);
        assert_eq!(s3d.layers, 1);
        assert_eq!(s3d.subresources(), 7);

        let d_ds = tex_desc(3, 64, 64, 2, 3, DxgiFormat::D32_FLOAT_S8X24_UINT, FLAG_ALLOW_DEPTH_STENCIL);
        let s_ds = ImageShape::of(&d_ds, true);
        assert_eq!(s_ds.guest_planes, 2);
        assert_eq!(s_ds.host_aspects, HostAspects::DepthStencil);
        assert_eq!(s_ds.subresources(), 12);

        let d_191 = tex_desc(3, 64, 64, 2, 3, DxgiFormat(191), FLAG_ALLOW_DEPTH_STENCIL);
        let s_191 = ImageShape::of(&d_191, true);
        assert_eq!(s_191.guest_planes, 1);
        assert_eq!(s_191.host_aspects, HostAspects::DepthStencil);
        assert_eq!(s_191.subresources(), 6);

        let d_typeless_depth = tex_desc(3, 32, 32, 1, 1, DxgiFormat::R32_TYPELESS, FLAG_ALLOW_DEPTH_STENCIL);
        assert_eq!(ImageShape::of(&d_typeless_depth, false).host_aspects, HostAspects::Depth);
        let d_typeless_color = tex_desc(3, 32, 32, 1, 1, DxgiFormat::R32_TYPELESS, 0);
        assert_eq!(ImageShape::of(&d_typeless_color, false).host_aspects, HostAspects::Color);

        let d_zero = tex_desc(3, 0, 0, 0, 0, DxgiFormat::R8_UNORM, 0);
        assert_eq!(effective_mip_levels(&d_zero), 1);
        assert_eq!(ImageShape::of(&d_zero, false).layers, 1);
    }

    #[test]
    fn resolve_never_empty_never_overflows() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let dim_pool = [0u32, 1, 2, 3, 4, 8, 16, 64, u32::MAX - 1, u32::MAX];
        let val_pool = [0u32, 1, 2, 3, 4, 5, 10, 100, u32::MAX - 1, u32::MAX];
        let aspects_pool = [HostAspects::Color, HostAspects::Depth, HostAspects::DepthStencil];

        for _ in 0..20_000 {
            let host_aspects = aspects_pool[(xorshift(&mut rng) % 3) as usize];
            let guest_planes = match host_aspects {
                HostAspects::DepthStencil => 1 + (xorshift(&mut rng) % 2) as u32,
                _ => 1,
            };
            let shape = ImageShape {
                mips: dim_pool[(xorshift(&mut rng) % dim_pool.len() as u64) as usize],
                layers: dim_pool[(xorshift(&mut rng) % dim_pool.len() as u64) as usize],
                guest_planes,
                host_aspects,
                split_ds_layouts: (xorshift(&mut rng) & 1) != 0,
            };
            let pick = |rng: &mut u64| -> u32 {
                if xorshift(rng) % 3 == 0 {
                    xorshift(rng) as u32
                } else {
                    val_pool[(xorshift(rng) % val_pool.len() as u64) as usize]
                }
            };
            let sub = SubresourceRange {
                index_or_first_mip_level: pick(&mut rng),
                num_mip_levels: pick(&mut rng),
                first_array_slice: pick(&mut rng),
                num_array_slices: pick(&mut rng),
                first_plane: pick(&mut rng),
                num_planes: pick(&mut rng),
            };
            let res = ResolvedRange::resolve(&sub, &shape);
            let eff_mips = shape.mips.max(1);
            let eff_layers = shape.layers.max(1);
            let eff_planes = match shape.host_aspects {
                HostAspects::Color | HostAspects::Depth => 1,
                HostAspects::DepthStencil => shape.guest_planes.max(1),
            };
            assert!(!res.mips.is_empty());
            assert!(res.mips.end <= eff_mips);
            assert!(!res.layers.is_empty());
            assert!(res.layers.end <= eff_layers);
            assert!(!res.guest_planes.is_empty());
            assert!(res.guest_planes.end <= eff_planes);
            if !shape.split_ds_layouts
                || shape.host_aspects != HostAspects::DepthStencil
                || shape.guest_planes != 2
            {
                assert_eq!(res.aspects, AspectSel::All);
            }
            if shape.subresources() <= 1024 {
                let idxs: Vec<u32> = res.indices(&shape).collect();
                assert!(!idxs.is_empty());
                for w in idxs.windows(2) {
                    assert!(w[0] < w[1]);
                }
                assert!(*idxs.last().unwrap() < shape.subresources());
            }
        }
    }

    #[test]
    fn resolve_matches_vk_emission_golden() {
        let color = ImageShape {
            mips: 4,
            layers: 3,
            guest_planes: 1,
            host_aspects: HostAspects::Color,
            split_ds_layouts: true,
        };
        let depth = ImageShape {
            mips: 4,
            layers: 2,
            guest_planes: 1,
            host_aspects: HostAspects::Depth,
            split_ds_layouts: true,
        };
        let ds_split = ImageShape {
            mips: 4,
            layers: 3,
            guest_planes: 2,
            host_aspects: HostAspects::DepthStencil,
            split_ds_layouts: true,
        };
        let ds_nosplit = ImageShape {
            split_ds_layouts: false,
            ..ds_split
        };
        let fmt191_split = ImageShape {
            mips: 4,
            layers: 3,
            guest_planes: 1,
            host_aspects: HostAspects::DepthStencil,
            split_ds_layouts: true,
        };
        let fmt191_nosplit = ImageShape {
            split_ds_layouts: false,
            ..fmt191_split
        };

        let cases: &[(&str, ImageShape, [u32; 6], ResolvedRange)] = &[
            (
                "color whole MAX",
                color,
                [u32::MAX, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 4), layers: r(0, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color flat 0",
                color,
                [0, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 1), layers: r(0, 1), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color flat mip 3 layer 0",
                color,
                [3, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(3, 4), layers: r(0, 1), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color flat mip 1 layer 2",
                color,
                [9, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(2, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color flat oob wraps plane stays All",
                color,
                [14, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(2, 3), layers: r(0, 1), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color box exact",
                color,
                [1, 2, 1, 2, 0, 1],
                ResolvedRange { mips: r(1, 3), layers: r(1, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color box mips MAX",
                color,
                [2, u32::MAX, 1, 1, 0, 1],
                ResolvedRange { mips: r(2, 4), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color box layers 0 means remaining",
                color,
                [0, 1, 1, 0, 0, 1],
                ResolvedRange { mips: r(0, 1), layers: r(1, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color box layers MAX means remaining",
                color,
                [0, 1, 2, u32::MAX, 0, 1],
                ResolvedRange { mips: r(0, 1), layers: r(2, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color box clamps excess mips and layers",
                color,
                [2, 99, 1, 99, 0, 1],
                ResolvedRange { mips: r(2, 4), layers: r(1, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color box oob start clamps to last",
                color,
                [10, 2, 10, 2, 0, 1],
                ResolvedRange { mips: r(3, 4), layers: r(2, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "color box oob start MAX count clamps to last",
                color,
                [10, u32::MAX, 10, u32::MAX, 0, 0],
                ResolvedRange { mips: r(3, 4), layers: r(2, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "depth whole MAX",
                depth,
                [u32::MAX, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 4), layers: r(0, 2), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "depth flat idx",
                depth,
                [5, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "depth box ignores plane 1",
                depth,
                [1, 2, 0, 1, 1, 1],
                ResolvedRange { mips: r(1, 3), layers: r(0, 1), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "ds_split whole MAX",
                ds_split,
                [u32::MAX, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 4), layers: r(0, 3), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_split flat plane 0 -> Depth",
                ds_split,
                [5, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::Depth },
            ),
            (
                "ds_split flat plane 1 -> Stencil",
                ds_split,
                [17, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(1, 2), guest_planes: r(1, 2), aspects: AspectSel::Stencil },
            ),
            (
                "ds_split flat plane >=2 -> Stencil",
                ds_split,
                [25, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(0, 1), guest_planes: r(1, 2), aspects: AspectSel::Stencil },
            ),
            (
                "ds_split box plane 0 count 1 -> Depth",
                ds_split,
                [0, 2, 1, 1, 0, 1],
                ResolvedRange { mips: r(0, 2), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::Depth },
            ),
            (
                "ds_split box plane 1 count 1 -> Stencil",
                ds_split,
                [0, 2, 1, 1, 1, 1],
                ResolvedRange { mips: r(0, 2), layers: r(1, 2), guest_planes: r(1, 2), aspects: AspectSel::Stencil },
            ),
            (
                "ds_split box plane 0 count 0 -> All",
                ds_split,
                [0, 2, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 2), layers: r(0, 3), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_split box plane 1 count 0 -> All",
                ds_split,
                [0, 2, 0, 0, 1, 0],
                ResolvedRange { mips: r(0, 2), layers: r(0, 3), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_split box plane 0 count 2 -> All",
                ds_split,
                [0, 2, 0, 1, 0, 2],
                ResolvedRange { mips: r(0, 2), layers: r(0, 1), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_split box plane 0 count MAX -> All",
                ds_split,
                [1, u32::MAX, 0, u32::MAX, 0, u32::MAX],
                ResolvedRange { mips: r(1, 4), layers: r(0, 3), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_split box plane 2 count 1 -> Stencil",
                ds_split,
                [0, 1, 0, 1, 2, 1],
                ResolvedRange { mips: r(0, 1), layers: r(0, 1), guest_planes: r(1, 2), aspects: AspectSel::Stencil },
            ),
            (
                "ds_nosplit whole MAX",
                ds_nosplit,
                [u32::MAX, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 4), layers: r(0, 3), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_nosplit flat plane 0 -> All (intended diff)",
                ds_nosplit,
                [5, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(1, 2), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_nosplit flat plane 1 -> All (intended diff)",
                ds_nosplit,
                [17, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(1, 2), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_nosplit box plane 0 count 1 -> All (intended diff)",
                ds_nosplit,
                [0, 2, 1, 1, 0, 1],
                ResolvedRange { mips: r(0, 2), layers: r(1, 2), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_nosplit box plane 1 count 1 -> All (intended diff)",
                ds_nosplit,
                [0, 2, 1, 1, 1, 1],
                ResolvedRange { mips: r(0, 2), layers: r(1, 2), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "ds_nosplit box plane 0 count 2 -> All",
                ds_nosplit,
                [0, 4, 0, 3, 0, 2],
                ResolvedRange { mips: r(0, 4), layers: r(0, 3), guest_planes: r(0, 2), aspects: AspectSel::All },
            ),
            (
                "191_split whole MAX -> All",
                fmt191_split,
                [u32::MAX, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 4), layers: r(0, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "191_split flat 0 -> All (intended diff)",
                fmt191_split,
                [0, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 1), layers: r(0, 1), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "191_split flat 5 -> All (intended diff)",
                fmt191_split,
                [5, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "191_split box plane 0 count 1 -> All (intended diff)",
                fmt191_split,
                [1, 2, 1, 1, 0, 1],
                ResolvedRange { mips: r(1, 3), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "191_split box plane 1 count 1 -> All (intended diff)",
                fmt191_split,
                [1, 2, 1, 1, 1, 1],
                ResolvedRange { mips: r(1, 3), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "191_nosplit flat 5 -> All",
                fmt191_nosplit,
                [5, 0, 0, 0, 0, 0],
                ResolvedRange { mips: r(1, 2), layers: r(1, 2), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "191_nosplit box all -> All",
                fmt191_nosplit,
                [0, u32::MAX, 0, 0, 0, 0],
                ResolvedRange { mips: r(0, 4), layers: r(0, 3), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
            (
                "single mip single layer whole",
                ImageShape {
                    mips: 1,
                    layers: 1,
                    guest_planes: 1,
                    host_aspects: HostAspects::Color,
                    split_ds_layouts: false,
                },
                [0, 1, 0, 1, 0, 1],
                ResolvedRange { mips: r(0, 1), layers: r(0, 1), guest_planes: r(0, 1), aspects: AspectSel::All },
            ),
        ];

        for &(name, shape, raw, want) in cases {
            let sub = subresource_range(raw);
            assert_eq!(ResolvedRange::resolve(&sub, &shape), want, "{name}");
            assert_eq!(ResolvedRange::resolve_raw(raw, &shape), want, "{name} raw");
        }

        let ds_whole: Vec<u32> = ResolvedRange::whole(&ds_split).indices(&ds_split).collect();
        assert_eq!(ds_whole, (0..24).collect::<Vec<u32>>());
        let ds_split_p1: Vec<u32> = ResolvedRange::resolve_raw([17, 0, 0, 0, 0, 0], &ds_split)
            .indices(&ds_split)
            .collect();
        assert_eq!(ds_split_p1, vec![17]);
        let ds_nosplit_p1: Vec<u32> = ResolvedRange::resolve_raw([17, 0, 0, 0, 0, 0], &ds_nosplit)
            .indices(&ds_nosplit)
            .collect();
        assert_eq!(ds_nosplit_p1, vec![5, 17]);
    }
}
