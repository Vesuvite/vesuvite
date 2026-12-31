use crate::format::DxgiFormat;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Block {
    pub bytes: u32,
    pub dim: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HostAspects {
    Color,
    Depth,
    DepthStencil,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PlaneEncoding {
    Same,
    Depth32Float,
    Depth24Unorm,
    Depth16Unorm,
    Stencil8,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GuestPlane {
    pub block: Block,
    pub copy_format: DxgiFormat,
    pub encoding: PlaneEncoding,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FormatGeometry {
    pub element: Option<Block>,
    pub texel_buffer_stride: u32,
    pub guest_planes: u8,
    pub guest_plane: [Option<GuestPlane>; 2],
}

const fn blk(bytes: u32, dim: u32) -> Block {
    Block { bytes, dim }
}

const fn element_block(fmt: DxgiFormat) -> Option<Block> {
    match fmt.0 {
        1..=4 => Some(blk(16, 1)),
        5..=8 => Some(blk(12, 1)),
        9..=22 => Some(blk(8, 1)),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => Some(blk(4, 1)),
        118..=120 => Some(blk(3, 1)),
        48..=59 | 68 | 69 | 85 | 86 | 115 => Some(blk(2, 1)),
        60..=65 | 190 => Some(blk(1, 1)),
        70..=72 | 79..=81 => Some(blk(8, 4)),
        73..=78 | 82..=84 | 94..=99 => Some(blk(16, 4)),
        _ => None,
    }
}

const fn texel_buffer_stride(fmt: DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 | 67..=69 | 87..=93 | 116..=117 | 189 | 191 => 4,
        48..=59 | 85..=86 | 115 => 2,
        60..=65 | 190 => 1,
        _ => 4,
    }
}

pub const fn format_geometry(fmt: DxgiFormat) -> FormatGeometry {
    let element = element_block(fmt);
    let stride = texel_buffer_stride(fmt);
    match fmt.0 {
        19..=22 => FormatGeometry {
            element,
            texel_buffer_stride: stride,
            guest_planes: 2,
            guest_plane: [
                Some(GuestPlane {
                    block: blk(4, 1),
                    copy_format: DxgiFormat::R32_TYPELESS,
                    encoding: PlaneEncoding::Depth32Float,
                }),
                Some(GuestPlane {
                    block: blk(1, 1),
                    copy_format: DxgiFormat::R8_TYPELESS,
                    encoding: PlaneEncoding::Stencil8,
                }),
            ],
        },
        44..=47 => FormatGeometry {
            element,
            texel_buffer_stride: stride,
            guest_planes: 2,
            guest_plane: [
                Some(GuestPlane {
                    block: blk(4, 1),
                    copy_format: DxgiFormat::R32_TYPELESS,
                    encoding: PlaneEncoding::Depth24Unorm,
                }),
                Some(GuestPlane {
                    block: blk(1, 1),
                    copy_format: DxgiFormat::R8_TYPELESS,
                    encoding: PlaneEncoding::Stencil8,
                }),
            ],
        },
        118..=120 => FormatGeometry {
            element,
            texel_buffer_stride: stride,
            guest_planes: 2,
            guest_plane: [
                Some(GuestPlane {
                    block: blk(2, 1),
                    copy_format: DxgiFormat::R16_TYPELESS,
                    encoding: PlaneEncoding::Depth16Unorm,
                }),
                Some(GuestPlane {
                    block: blk(1, 1),
                    copy_format: DxgiFormat::R8_TYPELESS,
                    encoding: PlaneEncoding::Stencil8,
                }),
            ],
        },
        191 => FormatGeometry {
            element,
            texel_buffer_stride: stride,
            guest_planes: 1,
            guest_plane: [
                Some(GuestPlane {
                    block: blk(4, 1),
                    copy_format: DxgiFormat(191),
                    encoding: PlaneEncoding::Same,
                }),
                None,
            ],
        },
        _ => {
            let plane0 = match element {
                Some(block) => Some(GuestPlane {
                    block,
                    copy_format: fmt,
                    encoding: PlaneEncoding::Same,
                }),
                None => None,
            };
            FormatGeometry {
                element,
                texel_buffer_stride: stride,
                guest_planes: 1,
                guest_plane: [plane0, None],
            }
        }
    }
}

pub const fn host_aspects(fmt: DxgiFormat, depth_usage: bool) -> HostAspects {
    match fmt.0 {
        19..=22 | 44..=47 | 118..=120 | 191 => HostAspects::DepthStencil,
        40 | 55 => HostAspects::Depth,
        39 | 53 if depth_usage => HostAspects::Depth,
        _ => HostAspects::Color,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn b(bytes: u32, dim: u32) -> Option<Block> {
        Some(Block { bytes, dim })
    }

    #[test]
    fn golden_element_256() {
        let mut expected: [Option<Block>; 256] = [None; 256];
        for i in 1..=4 {
            expected[i] = b(16, 1);
        }
        for i in 5..=8 {
            expected[i] = b(12, 1);
        }
        for i in 9..=22 {
            expected[i] = b(8, 1);
        }
        for i in 23..=47 {
            expected[i] = b(4, 1);
        }
        for i in 48..=59 {
            expected[i] = b(2, 1);
        }
        for i in 60..=65 {
            expected[i] = b(1, 1);
        }
        expected[67] = b(4, 1);
        expected[68] = b(2, 1);
        expected[69] = b(2, 1);
        for i in 70..=72 {
            expected[i] = b(8, 4);
        }
        for i in 73..=78 {
            expected[i] = b(16, 4);
        }
        for i in 79..=81 {
            expected[i] = b(8, 4);
        }
        for i in 82..=84 {
            expected[i] = b(16, 4);
        }
        expected[85] = b(2, 1);
        expected[86] = b(2, 1);
        for i in 87..=93 {
            expected[i] = b(4, 1);
        }
        for i in 94..=99 {
            expected[i] = b(16, 4);
        }
        expected[115] = b(2, 1);
        expected[116] = b(4, 1);
        expected[117] = b(4, 1);
        expected[118] = b(3, 1);
        expected[119] = b(3, 1);
        expected[120] = b(3, 1);
        expected[189] = b(4, 1);
        expected[190] = b(1, 1);
        expected[191] = b(4, 1);

        for (i, &want) in expected.iter().enumerate() {
            assert_eq!(format_geometry(DxgiFormat(i as u32)).element, want, "dxgi {i}");
        }
        assert_eq!(format_geometry(DxgiFormat(256)).element, None);
        assert_eq!(format_geometry(DxgiFormat(u32::MAX)).element, None);
    }

    #[test]
    fn golden_texel_buffer_stride_256() {
        let mut expected = [4u32; 256];
        for i in 1..=4 {
            expected[i] = 16;
        }
        for i in 5..=8 {
            expected[i] = 12;
        }
        for i in 9..=22 {
            expected[i] = 8;
        }
        for i in 48..=59 {
            expected[i] = 2;
        }
        for i in 60..=65 {
            expected[i] = 1;
        }
        expected[85] = 2;
        expected[86] = 2;
        expected[115] = 2;
        expected[190] = 1;

        for (i, &want) in expected.iter().enumerate() {
            assert_eq!(
                format_geometry(DxgiFormat(i as u32)).texel_buffer_stride,
                want,
                "dxgi {i}"
            );
        }
        assert_eq!(format_geometry(DxgiFormat(68)).texel_buffer_stride, 4);
        assert_eq!(format_geometry(DxgiFormat(69)).texel_buffer_stride, 4);
        assert_eq!(format_geometry(DxgiFormat(118)).texel_buffer_stride, 4);
        assert_eq!(format_geometry(DxgiFormat(71)).texel_buffer_stride, 4);
        assert_eq!(format_geometry(DxgiFormat(0)).texel_buffer_stride, 4);
        assert_eq!(format_geometry(DxgiFormat(256)).texel_buffer_stride, 4);
        assert_eq!(format_geometry(DxgiFormat(u32::MAX)).texel_buffer_stride, 4);
    }

    #[test]
    fn golden_host_aspects_256x2() {
        for depth_usage in [false, true] {
            for i in 0..256u32 {
                let want = match i {
                    19..=22 | 44..=47 | 118..=120 | 191 => HostAspects::DepthStencil,
                    40 | 55 => HostAspects::Depth,
                    39 | 53 if depth_usage => HostAspects::Depth,
                    _ => HostAspects::Color,
                };
                assert_eq!(
                    host_aspects(DxgiFormat(i), depth_usage),
                    want,
                    "dxgi {i} depth_usage={depth_usage}"
                );
            }
            assert_eq!(host_aspects(DxgiFormat(256), depth_usage), HostAspects::Color);
            assert_eq!(host_aspects(DxgiFormat(u32::MAX), depth_usage), HostAspects::Color);
        }
    }

    #[test]
    fn golden_planar_guest_planes() {
        for i in 19..=22 {
            let g = format_geometry(DxgiFormat(i));
            assert_eq!(g.guest_planes, 2, "dxgi {i}");
            assert_eq!(
                g.guest_plane[0],
                Some(GuestPlane {
                    block: Block { bytes: 4, dim: 1 },
                    copy_format: DxgiFormat::R32_TYPELESS,
                    encoding: PlaneEncoding::Depth32Float,
                }),
                "dxgi {i} p0"
            );
            assert_eq!(
                g.guest_plane[1],
                Some(GuestPlane {
                    block: Block { bytes: 1, dim: 1 },
                    copy_format: DxgiFormat::R8_TYPELESS,
                    encoding: PlaneEncoding::Stencil8,
                }),
                "dxgi {i} p1"
            );
        }
        for i in 44..=47 {
            let g = format_geometry(DxgiFormat(i));
            assert_eq!(g.guest_planes, 2, "dxgi {i}");
            assert_eq!(
                g.guest_plane[0],
                Some(GuestPlane {
                    block: Block { bytes: 4, dim: 1 },
                    copy_format: DxgiFormat::R32_TYPELESS,
                    encoding: PlaneEncoding::Depth24Unorm,
                }),
                "dxgi {i} p0"
            );
            assert_eq!(
                g.guest_plane[1],
                Some(GuestPlane {
                    block: Block { bytes: 1, dim: 1 },
                    copy_format: DxgiFormat::R8_TYPELESS,
                    encoding: PlaneEncoding::Stencil8,
                }),
                "dxgi {i} p1"
            );
        }
        for i in 118..=120 {
            let g = format_geometry(DxgiFormat(i));
            assert_eq!(g.guest_planes, 2, "dxgi {i}");
            assert_eq!(
                g.guest_plane[0],
                Some(GuestPlane {
                    block: Block { bytes: 2, dim: 1 },
                    copy_format: DxgiFormat::R16_TYPELESS,
                    encoding: PlaneEncoding::Depth16Unorm,
                }),
                "dxgi {i} p0"
            );
            assert_eq!(
                g.guest_plane[1],
                Some(GuestPlane {
                    block: Block { bytes: 1, dim: 1 },
                    copy_format: DxgiFormat::R8_TYPELESS,
                    encoding: PlaneEncoding::Stencil8,
                }),
                "dxgi {i} p1"
            );
        }
        let g191 = format_geometry(DxgiFormat(191));
        assert_eq!(g191.guest_planes, 1);
        assert_eq!(
            g191.guest_plane,
            [
                Some(GuestPlane {
                    block: Block { bytes: 4, dim: 1 },
                    copy_format: DxgiFormat(191),
                    encoding: PlaneEncoding::Same,
                }),
                None,
            ]
        );
        let g_rgba = format_geometry(DxgiFormat::R8G8B8A8_UNORM);
        assert_eq!(g_rgba.guest_planes, 1);
        assert_eq!(
            g_rgba.guest_plane,
            [
                Some(GuestPlane {
                    block: Block { bytes: 4, dim: 1 },
                    copy_format: DxgiFormat::R8G8B8A8_UNORM,
                    encoding: PlaneEncoding::Same,
                }),
                None,
            ]
        );
        let g_bc7 = format_geometry(DxgiFormat::BC7_UNORM);
        assert_eq!(g_bc7.guest_planes, 1);
        assert_eq!(
            g_bc7.guest_plane,
            [
                Some(GuestPlane {
                    block: Block { bytes: 16, dim: 4 },
                    copy_format: DxgiFormat::BC7_UNORM,
                    encoding: PlaneEncoding::Same,
                }),
                None,
            ]
        );
        let g_unk = format_geometry(DxgiFormat::UNKNOWN);
        assert_eq!(g_unk.guest_planes, 1);
        assert_eq!(g_unk.guest_plane, [None, None]);
    }

    #[test]
    fn is_depth_dxgi_parity() {
        for i in 0..=512u32 {
            let fmt = DxgiFormat(i);
            assert_eq!(
                host_aspects(fmt, false) != HostAspects::Color,
                crate::identity::is_depth_dxgi(fmt),
                "dxgi {i}"
            );
        }
        assert_eq!(
            host_aspects(DxgiFormat(u32::MAX), false) != HostAspects::Color,
            crate::identity::is_depth_dxgi(DxgiFormat(u32::MAX))
        );
    }
}
