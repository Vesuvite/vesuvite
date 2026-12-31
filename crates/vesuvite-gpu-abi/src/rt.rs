use crate::format::DxgiFormat;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum AccelStructLevel {
    TopLevel = 0,
    BottomLevel = 1,
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct AccelStructBuildFlags(pub u32);
const _: () = assert!(size_of::<AccelStructBuildFlags>() == 4);

impl AccelStructBuildFlags {
    pub const NONE: Self = Self(0);
    pub const ALLOW_UPDATE: Self = Self(1 << 0);
    pub const ALLOW_COMPACTION: Self = Self(1 << 1);
    pub const PREFER_FAST_TRACE: Self = Self(1 << 2);
    pub const PREFER_FAST_BUILD: Self = Self(1 << 3);
    pub const MINIMIZE_MEMORY: Self = Self(1 << 4);
    pub const PERFORM_UPDATE: Self = Self(1 << 5);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn canonical_build_flags(flags: u32) -> Self {
        let mut out = 0u32;
        if (flags & Self::ALLOW_UPDATE.0) != 0 {
            out |= Self::ALLOW_UPDATE.0;
        }
        if (flags & Self::ALLOW_COMPACTION.0) != 0 {
            out |= Self::ALLOW_COMPACTION.0;
        }
        let minimize_memory = (flags & Self::MINIMIZE_MEMORY.0) != 0;
        if minimize_memory {
            out |= Self::MINIMIZE_MEMORY.0;
        }
        let want_fast_trace = (flags & Self::PREFER_FAST_TRACE.0) != 0;
        let want_fast_build = (flags & Self::PREFER_FAST_BUILD.0) != 0;
        if want_fast_trace {
            out |= Self::PREFER_FAST_TRACE.0;
        } else if want_fast_build {
            out |= Self::PREFER_FAST_BUILD.0;
        } else if !minimize_memory {
            out |= Self::PREFER_FAST_TRACE.0;
        }
        Self(out)
    }
}

pub const RT_GEOMETRY_FLAGS_MASK: u32 = 0x3;

pub const fn canonical_rt_geometry_flags(flags: u32) -> u32 {
    flags & RT_GEOMETRY_FLAGS_MASK
}

pub const fn canonical_rt_vertex_format(format: DxgiFormat) -> DxgiFormat {
    match format.0 {
        1 | 2 | 5 | 6 => DxgiFormat::R32G32B32_FLOAT,
        9 | 10 => DxgiFormat::R16G16B16A16_FLOAT,
        15 | 16 => DxgiFormat::R32G32_FLOAT,
        23 | 24 | 89 | 101 | 117 => DxgiFormat::R10G10B10A2_UNORM,
        27 | 28 | 100 => DxgiFormat::R8G8B8A8_UNORM,
        33 | 34 => DxgiFormat::R16G16_FLOAT,
        39 => DxgiFormat::R32_UINT,
        48 | 49 => DxgiFormat::R8G8_UNORM,
        53 | 56 => DxgiFormat::R16_UNORM,
        60 | 61 => DxgiFormat::R8_UNORM,
        87 | 88 | 90 | 92 => DxgiFormat::B8G8R8A8_UNORM,
        91 | 93 => DxgiFormat::B8G8R8A8_UNORM_SRGB,
        102 => DxgiFormat::R16G16B16A16_UNORM,
        116 => DxgiFormat::R11G11B10_FLOAT,
        _ => format,
    }
}

pub const fn canonical_rt_index_format(format: DxgiFormat, index_count: u32) -> DxgiFormat {
    if index_count == 0 {
        return DxgiFormat::UNKNOWN;
    }
    if format.0 == DxgiFormat::R16_UINT.0 {
        DxgiFormat::R16_UINT
    } else if format.0 == DxgiFormat::R32_UINT.0 {
        DxgiFormat::R32_UINT
    } else {
        DxgiFormat::UNKNOWN
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum AccelStructCopyMode {
    Clone = 0,
    Compact = 1,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtTriangleGeometry {
    pub transform_va: u64,
    pub index_format: DxgiFormat,
    pub vertex_format: DxgiFormat,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer_va: u64,
    pub vertex_buffer_va: u64,
    pub vertex_stride: u64,
    pub flags: u32,
}

impl RtTriangleGeometry {
    pub const fn primitive_count(&self) -> u32 {
        if self.index_format.0 != DxgiFormat::UNKNOWN.0 {
            self.index_count / 3
        } else {
            self.vertex_count / 3
        }
    }

    pub const fn has_required_buffers(&self) -> bool {
        if self.primitive_count() == 0 {
            return true;
        }
        if self.vertex_count == 0 || self.vertex_buffer_va == 0 {
            return false;
        }
        if self.index_format.0 != DxgiFormat::UNKNOWN.0 {
            let valid_index = self.index_format.0 == DxgiFormat::R16_UINT.0
                || self.index_format.0 == DxgiFormat::R32_UINT.0;
            return valid_index && self.index_buffer_va != 0;
        }
        true
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum AccelStructInputs {
    TopLevel {
        num_instances: u32,
        instance_descs_va: u64,
    },
    BottomLevel {
        geometries: Vec<RtTriangleGeometry>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BlasGeomSig {
    pub flags: u32,
    pub vertex_format: DxgiFormat,
    pub index_format: DxgiFormat,
    pub has_transform: bool,
    pub prim_count: u32,
    pub max_vertex: u32,
}

impl BlasGeomSig {
    pub const fn from_triangle(g: &RtTriangleGeometry) -> Self {
        let flags = canonical_rt_geometry_flags(g.flags);
        let vertex_format = canonical_rt_vertex_format(g.vertex_format);
        let prim_count = g.primitive_count();
        if prim_count == 0 {
            Self {
                flags,
                vertex_format,
                index_format: DxgiFormat::UNKNOWN,
                has_transform: false,
                prim_count: 0,
                max_vertex: 0,
            }
        } else {
            Self {
                flags,
                vertex_format,
                index_format: canonical_rt_index_format(g.index_format, g.index_count),
                has_transform: g.transform_va != 0,
                prim_count,
                max_vertex: g.vertex_count.saturating_sub(1),
            }
        }
    }
}

pub fn blas_geom_sigs(inputs: &AccelStructInputs) -> Option<Vec<BlasGeomSig>> {
    let AccelStructInputs::BottomLevel { geometries } = inputs else {
        return None;
    };
    Some(geometries.iter().map(BlasGeomSig::from_triangle).collect())
}

pub fn rt_update_compatible(
    src_level: AccelStructLevel,
    src_build_flags: AccelStructBuildFlags,
    src_blas_sigs: Option<&[BlasGeomSig]>,
    dst_level: AccelStructLevel,
    dst_blas_sigs: &[BlasGeomSig],
) -> bool {
    dst_level == AccelStructLevel::BottomLevel
        && src_level == dst_level
        && src_build_flags.contains(AccelStructBuildFlags::ALLOW_UPDATE)
        && src_blas_sigs == Some(dst_blas_sigs)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct AccelStructPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}

// Bit-identical to D3D12_RAYTRACING_INSTANCE_DESC and VkAccelerationStructureInstanceKHR.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RtInstanceDesc {
    pub transform: [[f32; 4]; 3],
    pub instance_id_and_mask: u32,
    pub sbt_offset_and_flags: u32,
    pub acceleration_structure: u64,
}
const _: () = assert!(size_of::<RtInstanceDesc>() == 64);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum RtPostbuildInfoKind {
    CompactedSize = 0,
    ToolsVisualization = 1,
    Serialization = 2,
    CurrentSize = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtInstancesPassDesc {
    pub count: u32,
    pub entries: u32,
    pub bias: u32,
    pub src_va: u64,
    pub table_va: u64,
    pub copies_va: u64,
    pub out_va: u64,
    pub misses_va: u64,
    pub array_va: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RtTrianglesPassDesc {
    pub triangles: u32,
    pub first: u32,
    pub geometry: u32,
    pub geometries: u32,
    pub format: u32,
    pub stride: u32,
    pub vertices: u32,
    pub vbias: u32,
    pub index_size: u32,
    pub ibias: u32,
    pub transform: u32,
    pub tbias: u32,
    pub threads: u32,
    pub vb_va: u64,
    pub ib_va: u64,
    pub tf_va: u64,
    pub out_va: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geo(index_format: DxgiFormat, index_count: u32, vertex_count: u32, ib: u64, vb: u64) -> RtTriangleGeometry {
        RtTriangleGeometry {
            transform_va: 0,
            index_format,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count,
            vertex_count,
            index_buffer_va: ib,
            vertex_buffer_va: vb,
            vertex_stride: 12,
            flags: 0,
        }
    }

    #[test]
    fn primitive_count_follows_index_or_vertex_count() {
        assert_eq!(geo(DxgiFormat::UNKNOWN, 99, 11, 0, 0x1000).primitive_count(), 3);
        assert_eq!(geo(DxgiFormat::UNKNOWN, 0, 2, 0, 0).primitive_count(), 0);
        assert_eq!(geo(DxgiFormat::R16_UINT, 11, 4, 0x2000, 0x1000).primitive_count(), 3);
        assert_eq!(geo(DxgiFormat::R32_UINT, 2, 9, 0, 0).primitive_count(), 0);
    }

    #[test]
    fn has_required_buffers_allows_empty_and_rejects_null_nonempty_inputs() {
        assert!(geo(DxgiFormat::UNKNOWN, 0, 0, 0, 0).has_required_buffers());
        assert!(geo(DxgiFormat::UNKNOWN, 0, 2, 0, 0).has_required_buffers());
        assert!(geo(DxgiFormat::R16_UINT, 2, 0, 0, 0).has_required_buffers());
        assert!(geo(DxgiFormat::R32_UINT, 2, 9, 0, 0).has_required_buffers());
        assert!(geo(DxgiFormat::UNKNOWN, 0, 3, 0, 0x1000).has_required_buffers());
        assert!(!geo(DxgiFormat::UNKNOWN, 0, 3, 0, 0).has_required_buffers());
        assert!(geo(DxgiFormat::R16_UINT, 3, 3, 0x2000, 0x1000).has_required_buffers());
        assert!(geo(DxgiFormat::R32_UINT, 3, 3, 0x2000, 0x1000).has_required_buffers());
        assert!(!geo(DxgiFormat::R16_UINT, 3, 3, 0, 0x1000).has_required_buffers());
        assert!(!geo(DxgiFormat::R32_UINT, 3, 3, 0x2000, 0).has_required_buffers());
        assert!(!geo(DxgiFormat::R16_UINT, 3, 0, 0x2000, 0x1000).has_required_buffers());
        assert!(!geo(DxgiFormat::R8_UINT, 3, 3, 0x2000, 0x1000).has_required_buffers());
    }

    #[test]
    fn blas_geom_sig_canonicalizes_flags_formats_and_empty_inputs() {
        let mut raw_a = geo(DxgiFormat::R16_UINT, 9, 6, 0x2000, 0x1000);
        raw_a.vertex_format = DxgiFormat::R32G32B32A32_FLOAT;
        raw_a.flags = 1 | 0x80;
        raw_a.transform_va = 0x3000;

        let mut canon_a = geo(DxgiFormat::R16_UINT, 9, 6, 0x9000, 0x8000);
        canon_a.vertex_format = DxgiFormat::R32G32B32_FLOAT;
        canon_a.flags = 1;
        canon_a.transform_va = 0x7000;

        let sig_raw = BlasGeomSig::from_triangle(&raw_a);
        let sig_canon = BlasGeomSig::from_triangle(&canon_a);
        assert_eq!(sig_raw, sig_canon);
        assert_eq!(sig_canon.flags, 1);
        assert_eq!(sig_canon.vertex_format, DxgiFormat::R32G32B32_FLOAT);
        assert_eq!(sig_canon.index_format, DxgiFormat::R16_UINT);
        assert!(sig_canon.has_transform);
        assert_eq!((sig_canon.prim_count, sig_canon.max_vertex), (3, 5));

        let mut typeless = geo(DxgiFormat::UNKNOWN, 0, 6, 0, 0x1000);
        typeless.vertex_format = DxgiFormat::R16G16B16A16_TYPELESS;
        let mut typed = geo(DxgiFormat::UNKNOWN, 0, 6, 0, 0x1000);
        typed.vertex_format = DxgiFormat::R16G16B16A16_FLOAT;
        assert_eq!(BlasGeomSig::from_triangle(&typeless), BlasGeomSig::from_triangle(&typed));

        let mut bad_idx = geo(DxgiFormat::R8_UINT, 6, 6, 0x2000, 0x1000);
        bad_idx.vertex_format = DxgiFormat::R16G16B16A16_FLOAT;
        assert_eq!(BlasGeomSig::from_triangle(&bad_idx), BlasGeomSig::from_triangle(&typed));

        let mut empty_a = geo(DxgiFormat::R32_UINT, 2, 9, 0x2000, 0x1000);
        empty_a.transform_va = 0x3000;
        empty_a.flags = 2 | 0x40;
        let mut empty_b = geo(DxgiFormat::UNKNOWN, 0, 0, 0, 0);
        empty_b.flags = 2;
        assert_eq!(BlasGeomSig::from_triangle(&empty_a), BlasGeomSig::from_triangle(&empty_b));

        let sigs = blas_geom_sigs(&AccelStructInputs::BottomLevel { geometries: vec![raw_a] }).unwrap();
        let src_flags = AccelStructBuildFlags::canonical_build_flags(
            AccelStructBuildFlags::ALLOW_UPDATE.0 | AccelStructBuildFlags::PERFORM_UPDATE.0,
        );
        assert!(rt_update_compatible(
            AccelStructLevel::BottomLevel,
            src_flags,
            Some(&sigs),
            AccelStructLevel::BottomLevel,
            &[sig_canon],
        ));
        assert!(!rt_update_compatible(
            AccelStructLevel::BottomLevel,
            src_flags,
            None,
            AccelStructLevel::BottomLevel,
            &[sig_canon],
        ));
        assert!(!rt_update_compatible(
            AccelStructLevel::TopLevel,
            src_flags,
            Some(&[]),
            AccelStructLevel::TopLevel,
            &[],
        ));
    }
}
