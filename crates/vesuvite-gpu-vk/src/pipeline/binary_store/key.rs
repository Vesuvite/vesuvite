use vesuvite_gpu_abi::identity::{
    CacheModeSet, ComputeId, FragId, GraphicsId, IdentityDigest, PreRastId, digest,
};

use crate::device::pipeline_binary::{DeviceIdentity, hex_lower};

pub(crate) const STORE_FORMAT_VERSION: u32 = 3;
const FP_DOMAIN: &[u8] = b"vesuvite-pbin-fp-v3";
const CONTENT_DOMAIN: &[u8] = b"vesuvite-pbin-content-v3";
const OBJECTS_DOMAIN: &[u8] = b"vesuvite-pbin-objects-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum StoredKind {
    Compute = 1,
    Monolithic = 2,
    PreRastLib = 3,
    FragLib = 4,
    LtoLink = 5,
    /// The driver's binary of a compute shader object.
    ComputeObject = 6,
}

impl StoredKind {
    pub(crate) fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Compute),
            2 => Some(Self::Monolithic),
            3 => Some(Self::PreRastLib),
            4 => Some(Self::FragLib),
            5 => Some(Self::LtoLink),
            6 => Some(Self::ComputeObject),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ContentKey(pub [u8; 32]);

impl ContentKey {
    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AliasKey(pub [u8; 32]);

impl AliasKey {
    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StoreFingerprint(pub [u8; 32]);

impl StoreFingerprint {
    pub(crate) fn dir_name(&self) -> String {
        hex_lower(&self.0[..8])
    }

    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

pub(crate) fn fingerprint(
    id: &DeviceIdentity,
    mode: CacheModeSet,
    subgroup_size: u32,
) -> StoreFingerprint {
    let DeviceIdentity {
        vendor_id,
        device_id,
        driver_version,
        driver_id,
        pipeline_cache_uuid,
        driver_uuid,
        device_uuid,
        luid,
        global_key,
    } = id;
    let mut h = blake3::Hasher::new();
    h.update(FP_DOMAIN);
    h.update(&STORE_FORMAT_VERSION.to_le_bytes());
    h.update(&vendor_id.to_le_bytes());
    h.update(&device_id.to_le_bytes());
    h.update(&driver_version.to_le_bytes());
    h.update(&driver_id.to_le_bytes());
    h.update(pipeline_cache_uuid);
    h.update(driver_uuid);
    h.update(device_uuid);
    match luid {
        Some(bytes) => {
            h.update(&[1]);
            h.update(bytes);
        }
        None => {
            h.update(&[0]);
        }
    }
    match global_key {
        Some(gk) => {
            h.update(&[1]);
            h.update(&(gk.as_bytes().len() as u32).to_le_bytes());
            h.update(gk.as_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    h.update(&mode.bits().to_le_bytes());
    h.update(&subgroup_size.to_le_bytes());
    StoreFingerprint(*h.finalize().as_bytes())
}

/// The store of a device whose compute programs are shader objects: beside `pipelines`, because a build that does not know [`StoredKind::ComputeObject`] cuts a store off at the first one, and because the two forms share their aliases.
pub(crate) fn objects_fingerprint(pipelines: StoreFingerprint, binary_uuid: &[u8; 16], binary_version: u32) -> StoreFingerprint {
    let mut h = blake3::Hasher::new();
    h.update(OBJECTS_DOMAIN);
    h.update(pipelines.as_bytes());
    h.update(binary_uuid);
    h.update(&binary_version.to_le_bytes());
    StoreFingerprint(*h.finalize().as_bytes())
}

pub(crate) fn content_key<T: IdentityDigest>(
    kind: StoredKind,
    id: &T,
    mode: CacheModeSet,
) -> ContentKey {
    content_key_of_digest(kind, &digest(id, mode))
}

pub(crate) fn content_key_of_digest(kind: StoredKind, digest: &[u8; 32]) -> ContentKey {
    let mut h = blake3::Hasher::new();
    h.update(CONTENT_DOMAIN);
    h.update(&[kind as u8]);
    h.update(digest);
    ContentKey(*h.finalize().as_bytes())
}

pub(crate) fn pre_rast_key(id: &PreRastId, mode: CacheModeSet) -> ContentKey {
    content_key(StoredKind::PreRastLib, id, mode)
}

pub(crate) fn frag_key(id: &FragId, mode: CacheModeSet) -> ContentKey {
    content_key(StoredKind::FragLib, id, mode)
}

pub(crate) fn monolithic_key(id: &GraphicsId, mode: CacheModeSet) -> ContentKey {
    content_key(StoredKind::Monolithic, id, mode)
}

#[allow(dead_code)]
pub(crate) fn lto_key(id: &GraphicsId, mode: CacheModeSet) -> ContentKey {
    content_key(StoredKind::LtoLink, id, mode)
}

pub(crate) fn compute_key(id: &ComputeId, mode: CacheModeSet) -> ContentKey {
    content_key(StoredKind::Compute, id, mode)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vesuvite_gpu_abi::identity::{CacheTail, IdentityCaps, MsId, RasterId};
    use vesuvite_gpu_abi::{
        BlendDesc, ComputePipelineDesc, DepthStencilDesc1, DxgiFormat, GraphicsPipelineDesc,
        IndexStripCut, PrimitiveTopologyType, RasterizerDesc, RtFormatArray, SampleDesc,
        ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema, StaticSamplerDesc,
    };

    use super::*;

    fn shader(stage: ShaderStage, bytes: &[u8], sg: Option<u32>) -> ShaderBytecode {
        ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), 0x1234, sg)
    }

    fn sampler(reg: u32) -> StaticSamplerDesc {
        StaticSamplerDesc {
            filter: 1,
            address_u: 2,
            address_v: 3,
            address_w: 4,
            mip_lod_bias: 0.25,
            max_anisotropy: 8,
            comparison_func: 5,
            border_color: 6,
            min_lod: 0.0,
            max_lod: 12.0,
            shader_register: reg,
            register_space: 0,
            shader_visibility: 1,
        }
    }

    fn base_desc() -> GraphicsPipelineDesc {
        GraphicsPipelineDesc {
            vs: Some(shader(ShaderStage::Vertex, b"vs-spirv", Some(32))),
            ms: None,
            ps: Some(shader(ShaderStage::Pixel, b"ps-spirv", Some(32))),
            gs: None,
            stage0_schema: StageBindingSchema::default(),
            ps_schema: StageBindingSchema::default(),
            blend: BlendDesc::default(),
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc::default(),
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats: RtFormatArray {
                rt_formats: [DxgiFormat::R8G8B8A8_UNORM; 8],
                num_render_targets: 1,
            },
            dsv_format: DxgiFormat::D32_FLOAT,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            quad_mask: None,
            cache_key: 1,
        }
    }

    fn base_compute() -> ComputePipelineDesc {
        ComputePipelineDesc {
            cs: shader(ShaderStage::Compute, b"cs-spirv", Some(32)),
            schema: StageBindingSchema::default(),
            cache_key: 1,
        }
    }

    #[test]
    fn content_keys_separate_kinds_and_every_input() {
        let caps = IdentityCaps {
            eds3_polygon_mode: false,
            eds3_depth_clip: false,
            conservative_tier: 1,
            dual_src_attachments: 1,
            depth_bounds: true,
        };
        let mode0 = CacheModeSet::EMPTY;
        let mode1 = CacheModeSet::new(1, CacheTail::None);
        let desc = base_desc();
        let cs_desc = base_compute();

        let cs_id = ComputeId::of(&cs_desc);
        let pre_id = PreRastId::of(&desc, &caps);
        let frag_id = FragId::of(&desc);
        let gfx_id = GraphicsId::of(&desc, &caps);

        let k_cs = compute_key(&cs_id, mode0);
        let k_pre = pre_rast_key(&pre_id, mode0);
        let k_frag = frag_key(&frag_id, mode0);
        let k_mono = monolithic_key(&gfx_id, mode0);
        let k_lto = lto_key(&gfx_id, mode0);
        let all = [k_cs, k_pre, k_frag, k_mono, k_lto];
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(all[i], all[j], "kinds {i} and {j} collided");
            }
        }

        let mut cs_sg = cs_desc.clone();
        cs_sg.cs = shader(ShaderStage::Compute, b"cs-spirv", Some(64));
        assert_ne!(compute_key(&ComputeId::of(&cs_sg), mode0), k_cs);

        let mut cs_samp = cs_desc.clone();
        cs_samp.schema.static_samplers.push(sampler(0));
        assert_ne!(compute_key(&ComputeId::of(&cs_samp), mode0), k_cs);
        assert_ne!(compute_key(&cs_id, mode1), k_cs);

        let mut d2 = desc.clone();
        d2.cache_key = 999_999;
        assert_eq!(monolithic_key(&GraphicsId::of(&d2, &caps), mode0), k_mono);
        assert_eq!(lto_key(&GraphicsId::of(&d2, &caps), mode0), k_lto);

        let mut d3 = desc.clone();
        d3.rasterizer.slope_scaled_depth_bias = 1.5;
        assert_ne!(monolithic_key(&GraphicsId::of(&d3, &caps), mode0), k_mono);

        let mut d4 = desc.clone();
        d4.quad_mask = Some(0x0f);
        assert_ne!(monolithic_key(&GraphicsId::of(&d4, &caps), mode0), k_mono);

        let mut d5 = desc.clone();
        d5.stage0_schema.static_samplers.push(sampler(1));
        assert_ne!(pre_rast_key(&PreRastId::of(&d5, &caps), mode0), k_pre);
        assert_ne!(monolithic_key(&GraphicsId::of(&d5, &caps), mode0), k_mono);

        let mut d6 = desc.clone();
        d6.ps_schema.static_samplers.push(sampler(2));
        assert_ne!(frag_key(&FragId::of(&d6), mode0), k_frag);
        assert_ne!(monolithic_key(&GraphicsId::of(&d6, &caps), mode0), k_mono);

        let pre_alt = PreRastId {
            raster: RasterId { conservative: true, ..pre_id.raster },
            ..pre_id
        };
        assert_ne!(pre_rast_key(&pre_alt, mode0), k_pre);

        let frag_ms = FragId {
            ms: Some(MsId { samples: 1, mask: 1, alpha_to_coverage: false }),
            ..frag_id
        };
        assert_ne!(frag_key(&frag_ms, mode0), k_frag);

        let mut d_dyn = desc.clone();
        d_dyn.rasterizer.cull_mode = 2;
        d_dyn.rasterizer.front_counter_clockwise = 1;
        d_dyn.rasterizer.depth_bias = 9;
        d_dyn.dsv_format = DxgiFormat::UNKNOWN;
        d_dyn.rt_formats.num_render_targets = 4;
        d_dyn.blend.render_target[0].blend_enable = 1;
        assert_eq!(pre_rast_key(&PreRastId::of(&d_dyn, &caps), mode0), k_pre);
        assert_eq!(frag_key(&FragId::of(&d_dyn), mode0), k_frag);

        let mut d_mono = desc.clone();
        d_mono.rasterizer.cull_mode = 2;
        d_mono.rasterizer.front_counter_clockwise = 1;
        d_mono.rasterizer.depth_bias_clamp = 0.5;
        d_mono.depth_stencil.base.depth_enable = 1;
        d_mono.depth_stencil.base.stencil_enable = 1;
        d_mono.depth_stencil.depth_bounds_test_enable = 1;
        assert_eq!(monolithic_key(&GraphicsId::of(&d_mono, &caps), mode0), k_mono);
        assert_eq!(lto_key(&GraphicsId::of(&d_mono, &caps), mode0), k_lto);
    }

    #[test]
    fn digest_keys_equal_identity_keys_for_every_kind() {
        let caps = IdentityCaps::default();
        let desc = base_desc();
        let cs = ComputeId::of(&base_compute());
        let pre = PreRastId::of(&desc, &caps);
        let frag = FragId::of(&desc);
        let gfx = GraphicsId::of(&desc, &caps);
        for mode in [CacheModeSet::EMPTY, CacheModeSet::new(1, CacheTail::None)] {
            assert_eq!(content_key_of_digest(StoredKind::Compute, &digest(&cs, mode)), compute_key(&cs, mode));
            assert_eq!(content_key_of_digest(StoredKind::PreRastLib, &digest(&pre, mode)), pre_rast_key(&pre, mode));
            assert_eq!(content_key_of_digest(StoredKind::FragLib, &digest(&frag, mode)), frag_key(&frag, mode));
            assert_eq!(
                content_key_of_digest(StoredKind::Monolithic, &digest(&gfx, mode)),
                monolithic_key(&gfx, mode)
            );
        }
    }

    #[test]
    fn the_store_keeps_the_interfaces_apart() {
        use vesuvite_gpu_abi::interface::ShaderInterface;

        let (caps, mode) = (IdentityCaps::default(), CacheModeSet::EMPTY);
        let keys = |interface| {
            let mut desc = base_desc();
            (desc.stage0_schema.interface, desc.ps_schema.interface) = (interface, interface);
            let empty = GraphicsPipelineDesc { ps: None, ..desc.clone() };
            let mut cs = base_compute();
            cs.schema.interface = interface;
            [
                pre_rast_key(&PreRastId::of(&desc, &caps), mode),
                frag_key(&FragId::of(&desc), mode),
                frag_key(&FragId::of(&empty), mode),
                compute_key(&ComputeId::of(&cs), mode),
                monolithic_key(&GraphicsId::of(&desc, &caps), mode),
                lto_key(&GraphicsId::of(&desc, &caps), mode),
            ]
        };
        let all = [None, Some(ShaderInterface::Records { k_high: 0 }), Some(ShaderInterface::Records { k_high: 0x2d5b })].map(keys);
        let distinct: std::collections::HashSet<_> = all.iter().flatten().collect();
        assert_eq!(distinct.len(), 18);
    }

    #[test]
    fn content_key_bytes_are_domain_then_kind_then_digest() {
        let raw = [b"vesuvite-pbin-content-v3".as_slice(), &[3], &[0x5a; 32]].concat();
        assert_eq!(
            content_key_of_digest(StoredKind::PreRastLib, &[0x5a; 32]).0,
            *blake3::hash(&raw).as_bytes()
        );
    }

    #[test]
    fn layout_content_not_handle() {
        let caps = IdentityCaps::default();
        let mode0 = CacheModeSet::EMPTY;
        let mut a = base_desc();
        let mut b = base_desc();
        a.stage0_schema.static_samplers.push(sampler(3));
        b.stage0_schema.static_samplers.push(sampler(3));
        assert_eq!(
            pre_rast_key(&PreRastId::of(&a, &caps), mode0),
            pre_rast_key(&PreRastId::of(&b, &caps), mode0)
        );
        b.stage0_schema.static_samplers[0].mip_lod_bias = 0.5;
        assert_ne!(
            pre_rast_key(&PreRastId::of(&a, &caps), mode0),
            pre_rast_key(&PreRastId::of(&b, &caps), mode0)
        );
    }

    #[test]
    fn fingerprint_changes_on_each_identity_field_and_mode_bit() {
        let base_id = DeviceIdentity {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 560,
            driver_id: 4,
            pipeline_cache_uuid: [1; 16],
            driver_uuid: [2; 16],
            device_uuid: [3; 16],
            luid: Some([4; 8]),
            global_key: None,
        };
        let base = fingerprint(&base_id, CacheModeSet::EMPTY, 32);
        assert_eq!(base.dir_name().len(), 16);

        let mut ids = vec![
            DeviceIdentity { vendor_id: 0x1002, ..base_id },
            DeviceIdentity { device_id: 0x2685, ..base_id },
            DeviceIdentity { driver_version: 561, ..base_id },
            DeviceIdentity { driver_id: 5, ..base_id },
            DeviceIdentity { pipeline_cache_uuid: [9; 16], ..base_id },
            DeviceIdentity { driver_uuid: [9; 16], ..base_id },
            DeviceIdentity { device_uuid: [9; 16], ..base_id },
            DeviceIdentity { luid: Some([9; 8]), ..base_id },
            DeviceIdentity { luid: None, ..base_id },
        ];
        for id in ids.drain(..) {
            assert_ne!(fingerprint(&id, CacheModeSet::EMPTY, 32), base);
        }
        for bit in 0u16..11 {
            let mode = CacheModeSet::new(1 << bit, CacheTail::None);
            assert_ne!(fingerprint(&base_id, mode, 32), base);
        }
        assert_ne!(fingerprint(&base_id, CacheModeSet::EMPTY, 64), base);
    }

    #[test]
    fn fingerprint_folds_global_pipeline_key_and_ignores_tail_bytes() {
        use crate::device::pipeline_binary::{GlobalPipelineKey, PipelineBinaryKeyKHR};

        let base_id = DeviceIdentity {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 560,
            driver_id: 4,
            pipeline_cache_uuid: [1; 16],
            driver_uuid: [2; 16],
            device_uuid: [3; 16],
            luid: Some([4; 8]),
            global_key: None,
        };
        let fp_none = fingerprint(&base_id, CacheModeSet::EMPTY, 32);
        let gk_16 = GlobalPipelineKey::from_slice(&[0u8; 16]).expect("16-byte key");
        let gk_32 = GlobalPipelineKey::from_slice(&[0u8; 32]).expect("32-byte key");
        let mut flipped = [0u8; 32];
        flipped[31] = 1;
        let gk_32_flip = GlobalPipelineKey::from_slice(&flipped).expect("flipped 32-byte key");

        let fp_16 = fingerprint(
            &DeviceIdentity { global_key: Some(gk_16), ..base_id },
            CacheModeSet::EMPTY,
            32,
        );
        let fp_32 = fingerprint(
            &DeviceIdentity { global_key: Some(gk_32), ..base_id },
            CacheModeSet::EMPTY,
            32,
        );
        let fp_32_flip = fingerprint(
            &DeviceIdentity { global_key: Some(gk_32_flip), ..base_id },
            CacheModeSet::EMPTY,
            32,
        );

        let all = [fp_none, fp_16, fp_32, fp_32_flip];
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(all[i], all[j], "fingerprints {i} and {j} collided");
            }
        }

        let mut raw_a =
            PipelineBinaryKeyKHR { key_size: 16, key: [0x11; 32], ..Default::default() };
        let mut raw_b =
            PipelineBinaryKeyKHR { key_size: 16, key: [0x11; 32], ..Default::default() };
        raw_a.key[16..].fill(0xAA);
        raw_b.key[16..].fill(0x55);
        let id_a = DeviceIdentity { global_key: GlobalPipelineKey::from_vk(&raw_a), ..base_id };
        let id_b = DeviceIdentity { global_key: GlobalPipelineKey::from_vk(&raw_b), ..base_id };
        assert_eq!(
            fingerprint(&id_a, CacheModeSet::EMPTY, 32),
            fingerprint(&id_b, CacheModeSet::EMPTY, 32)
        );
    }

    #[test]
    fn objects_have_a_store_and_keys_of_their_own_for_each_binary_format() {
        let pipelines = StoreFingerprint([7; 32]);
        let of = objects_fingerprint(pipelines, &[1; 16], 1);
        for other in [pipelines, objects_fingerprint(StoreFingerprint([8; 32]), &[1; 16], 1), objects_fingerprint(pipelines, &[2; 16], 1), objects_fingerprint(pipelines, &[1; 16], 2)] {
            assert_ne!(of, other);
        }
        let id = ComputeId::of(&base_compute());
        assert_ne!(content_key(StoredKind::ComputeObject, &id, CacheModeSet::EMPTY), compute_key(&id, CacheModeSet::EMPTY));
    }

    #[test]
    fn domain_strings_are_stable() {
        assert_eq!(STORE_FORMAT_VERSION, 3);
        assert_eq!(FP_DOMAIN, b"vesuvite-pbin-fp-v3");
        assert_eq!(CONTENT_DOMAIN, b"vesuvite-pbin-content-v3");
        assert_eq!(StoredKind::Compute as u8, 1);
        assert_eq!(StoredKind::Monolithic as u8, 2);
        assert_eq!(StoredKind::PreRastLib as u8, 3);
        assert_eq!(StoredKind::FragLib as u8, 4);
        assert_eq!(StoredKind::LtoLink as u8, 5);
        assert_eq!(StoredKind::ComputeObject as u8, 6);
        for v in 1..=6 {
            assert!(StoredKind::from_u8(v).is_some());
        }
        assert_eq!(StoredKind::from_u8(0), None);
        assert_eq!(StoredKind::from_u8(7), None);
    }
}
