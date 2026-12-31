use std::sync::Arc;

use super::*;
use crate::pipeline::StageBindingSchema;

const RECORDS: ShaderInterface = ShaderInterface::Records { k_high: 0 };

fn code(stage: ShaderStage) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from([3u8, 2, 35, 7].as_slice()), 7, None)
}

fn graphics(interface: ShaderInterface, pixel: bool) -> GraphicsPipelineDesc {
    let schema = StageBindingSchema { interface: Some(interface), ..Default::default() };
    GraphicsPipelineDesc {
        vs: Some(code(ShaderStage::Vertex)),
        ms: None,
        ps: pixel.then(|| code(ShaderStage::Pixel)),
        gs: None,
        stage0_schema: schema.clone(),
        ps_schema: schema,
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc::default(),
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: Default::default(),
        topology_type: Default::default(),
        rt_formats: Default::default(),
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: Default::default(),
        quad_mask: None,
        cache_key: 0,
    }
}

/// The keys of the vertex stage, the pixel stage, an empty pixel stage, compute and the whole pipeline.
fn keys(interface: ShaderInterface) -> [[u8; 32]; 5] {
    keys_in(interface, CacheModeSet::EMPTY)
}

fn keys_in(interface: ShaderInterface, mode: CacheModeSet) -> [[u8; 32]; 5] {
    let (full, empty) = (graphics(interface, true), graphics(interface, false));
    let compute = ComputePipelineDesc {
        cs: code(ShaderStage::Compute),
        schema: StageBindingSchema { interface: Some(interface), ..Default::default() },
        cache_key: 0,
    };
    let caps = IdentityCaps::default();
    [
        digest(&PreRastId::of(&full, &caps), mode),
        digest(&FragId::of(&full), mode),
        digest(&FragId::of(&empty), mode),
        digest(&ComputeId::of(&compute), mode),
        digest(&GraphicsId::of(&full, &caps), mode),
    ]
}

#[test]
fn the_same_code_has_a_key_of_its_own_for_each_k() {
    let forms = [RECORDS, ShaderInterface::Records { k_high: 1 }, ShaderInterface::Records { k_high: 0x2d5b }];
    let all = forms.map(keys);
    let distinct: std::collections::HashSet<_> = all.iter().flatten().collect();
    assert_eq!(distinct.len(), forms.len() * 5);
}

#[test]
fn an_empty_pixel_stage_takes_its_interface_from_its_schema() {
    let mut desc = graphics(RECORDS, false);
    let plain = FragId::of(&desc);
    desc.ps_schema.interface = Some(ShaderInterface::Records { k_high: 0x2d5b });
    assert_ne!(FragId::of(&desc), plain, "the caches in memory hold them apart too");
}

/// A pipeline is kept by the form of its set 0; the switch that makes that a plain set changes no key by itself where all sets are plain, and none of what binds nothing.
#[test]
fn a_plain_final_set_changes_the_keys_of_what_binds_it() {
    let buffers = CacheModeSet::EMPTY.with_bit(CacheModeBit::Descbuf, true);
    let plain = buffers.with_plain_records(true);
    assert_eq!((plain.bits(), plain.tail()), (buffers.bits(), buffers.tail()), "the device's own mode is the same");
    let output = FragOutId::of(&graphics(RECORDS, true), &IdentityCaps::default());
    assert_eq!(digest(&output, plain), digest(&output, buffers));
    let (before, after) = (keys_in(RECORDS, buffers), keys_in(RECORDS, plain));
    assert!(before.iter().zip(&after).all(|(a, b)| a != b));
    assert_eq!(after, keys_in(RECORDS, CacheModeSet::EMPTY));
    assert_eq!(keys_in(RECORDS, CacheModeSet::EMPTY.with_plain_records(true)), after);
    assert_eq!(plain.with_plain_records(false), buffers);
}
