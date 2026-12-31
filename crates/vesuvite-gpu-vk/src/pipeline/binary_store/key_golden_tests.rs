//! Golden content keys of records pipelines: one byte of drift and every stored driver binary is compiled again.

use std::sync::Arc;

use vesuvite_gpu_abi::identity::{CacheModeBit, CacheModeSet, ComputeId, FragId, GraphicsId, IdentityCaps, PreRastId};
use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::{
    BlendDesc, ComputePipelineDesc, DepthStencilDesc1, DxgiFormat, GraphicsPipelineDesc, IndexStripCut, PrimitiveTopologyType,
    RasterizerDesc, RtFormatArray, SampleDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema,
};

use super::key::*;

fn shader(stage: ShaderStage, bytes: &[u8]) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), 0x1234, Some(32))
}

fn ids(k_high: u32) -> (ComputeId, PreRastId, FragId, GraphicsId) {
    let schema = StageBindingSchema { interface: Some(ShaderInterface::Records { k_high }), ..Default::default() };
    let graphics = GraphicsPipelineDesc {
        vs: Some(shader(ShaderStage::Vertex, b"vs-spirv")),
        ms: None,
        ps: Some(shader(ShaderStage::Pixel, b"ps-spirv")),
        gs: None,
        stage0_schema: schema.clone(),
        ps_schema: schema.clone(),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc::default(),
        depth_stencil: DepthStencilDesc1::default(),
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats: RtFormatArray { rt_formats: [DxgiFormat::R8G8B8A8_UNORM; 8], num_render_targets: 1 },
        dsv_format: DxgiFormat::D32_FLOAT,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        quad_mask: None,
        cache_key: 1,
    };
    let compute = ComputePipelineDesc { cs: shader(ShaderStage::Compute, b"cs-spirv"), schema, cache_key: 1 };
    let caps = IdentityCaps::default();
    (ComputeId::of(&compute), PreRastId::of(&graphics, &caps), FragId::of(&graphics), GraphicsId::of(&graphics, &caps))
}

/// Printed by one run at 43ca1075f706edb58c918b38913fd6be26ef38e9; kind byte and digest as `key.rs` puts them together. No check of picks goes into these keys.
const KEYS: &str = r"k=0 buffers compute b28dad43abcbb142b3eae39472ba0deb1929a468244e7dedb211524127ce628a
k=0 buffers compute-object 657e1f288b0f9b798c789ff9e2872e7f5c7806105806ed7bd1400258f8259bba
k=0 buffers pre-rast c1c257781e7f46d7ff93090bc0c2839bb21bb2b90728db710faebfa5dc66ed1c
k=0 buffers frag 083aa063cfd053b836d8a077104fa925ce5ed01c685914bdc23d28fea3092bd3
k=0 buffers monolithic 7a169e334a3ebbba0626bde5f3c8767624aa12dd40046a2162b96618ab42a201
k=0 buffers lto dac97d842a21748ceae023d9de13df46b3efe611597d40361ae37c4820b11558
k=0 plain compute 44749ebc7a4a754ba4d04a08aaff9ae71e73e7a0ff01a14e4424dd18deedf8a7
k=0 plain compute-object e0cb750eff4960e592997fd8fe9c5951546a891e8d40082b3675b728898c947f
k=0 plain pre-rast 9a69824ef6081ce490164a950dad27e7bf0937aab99ca6e3e2a2da3ee3e8b8af
k=0 plain frag 6042e8f0de37bcb8fc575bd5bd5f144fa7e234af8bc5e57a239f4294af786978
k=0 plain monolithic ef872c0b7f88d813ca3bcd1d883b78d0f910c03f3525af6f5cf654da0acce283
k=0 plain lto 20fc0db240ec6ad7b44f5a5f24e6270d1bc6c2f8a6d432ce2a2fda7270f0428b
k=2d5b buffers compute 222e566397b592bd9ffea5f3fbd9b8e9677dc137aa5b6f4e9c4301789f2917aa
k=2d5b buffers compute-object aca870304637f6f6dab6b772c953c4bc0a8e5ced7878290e106a7df0bfbf37d3
k=2d5b buffers pre-rast f286e98f3fd6c28d474009358c9b1fc883c0137b4fb776401db2c1a02c006db2
k=2d5b buffers frag 50fbb3b26db1e7154a717c1c0ceea7b3e0a704e63e5760af92ae53e4550e056a
k=2d5b buffers monolithic 5452ee30c3d9ea104990c91331ad08804edadcf2140845367a44d3fb5f51db94
k=2d5b buffers lto 0f231e0cb50714b56c999b4448fbbd9b3e5b81cc266a9d9b65f153739fde7ae1
k=2d5b plain compute 6e3969a8e11872b6eeb35b58fe377082dea7bc25e94634938be4c32fb50d6656
k=2d5b plain compute-object f8ff3e7eb60f21b9fa228a7e0681363be5dfe7838b66b9cb5b8aa1beb344cbd4
k=2d5b plain pre-rast 0045597b19f1b3b79de026f9be5080bba943ee7ad8cd7e16fbcc11e90769f00f
k=2d5b plain frag 09389b6e9958b8de8de8e87d87ae9d01d044b922999ca8d46e1eb17004ece5ba
k=2d5b plain monolithic e0d22ac368a61692f68bb7b298681f42c01c744faf18de5b1382735a3603651e
k=2d5b plain lto 2008464802a7a90e8c30a7cd392593bd184a469f405482e6b8ec1ad5b9c8a1ee
";

#[test]
fn the_content_keys_of_records_pipelines_keep_their_bytes() {
    let buffers = CacheModeSet::EMPTY.with_bit(CacheModeBit::Descbuf, true);
    let mut out = String::new();
    for k_high in [0u32, 0x2d5b] {
        let (cs, pre, frag, graphics) = ids(k_high);
        for (label, mode) in [("buffers", buffers), ("plain", buffers.with_plain_records(true))] {
            for (kind, key) in [
                ("compute", compute_key(&cs, mode)),
                ("compute-object", content_key(StoredKind::ComputeObject, &cs, mode)),
                ("pre-rast", pre_rast_key(&pre, mode)),
                ("frag", frag_key(&frag, mode)),
                ("monolithic", monolithic_key(&graphics, mode)),
                ("lto", lto_key(&graphics, mode)),
            ] {
                let hex: String = key.0.iter().map(|b| format!("{b:02x}")).collect();
                out += &format!("k={k_high:x} {label} {kind} {hex}\n");
            }
        }
    }
    let keys: std::collections::HashSet<_> = out.lines().map(|line| line.rsplit(' ').next()).collect();
    assert_eq!(keys.len(), out.lines().count(), "mode, K and kind all move the key");
    assert_eq!(out, KEYS);
}
