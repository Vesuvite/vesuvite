use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use vesuvite_gpu_abi::identity::{
    CacheModeBit, CacheModeSet, FragId, IdentityCaps, PreRastId, digest,
};
use vesuvite_gpu_abi::{
    DeviceCapabilities, DxgiFormat, GraphicsPipelineDesc, HostBackend as _, ShaderBytecode,
    ShaderStage, ShaderTarget, StaticSamplerDesc,
};
use vesuvite_shader::emit_spirv::{IoSemantic, SpirvCapabilities, SpirvShader};

use super::{
    GraphicsState, HostPipeline, RECTANGLES, Shader, Translated, build_stage_meta,
    host_rt_formats_abi, linked_pixel_bytecode, parse_spirv_local_size, ps_uses_dual_src,
    record_warmed_stages, sidecar, spirv_bytecode, stages_already_warmed,
};
use crate::shader_cache::test_device::with_test_device;
use crate::shader_cache::test_support;

pub(in crate::pipeline) fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Default::default(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &hash),
    })
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn make_spv(
    stage: vesuvite_shader::HwStage,
    inputs: Vec<IoSemantic>,
    outputs: Vec<IoSemantic>,
    subgroup: Option<u32>,
) -> SpirvShader {
    SpirvShader {
        stage,
        spirv: Vec::new(),
        entry_point: "main",
        workgroup_size: None,
        required_subgroup_size: subgroup,
        mesh_info: None,
        capabilities: SpirvCapabilities::default(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_bindings: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        input_semantics: inputs,
        output_semantics: outputs,
        prim_output_semantics: Vec::new(),
        push_plan: None,
    }
}

/// A pixel module declaring one `lanes`-wide float `Input` variable `var_id` at `Location loc`.
fn minimal_ps_spirv_with_location(var_id: u32, loc: u32, lanes: u32) -> Vec<u8> {
    let (f32_ty, vec_ty, ptr_ty) = (var_id + 1, var_id + 2, var_id + 3);
    let words: [u32; 24] = [
        0x0723_0203,
        0x0001_0500,
        0,
        var_id + 4,
        0,
        (4u32 << 16) | 71,
        var_id,
        30,
        loc,
        (3u32 << 16) | 22,
        f32_ty,
        32,
        (4u32 << 16) | 23,
        vec_ty,
        f32_ty,
        lanes,
        (4u32 << 16) | 32,
        ptr_ty,
        1,
        vec_ty,
        (4u32 << 16) | 59,
        ptr_ty,
        var_id,
        1,
    ];
    words_to_bytes(&words)
}

fn io_sem(name: &str, index: u32, location: u32, var_id: u32) -> IoSemantic {
    IoSemantic {
        name: name.to_owned(),
        index,
        kind: 0,
        comp: 0,
        row: 0,
        col: 0,
        cols: 4,
        location,
        component: 0,
        per_primitive: false,
        var_id,
    }
}

#[test]
fn parse_spirv_local_size_finds_execution_mode() {
    let words = [
        0x0723_0203,
        0x0001_0500,
        0,
        10,
        0,
        (2u32 << 16) | 17,
        1,
        (6u32 << 16) | 16,
        4,
        17,
        8,
        8,
        1,
    ];
    assert_eq!(parse_spirv_local_size(&words_to_bytes(&words)), Some([8, 8, 1]));
}

#[test]
fn parse_spirv_local_size_rejects_invalid_or_missing() {
    assert_eq!(parse_spirv_local_size(&[]), None);
    let bad_magic = [0x1234_5678u32, 0, 0, 0, 0, (6u32 << 16) | 16, 4, 17, 8, 8, 1];
    assert_eq!(parse_spirv_local_size(&words_to_bytes(&bad_magic)), None);
    let no_local_size = [0x0723_0203u32, 0x0001_0500, 0, 10, 0, (2u32 << 16) | 17, 1];
    assert_eq!(parse_spirv_local_size(&words_to_bytes(&no_local_size)), None);
}

#[test]
fn request_keys_respect_eds3_conservative_and_dsv_invariance() {
    let vs = test_shader("vertex", "eds3_vs_1");
    let ps = test_shader("pixel", "eds3_ps_1");
    let mut g1 = GraphicsState::default();
    g1.rasterizer.fill_mode = 3;
    g1.rasterizer.cull_mode = 3;
    g1.rasterizer.depth_clip_enable = 1;
    g1.rasterizer.conservative_raster = 0;
    g1.depth_format = DxgiFormat(40);
    g1.targets.num_render_targets = 1;
    g1.targets.rt_formats[0] = DxgiFormat(28);

    let mut g2 = g1.clone();
    g2.rasterizer.fill_mode = 2;
    g2.rasterizer.cull_mode = 2;
    g2.rasterizer.depth_clip_enable = 0;
    g2.rasterizer.conservative_raster = 1;
    g2.depth_format = DxgiFormat(45);
    g2.targets.num_render_targets = 4;

    let eds3_caps = DeviceCapabilities {
        eds3_depth_clip: true,
        eds3_polygon_mode: true,
        conservative_raster_tier: 0,
        ..Default::default()
    };
    let p1 = sidecar::PreRastRequestKey::of(&[vs.clone(), ps.clone()], &g1, &eds3_caps).unwrap();
    let p2 = sidecar::PreRastRequestKey::of(&[vs.clone(), ps.clone()], &g2, &eds3_caps).unwrap();
    let f1 = sidecar::FragRequestKey::of(&[vs.clone(), ps.clone()], &g1, false).unwrap();
    let f2 = sidecar::FragRequestKey::of(&[vs.clone(), ps.clone()], &g2, false).unwrap();
    assert_eq!(p1, p2);
    assert_eq!(f1, f2);

    let no_eds3_caps = DeviceCapabilities {
        eds3_depth_clip: false,
        eds3_polygon_mode: false,
        conservative_raster_tier: 3,
        ..Default::default()
    };
    let p3 = sidecar::PreRastRequestKey::of(&[vs.clone(), ps.clone()], &g1, &no_eds3_caps).unwrap();
    let p4 = sidecar::PreRastRequestKey::of(&[vs.clone(), ps.clone()], &g2, &no_eds3_caps).unwrap();
    assert_ne!(p3, p4);

    let mut g_fill0 = g1.clone();
    g_fill0.rasterizer.fill_mode = 0;
    let p_fill0 = sidecar::PreRastRequestKey::of(&[vs, ps], &g_fill0, &no_eds3_caps).unwrap();
    assert_eq!(p3, p_fill0);
}

fn dual_src_blend(src: u32, dst: u32, src_a: u32, dst_a: u32, enable: i32) -> vesuvite_gpu_abi::BlendDesc {
    let mut b = vesuvite_gpu_abi::BlendDesc::default();
    b.render_target[0] = vesuvite_gpu_abi::RenderTargetBlendDesc {
        blend_enable: enable,
        src_blend: src,
        dest_blend: dst,
        blend_op: 1,
        src_blend_alpha: src_a,
        dest_blend_alpha: dst_a,
        blend_op_alpha: 1,
        logic_op: 4,
        render_target_write_mask: 0xf,
        ..Default::default()
    };
    b
}

#[test]
fn ps_uses_dual_src_checks_rt0_factors_enable_and_format() {
    let mut non_int_rt = vesuvite_gpu_abi::RtFormatArray::default();
    non_int_rt.num_render_targets = 1;
    non_int_rt.rt_formats[0] = DxgiFormat(28);

    let mut int_rt = non_int_rt;
    int_rt.rt_formats[0] = DxgiFormat(30);

    let zero_rt = vesuvite_gpu_abi::RtFormatArray::default();

    for f in 16..=19 {
        for blend in [
            dual_src_blend(f, 2, 2, 1, 1),
            dual_src_blend(2, f, 2, 1, 1),
            dual_src_blend(2, 1, f, 1, 1),
            dual_src_blend(2, 1, 2, f, 1),
        ] {
            assert!(ps_uses_dual_src(&blend, &non_int_rt), "factor {f} on non-integer RT0");
            assert!(!ps_uses_dual_src(&blend, &int_rt), "integer RT0 disables blending");
            assert!(!ps_uses_dual_src(&blend, &zero_rt), "zero render targets");
        }
        assert!(!ps_uses_dual_src(&dual_src_blend(f, 2, 2, 1, 0), &non_int_rt), "blend disabled");
    }

    for normal in [1u32, 2, 5, 6, 15, 20] {
        assert!(!ps_uses_dual_src(&dual_src_blend(normal, 1, 2, 1, 1), &non_int_rt));
    }

    let mut multi_rt = non_int_rt;
    multi_rt.num_render_targets = 4;
    multi_rt.rt_formats[1] = DxgiFormat(28);
    let dual = dual_src_blend(2, 17, 2, 1, 1);
    assert_eq!(host_rt_formats_abi(&dual, &multi_rt).num_render_targets, 4);
    let normal = dual_src_blend(5, 6, 2, 1, 1);
    assert_eq!(host_rt_formats_abi(&normal, &multi_rt).num_render_targets, 4);
}

#[test]
fn frag_request_key_and_sidecar_alias_distinguish_dual_src() {
    let vs = test_shader("vertex", "dual_src_vs");
    let ps = test_shader("pixel", "dual_src_ps");

    let mut g_normal = GraphicsState::default();
    g_normal.targets.num_render_targets = 1;
    g_normal.targets.rt_formats[0] = DxgiFormat(28);
    g_normal.blend = dual_src_blend(5, 6, 2, 1, 1);

    let mut g_dual = g_normal.clone();
    g_dual.blend = dual_src_blend(2, 17, 2, 1, 1);

    let f_normal = sidecar::FragRequestKey::of(&[vs.clone(), ps.clone()], &g_normal, false).unwrap();
    let f_dual = sidecar::FragRequestKey::of(&[vs.clone(), ps], &g_dual, false).unwrap();
    assert!(!f_normal.dual_src);
    assert!(f_dual.dual_src);
    assert_ne!(f_normal, f_dual);
    assert_ne!(
        sidecar::frag_stage_alias(&f_normal, CacheModeSet::EMPTY),
        sidecar::frag_stage_alias(&f_dual, CacheModeSet::EMPTY)
    );

    let f_no_ps = sidecar::FragRequestKey::of(&[vs], &g_dual, false).unwrap();
    assert!(!f_no_ps.dual_src);
}

#[test]
fn spirv_bytecode_hashes_distinguish_dual_src_and_quad_variants() {
    let ps = test_shader("pixel", "0123456789abcdef");
    let spv = make_spv(vesuvite_shader::HwStage::Ps, Vec::new(), Vec::new(), None);
    let bytes: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 8, 0]));
    let tr = Translated {
        host: spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(spv)),
        spirv_bytes: Some(crate::pipeline::SpirvBytes::resident(bytes)),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    };
    let stage = ShaderStage::Pixel;
    let variants = [(false, false), (false, true), (true, false), (true, true)]
        .map(|(quad, dual_src)| spirv_bytecode(&ps, &tr, stage, quad, dual_src).unwrap().0);
    let unique: HashSet<u64> = variants.iter().map(|bc| bc.title_hash()).collect();
    assert_eq!(unique.len(), 4);
    assert!(variants.iter().all(|bc| bc.source() == Some(0x0123_4567_89ab_cdef)), "a variant names the title's shader");
}

/// Its host code is in the shader cache, so a making may let it go.
pub(in crate::pipeline) fn cached_stage(hw: vesuvite_shader::HwStage) -> Translated {
    let spv = make_spv(hw, Vec::new(), Vec::new(), None);
    let bytes: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 8, 0]));
    Translated {
        host: spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: Some([8, 8, 1]),
        replaced: false,
        spirv: Some(Arc::new(spv)),
        spirv_bytes: Some(crate::pipeline::SpirvBytes::cached(bytes, false, false, Default::default(), None)),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(hw),
        roots: Vec::new(),
    }
}

#[test]
fn compute_code_goes_with_its_making_and_other_kept_code_is_counted() {
    let name = "pipeline::host::tests::compute_code_goes_with_its_making_and_other_kept_code_is_counted";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_COMPUTE_CODE", name, |_| ()) {
        return;
    }
    let cs = test_shader("compute", "0000000000000c5c");
    let tr = cached_stage(vesuvite_shader::HwStage::Cs);
    let weak = {
        let _making = crate::pipeline::make::CodeHold::begin();
        let (first, _) = spirv_bytecode(&cs, &tr, ShaderStage::Compute, false, false).unwrap();
        let (second, _) = spirv_bytecode(&cs, &tr, ShaderStage::Compute, false, false).unwrap();
        assert!(Arc::ptr_eq(first.bytes(), second.bytes()), "one making reads its code once");
        assert_eq!(first.content(), second.content());
        let weak = Arc::downgrade(first.bytes());
        drop((first, second));
        assert!(weak.upgrade().is_some(), "there until the pipeline is made");
        weak
    };
    assert!(weak.upgrade().is_none(), "nothing keeps compute code after its making");
    assert!(!tr.has_resident_spirv());
    assert_eq!((tr.stage_memo_len(), crate::pipeline::memo_bytes(), crate::pipeline::kept()[3]), (0, 0, 0));
    assert_eq!(crate::pipeline::code_read_again(), [0, 0]);

    let (vs, kept) = (test_shader("vertex", "0000000000000c5d"), cached_stage(vesuvite_shader::HwStage::Vs));
    {
        let _making = crate::pipeline::make::CodeHold::begin();
        spirv_bytecode(&vs, &kept, ShaderStage::Vertex, false, false).unwrap();
        spirv_bytecode(&vs, &kept, ShaderStage::Vertex, false, false).unwrap();
        spirv_bytecode(&vs, &kept, ShaderStage::Vertex, true, false).unwrap();
    }
    assert_eq!(kept.stage_memo_len(), 2);
    assert_eq!(crate::pipeline::memo_bytes(), 20, "the same code under two keys is held and counted once");
    drop(kept);
    assert_eq!(crate::pipeline::memo_bytes(), 0);
}

#[test]
fn t2_host_agreement_distinguishes_subgroup_sampler_and_rect_gs_variants() {
    let icaps = IdentityCaps::default();
    let mode = CacheModeSet::EMPTY.with_bit(CacheModeBit::Descbuf, true);
    let vs_bytes: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 12, 0]));
    let ps_bytes: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 14, 0]));
    let gs_a: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 20, 0]));
    let gs_b: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 21, 0]));

    let base_desc = GraphicsPipelineDesc {
        vs: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Vertex, vs_bytes.clone(), 0x100, Some(32))),
        ms: None,
        ps: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Pixel, ps_bytes.clone(), 0x200, None)),
        gs: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Geometry, gs_a, 0x300, None)),
        stage0_schema: Default::default(),
        ps_schema: Default::default(),
        blend: Default::default(),
        sample_mask: u32::MAX,
        rasterizer: Default::default(),
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: Default::default(),
        topology_type: Default::default(),
        rt_formats: Default::default(),
        dsv_format: Default::default(),
        sample_desc: Default::default(),
        quad_mask: None,
        cache_key: 0,
    };

    let mut subgroup_desc = base_desc.clone();
    subgroup_desc.vs = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Vertex,
        vs_bytes.clone(),
        0x100,
        Some(64),
    ));

    let mut sampler_desc = base_desc.clone();
    sampler_desc.stage0_schema.static_samplers.push(StaticSamplerDesc {
        filter: 1,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod: 0.0,
        max_lod: 10.0,
        shader_register: 0,
        register_space: 0,
        shader_visibility: 1,
    });

    let mut rect_gs_via_ps_desc = base_desc.clone();
    rect_gs_via_ps_desc.gs = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Geometry,
        gs_b,
        0x300,
        None,
    ));

    let pre_base = PreRastId::of(&base_desc, &icaps);
    let frag_base = FragId::of(&base_desc);
    let pre_sub = PreRastId::of(&subgroup_desc, &icaps);
    let pre_samp = PreRastId::of(&sampler_desc, &icaps);
    let pre_rect = PreRastId::of(&rect_gs_via_ps_desc, &icaps);

    assert_ne!(pre_base, pre_sub);
    assert_ne!(pre_base, pre_samp);
    assert_ne!(pre_base, pre_rect);
    assert_ne!(digest(&pre_base, mode), digest(&pre_sub, mode));
    assert_ne!(digest(&pre_base, mode), digest(&pre_samp, mode));
    assert_ne!(digest(&pre_base, mode), digest(&pre_rect, mode));

    record_warmed_stages(Some(pre_base), frag_base);
    assert!(stages_already_warmed(&pre_base, &frag_base));
    assert!(!stages_already_warmed(&pre_sub, &frag_base));
    assert!(!stages_already_warmed(&pre_samp, &frag_base));
    assert!(!stages_already_warmed(&pre_rect, &frag_base));
}

#[test]
fn t3b_one_ps_two_producers_yields_two_memo_entries_stage_ids_and_frag_ids() {
    let ps = test_shader("pixel", "000000000000t3b0");
    let ps_var_id = 10u32;
    let ps_spv = make_spv(
        vesuvite_shader::HwStage::Ps,
        vec![io_sem("TEXCOORD", 0, 0, ps_var_id)],
        Vec::new(),
        None,
    );
    let ps_bytes: Arc<[u8]> = Arc::from(minimal_ps_spirv_with_location(ps_var_id, 0, 4));
    let ps_tr = Translated {
        host: ps_spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(ps_spv)),
        spirv_bytes: Some(crate::pipeline::SpirvBytes::resident(ps_bytes)),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    };

    let prod_a = make_spv(
        vesuvite_shader::HwStage::Vs,
        Vec::new(),
        vec![io_sem("TEXCOORD", 0, 1, 1)],
        None,
    );
    let prod_b = make_spv(
        vesuvite_shader::HwStage::Vs,
        Vec::new(),
        vec![io_sem("TEXCOORD", 0, 2, 1)],
        None,
    );

    let (bc_a, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&prod_a), false, false, &[ps.clone()]).unwrap();
    let (bc_b, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&prod_b), false, false, &[ps.clone()]).unwrap();

    assert_eq!(ps_tr.pixel_memo_len(), 2);
    assert_ne!(bc_a.content(), bc_b.content());

    let mut desc_a = GraphicsPipelineDesc {
        vs: None,
        ms: None,
        ps: Some(bc_a.clone()),
        gs: None,
        stage0_schema: Default::default(),
        ps_schema: Default::default(),
        blend: Default::default(),
        sample_mask: u32::MAX,
        rasterizer: Default::default(),
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: Default::default(),
        topology_type: Default::default(),
        rt_formats: Default::default(),
        dsv_format: Default::default(),
        sample_desc: Default::default(),
        quad_mask: None,
        cache_key: 0,
    };
    let mut desc_b = desc_a.clone();
    desc_b.ps = Some(bc_b.clone());

    let frag_a = FragId::of(&desc_a);
    let frag_b = FragId::of(&desc_b);
    assert_ne!(frag_a, frag_b);

    let (bc_a2, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&prod_a), false, false, &[ps.clone()]).unwrap();
    let (bc_b2, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&prod_b), false, false, &[ps.clone()]).unwrap();
    assert_eq!(ps_tr.pixel_memo_len(), 2);
    assert_eq!(bc_a2.content(), bc_a.content());
    assert_eq!(bc_b2.content(), bc_b.content());
    desc_a.ps = Some(bc_a2);
    assert_eq!(FragId::of(&desc_a), frag_a);
}

#[test]
fn t3b_producer_interface_id_follows_first_match_linker_semantics() {
    let ps = test_shader("pixel", "000000000000t3b1");
    let ps_var_id = 10u32;
    let ps_spv = make_spv(
        vesuvite_shader::HwStage::Ps,
        vec![io_sem("TEXCOORD", 0, 0, ps_var_id)],
        Vec::new(),
        None,
    );
    let ps_bytes: Arc<[u8]> = Arc::from(minimal_ps_spirv_with_location(ps_var_id, 0, 4));
    let ps_tr = Translated {
        host: ps_spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(ps_spv)),
        spirv_bytes: Some(crate::pipeline::SpirvBytes::resident(ps_bytes)),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    };

    let first_out = IoSemantic {
        location: 1,
        component: 0,
        per_primitive: false,
        ..io_sem("TEXCOORD", 0, 1, 1)
    };
    let second_out = IoSemantic {
        location: 2,
        component: 1,
        per_primitive: true,
        ..io_sem("texcoord", 0, 2, 2)
    };

    let prod_ab = make_spv(
        vesuvite_shader::HwStage::Vs,
        Vec::new(),
        vec![first_out.clone(), second_out.clone()],
        None,
    );
    let prod_ba = make_spv(
        vesuvite_shader::HwStage::Vs,
        Vec::new(),
        vec![second_out.clone(), first_out.clone()],
        None,
    );
    let prod_a_only = make_spv(
        vesuvite_shader::HwStage::Vs,
        Vec::new(),
        vec![first_out],
        None,
    );

    let id_ab = crate::pipeline::ProducerInterfaceId::of(Some(&prod_ab));
    let id_ba = crate::pipeline::ProducerInterfaceId::of(Some(&prod_ba));
    let id_a_only = crate::pipeline::ProducerInterfaceId::of(Some(&prod_a_only));
    assert_ne!(id_ab, id_ba, "reversing duplicate (name, index) outputs must change ProducerInterfaceId");
    assert_eq!(id_ab, id_a_only, "trailing shadowed duplicate must match first-match semantics");

    let (bc_ab, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&prod_ab), false, false, &[ps.clone()]).unwrap();
    let (bc_ba, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&prod_ba), false, false, &[ps.clone()]).unwrap();
    let (bc_a_only, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&prod_a_only), false, false, &[ps.clone()]).unwrap();
    assert_eq!(ps_tr.pixel_memo_len(), 2);
    assert_ne!(bc_ab.content(), bc_ba.content());
    assert_eq!(bc_ab.content(), bc_a_only.content());
}

fn pixel_translated(inputs: Vec<IoSemantic>, ps_var_id: u32, lanes: u32) -> Translated {
    let ps_spv = make_spv(vesuvite_shader::HwStage::Ps, inputs, Vec::new(), None);
    Translated {
        host: ps_spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(ps_spv)),
        spirv_bytes: Some(crate::pipeline::SpirvBytes::resident(Arc::from(minimal_ps_spirv_with_location(ps_var_id, 0, lanes)))),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    }
}

#[test]
fn failed_stage_io_link_refuses_the_pixel_stage() {
    let ps = test_shader("pixel", "00000000000f4990");
    let packed = |index, col| IoSemantic { col, cols: 2, ..io_sem("TEXCOORD", index, 0, 10) };
    let ps_tr = pixel_translated(vec![packed(0, 0), packed(1, 2)], 10, 4);
    let split = make_spv(
        vesuvite_shader::HwStage::Vs,
        Vec::new(),
        vec![
            IoSemantic { col: 0, cols: 2, ..io_sem("TEXCOORD", 0, 1, 1) },
            IoSemantic { col: 2, cols: 2, ..io_sem("TEXCOORD", 1, 2, 2) },
        ],
        None,
    );
    assert!(linked_pixel_bytecode(&ps, &ps_tr, Some(&split), false, false, &[ps.clone()]).is_none());
    assert_eq!(ps_tr.pixel_memo_len(), 0, "a failed link is never memoized");
    let together = make_spv(
        vesuvite_shader::HwStage::Vs,
        Vec::new(),
        vec![
            IoSemantic { col: 0, cols: 2, ..io_sem("TEXCOORD", 0, 1, 1) },
            IoSemantic { col: 2, cols: 2, ..io_sem("TEXCOORD", 1, 1, 1) },
        ],
        None,
    );
    assert!(linked_pixel_bytecode(&ps, &ps_tr, Some(&together), false, false, &[ps.clone()]).is_some());
}

#[test]
fn producer_interface_id_keys_on_the_producer_channel() {
    let ps = test_shader("pixel", "00000000000f4991");
    let ps_tr = pixel_translated(vec![IoSemantic { cols: 2, ..io_sem("TEXCOORD", 0, 0, 10) }], 10, 2);
    let at_col = |col| {
        make_spv(
            vesuvite_shader::HwStage::Vs,
            Vec::new(),
            vec![IoSemantic { col, cols: 2, ..io_sem("TEXCOORD", 0, 1, 1) }],
            None,
        )
    };
    let (xy, zw) = (at_col(0), at_col(2));
    assert_ne!(crate::pipeline::ProducerInterfaceId::of(Some(&xy)), crate::pipeline::ProducerInterfaceId::of(Some(&zw)));
    let (bc_xy, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&xy), false, false, &[ps.clone()]).unwrap();
    let (bc_zw, _) = linked_pixel_bytecode(&ps, &ps_tr, Some(&zw), false, false, &[ps.clone()]).unwrap();
    assert_eq!(ps_tr.pixel_memo_len(), 2);
    assert_ne!(bc_xy.content(), bc_zw.content(), "packed .zw links to Component 2");
}

#[test]
fn t4_request_key_never_marks_pipeline_warmed() {
    let vs = test_shader("vertex", "t4_untranslated_vs");
    let ps = test_shader("pixel", "t4_untranslated_ps");
    let g = GraphicsState::default();
    let req = sidecar::RequestKey::of("t4_pending_key", &[vs.clone(), ps.clone()], Some(&g), false);
    let _alias = sidecar::alias_for_request(&req, CacheModeSet::EMPTY);
    assert!(HostPipeline::ready_stage_ids(&[vs, ps], &g, false).is_none());
}

#[test]
fn t13_changed_stage_alias_invalidates_warm_boot_before_binding() {
    use std::sync::atomic::Ordering;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};
    use crate::pipeline::prepare::{PrepareOptions, prepare_pipelines_with_host_backend};

    let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let cs_container = sidecar::test_containers::minimal_cs_container();
    let vs_container = sidecar::test_containers::minimal_vs_container();
    let ps_container = sidecar::test_containers::minimal_ps_dual_target_container();
    assert!(vesuvite_shader::Container::parse(&cs_container).is_ok());
    assert!(vesuvite_shader::Container::parse(&vs_container).is_ok());
    assert!(vesuvite_shader::Container::parse(&ps_container).is_ok());

    let make_fresh_jobs = |vs_hash: &str| {
        let cs = Arc::new(Shader {
            stage: "compute",
            hash: "9999aaaabbbbcccc".to_owned(),
            container: Arc::new(cs_container.clone()),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("compute", &"9999aaaabbbbcccc"),
        });
        let vs = Arc::new(Shader {
            stage: "vertex",
            hash: vs_hash.to_owned(),
            container: Arc::new(vs_container.clone()),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("vertex", &vs_hash),
        });
        let ps = Arc::new(Shader {
            stage: "pixel",
            hash: "5555666677778888".to_owned(),
            container: Arc::new(ps_container.clone()),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("pixel", &"5555666677778888"),
        });
        let mut g = GraphicsState::default();
        g.targets.num_render_targets = 1;
        g.topology = 3;
        let cs_job = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&cs)], None));
        let gfx_job = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&vs), Arc::clone(&ps)], Some(Box::new(g))));
        (cs, vs, ps, cs_job, gfx_job)
    };

    let store = Arc::new(PersistedBinaryStore::default());
    let opts = PrepareOptions {
        threads: Some(1),
        conservative_variants: false,
        game_dir: None,
        ..Default::default()
    };

    let (_, _, _, cs_cold, gfx_cold) = make_fresh_jobs("1111222233334444");
    let drawn: HashSet<String> = [gfx_cold.key().to_owned()].into_iter().collect();
    let cold_backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let _device = with_test_device(&cold_backend.capabilities());
    let cold_report = prepare_pipelines_with_host_backend(
        &cold_backend,
        vec![Arc::clone(&cs_cold), Arc::clone(&gfx_cold)],
        &drawn,
        &HashSet::new(),
        &opts,
    );
    assert_eq!(cold_report.compute_compiled, 1);
    assert_eq!(cold_report.pre_rast_compiled, 1);
    assert_eq!(cold_report.frag_compiled, 1);
    assert_eq!(cold_report.drawn_compiled, 0, "GPL + binary_active seals primary alias from stage libs without monolithic compile");
    assert_eq!(cold_report.drawn_aliased, 1);
    assert_eq!(cold_report.failed, 0);

    let (cs_warm, vs_warm, ps_warm, cs_job_warm, gfx_job_warm) = make_fresh_jobs("1111222233334444");
    let warm_backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let misses_warm = sidecar::thread_alias_miss_count();
    let warm_report = prepare_pipelines_with_host_backend(
        &warm_backend,
        vec![cs_job_warm, gfx_job_warm],
        &drawn,
        &HashSet::new(),
        &opts,
    );
    assert_eq!(warm_report.compute_skipped, 1);
    assert_eq!(warm_report.pre_rast_skipped, 1);
    assert_eq!(warm_report.frag_skipped, 1);
    assert_eq!(warm_report.drawn_skipped, 1);
    assert_eq!(warm_report.failed, 0);
    assert_eq!(warm_backend.precompile_calls.load(Ordering::Relaxed), 0);
    assert_eq!(sidecar::thread_alias_miss_count(), misses_warm);
    assert!(cs_warm.translated.get().is_none());
    assert!(vs_warm.translated.get().is_none());
    assert!(ps_warm.translated.get().is_none());

    let (cs_p, vs_p, ps_p, cs_job_p, gfx_job_p) = make_fresh_jobs("1111222233335555");
    assert_ne!(gfx_job_p.key(), gfx_cold.key(), "a changed VS must change the drawn request");
    let drawn_p: HashSet<String> = [gfx_job_p.key().to_owned()].into_iter().collect();
    let perturbed_backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let misses_before = sidecar::thread_alias_miss_count();
    let unbound_before = sidecar::thread_alias_miss_count_by(sidecar::AliasMissReason::MissingOrCorrupt);
    let global_misses_before = sidecar::alias_miss_count();
    let perturbed_report = prepare_pipelines_with_host_backend(
        &perturbed_backend,
        vec![cs_job_p, gfx_job_p],
        &drawn_p,
        &HashSet::new(),
        &opts,
    );

    assert_eq!(
        sidecar::thread_alias_miss_count(),
        misses_before + 1,
        "changed stage alias must record alias_miss before warm skip/bind"
    );
    assert_eq!(
        sidecar::thread_alias_miss_count_by(sidecar::AliasMissReason::MissingOrCorrupt),
        unbound_before + 1,
        "the changed request's drawn alias was never bound"
    );
    assert!(sidecar::alias_miss_count() > global_misses_before);
    assert_eq!(perturbed_report.compute_skipped, 1);
    assert!(cs_p.translated.get().is_none(), "unperturbed compute stage must stay warm-skipped");
    assert_eq!(perturbed_report.pre_rast_skipped, 0);
    assert_eq!(perturbed_report.frag_skipped, 0);
    assert_eq!(perturbed_report.drawn_skipped, 0);
    assert_eq!(perturbed_report.pre_rast_aliased, 1);
    assert_eq!(perturbed_report.frag_aliased, 1);
    assert_eq!(perturbed_report.drawn_aliased, 1);
    assert_eq!(perturbed_report.failed, 0);
    assert!(vs_p.translated.get().is_some(), "perturbed VS must fall through to translation");
    assert!(ps_p.translated.get().is_some(), "perturbed pipeline PS must fall through to translation");
    assert_eq!(
        perturbed_backend.precompile_calls.load(Ordering::Relaxed),
        2,
        "perturbed GPL pipeline compiles only pre-rast and frag stages and seals the primary alias directly from them"
    );

    // Explicit --monolithic opt-in still compiles drawn graphics monolithically.
    let mono_opts = PrepareOptions { monolithic: true, ..opts };
    let (_, _, _, cs_m, gfx_m) = make_fresh_jobs("1111222233336666");
    let drawn_m: HashSet<String> = [gfx_m.key().to_owned()].into_iter().collect();
    let mono_backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let mono_report = prepare_pipelines_with_host_backend(
        &mono_backend,
        vec![cs_m, gfx_m],
        &drawn_m,
        &HashSet::new(),
        &mono_opts,
    );
    assert_eq!(mono_report.drawn_compiled, 1, "--monolithic opt-in compiles drawn pipeline monolithically");
    assert_eq!(mono_report.failed, 0);
}

fn pretranslated_vs(hash: &str, outputs: Vec<IoSemantic>) -> Arc<Shader> {
    pretranslated_vs_io(hash, Vec::new(), outputs)
}

fn pretranslated_vs_io(hash: &str, inputs: Vec<IoSemantic>, outputs: Vec<IoSemantic>) -> Arc<Shader> {
    let spv = make_spv(vesuvite_shader::HwStage::Vs, inputs, outputs, None);
    let bytes: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 8, 0]));
    let tr = Translated {
        host: spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(spv)),
        spirv_bytes: Some(crate::pipeline::SpirvBytes::resident(bytes)),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Vs),
        roots: Vec::new(),
    };
    let shader = test_shader("vertex", hash);
    assert!(shader.translated.set(Some(tr)).is_ok());
    shader
}

fn position_out() -> IoSemantic {
    IoSemantic {
        kind: 3,
        comp: 9,
        ..io_sem("SV_Position", 0, 0, 1)
    }
}

fn real_shader(stage: &'static str, hash: &str, container: Vec<u8>) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Arc::new(container),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &hash),
    })
}

fn graphics_state(topology: u32) -> GraphicsState {
    let mut g = GraphicsState::default();
    g.targets.num_render_targets = 1;
    g.topology = topology;
    g
}

fn backend_mode(backend: &dyn vesuvite_gpu_abi::HostBackend) -> CacheModeSet {
    sidecar::cache_mode_of(backend)
}

fn mono_alias_of(backend: &dyn vesuvite_gpu_abi::HostBackend, key: &str, shaders: &[Arc<Shader>], g: &GraphicsState, quad: bool) -> [u8; 32] {
    sidecar::alias_of_pending(&format!("{key}:mono"), shaders, Some(g), quad, backend_mode(backend))
}

fn primary_alias_of(backend: &dyn vesuvite_gpu_abi::HostBackend, key: &str, shaders: &[Arc<Shader>], g: &GraphicsState, quad: bool) -> [u8; 32] {
    sidecar::alias_of_pending(key, shaders, Some(g), quad, backend_mode(backend))
}

#[test]
fn failed_synthetic_rect_gs_fails_every_graphics_path_without_driver_calls_or_aliases() {
    use std::sync::atomic::Ordering;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let vs = pretranslated_vs("00000000000a0e01", Vec::new());
    let ok_vs = pretranslated_vs("00000000000a0e02", vec![position_out()]);
    let rect = graphics_state(RECTANGLES as u32);
    let tri = graphics_state(3);
    for gpl in [true, false] {
        let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
        let caps = vesuvite_gpu_abi::HostBackend::capabilities(&backend);
        let shaders = [vs.clone()];
        let key = "rect_gs_synth_fail";
        let alias = primary_alias_of(&backend, key, &shaders, &rect, false);
        let mono_alias = mono_alias_of(&backend, key, &shaders, &rect, false);
        assert_eq!(
            HostPipeline::precompile_pre_rast_attempt(&backend, caps, &shaders, &rect, &alias),
            PrecompileAttempt::Failed
        );
        assert_eq!(
            HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders, &rect, false, key, &mono_alias),
            PrecompileAttempt::Failed
        );
        let rect_arc = Arc::new(rect.clone());
        assert!(HostPipeline::build_with_backend(&backend, caps, &shaders, Some(&rect_arc), false, Some(key)).is_none());
        assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 0, "no GS-less driver call");
        assert_eq!(backend.live_graphics_creates.load(Ordering::Relaxed), 0, "no GS-less live pipeline");
        assert_eq!(backend.live_graphics_restores.load(Ordering::Relaxed), 0);
        assert!(backend.pipeline_binary_get_sidecar(&alias).is_none(), "no GS-less primary alias");
        assert!(backend.pipeline_binary_get_sidecar(&mono_alias).is_none(), "no GS-less mono alias");
        assert!(
            HostPipeline::precompile_pre_rast_attempt(&backend, caps, &[ok_vs.clone()], &rect, &alias).ok().is_some(),
            "a VS with a four-component position makes the rectangle stage"
        );
    }
    assert!(HostPipeline::canonical_fingerprint(&[vs.clone()], Some(&tri), false).is_some());
    assert!(HostPipeline::canonical_fingerprint(&[vs], Some(&rect), false).is_none(), "warm_desc must fail the key");
}

#[test]
fn failed_synthetic_quad_mask_ps_fails_every_graphics_path_without_driver_calls_or_aliases() {
    use std::sync::atomic::Ordering;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let vs = pretranslated_vs("00000000000a0e03", vec![position_out()]);
    let tri = graphics_state(3);
    for gpl in [true, false] {
        let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
        let caps = vesuvite_gpu_abi::HostBackend::capabilities(&backend);
        let shaders = [vs.clone()];
        let key = "quad_ps_synth_fail";
        let alias = primary_alias_of(&backend, key, &shaders, &tri, true);
        let mono_alias = mono_alias_of(&backend, key, &shaders, &tri, true);
        assert_eq!(
            HostPipeline::precompile_frag_attempt(&backend, caps, &shaders, &tri, true, &[&alias]),
            PrecompileAttempt::Failed
        );
        assert_eq!(
            HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders, &tri, true, key, &mono_alias),
            PrecompileAttempt::Failed
        );
        let tri_arc = Arc::new(tri.clone());
        assert!(HostPipeline::build_with_backend(&backend, caps, &shaders, Some(&tri_arc), true, Some(key)).is_none());
        assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 0, "no PS-less quad driver call");
        assert_eq!(backend.live_graphics_creates.load(Ordering::Relaxed), 0, "no PS-less quad live pipeline");
        assert!(backend.pipeline_binary_get_sidecar(&alias).is_none(), "no PS-less quad primary alias");
        assert!(backend.pipeline_binary_get_sidecar(&mono_alias).is_none(), "no PS-less quad mono alias");
        assert!(
            HostPipeline::precompile_frag_attempt(&backend, caps, &shaders, &tri, false, &[&alias]).ok().is_some(),
            "the same shaders without the quad variant still compile"
        );
    }
    assert!(HostPipeline::canonical_fingerprint(&[vs.clone()], Some(&tri), false).is_some());
    assert!(HostPipeline::canonical_fingerprint(&[vs], Some(&tri), true).is_none(), "warm_desc must fail the key");
}

#[test]
fn rect_gs_driver_failure_fails_the_key_with_one_call_and_no_gs_less_alias() {
    use std::sync::atomic::Ordering;

    use vesuvite_gpu_abi::GraphicsPrecompileStage;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let vs = real_shader("vertex", "1111222233330e04", sidecar::test_containers::minimal_vs_container());
    let ps = real_shader("pixel", "5555666677770e04", sidecar::test_containers::minimal_ps_dual_target_container());
    let rect = graphics_state(RECTANGLES as u32);
    let shaders = [vs, ps];
    let key = "rect_gs_driver_fail";
    let cases = [
        (true, GraphicsPrecompileStage::PreRast),
        (true, GraphicsPrecompileStage::Monolithic),
        (false, GraphicsPrecompileStage::Monolithic),
    ];
    for (gpl, fail) in cases {
        let mut backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
        backend.fail_stage = Some(fail);
        let caps = vesuvite_gpu_abi::HostBackend::capabilities(&backend);
        let _device = with_test_device(&caps);
        let alias = primary_alias_of(&backend, key, &shaders, &rect, false);
        let mono_alias = mono_alias_of(&backend, key, &shaders, &rect, false);
        let attempt = match fail {
            GraphicsPrecompileStage::PreRast => {
                HostPipeline::precompile_pre_rast_attempt(&backend, caps, &shaders, &rect, &alias)
            }
            _ => HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders, &rect, false, key, &mono_alias),
        };
        assert_eq!(attempt, PrecompileAttempt::Failed, "gpl={gpl} {fail:?}");
        assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 1, "gpl={gpl} {fail:?}: no GS-less retry");
        assert!(backend.pipeline_binary_get_sidecar(&alias).is_none(), "gpl={gpl} {fail:?}: primary alias");
        assert!(backend.pipeline_binary_get_sidecar(&mono_alias).is_none(), "gpl={gpl} {fail:?}: mono alias");
    }
}

#[test]
fn gpl_monolithic_precompile_binds_exact_mono_and_live_gpl_aliases() {
    use vesuvite_gpu_abi::GraphicsPrecompileStage;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let vs = real_shader("vertex", "1111222233330e05", sidecar::test_containers::minimal_vs_container());
    let ps = real_shader("pixel", "5555666677770e05", sidecar::test_containers::minimal_ps_dual_target_container());
    let cases = [
        (vec![vs.clone(), ps], graphics_state(RECTANGLES as u32), false, true, false),
        (vec![vs.clone()], graphics_state(3), true, false, true),
        (vec![vs], graphics_state(RECTANGLES as u32), true, true, true),
    ];
    for (shaders, g, quad, rects, quad_stage) in cases {
        let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
        let caps = vesuvite_gpu_abi::HostBackend::capabilities(&backend);
        let _device = with_test_device(&caps);
        let key = "gpl_mono_live_alias";
        let alias = primary_alias_of(&backend, key, &shaders, &g, quad);
        let mono_alias = mono_alias_of(&backend, key, &shaders, &g, quad);
        let attempt = HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders, &g, quad, key, &mono_alias);
        assert!(matches!(attempt, PrecompileAttempt::Ok(_)), "quad={quad} rects={rects}: {attempt:?}");
        let decode = |a: &[u8; 32]| {
            sidecar::decode(&backend.pipeline_binary_get_sidecar(a).expect("alias bound")).expect("sidecar decodes")
        };
        let mono = decode(&mono_alias);
        assert_eq!(mono.kind, sidecar::AliasKind::Monolithic);
        assert_eq!((mono.rects, mono.quad_stage), (rects, quad_stage), "mono quad={quad}");
        assert_eq!(backend.pipeline_binary_alias_keys(&mono_alias).map(|k| k.len()), Some(1));
        let live = decode(&alias);
        assert_eq!(live.kind, sidecar::AliasKind::Gpl);
        assert_eq!((live.rects, live.quad_stage), (rects, quad_stage), "live quad={quad}");
        assert_eq!(backend.pipeline_binary_alias_keys(&alias).map(|k| k.len()), Some(2), "pre-rast + frag stages");

        let mut frag_fail = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
        frag_fail.fail_stage = Some(GraphicsPrecompileStage::Frag);
        assert_eq!(
            HostPipeline::precompile_monolithic_attempt(&frag_fail, caps, &shaders, &g, quad, key, &mono_alias),
            PrecompileAttempt::Failed,
            "a missing exact frag stage fails the key"
        );
        assert!(frag_fail.pipeline_binary_get_sidecar(&alias).is_none(), "no live GPL alias without its frag stage");
    }
}

#[test]
fn t13b_request_key_and_alias_v2_completeness() {
    use vesuvite_shader::emit_spirv::{SpirvOptions, rect_list_gs_for_spirv};

    let vs_container = sidecar::test_containers::minimal_vs_container();
    let ps_container = sidecar::test_containers::minimal_ps_dual_target_container();

    let translate = |container: &[u8], opts: SpirvOptions| {
        vesuvite_shader::translate_selected(
            container,
            &SpirvOptions {
                host_wave: Some(vesuvite_shader::v2::ir::Width::W32),
                interface: Some(vesuvite_shader::ShaderInterface::Records { k_high: 0 }),
                ..opts
            },
        )
        .expect("translate container")
        .translated
        .shader
    };
    let vs_spv = translate(&vs_container, SpirvOptions::default());
    let ps_plain_spv = translate(
        &ps_container,
        SpirvOptions {
            quad_mask: false,
            dual_src_blend: false,
            ..SpirvOptions::default()
        },
    );
    let ps_quad_spv = translate(
        &ps_container,
        SpirvOptions {
            quad_mask: true,
            dual_src_blend: false,
            ..SpirvOptions::default()
        },
    );
    let ps_dual_spv = translate(
        &ps_container,
        SpirvOptions {
            quad_mask: false,
            dual_src_blend: true,
            ..SpirvOptions::default()
        },
    );
    let ps_quad_dual_spv = translate(
        &ps_container,
        SpirvOptions {
            quad_mask: true,
            dual_src_blend: true,
            ..SpirvOptions::default()
        },
    );
    let rect_gs_words = rect_list_gs_for_spirv(&vs_spv, Some(&ps_plain_spv))
        .expect("build real rect_list_gs_for_spirv");

    let stage_id_of = |stage: ShaderStage, bytes: &[u8], title_hash: u64, subgroup: Option<u32>| {
        ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), title_hash, subgroup).content()
    };
    let ps_stage_ids: HashSet<_> = [
        stage_id_of(ShaderStage::Pixel, ps_plain_spv.spirv_bytes(), 0xcccc_2222_dddd_3333, ps_plain_spv.required_subgroup_size),
        stage_id_of(ShaderStage::Pixel, ps_quad_spv.spirv_bytes(), 0xcccc_2222_dddd_3333, ps_quad_spv.required_subgroup_size),
        stage_id_of(ShaderStage::Pixel, ps_dual_spv.spirv_bytes(), 0xcccc_2222_dddd_3333, ps_dual_spv.required_subgroup_size),
        stage_id_of(
            ShaderStage::Pixel,
            ps_quad_dual_spv.spirv_bytes(),
            0xcccc_2222_dddd_3333,
            ps_quad_dual_spv.required_subgroup_size,
        ),
    ]
    .into();
    assert_eq!(ps_stage_ids.len(), 4, "real translator options must yield 4 distinct StageIds");
    let rect_gs_bytes = words_to_bytes(&rect_gs_words);
    let vs_title_hash = 0xaaaa_0000_bbbb_1111u64;
    let rect_gs_id = stage_id_of(ShaderStage::Geometry, &rect_gs_bytes, 0, None);
    let vs_id = stage_id_of(ShaderStage::Vertex, vs_spv.spirv_bytes(), vs_title_hash, vs_spv.required_subgroup_size);
    assert_ne!(rect_gs_id, vs_id);

    let rep_spirv_words: [u32; 13] = [
        0x0723_0203,
        0x0001_0500,
        0,
        8,
        0,
        (4u32 << 16) | 21,
        2,
        32,
        0,
        (4u32 << 16) | 43,
        2,
        3,
        999_999,
    ];
    let mut patched_rep_words = rep_spirv_words;
    patched_rep_words[12] = 2_097_151;
    let rep_orig_bytes = words_to_bytes(&rep_spirv_words);
    let rep_patched_bytes = words_to_bytes(&patched_rep_words);
    let rep_orig_stage_id = stage_id_of(ShaderStage::Vertex, &rep_orig_bytes, vs_title_hash, None);
    let rep_patched_stage_id = stage_id_of(ShaderStage::Vertex, &rep_patched_bytes, vs_title_hash, None);
    let vs_replacement_stage_ids: HashSet<_> = [vs_id, rep_orig_stage_id, rep_patched_stage_id].into();
    assert_eq!(
        vs_replacement_stage_ids.len(),
        3,
        "identical title hash with a replacement and another build of it must yield 3 distinct StageIds"
    );

    let vs = Arc::new(Shader {
        stage: "vertex",
        hash: "aaaa0000bbbb1111".to_owned(),
        container: Arc::new(vs_container.clone()),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records("vertex", &"aaaa0000bbbb1111"),
    });
    let ps = Arc::new(Shader {
        stage: "pixel",
        hash: "cccc2222dddd3333".to_owned(),
        container: Arc::new(ps_container),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records("pixel", &"cccc2222dddd3333"),
    });
    let mut g_tri = GraphicsState::default();
    g_tri.targets.num_render_targets = 1;
    g_tri.targets.rt_formats[0] = DxgiFormat(28);
    g_tri.blend = dual_src_blend(5, 6, 2, 1, 1);

    let mut g_dual = g_tri.clone();
    g_dual.blend = dual_src_blend(2, 17, 2, 1, 1);

    let mut g_rect = g_tri.clone();
    g_rect.topology = RECTANGLES as u32;

    let rep_empty = crate::shader_replace::replace_hash_from_raw(&[]);
    let rep_orig = crate::shader_replace::replace_hash_from_raw(&[("aaaa0000bbbb1111.vertex.spv", &rep_orig_bytes)]);
    let rep_patched =
        crate::shader_replace::replace_hash_from_raw(&[("aaaa0000bbbb1111.vertex.spv", &rep_patched_bytes)]);
    let mode = CacheModeSet::EMPTY;
    let mode_descbuf = mode.with_bit(CacheModeBit::Descbuf, true);

    let req_base = sidecar::RequestKey::of("t13b_key", &[vs.clone(), ps.clone()], Some(&g_tri), false);
    let alias_base = sidecar::alias_v2(&req_base, "build_v1", &rep_empty, mode);

    let alias_quad = sidecar::alias_v2(
        &sidecar::RequestKey::of("t13b_key", &[vs.clone(), ps.clone()], Some(&g_tri), true),
        "build_v1",
        &rep_empty,
        mode,
    );
    let alias_dual = sidecar::alias_v2(
        &sidecar::RequestKey::of("t13b_key", &[vs.clone(), ps.clone()], Some(&g_dual), false),
        "build_v1",
        &rep_empty,
        mode,
    );
    let alias_quad_dual = sidecar::alias_v2(
        &sidecar::RequestKey::of("t13b_key", &[vs.clone(), ps.clone()], Some(&g_dual), true),
        "build_v1",
        &rep_empty,
        mode,
    );
    let alias_rect = sidecar::alias_v2(
        &sidecar::RequestKey::of("t13b_key", &[vs.clone(), ps.clone()], Some(&g_rect), false),
        "build_v1",
        &rep_empty,
        mode,
    );
    let alias_build = sidecar::alias_v2(&req_base, "build_v2", &rep_empty, mode);
    let alias_replace_orig = sidecar::alias_v2(&req_base, "build_v1", &rep_orig, mode);
    let alias_replace_patched = sidecar::alias_v2(&req_base, "build_v1", &rep_patched, mode);
    let alias_mode = sidecar::alias_v2(&req_base, "build_v1", &rep_empty, mode_descbuf);

    let all: HashSet<[u8; 32]> = [
        alias_base,
        alias_quad,
        alias_dual,
        alias_quad_dual,
        alias_rect,
        alias_build,
        alias_replace_orig,
        alias_replace_patched,
        alias_mode,
    ]
    .into();
    assert_eq!(all.len(), 9);
}

fn input_element(name: &str, format: u32) -> vesuvite_gpu_abi::InputElement {
    vesuvite_gpu_abi::InputElement {
        semantic_name: name.to_owned(),
        semantic_index: 0,
        format: DxgiFormat(format),
        input_slot: 0,
        aligned_byte_offset: u32::MAX,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }
}

#[test]
fn f298_warm_desc_input_layout_and_graphics_id_match_live_and_monolithic_builds() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let vs = pretranslated_vs_io(
        "00000000000f2980",
        vec![io_sem("TEXCOORD", 0, 0, 2), io_sem("POSITION", 0, 1, 3)],
        vec![position_out()],
    );
    let shaders = [vs];
    let mut g = graphics_state(3);
    g.inputs = vec![input_element("POSITION", 6), input_element("TEXCOORD", 16)];
    g.depth.depth_enable = 1;
    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), false);
    let caps = backend.capabilities();
    let icaps = IdentityCaps::of(&caps);
    let mode = backend_mode(&backend);

    let desc = HostPipeline::warm_desc(&shaders, &g, false, &icaps).expect("warm desc");
    let layout: Vec<(&str, u32)> =
        desc.input_layout.iter().map(|e| (e.semantic_name.as_str(), e.aligned_byte_offset)).collect();
    assert_eq!(layout, [("TEXCOORD", 12), ("POSITION", 0)], "matched to VS input locations with resolved offsets");
    assert_eq!(desc.depth_stencil.base.depth_enable, 1, "warm keeps the live depth state");

    let expected = HostPipeline::expected_graphics_identity_digests(
        &shaders,
        &g,
        false,
        sidecar::AliasKind::Monolithic,
        &icaps,
        mode,
    )
    .expect("expected mono ids");
    assert_eq!(expected, sidecar::mono_identity_digests(&desc, &icaps, mode));
    let mut unmatched = desc.clone();
    unmatched.input_layout.clear();
    assert_ne!(sidecar::mono_identity_digests(&unmatched, &icaps, mode), expected, "input layout is part of GraphicsId");

    let key = "f298_warm_input_layout";
    let mono_alias = mono_alias_of(&backend, key, &shaders, &g, false);
    let attempt = HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders, &g, false, key, &mono_alias);
    assert!(matches!(attempt, PrecompileAttempt::Ok(_)), "{attempt:?}");
    let mono = sidecar::decode(&backend.pipeline_binary_get_sidecar(&mono_alias).expect("mono alias bound"))
        .expect("mono sidecar decodes");
    assert_eq!(mono.ids, expected, "monolithic precompile compiles the warm GraphicsId");

    let g_arc = Arc::new(g);
    let (_, live) = HostPipeline::build_with_backend(&backend, caps, &shaders, Some(&g_arc), false, Some(key))
        .expect("live build");
    let live = sidecar::decode(&live.expect("live sidecar")).expect("live sidecar decodes");
    assert_eq!(live.ids, expected, "live build compiles the warm GraphicsId");
}

#[test]
fn f303_stage_precompiles_bind_exact_pre_rast_and_frag_sidecars() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let vs = real_shader("vertex", "111122223333f303", sidecar::test_containers::minimal_vs_container());
    let ps = real_shader("pixel", "555566667777f303", sidecar::test_containers::minimal_ps_dual_target_container());
    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
    let caps = backend.capabilities();
    let _device = with_test_device(&caps);
    let mode = backend_mode(&backend);
    let keys_of = |a: &[u8; 32]| backend.pipeline_binary_alias_keys(a);
    let sidecar_of = |a: &[u8; 32]| backend.pipeline_binary_get_sidecar(a);

    for (n, (topology, rects)) in [(3, false), (RECTANGLES as u32, true)].into_iter().enumerate() {
        let g = graphics_state(topology);
        let shaders = [vs.clone(), ps.clone()];
        let alias = [0xA0 + n as u8; 32];
        let attempt = HostPipeline::precompile_pre_rast_attempt(&backend, caps, &shaders, &g, &alias);
        let PrecompileAttempt::Ok(res) = attempt else { panic!("pre-rast rects={rects}: {attempt:?}") };
        let id = HostPipeline::expected_pre_rast_stage_id(&shaders, &g, caps, mode).expect("expected pre-rast id");
        let meta = sidecar::decode_pre_rast_stage_sidecar(&sidecar_of(&alias).expect("stage sidecar bound"))
            .expect("pre-rast stage sidecar decodes");
        assert_eq!(meta, sidecar::PreRastStageSidecar { mesh: false, rects, pre_rast_id: id });
        assert_eq!(keys_of(&alias), res.binary_key.map(|k| vec![k]), "rects={rects}");
        assert!(sidecar::verify_pre_rast_stage_alias(&alias, false, rects, Some(id), keys_of, sidecar_of));
        assert!(!sidecar::verify_pre_rast_stage_alias(&alias, false, !rects, Some(id), keys_of, sidecar_of));
        assert!(!sidecar::verify_pre_rast_stage_alias(&alias, false, rects, Some([0; 32]), keys_of, sidecar_of));
    }

    let g = graphics_state(3);
    let cases = [
        (vec![vs.clone(), ps.clone()], false, true, false),
        (vec![vs.clone()], true, true, true),
        (vec![vs.clone()], false, false, false),
    ];
    for (n, (shaders, quad, has_ps, quad_stage)) in cases.into_iter().enumerate() {
        let aliases = [[0xC0 + n as u8; 32], [0xE0 + n as u8; 32]];
        let attempt = HostPipeline::precompile_frag_attempt(&backend, caps, &shaders, &g, quad, &[&aliases[0], &aliases[1]]);
        let PrecompileAttempt::Ok(res) = attempt else { panic!("frag case {n}: {attempt:?}") };
        let id = HostPipeline::expected_frag_stage_id(&shaders, &g, quad, mode).expect("expected frag id");
        for alias in &aliases {
            let meta = sidecar::decode_frag_stage_sidecar(&sidecar_of(alias).expect("stage sidecar bound"))
                .expect("frag stage sidecar decodes");
            assert_eq!(meta, sidecar::FragStageSidecar { has_ps, quad_stage, frag_id: id }, "case {n}");
            assert_eq!(
                sidecar::verify_frag_stage_alias(alias, has_ps, quad_stage, Some(id), keys_of, sidecar_of),
                res.binary_key.map(|k| vec![k]),
                "case {n}"
            );
            assert!(sidecar::verify_frag_stage_alias(alias, has_ps, !quad_stage, Some(id), keys_of, sidecar_of).is_none());
            assert!(sidecar::verify_frag_stage_alias(alias, has_ps, quad_stage, Some([0; 32]), keys_of, sidecar_of).is_none());
        }
    }
}

#[test]
fn f303_expected_identity_digests_match_precompiled_sidecars() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let cs = real_shader("compute", "9999aaaabbbbf303", sidecar::test_containers::minimal_cs_container());
    let vs = real_shader("vertex", "11112222333af303", sidecar::test_containers::minimal_vs_container());
    let ps = real_shader("pixel", "55556666777af303", sidecar::test_containers::minimal_ps_dual_target_container());
    for gpl in [true, false] {
        let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
        let caps = backend.capabilities();
        let _device = with_test_device(&caps);
        let icaps = IdentityCaps::of(&caps);
        let mode = backend_mode(&backend);
        let decode = |a: &[u8; 32]| {
            sidecar::decode(&backend.pipeline_binary_get_sidecar(a).expect("alias bound")).expect("sidecar decodes")
        };

        let compute = [cs.clone()];
        let attempt = HostPipeline::precompile_compute_attempt(&backend, &compute, "f303_cs");
        assert!(matches!(attempt, PrecompileAttempt::Ok(_)), "gpl={gpl}: {attempt:?}");
        let cs_alias = sidecar::alias_of_pending("f303_cs", &compute, None, false, mode);
        let expected_cs = HostPipeline::expected_compute_identity_digests(&compute, mode).expect("expected compute ids");
        assert_eq!(decode(&cs_alias).ids, expected_cs, "gpl={gpl}");

        let cases = [
            (vec![vs.clone(), ps.clone()], graphics_state(3), false),
            (vec![vs.clone()], graphics_state(3), true),
            (vec![vs.clone(), ps.clone()], graphics_state(RECTANGLES as u32), false),
        ];
        for (shaders, g, quad) in cases {
            let key = "f303_gfx";
            let alias = primary_alias_of(&backend, key, &shaders, &g, quad);
            let mono_alias = mono_alias_of(&backend, key, &shaders, &g, quad);
            let attempt = HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders, &g, quad, key, &mono_alias);
            assert!(matches!(attempt, PrecompileAttempt::Ok(_)), "gpl={gpl} quad={quad}: {attempt:?}");
            let expect = |kind| {
                HostPipeline::expected_graphics_identity_digests(&shaders, &g, quad, kind, &icaps, mode)
                    .expect("translated graphics key")
            };
            assert_eq!(decode(&mono_alias).ids, expect(sidecar::AliasKind::Monolithic), "gpl={gpl} quad={quad}");
            let primary_kind = if gpl { sidecar::AliasKind::Gpl } else { sidecar::AliasKind::Monolithic };
            let primary = decode(&alias);
            assert_eq!(primary.kind, primary_kind, "gpl={gpl} quad={quad}");
            assert_eq!(primary.ids, expect(primary_kind), "gpl={gpl} quad={quad}");
            let gpl_ids = expect(sidecar::AliasKind::Gpl);
            assert_eq!(
                HostPipeline::expected_pre_rast_stage_id(&shaders, &g, caps, mode),
                Some(gpl_ids[0]),
                "gpl={gpl} quad={quad} topology={}: pre-rast stage id is the live GPL PreRastId",
                g.topology
            );
            assert_eq!(
                HostPipeline::expected_frag_stage_id(&shaders, &g, quad, mode),
                Some(gpl_ids[1]),
                "gpl={gpl} quad={quad}: frag stage id is the live GPL FragId"
            );
            assert!(
                HostPipeline::expected_graphics_identity_digests(
                    &shaders,
                    &g,
                    quad,
                    sidecar::AliasKind::Compute,
                    &icaps,
                    mode
                )
                .is_none()
            );
        }
    }
}

#[test]
fn f303_bound_sidecar_rejects_swapped_stored_binary_key_from_fresh_state() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let _lock = sidecar::ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let shaders_of = |tag: &str| {
        (
            vec![real_shader("compute", &format!("9999aaaabbbb{tag}"), sidecar::test_containers::minimal_cs_container())],
            vec![
                real_shader("vertex", &format!("1111222233b3{tag}"), sidecar::test_containers::minimal_vs_container()),
                real_shader("pixel", &format!("5555666677b3{tag}"), sidecar::test_containers::minimal_ps_dual_target_container()),
            ],
        )
    };
    let g = graphics_state(3);
    for gpl in [true, false] {
        let tag = if gpl { "f3a1" } else { "f3a0" };
        let (compute, gfx) = shaders_of(tag);
        let store = Arc::new(PersistedBinaryStore::default());
        let backend = StatefulHostBackend::new(Arc::clone(&store), gpl);
        let caps = backend.capabilities();
        let _device = with_test_device(&caps);
        let mode = backend_mode(&backend);
        let key = "f303_bound";

        assert!(matches!(HostPipeline::precompile_compute_attempt(&backend, &compute, key), PrecompileAttempt::Ok(_)));
        let pre_alias = [0xB1; 32];
        assert!(matches!(HostPipeline::precompile_pre_rast_attempt(&backend, caps, &gfx, &g, &pre_alias), PrecompileAttempt::Ok(_)));
        let frag_aliases = [[0xB2; 32], [0xB3; 32]];
        let frag = HostPipeline::precompile_frag_attempt(&backend, caps, &gfx, &g, false, &[&frag_aliases[0], &frag_aliases[1]]);
        assert!(matches!(frag, PrecompileAttempt::Ok(_)), "gpl={gpl}: {frag:?}");
        let mono_alias = mono_alias_of(&backend, key, &gfx, &g, false);
        let mono = HostPipeline::precompile_monolithic_attempt(&backend, caps, &gfx, &g, false, key, &mono_alias);
        assert!(matches!(mono, PrecompileAttempt::Ok(_)), "gpl={gpl}: {mono:?}");

        let cs_alias = sidecar::alias_of_pending(key, &compute, None, false, mode);
        let primary_alias = primary_alias_of(&backend, key, &gfx, &g, false);
        let primary_kind = if gpl { sidecar::AliasKind::Gpl } else { sidecar::AliasKind::Monolithic };
        let (fresh_compute, fresh_gfx) = shaders_of(tag);
        let executables = [
            (cs_alias, sidecar::ExpectedStageIdentity::compute()),
            (primary_alias, sidecar::ExpectedStageIdentity::graphics(primary_kind, &fresh_gfx, &g, false)),
            (mono_alias, sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Monolithic, &fresh_gfx, &g, false)),
        ];
        let executable_ids: Vec<Vec<[u8; 32]>> = executables
            .iter()
            .map(|(alias, _)| {
                let sc = sidecar::decode(&store.get_sidecar(alias).expect("executable alias bound")).expect("sidecar decodes");
                assert!(sc.has_valid_evidence(alias, &store.alias_keys(alias).expect("keys")), "gpl={gpl}: v3 evidence");
                sc.ids
            })
            .collect();
        let pre_meta = sidecar::decode_pre_rast_stage_sidecar(&store.get_sidecar(&pre_alias).expect("pre-rast bound"))
            .expect("pre-rast sidecar decodes");
        let frag_meta = sidecar::decode_frag_stage_sidecar(&store.get_sidecar(&frag_aliases[0]).expect("frag bound"))
            .expect("frag sidecar decodes");

        let all_aliases = [cs_alias, primary_alias, mono_alias, pre_alias, frag_aliases[0], frag_aliases[1]];
        let all_keys: Vec<[u8; 32]> = {
            let mut keys: Vec<[u8; 32]> = all_aliases.iter().flat_map(|a| store.alias_keys(a).expect("alias keys")).collect();
            keys.sort_unstable();
            keys.dedup();
            keys
        };
        assert!(all_keys.len() >= 3, "gpl={gpl}: compute, stage and monolithic binaries are distinct");

        let verify_all = |label: &str, want: bool| {
            let fresh = StatefulHostBackend::new(Arc::clone(&store), gpl);
            let keys_of = |a: &[u8; 32]| fresh.pipeline_binary_alias_keys(a);
            let sidecar_of = |a: &[u8; 32]| fresh.pipeline_binary_get_sidecar(a);
            for ((alias, expected), ids) in executables.iter().zip(&executable_ids) {
                let resolved = sidecar::resolve_warm_alias_exact(alias, &expected.with_ids(ids.clone()), keys_of, sidecar_of);
                assert_eq!(resolved.is_some(), want, "gpl={gpl} {label}: {:?} executable alias", expected.kind);
            }
            let pre = sidecar::verify_pre_rast_stage_alias(
                &pre_alias,
                pre_meta.mesh,
                pre_meta.rects,
                Some(pre_meta.pre_rast_id),
                keys_of,
                sidecar_of,
            );
            assert_eq!(pre, want, "gpl={gpl} {label}: pre-rast stage alias");
            for alias in &frag_aliases {
                let frag = sidecar::verify_frag_stage_alias(
                    alias,
                    frag_meta.has_ps,
                    frag_meta.quad_stage,
                    Some(frag_meta.frag_id),
                    keys_of,
                    sidecar_of,
                );
                assert_eq!(frag.is_some(), want, "gpl={gpl} {label}: frag stage alias");
            }
        };
        verify_all("sealed", true);

        for alias in &all_aliases {
            let keys = store.alias_keys(alias).expect("alias keys");
            let raw = store.get_sidecar(alias).expect("alias sidecar");
            let other = *all_keys.iter().find(|k| !keys.contains(k)).expect("another persisted binary");
            let mut swapped = keys.clone();
            *swapped.last_mut().expect("non-empty keys") = other;
            assert!(store.put_alias_checked(*alias, &swapped, &raw, true), "gpl={gpl}: swap stays persisted");
            assert_eq!(store.alias_keys(alias), Some(swapped));
            assert_eq!(store.get_sidecar(alias), Some(raw), "gpl={gpl}: sidecar bytes unchanged");
        }
        verify_all("swapped", false);
        assert!(fresh_compute.iter().chain(&fresh_gfx).all(|s| s.translated.get().is_none()), "verification never translates");
    }
}

#[test]
fn f303_live_builds_seal_every_executable_alias_with_v3_evidence() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let cs = real_shader("compute", "9999aaaabbbbf3c0", sidecar::test_containers::minimal_cs_container());
    let vs = real_shader("vertex", "11112222333bf3c0", sidecar::test_containers::minimal_vs_container());
    let ps = real_shader("pixel", "55556666777bf3c0", sidecar::test_containers::minimal_ps_dual_target_container());
    let g = graphics_state(3);
    for gpl in [true, false] {
        let store = Arc::new(PersistedBinaryStore::default());
        let backend = StatefulHostBackend::new(Arc::clone(&store), gpl);
        let caps = backend.capabilities();
        let _device = with_test_device(&caps);
        let mode = backend_mode(&backend);
        let key = "f303_live";
        let compute = [cs.clone()];
        let gfx = [vs.clone(), ps.clone()];
        let g_arc = Arc::new(g.clone());
        let (_, cs_bytes) = HostPipeline::build_with_backend(&backend, caps, &compute, None, false, Some(key)).expect("live compute");
        let (_, gfx_bytes) = HostPipeline::build_with_backend(&backend, caps, &gfx, Some(&g_arc), false, Some(key)).expect("live graphics");
        let cs_alias = sidecar::alias_of_pending(key, &compute, None, false, mode);
        let primary_alias = primary_alias_of(&backend, key, &gfx, &g, false);
        let mono_alias = mono_alias_of(&backend, key, &gfx, &g, false);
        assert_eq!(store.get_sidecar(&cs_alias), cs_bytes, "gpl={gpl}: compute returns the persisted sealed bytes");
        assert_eq!(store.get_sidecar(&primary_alias), gfx_bytes, "gpl={gpl}: graphics returns the persisted sealed bytes");
        assert_eq!(store.get_sidecar(&mono_alias).is_some(), !gpl, "a cold GPL link holds stage keys, never a monolithic one");
        let bound = if gpl { &[cs_alias, primary_alias][..] } else { &[cs_alias, primary_alias, mono_alias][..] };
        for &alias in bound {
            let sc = sidecar::decode(&store.get_sidecar(&alias).expect("live alias bound")).expect("sidecar decodes");
            assert!(sc.has_valid_evidence(&alias, &store.alias_keys(&alias).expect("keys")), "gpl={gpl}: v3 evidence");
        }
        let before = store.get_sidecar(&primary_alias);
        assert!(HostPipeline::build_with_backend(&backend, caps, &gfx, Some(&g_arc), false, Some(key)).is_some());
        assert_eq!(store.get_sidecar(&primary_alias), before, "gpl={gpl}: a rebuild keeps the sealed record");
    }
}

fn f303_stale_v2_fixture(
    gpl: bool,
    tag: &str,
) -> (Vec<Arc<Shader>>, GraphicsState, [u8; 32], sidecar::PipelineSidecar, Vec<[u8; 32]>, Vec<[u8; 32]>) {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let gfx = vec![
        real_shader("vertex", &format!("1111222233d3{tag}"), sidecar::test_containers::minimal_vs_container()),
        real_shader("pixel", &format!("5555666677d3{tag}"), sidecar::test_containers::minimal_ps_dual_target_container()),
    ];
    let g = graphics_state(3);
    let key = "f303_stale_v2";
    let scratch = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
    let caps = scratch.capabilities();
    let alias = primary_alias_of(&scratch, key, &gfx, &g, false);
    let mono_alias = mono_alias_of(&scratch, key, &gfx, &g, false);
    let attempt = HostPipeline::precompile_monolithic_attempt(&scratch, caps, &gfx, &g, false, key, &mono_alias);
    assert!(matches!(attempt, PrecompileAttempt::Ok(_)), "gpl={gpl}: {attempt:?}");
    let mut meta = sidecar::decode(&scratch.pipeline_binary_get_sidecar(&alias).expect("primary sealed")).expect("decodes");
    meta.evidence = None;
    let fresh_keys = scratch.pipeline_binary_alias_keys(&alias).expect("fresh keys");
    let stale_keys: Vec<[u8; 32]> = (0..fresh_keys.len()).map(|i| [0xE0 + i as u8; 32]).collect();
    assert!(stale_keys.iter().all(|k| !fresh_keys.contains(k)));
    (gfx, g, alias, meta, fresh_keys, stale_keys)
}

#[test]
fn f303_failed_bind_over_legacy_v2_alias_never_seals_stale_keys() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::build::bind_live_sealed;

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _device = with_test_device(&test_support::caps(1));
    for gpl in [true, false] {
        let (gfx, g, alias, meta, fresh_keys, stale_keys) = f303_stale_v2_fixture(gpl, if gpl { "f3d1" } else { "f3d0" });
        let expected = sidecar::ExpectedStageIdentity::graphics(meta.kind, &gfx, &g, false).with_ids(meta.ids.clone());
        let store = Arc::new(PersistedBinaryStore::default());
        let backend = StatefulHostBackend::new(Arc::clone(&store), gpl);
        let extra = [0xEF; 32];
        for k in stale_keys.iter().chain(&fresh_keys).chain([&extra]) {
            store.put_binary(*k, vec![0x5A; 8]);
        }
        let legacy = sidecar::encode(&meta);
        assert!(store.put_alias_checked(alias, &stale_keys, &legacy, true), "gpl={gpl}: legacy v2 alias persisted");
        let exact = |want: &sidecar::ExpectedStageIdentity| {
            sidecar::check_warm_alias_exact(
                &alias,
                want,
                |a| backend.pipeline_binary_alias_keys(a),
                |a| backend.pipeline_binary_get_sidecar(a),
            )
            .is_some()
        };
        let untouched = |label: &str| {
            assert_eq!(store.get_sidecar(&alias), Some(legacy.clone()), "gpl={gpl} {label}: legacy sidecar untouched");
            assert_eq!(store.alias_keys(&alias), Some(stale_keys.clone()), "gpl={gpl} {label}: stale keys untouched");
            assert!(!exact(&expected), "gpl={gpl} {label}: legacy alias never resolves");
        };
        untouched("before");

        assert_eq!(bind_live_sealed(&backend, &alias, &meta, |_| {}), None, "gpl={gpl}: a no-op bind never seals");
        untouched("no-op bind");

        let wrong_arity: Vec<[u8; 32]> = fresh_keys.iter().copied().chain([extra]).collect();
        let wrong = bind_live_sealed(&backend, &alias, &meta, |bytes| {
            let _ = store.put_alias_checked(alias, &wrong_arity, bytes, true);
        });
        assert_eq!(wrong, None, "gpl={gpl}: the provisional stays arity-gated");
        untouched("wrong-arity bind");

        let sealed = bind_live_sealed(&backend, &alias, &meta, |bytes| {
            let _ = store.put_alias_checked(alias, &fresh_keys, bytes, true);
        })
        .expect("a real rebind seals");
        assert_eq!(store.get_sidecar(&alias), Some(sealed), "gpl={gpl}: sealed bytes persisted");
        assert_eq!(store.alias_keys(&alias), Some(fresh_keys.clone()), "gpl={gpl}: sealed over the freshly bound keys");
        assert!(exact(&expected.with_keys(fresh_keys.clone())), "gpl={gpl}: sealed alias resolves exactly");
    }
}

#[test]
fn f303_failed_gpl_stage_precompile_never_seals_stale_legacy_alias() {
    use vesuvite_gpu_abi::GraphicsPrecompileStage;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _device = with_test_device(&test_support::caps(1));
    let (gfx, g, alias, meta, fresh_keys, stale_keys) = f303_stale_v2_fixture(true, "f3e1");
    let expected = sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Gpl, &gfx, &g, false).with_ids(meta.ids.clone());
    let key = "f303_stale_v2";
    let legacy = sidecar::encode(&meta);
    for fail in [Some(GraphicsPrecompileStage::PreRast), Some(GraphicsPrecompileStage::Frag), None] {
        let store = Arc::new(PersistedBinaryStore::default());
        let mut backend = StatefulHostBackend::new(Arc::clone(&store), true);
        backend.fail_stage = fail;
        let caps = backend.capabilities();
        for k in &stale_keys {
            store.put_binary(*k, vec![0x5A; 8]);
        }
        assert!(store.put_alias_checked(alias, &stale_keys, &legacy, true), "{fail:?}: legacy v2 alias persisted");
        let mono_alias = mono_alias_of(&backend, key, &gfx, &g, false);
        let attempt = HostPipeline::precompile_monolithic_attempt(&backend, caps, &gfx, &g, false, key, &mono_alias);
        let resolves = |want: &sidecar::ExpectedStageIdentity| {
            sidecar::check_warm_alias_exact(
                &alias,
                want,
                |a| backend.pipeline_binary_alias_keys(a),
                |a| backend.pipeline_binary_get_sidecar(a),
            )
            .is_some()
        };
        if fail.is_some() {
            assert_eq!(attempt, PrecompileAttempt::Failed, "{fail:?}: a missing GPL stage fails the key");
            assert_eq!(store.get_sidecar(&alias), Some(legacy.clone()), "{fail:?}: legacy sidecar untouched");
            assert_eq!(store.alias_keys(&alias), Some(stale_keys.clone()), "{fail:?}: stale keys never sealed");
            assert!(!resolves(&expected), "{fail:?}: legacy alias never resolves");
        } else {
            assert!(matches!(attempt, PrecompileAttempt::Ok(_)), "{attempt:?}");
            assert_eq!(store.alias_keys(&alias), Some(fresh_keys.clone()), "sealed over exactly this precompile's stage keys");
            assert!(resolves(&expected.with_keys(fresh_keys.clone())), "sealed GPL alias resolves exactly");
        }
    }
}

/// A vertex module declaring `Position` (`%7`) and one `vec4` output `%8` at `Location 0`.
fn vs_vec4_location0_words() -> Vec<u32> {
    vec![
        0x0723_0203, 0x0001_0500, 0, 10, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (7 << 16) | 15, 0, 1, 0x6e69_616d, 0, 7, 8,
        (4 << 16) | 71, 7, 11, 0,
        (4 << 16) | 71, 8, 30, 0,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (3 << 16) | 22, 4, 32,
        (4 << 16) | 23, 5, 4, 4,
        (4 << 16) | 32, 6, 3, 5,
        (4 << 16) | 59, 6, 7, 3,
        (4 << 16) | 59, 6, 8, 3,
        (5 << 16) | 54, 2, 1, 0, 3,
        (2 << 16) | 248, 9,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ]
}

/// The per-vertex lane count of each variable decorated `Location loc` (one array level unwrapped).
fn location_lanes(words: &[u32], loc: u32) -> Vec<u32> {
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16).max(1) as usize;
        insts.push(&words[at..at + n]);
        at += n;
    }
    let def = |id: u32| {
        insts.iter().copied().find(|i| match i[0] as u16 {
            59 => i[2] == id,
            21 | 22 | 23 | 28 | 32 => i[1] == id,
            _ => false,
        })
    };
    insts
        .iter()
        .filter(|i| i[0] as u16 == 71 && i[2] == 30 && i[3] == loc)
        .map(|d| {
            let var = def(d[1]).expect("variable");
            let mut ty = def(def(var[1]).expect("pointer")[3]).expect("value type");
            if ty[0] as u16 == 28 {
                ty = def(ty[2]).expect("array element");
            }
            if ty[0] as u16 == 23 { ty[3] } else { 1 }
        })
        .collect()
}

#[test]
fn f497_rect_gs_reads_the_cached_split_vs_words_not_the_empty_reflection() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    let vs_words = vs_vec4_location0_words();
    vesuvite_shader::emit_spirv::validate_spirv(&vs_words).expect("self-validate test VS");
    let lone_xy = IoSemantic { comp: 9, cols: 2, ..io_sem("TEXCOORD", 0, 0, 8) };
    let spv = make_spv(vesuvite_shader::HwStage::Vs, Vec::new(), vec![position_out(), lone_xy], None);
    assert!(spv.spirv.is_empty(), "shader_cache keeps the module out of the reflection");
    let tr = Translated {
        host: spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(spv)),
        spirv_bytes: Some(crate::pipeline::SpirvBytes::resident(Arc::from(words_to_bytes(&vs_words)))),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Vs),
        roots: Vec::new(),
    };
    let vs = test_shader("vertex", "00000000000f4970");
    assert!(vs.translated.set(Some(tr)).is_ok());

    let check_gs = |gs: &ShaderBytecode, path: &str| {
        let words: Vec<u32> = gs.bytes().chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        vesuvite_shader::emit_spirv::validate_spirv(&words).unwrap_or_else(|e| panic!("{path}: self-validate GS: {e}"));
        if vesuvite_shader::spirv_val::is_available_for("vulkan1.3")
            && let Err(err) = vesuvite_shader::spirv_val::validate_words(&words, "vulkan1.3")
        {
            panic!("{path}: spirv-val failed:\n{err}");
        }
        assert_eq!(location_lanes(&words, 0), vec![4, 4], "{path}: the VS declares a vec4, never the semantic's vec2");
    };

    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), false);
    let icaps = IdentityCaps::of(&backend.capabilities());
    let desc = HostPipeline::warm_desc(&[vs.clone()], &graphics_state(RECTANGLES as u32), false, &icaps)
        .expect("live graphics desc with the rectangle stage");
    check_gs(desc.gs.as_ref().expect("rectangle GS"), "full_graphics");

    let tr = vs.translated().expect("pretranslated VS");
    let (first_bc, first_spv) =
        spirv_bytecode(&vs, tr, ShaderStage::Vertex, false, false).expect("pre-rast vertex bytecode");
    let shaders = [vs.clone()];
    let gs = super::rect_list_gs(&first_bc, first_spv.as_deref(), None, &shaders).expect("pre-rast rectangle GS");
    check_gs(&gs, "pre_rast");

    let empty = first_bc.with_bytes(Arc::from(Vec::<u8>::new()));
    assert!(
        super::rect_list_gs(&empty, first_spv.as_deref(), None, &shaders).is_none(),
        "empty vertex words fail closed, never a semantic-guessed vec2"
    );
}

#[test]
fn build_stage_meta_translated_uses_spirv_reflection_without_host_fallback() {
    use vesuvite_shader::RootType;
    use vesuvite_shader::emit::UserData;
    use vesuvite_shader::emit::sites::SLOT_RTAS;
    use vesuvite_shader::emit_spirv::{RootBinding, RootDescKind};

    let cs = test_shader("compute", "000000000000b301");
    let mut spv = make_spv(vesuvite_shader::HwStage::Cs, Vec::new(), Vec::new(), None);
    spv.user_data = vec![UserData { index: 5, slot: 2, root: RootType::Constants, dword: 1 }];
    spv.root_bindings = vec![
        RootBinding { kind: RootDescKind::Cbv, slot: 3 },
        RootBinding { kind: RootDescKind::Srv, slot: 7 },
    ];
    spv.workgroup_size = Some([16, 4, 2]);

    let mut host = spv.to_host_shader();
    host.user_data = vec![UserData { index: 0, slot: 9, root: RootType::Table, dword: 0 }];
    host.root_cbvs = vec![10];
    host.root_srvs = vec![11, SLOT_RTAS + 1];
    host.root_uavs = vec![12, crate::rt::SLOT_INSTANCES + 3];

    let tr = Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: Some([64, 1, 1]),
        replaced: false,
        spirv: Some(Arc::new(spv.clone())),
        spirv_bytes: None,
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Cs),
        roots: Vec::new(),
    };

    let stage = build_stage_meta(&cs, &tr, Some(&spv), false, false, true);
    assert_eq!((stage.user_data, stage.spv.user_data_dwords), (None, 0), "its push plan says what it is given, not the host's words");
    assert!(stage.spv.user_data.is_empty() && stage.spv.root_bindings.is_empty() && !stage.spv.uses_bda_user_data);
    assert_eq!((stage.spv.rtas_mask, stage.spv.rt_instances_mask), (0, 0), "the host names ray slots of a replacement alone");
    assert!(!stage.spv.is_pixel);
    assert_eq!(stage.spv.workgroup_size, Some([16, 4, 2]));
}

#[test]
#[should_panic(expected = "missing SpirvShader reflection")]
fn build_stage_meta_panics_when_translated_stage_misses_spirv() {
    let cs = test_shader("compute", "000000000000b302");
    let spv = make_spv(vesuvite_shader::HwStage::Cs, Vec::new(), Vec::new(), None);
    let tr = Translated {
        host: spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: None,
        spirv_bytes: None,
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Cs),
        roots: Vec::new(),
    };
    let _ = build_stage_meta(&cs, &tr, None, false, false, true);
}

#[test]
#[should_panic(expected = "missing SpirvShader reflection")]
fn build_stage_meta_panics_when_replaced_quad_pixel_misses_spirv() {
    let ps = test_shader("pixel", "000000000000b303");
    let spv = make_spv(vesuvite_shader::HwStage::Ps, Vec::new(), Vec::new(), None);
    let tr = Translated {
        host: spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        spirv: None,
        spirv_bytes: None,
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    };
    let _ = build_stage_meta(&ps, &tr, None, true, false, false);
}

#[test]
#[should_panic(expected = "missing SpirvShader reflection")]
fn build_stage_meta_panics_when_replaced_dual_src_pixel_misses_spirv() {
    let ps = test_shader("pixel", "000000000000b304");
    let spv = make_spv(vesuvite_shader::HwStage::Ps, Vec::new(), Vec::new(), None);
    let tr = Translated {
        host: spv.to_host_shader(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        spirv: None,
        spirv_bytes: None,
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    };
    let _ = build_stage_meta(&ps, &tr, None, false, true, false);
}

#[test]
fn build_stage_meta_replacement_preserves_host_reflection_and_local_size() {
    use vesuvite_shader::RootType;
    use vesuvite_shader::emit::UserData;
    use vesuvite_shader::emit::sites::{RTAS_VIEWS, SLOT_RTAS};
    use vesuvite_shader::emit_spirv::{RootBinding, RootDescKind};

    let cs_words = [
        0x0723_0203,
        0x0001_0500,
        0,
        10,
        0,
        (2u32 << 16) | 17,
        1,
        (6u32 << 16) | 16,
        4,
        17,
        8,
        4,
        2,
    ];
    let cs = test_shader("compute", "000000000000b305");
    let mut host = make_spv(vesuvite_shader::HwStage::Cs, Vec::new(), Vec::new(), None).to_host_shader();
    host.user_data = vec![UserData { index: 3, slot: 1, root: RootType::Constants, dword: 0 }];
    host.root_cbvs = vec![0, 4];
    host.root_srvs = vec![2, SLOT_RTAS, SLOT_RTAS + 2, SLOT_RTAS + RTAS_VIEWS];
    host.root_uavs = vec![
        5,
        crate::rt::SLOT_INSTANCES + 1,
        crate::rt::SLOT_INSTANCES + 3,
        crate::rt::SLOT_POOL,
    ];

    let tr_inline = Translated {
        host: host.clone(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        spirv: None,
        spirv_bytes: Some(crate::pipeline::SpirvBytes::replacement(Arc::from(words_to_bytes(&cs_words)))),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Cs),
        roots: Vec::new(),
    };
    let inline = build_stage_meta(&cs, &tr_inline, None, false, false, true);
    assert_eq!(inline.user_data, Some((0, 4)));
    assert_eq!(inline.spv.user_data, host.user_data);
    assert_eq!(inline.spv.user_data_dwords, 4);
    assert!(!inline.spv.uses_bda_user_data);
    assert_eq!(inline.spv.rtas_mask, 0b0101);
    assert_eq!(inline.spv.rt_instances_mask, 0b1010);
    assert_eq!(
        inline.spv.root_bindings,
        vec![
            RootBinding { kind: RootDescKind::Cbv, slot: 0 },
            RootBinding { kind: RootDescKind::Cbv, slot: 4 },
            RootBinding { kind: RootDescKind::Srv, slot: 2 },
            RootBinding { kind: RootDescKind::Srv, slot: SLOT_RTAS + RTAS_VIEWS },
            RootBinding { kind: RootDescKind::Uav, slot: 5 },
            RootBinding { kind: RootDescKind::Uav, slot: crate::rt::SLOT_POOL },
        ]
    );
    assert!(!inline.spv.is_pixel);
    assert_eq!(inline.spv.workgroup_size, Some([8, 4, 2]));

    let mut bda_host = host;
    bda_host.user_data = vec![UserData {
        index: vesuvite_gpu_abi::INLINE_USER_DATA_CS,
        slot: 1,
        root: RootType::Constants,
        dword: 0,
    }];
    let tr_bda = Translated {
        host: bda_host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: Some([16, 2, 1]),
        replaced: true,
        spirv: None,
        spirv_bytes: Some(crate::pipeline::SpirvBytes::replacement(Arc::from(words_to_bytes(&cs_words)))),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Cs),
        roots: Vec::new(),
    };
    let bda = build_stage_meta(&cs, &tr_bda, None, false, false, true);
    let expected_cs_bda = (vesuvite_gpu_abi::INLINE_USER_DATA_CS + 1).next_multiple_of(4);
    assert_eq!(bda.user_data, Some((0, expected_cs_bda)));
    assert_eq!(bda.spv.user_data_dwords, expected_cs_bda);
    assert!(bda.spv.uses_bda_user_data);
    assert_eq!(bda.spv.workgroup_size, Some([16, 2, 1]));

    let ps = test_shader("pixel", "000000000000b306");
    let mut ps_host = make_spv(vesuvite_shader::HwStage::Ps, Vec::new(), Vec::new(), None).to_host_shader();
    ps_host.user_data = vec![UserData {
        index: vesuvite_gpu_abi::INLINE_USER_DATA_GFX - 1,
        slot: 0,
        root: RootType::Constants,
        dword: 0,
    }];
    let tr_ps_inline = Translated {
        host: ps_host.clone(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        spirv: None,
        spirv_bytes: None,
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    };
    let ps_inline = build_stage_meta(&ps, &tr_ps_inline, None, false, false, false);
    assert!(ps_inline.spv.is_pixel);
    assert!(!ps_inline.spv.uses_bda_user_data);
    assert_eq!(ps_inline.spv.workgroup_size, None);

    ps_host.user_data = vec![UserData {
        index: vesuvite_gpu_abi::INLINE_USER_DATA_GFX,
        slot: 0,
        root: RootType::Constants,
        dword: 0,
    }];
    let tr_ps_bda = Translated {
        host: ps_host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        spirv: None,
        spirv_bytes: None,
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
        roots: Vec::new(),
    };
    let ps_bda = build_stage_meta(&ps, &tr_ps_bda, None, false, false, false);
    assert!(ps_bda.spv.is_pixel);
    assert!(ps_bda.spv.uses_bda_user_data);
}

#[test]
fn p0_14_frag_desc_requires_translated_stage0_and_unreplaced_spirv() {
    use std::sync::atomic::Ordering;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let ps = test_shader("pixel", "00000000000014a0");
    assert!(ps.translated.set(Some(pixel_translated(Vec::new(), 10, 4))).is_ok());

    let tri = graphics_state(3);
    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
    let caps = backend.capabilities();
    let alias = [0x14; 32];

    let vs_untranslated = test_shader("vertex", "00000000000014a1");
    assert!(vs_untranslated.translated.set(None).is_ok());
    assert_eq!(
        HostPipeline::precompile_frag_attempt(&backend, caps, &[vs_untranslated, ps.clone()], &tri, false, &[&alias]),
        PrecompileAttempt::Untranslated
    );

    let vs_no_spv = test_shader("vertex", "00000000000014a2");
    let vs_host = make_spv(vesuvite_shader::HwStage::Vs, Vec::new(), Vec::new(), None).to_host_shader();
    let vs_bytes: Arc<[u8]> = Arc::from(words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 8, 0]));
    let tr_no_spv = Translated {
        host: vs_host.clone(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: None,
        spirv_bytes: Some(crate::pipeline::SpirvBytes::resident(vs_bytes.clone())),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Vs),
        roots: Vec::new(),
    };
    assert!(vs_no_spv.translated.set(Some(tr_no_spv)).is_ok());
    assert_eq!(
        HostPipeline::precompile_frag_attempt(&backend, caps, &[vs_no_spv, ps.clone()], &tri, false, &[&alias]),
        PrecompileAttempt::Untranslated
    );
    assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 0);

    let vs_replaced = test_shader("vertex", "00000000000014a3");
    let tr_replaced = Translated {
        host: vs_host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        spirv: None,
        spirv_bytes: Some(crate::pipeline::SpirvBytes::replacement(vs_bytes)),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Vs),
        roots: Vec::new(),
    };
    assert!(vs_replaced.translated.set(Some(tr_replaced)).is_ok());
    assert!(matches!(
        HostPipeline::precompile_frag_attempt(&backend, caps, &[vs_replaced, ps], &tri, false, &[&alias]),
        PrecompileAttempt::Ok(_)
    ));
}

#[test]
fn p0_14_link_failure_maps_to_failed_and_missing_code_maps_to_untranslated() {
    use std::sync::atomic::Ordering;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::PrecompileAttempt;

    let tri = graphics_state(3);
    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
    let caps = backend.capabilities();
    let alias = [0x15; 32];

    let vs_split = pretranslated_vs(
        "00000000000014b1",
        vec![
            IoSemantic { col: 0, cols: 2, ..io_sem("TEXCOORD", 0, 1, 1) },
            IoSemantic { col: 2, cols: 2, ..io_sem("TEXCOORD", 1, 2, 2) },
        ],
    );
    let packed = |index, col| IoSemantic { col, cols: 2, ..io_sem("TEXCOORD", index, 0, 10) };
    let ps_split = test_shader("pixel", "00000000000014b2");
    assert!(ps_split.translated.set(Some(pixel_translated(vec![packed(0, 0), packed(1, 2)], 10, 4))).is_ok());

    let shaders_split = [vs_split.clone(), ps_split];
    let mono_split = mono_alias_of(&backend, "p0_14_split", &shaders_split, &tri, false);
    assert_eq!(
        HostPipeline::precompile_frag_attempt(&backend, caps, &shaders_split, &tri, false, &[&alias]),
        PrecompileAttempt::Failed
    );
    assert_eq!(
        HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders_split, &tri, false, "p0_14_split", &mono_split),
        PrecompileAttempt::Failed
    );

    let make_ps_with_bytes = |hash: &str, bytes: Option<Vec<u8>>| {
        let spv = make_spv(vesuvite_shader::HwStage::Ps, Vec::new(), Vec::new(), None);
        let tr = Translated {
            host: spv.to_host_shader(),
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            spirv: Some(Arc::new(spv)),
            spirv_bytes: bytes.map(|b| crate::pipeline::SpirvBytes::resident(Arc::from(b))),
            final_memo: crate::pipeline::FinalBytecodeMemo::default(),
            layout: crate::pipeline::interface::tests::stage_layout(vesuvite_shader::HwStage::Ps),
            roots: Vec::new(),
        };
        let ps = test_shader("pixel", hash);
        assert!(ps.translated.set(Some(tr)).is_ok());
        ps
    };

    for (hash, bytes) in [
        ("00000000000014b3", vec![0u8; 16]),
        ("00000000000014b4", [words_to_bytes(&[0x0723_0203, 0x0001_0500, 0, 8, 0]), vec![0, 0]].concat()),
    ] {
        let ps_bad = make_ps_with_bytes(hash, Some(bytes));
        let shaders_bad = [vs_split.clone(), ps_bad];
        let mono_bad = mono_alias_of(&backend, hash, &shaders_bad, &tri, false);
        assert_eq!(
            HostPipeline::precompile_frag_attempt(&backend, caps, &shaders_bad, &tri, false, &[&alias]),
            PrecompileAttempt::Failed
        );
        assert_eq!(
            HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders_bad, &tri, false, hash, &mono_bad),
            PrecompileAttempt::Failed
        );
    }

    let ps_missing_code = make_ps_with_bytes("00000000000014b5", None);
    let shaders_missing = [vs_split, ps_missing_code];
    let mono_missing = mono_alias_of(&backend, "p0_14_missing", &shaders_missing, &tri, false);
    assert_eq!(
        HostPipeline::precompile_frag_attempt(&backend, caps, &shaders_missing, &tri, false, &[&alias]),
        PrecompileAttempt::Untranslated
    );
    assert_eq!(
        HostPipeline::precompile_monolithic_attempt(
            &backend,
            caps,
            &shaders_missing,
            &tri,
            false,
            "p0_14_missing",
            &mono_missing,
        ),
        PrecompileAttempt::Untranslated
    );
    assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn p1_18_match_input_layout_fails_closed_on_missing_or_unmatched_semantics() {
    use std::sync::atomic::Ordering;

    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    use super::{PrecompileAttempt, match_input_layout};

    let pos = input_element("POSITION", 6);
    let uv = input_element("TEXCOORD", 16);
    let col = input_element("COLOR", 28);
    let unknown_pos = input_element("POSITION", 0);

    assert_eq!(match_input_layout(&[pos.clone()], &[]).unwrap().len(), 1);
    assert!(match_input_layout(&[], &[]).unwrap().is_empty());

    let sv_only = [
        io_sem("SV_VertexID", 0, 0, 1),
        io_sem("sv_instanceid", 0, 1, 2),
        IoSemantic { per_primitive: true, ..io_sem("PRIM", 0, 2, 3) },
    ];
    assert!(match_input_layout(&[], &sv_only).unwrap().is_empty());
    assert!(match_input_layout(&[pos.clone()], &sv_only).unwrap().is_empty());

    assert!(match_input_layout(&[], &[io_sem("POSITION", 0, 0, 1)]).is_err());
    assert!(match_input_layout(&[col], &[io_sem("POSITION", 0, 0, 1)]).is_err());
    assert!(match_input_layout(&[pos.clone()], &[io_sem("POSITION", 0, 0, 1), io_sem("NORMAL", 0, 1, 2)]).is_err());
    assert!(match_input_layout(&[unknown_pos], &[io_sem("POSITION", 0, 0, 1)]).is_err());

    let sparse = match_input_layout(
        &[pos.clone(), uv],
        &[
            io_sem("SV_VertexID", 0, 5, 1),
            io_sem("texcoord", 0, 2, 2),
            io_sem("POSITION", 0, 0, 3),
        ],
    )
    .expect("sparse required semantics with valid matches succeed");
    assert_eq!(sparse.len(), 3);
    assert_eq!((sparse[0].semantic_name.as_str(), sparse[0].aligned_byte_offset), ("POSITION", 0));
    assert_eq!(sparse[1].format, DxgiFormat::UNKNOWN);
    assert_eq!((sparse[2].semantic_name.as_str(), sparse[2].aligned_byte_offset), ("TEXCOORD", 12));

    let vs = pretranslated_vs_io(
        "00000000000018a1",
        vec![io_sem("POSITION", 0, 0, 2), io_sem("NORMAL", 0, 1, 3)],
        vec![position_out()],
    );
    let mut g = graphics_state(3);
    g.inputs = vec![pos];
    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), false);
    let caps = backend.capabilities();
    let icaps = IdentityCaps::of(&caps);
    let shaders = [vs];
    let mono = mono_alias_of(&backend, "p1_18_missing", &shaders, &g, false);
    assert!(HostPipeline::warm_desc(&shaders, &g, false, &icaps).is_none());
    assert_eq!(
        HostPipeline::precompile_monolithic_attempt(&backend, caps, &shaders, &g, false, "p1_18_missing", &mono),
        PrecompileAttempt::Failed
    );
    let g_arc = Arc::new(g);
    assert!(HostPipeline::build_with_backend(&backend, caps, &shaders, Some(&g_arc), false, Some("p1_18_missing")).is_none());
    assert_eq!(backend.precompile_calls.load(Ordering::Relaxed), 0);
    assert_eq!(backend.live_graphics_creates.load(Ordering::Relaxed), 0);
}

#[test]
fn host_pipeline_shares_graphics_arc_and_rebuilds_probe_descs() {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let cs = real_shader("compute", "aaaa111122223333", sidecar::test_containers::minimal_cs_container());
    let vs = real_shader("vertex", "bbbb111122223333", sidecar::test_containers::minimal_vs_container());
    let ps = real_shader("pixel", "cccc111122223333", sidecar::test_containers::minimal_ps_dual_target_container());
    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), false);
    let caps = backend.capabilities();

    let _device = with_test_device(&caps);
    let (hp_cs, _) = HostPipeline::build_with_backend(&backend, caps, &[cs], None, false, None).expect("compute");
    assert!(hp_cs.graphics.is_none());
    assert!(hp_cs.probe_graphics_desc_with_caps(&caps).is_none());
    let cs_desc = hp_cs.probe_compute_desc().expect("probe compute desc");
    assert_ne!(cs_desc.cache_key, 0);
    assert!(!cs_desc.cs.bytes().is_empty());

    let mut g = graphics_state(3);
    g.depth_bounds = true;
    g.sample_mask = 0x5;
    let g_arc = Arc::new(g);
    let (hp_gfx, _) =
        HostPipeline::build_with_backend(&backend, caps, &[vs, ps], Some(&g_arc), false, None).expect("graphics");
    let shared = hp_gfx.graphics.as_ref().expect("shared graphics arc");
    assert!(Arc::ptr_eq(shared, &g_arc));
    assert!(hp_gfx.probe_compute_desc().is_none());
    let gfx_desc = hp_gfx.probe_graphics_desc_with_caps(&caps).expect("probe graphics desc");
    assert!(gfx_desc.vs.is_some());
    assert!(gfx_desc.ps.is_some());
    assert_eq!(gfx_desc.sample_mask, 0x5);
    assert_ne!(gfx_desc.cache_key, 0);
}
