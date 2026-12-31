use super::*;
use super::child::{ChildOutcome, run_set0_child, set0_child_active, set0_child_done};

const CACHE_RELOAD_CHILD: &str = "pipelines::vk_pipeline_cache_save_and_reload_child";
const CACHE_CROSS_DEVICE_CHILD: &str = "pipelines::vk_pipeline_cache_cross_device_hit_and_no_bloat_child";
const CACHE_PREWARM_CHILD: &str = "pipelines::vk_pipeline_cache_prewarm_private_cache_merges_on_flush_child";
const CACHE_SHRINK_CHILD: &str = "pipelines::vk_pipeline_cache_preserves_larger_file_on_shrink_child";
const NO_SET: &str = "no final set 0";

// These tests need vesuvite's own VkPipelineCache file, which NVIDIA defaults replace with the binary store or the driver's cache, and which shader objects do not use.
fn run_app_cache_child(child: &str) {
    let envs = [("VSV_VK_PIPELINE_BINARY", "0"), ("VSV_VK_PIPELINE_CACHE", "1"), ("VSV_VK_COMPUTE_OBJECTS", "0"), ("__GL_SHADER_DISK_CACHE", "0"), ("MESA_SHADER_CACHE_DISABLE", "true")];
    run_set0_child(child, &envs, &[]).ran();
}

/// A fresh device creates `desc` without compiling from the cache file in `dir`, and cannot from an empty directory.
fn assert_only_filled_cache_hits(dir: &std::path::Path, desc: &ComputePipelineDesc) {
    let empty = dir.join("empty");
    for (dir, filled) in [(empty.as_path(), false), (dir, true)] {
        let backend = records::own().expect("the backend that filled the cache had a final set 0");
        backend.pipeline_cache_set_dir(dir);
        backend.set_compile_probe(true).expect("the app-managed cache supports the compile probe");
        let made = backend.create_compute_pipeline(desc);
        backend.set_compile_probe(false);
        match made {
            Ok(p) => {
                assert!(filled, "a pipeline hit without its cache file, so a hit proves nothing");
                backend.destroy_pipeline(p);
                backend.pipeline_cache_flush();
            }
            Err(e) => assert!(!filled && e.is_compile_required(), "expected a VkPipelineCache hit from {}: {e}", dir.display()),
        }
    }
}

fn app_cache_file(uuid_hex: &str, dir: &std::path::Path) -> std::path::PathBuf {
    assert!(
        !uuid_hex.ends_with("-pbin") && !uuid_hex.ends_with("-drv"),
        "VSV_VK_PIPELINE_BINARY=0 VSV_VK_PIPELINE_CACHE=1 must select the VkPipelineCache file: {uuid_hex}"
    );
    dir.join(format!("vk-pipeline-cache-{uuid_hex}.bin"))
}

fn probe_child(phase: &str, dir: &std::path::Path, envs: &[(&str, &str)]) -> String {
    let (gl, mesa) = (dir.join("gl"), dir.join("mesa"));
    std::fs::create_dir_all(&gl).expect("create gl dir");
    std::fs::create_dir_all(&mesa).expect("create mesa dir");
    let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args(["--exact", "pipelines::vk_probe_child", "--ignored", "--nocapture", "--test-threads=1"])
        .env("VSV_VK_PIPELINE_BINARY", "0")
        .env("VSV_VK_COMPUTE_OBJECTS", "0")
        .env_remove("VSV_VK_PIPELINE_BINARY_DISABLE_INTERNAL_CACHE")
        .env_remove("VSV_VK_PIPELINE_CACHE")
        .env_remove("__GL_SHADER_DISK_CACHE")
        .env("VSV_VK_SMOKE_CHILD", "1")
        .env("VSV_VK_PROBE_PHASE", phase)
        .env("VSV_VK_PROBE_DIR", dir)
        .env("__GL_SHADER_DISK_CACHE_PATH", &gl)
        .env("MESA_SHADER_CACHE_DIR", &mesa)
        .envs(envs.iter().copied())
        .output()
        .expect("spawn probe child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "probe child {phase} failed ({}):\nstdout:\n{stdout}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
        .lines()
        .find_map(|l| l.split_once("PROBE_RESULT=").map(|(_, v)| v))
        .unwrap_or_else(|| panic!("probe child {phase} printed no PROBE_RESULT:\n{stdout}"))
        .trim()
        .to_string()
}

fn probe_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("vesuvite-vk-probe-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
#[ignore]
// Private device: child process whose pipeline-cache env and directory are set per phase.
fn vk_probe_child() {
    if std::env::var("VSV_VK_SMOKE_CHILD").as_deref() != Ok("1") {
        return;
    }
    let phase = std::env::var("VSV_VK_PROBE_PHASE").expect("VSV_VK_PROBE_PHASE");
    let dir = std::path::PathBuf::from(std::env::var("VSV_VK_PROBE_DIR").expect("VSV_VK_PROBE_DIR"));
    let cs_spv = include_bytes!("../../src/shaders/indirect_clamp.comp.spv");
    let desc = ComputePipelineDesc {
        cs: ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            Arc::from(cs_spv.as_slice()),
            0xF5_0B_E0_01,
            None,
        ),
        schema: records::schema(),
        cache_key: 0xF5_0B_E0_01,
    };
    let Some(backend) = records::own() else { return println!("PROBE_RESULT={NO_SET}") };
    backend.pipeline_cache_set_dir(&dir);
    let result = match backend.set_compile_probe(true) {
        None => "unsupported",
        Some(_) => match backend.create_compute_pipeline(&desc) {
            Ok(h) => {
                backend.destroy_pipeline(h);
                "hit"
            }
            Err(e) if e.is_compile_required() => {
                if phase == "cold" {
                    backend.set_compile_probe(false);
                    let h = backend.create_compute_pipeline(&desc).expect("cold compile");
                    backend.destroy_pipeline(h);
                    backend.pipeline_cache_flush();
                }
                "miss"
            }
            Err(e) => panic!("create_compute_pipeline with compile probe failed: {e:?}"),
        },
    };
    drop(backend);
    println!("PROBE_RESULT={result}");
}

#[test]
fn vk_probe_fail_on_compile_required_miss_then_hit_across_processes() {
    let dir = probe_dir("basic");
    let cold = probe_child("cold", &dir, &[]);
    if cold == NO_SET {
        let _ = std::fs::remove_dir_all(&dir);
        return device_gate::skip(NO_SET);
    }
    if cold == "unsupported" {
        let _ = std::fs::remove_dir_all(&dir);
        return device_gate::skip("the backend does not support the compile probe");
    }
    assert_eq!(cold, "miss", "cold process must miss on a fresh cache dir");
    let warm = probe_child("warm", &dir, &[]);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(warm, "hit", "warm process must hit the persisted cache");
}

#[test]
fn vk_probe_nvidia_glcache_and_vk_cache_matrix() {
    let nvidia = VkInstance::new(&[]).expect("VkInstance::new failed").is_nvidia_proprietary;
    if !nvidia {
        return device_gate::skip("not the NVIDIA proprietary driver");
    }
    let rows = vec![
        (
            "glcache",
            vec![("__GL_SHADER_DISK_CACHE", "1"), ("VSV_VK_PIPELINE_BINARY", "0")],
            "hit",
        ),
        (
            "vkcache",
            vec![("__GL_SHADER_DISK_CACHE", "0"), ("VSV_VK_PIPELINE_BINARY", "0")],
            "hit",
        ),
        (
            "neither",
            vec![
                ("__GL_SHADER_DISK_CACHE", "0"),
                ("VSV_VK_PIPELINE_CACHE", "0"),
                ("VSV_VK_PIPELINE_BINARY", "0"),
            ],
            "miss",
        ),
    ];
    for (i, (tag, envs, want_warm)) in rows.iter().enumerate() {
        let dir = probe_dir(tag);
        let cold = probe_child("cold", &dir, envs);
        let warm = probe_child("warm", &dir, envs);
        eprintln!("matrix row {}: cold={cold} warm={warm} ({tag}, envs={envs:?})", i + 1);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(cold, "miss", "row {} ({tag}): cold process must miss", i + 1);
        assert_eq!(&warm, want_warm, "row {} ({tag}): unexpected warm result", i + 1);
    }
}

#[test]
fn vk_pipeline_cache_save_and_reload() {
    run_app_cache_child(CACHE_RELOAD_CHILD);
}

#[test]
#[ignore]
// Private device: closes and recreates backends against one on-disk pipeline cache directory.
fn vk_pipeline_cache_save_and_reload_child() {
    if !set0_child_active(CACHE_RELOAD_CHILD) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("vesuvite-vk-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cs_spv = include_bytes!("../../src/shaders/indirect_clamp.comp.spv");
    let desc = ComputePipelineDesc {
        cs: ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            Arc::from(cs_spv.as_slice()),
            0xCACE_CAFE_0001,
            None,
        ),
        schema: records::schema(),
        cache_key: 0xCACE_CAFE_0001,
    };

    let uuid_hex = {
        let Some(backend) = records::own() else { return set0_child_done(ChildOutcome::Skipped(NO_SET.into())) };
        backend.pipeline_cache_set_dir(&dir);
        let p1 = backend
            .create_compute_pipeline(&desc)
            .expect("create_compute_pipeline 1 failed");
        let p2 = backend
            .create_compute_pipeline(&desc)
            .expect("create_compute_pipeline 2 failed");
        backend.pipeline_cache_flush();
        backend.destroy_pipeline(p1);
        backend.destroy_pipeline(p2);
        backend.pipeline_cache_uuid_hex().expect("uuid hex")
    };

    let cache_file = app_cache_file(&uuid_hex, &dir);
    let meta = std::fs::metadata(&cache_file).expect("vk-pipeline-cache-<uuid>.bin missing");
    assert!(meta.len() >= 32, "vk-pipeline-cache-<uuid>.bin too small: {}", meta.len());

    assert_only_filled_cache_hits(&dir, &desc);

    let _ = std::fs::remove_dir_all(&dir);
    set0_child_done(ChildOutcome::Ran);
}

#[test]
fn vk_pipeline_cache_cross_device_hit_and_no_bloat() {
    run_app_cache_child(CACHE_CROSS_DEVICE_CHILD);
}

#[test]
#[ignore]
// Private devices: the test is about a pipeline cache crossing between two separate devices.
fn vk_pipeline_cache_cross_device_hit_and_no_bloat_child() {
    if !set0_child_active(CACHE_CROSS_DEVICE_CHILD) {
        return;
    }
    use std::time::Instant;

    let dir = std::path::PathBuf::from(format!(
        "/opt/vesuvite-lab/cache-hit-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);

    let s0 = StaticSamplerDesc {
        shader_register: 0,
        register_space: 0,
        shader_visibility: 0,
        filter: 0x15,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let s1 = StaticSamplerDesc {
        shader_register: 1,
        filter: 0x0,
        ..s0
    };

    let real_spv_path =
        std::path::Path::new("/opt/vesuvite-lab/target/shader-replace-spv/be1e7049f0bd75d0.compute.spv");
    let (spv_bytes, label) = if let Ok(bytes) = std::fs::read(real_spv_path) {
        (bytes, "real-80kb-compute")
    } else {
        (
            include_bytes!("../../src/shaders/indirect_clamp.comp.spv").to_vec(),
            "indirect_clamp",
        )
    };

    let desc_a = ComputePipelineDesc {
        cs: ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            Arc::from(spv_bytes.as_slice()),
            0xCACE_CAFE_0002,
            None,
        ),
        schema: StageBindingSchema {
            static_samplers: vec![s0, s1],
            ..records::schema()
        },
        cache_key: 0xCACE_CAFE_0002,
    };

    let t_cold = Instant::now();
    let uuid_hex = {
        let Some(backend) = records::own() else { return set0_child_done(ChildOutcome::Skipped(NO_SET.into())) };
        backend.pipeline_cache_set_dir(&dir);
        let p = backend
            .create_compute_pipeline(&desc_a)
            .expect("cold create_compute_pipeline failed");
        backend.pipeline_cache_flush();
        backend.destroy_pipeline(p);
        backend.pipeline_cache_uuid_hex().expect("uuid hex")
    };
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let cache_file = app_cache_file(&uuid_hex, &dir);
    let blob_a = std::fs::read(&cache_file).expect("vk-pipeline-cache-<uuid>.bin missing");
    assert!(blob_a.len() >= 32, "cache blob too small: {}", blob_a.len());

    // Static samplers in reversed order: canonical ordering must reach the same cache key.
    let desc_b = ComputePipelineDesc {
        schema: StageBindingSchema { static_samplers: vec![s1, s0], ..records::schema() },
        ..desc_a
    };
    assert_only_filled_cache_hits(&dir, &desc_b);
    let blob_b = std::fs::read(&cache_file).expect("vk-pipeline-cache-<uuid>.bin gone after the hit");
    eprintln!("vk_pipeline_cache_cross_device_hit ({label}): cold={cold_ms:.1}ms blob_a={} blob_b={}", blob_a.len(), blob_b.len());
    assert_eq!(blob_b.len(), blob_a.len(), "VkPipelineCache grew on cache hit");

    let _ = std::fs::remove_dir_all(&dir);
    set0_child_done(ChildOutcome::Ran);
}

#[test]
fn vk_pipeline_cache_prewarm_private_cache_merges_on_flush() {
    run_app_cache_child(CACHE_PREWARM_CHILD);
}

#[test]
#[ignore]
// Private device: flushes a private pipeline cache onto disk and reloads it.
fn vk_pipeline_cache_prewarm_private_cache_merges_on_flush_child() {
    if !set0_child_active(CACHE_PREWARM_CHILD) {
        return;
    }
    use vesuvite_gpu_abi::pipeline::CompileScope;

    let dir = std::env::temp_dir().join(format!("vesuvite-vk-prewarm-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let spv_bytes = include_bytes!("../../src/shaders/indirect_clamp.comp.spv").to_vec();
    let desc = ComputePipelineDesc {
        cs: ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            Arc::from(spv_bytes.as_slice()),
            0xCACE_CAFE_0003,
            None,
        ),
        schema: records::schema(),
        cache_key: 0xCACE_CAFE_0003,
    };

    let uuid_hex = {
        let Some(backend) = records::own() else { return set0_child_done(ChildOutcome::Skipped(NO_SET.into())) };
        backend.pipeline_cache_set_dir(&dir);
        let prev = backend.set_compile_scope(CompileScope::Prewarm);
        assert_eq!(prev, CompileScope::Default);
        let p = backend
            .create_compute_pipeline(&desc)
            .expect("prewarm create_compute_pipeline failed");
        assert_eq!(backend.set_compile_scope(CompileScope::Default), CompileScope::Prewarm);
        backend.pipeline_cache_flush();
        backend.destroy_pipeline(p);
        backend.pipeline_cache_uuid_hex().expect("uuid hex")
    };

    let cache_file = app_cache_file(&uuid_hex, &dir);
    let blob = std::fs::read(&cache_file).expect("vk-pipeline-cache-<uuid>.bin missing");
    assert!(blob.len() > 32, "prewarm compile was not merged into the flushed cache: {}", blob.len());

    assert_only_filled_cache_hits(&dir, &desc);
    let _ = std::fs::remove_dir_all(&dir);
    set0_child_done(ChildOutcome::Ran);
}

#[test]
fn vk_gpl_dynamic_state_and_independent_stage_layouts() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    if !device.has_gpl {
        return device_gate::skip("the device has no graphics pipeline library");
    }
    let Some(records::Managers { device, resources, pipelines, cmd: cmd_mgr, .. }) = records::managers(device) else { return };

    let s0 = StaticSamplerDesc {
        shader_register: 0,
        register_space: 0,
        shader_visibility: 0,
        filter: 0x15,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let s1 = StaticSamplerDesc {
        shader_register: 1,
        filter: 0x0,
        ..s0
    };

    let vs_spv: Arc<[u8]> = Arc::from(include_bytes!("../../src/shaders/depth_plane.vert.spv").as_slice());
    let ps_spv: Arc<[u8]> = Arc::from(minimal_frag_spv());
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;

    let make_desc = |cull_mode: u32,
                     front_ccw: i32,
                     depth_bias: i32,
                     depth_enable: i32,
                     stencil_enable: i32,
                     s0_samplers: Vec<StaticSamplerDesc>,
                     ps_samplers: Vec<StaticSamplerDesc>| GraphicsPipelineDesc {
        vs: Some(ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Vertex,
            Arc::clone(&vs_spv),
            0x6770_6C5F_0001,
            None,
        )),
        ms: None,
        ps: Some(ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Pixel,
            Arc::clone(&ps_spv),
            0x6770_6C5F_0002,
            None,
        )),
        gs: None,
        stage0_schema: StageBindingSchema {
            static_samplers: s0_samplers,
            ..records::schema()
        },
        ps_schema: StageBindingSchema {
            static_samplers: ps_samplers,
            ..records::schema()
        },
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc {
            fill_mode: 3,
            cull_mode,
            front_counter_clockwise: front_ccw,
            depth_bias,
            depth_bias_clamp: if depth_bias != 0 { 0.01 } else { 0.0 },
            slope_scaled_depth_bias: if depth_bias != 0 { 1.5 } else { 0.0 },
            depth_clip_enable: 1,
            ..RasterizerDesc::default()
        },
        depth_stencil: DepthStencilDesc1 {
            base: DepthStencilDesc {
                depth_enable,
                depth_write_mask: depth_enable as u32,
                depth_func: if depth_enable != 0 { 2 } else { 8 },
                stencil_enable,
                stencil_read_mask: if stencil_enable != 0 { 0x0F } else { 0xFF },
                stencil_write_mask: if stencil_enable != 0 { 0xF0 } else { 0xFF },
                front_face: DepthStencilOpDesc {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 1,
                    stencil_pass_op: if stencil_enable != 0 { 3 } else { 1 },
                    stencil_func: if stencil_enable != 0 { 4 } else { 8 },
                },
                back_face: DepthStencilOpDesc {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 2,
                    stencil_pass_op: 1,
                    stencil_func: 8,
                },
            },
            depth_bounds_test_enable: 0,
        },
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: SampleDesc::default(),
        quad_mask: None,
        cache_key: 0x6770_6C5F_0001,
    };

    let p1 = pipelines
        .create_graphics_pipeline(&make_desc(2, 0, 1, 1, 1, vec![s0], vec![s0]))
        .expect("p1 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));

    // Different dynamic raster/DS state + same VS samplers + different PS samplers => pre_rast_libs stays 1.
    let p2 = pipelines
        .create_graphics_pipeline(&make_desc(3, 1, 0, 0, 0, vec![s0], vec![s0, s1]))
        .expect("p2 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 2));

    // Different VS samplers + same PS samplers as p1 + different DS state => frag_libs stays 2.
    let p3 = pipelines
        .create_graphics_pipeline(&make_desc(1, 0, 0, 0, 1, vec![s0, s1], vec![s0]))
        .expect("p3 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (2, 2));

    // Same stage samplers as p1 + all dynamic raster/DS states changed => both library counts stay (2, 2).
    let mut d4 = make_desc(1, 1, 0, 0, 0, vec![s0], vec![s0]);
    d4.sample_mask = 0x1;
    let p4 = pipelines.create_graphics_pipeline(&d4).expect("p4 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (2, 2));

    let rt_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let rt_img = resources
        .create_image(
            MemoryPool::Textures,
            &rt_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create rt_img failed");
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };

    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_clear_rtv(cmd, rt_img, &rtv, [0.0, 0.0, 0.0, 1.0], &[]);
    cmd_mgr.cmd_set_render_targets(cmd, &[(rt_img, rtv)], None);
    cmd_mgr.cmd_set_viewports(
        cmd,
        &[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 32.0,
            height: 32.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    );
    cmd_mgr.cmd_set_scissors(
        cmd,
        &[Rect {
            left: 0,
            top: 0,
            right: 32,
            bottom: 32,
        }],
    );
    for p in [p1, p2, p3, p4] {
        cmd_mgr.cmd_bind_records(cmd, &records::graphics_bind(p, &records::graphics_words([0; 3], &[], &[]))).expect("bind");
        cmd_mgr.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    }
    cmd_mgr.close_cmd_list(cmd).expect("close_cmd_list failed");
    let fence = device.create_fence(0).expect("create_fence failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("fence_wait_cpu failed")
    );

    device.destroy_fence(fence);
    cmd_mgr.destroy_cmd_list(cmd);
    resources.destroy_image(rt_img);
    for p in [p1, p2, p3, p4] {
        pipelines.destroy_pipeline(p);
    }
}

#[test]
fn vk_warm_graphics_pipeline_precompiles_gpl_stages_only() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    if !device.has_gpl {
        return device_gate::skip("the device has no graphics pipeline library");
    }
    let Some(records::Managers { device, resources, pipelines, cmd: cmd_mgr, .. }) = records::managers(device) else { return };

    let vs_spv: Arc<[u8]> = Arc::from(include_bytes!("../../src/shaders/depth_plane.vert.spv").as_slice());
    let ps_spv: Arc<[u8]> = Arc::from(minimal_frag_spv());
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;

    let desc = GraphicsPipelineDesc {
        vs: Some(ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Vertex,
            vs_spv,
            0x7761_726D_0001,
            None,
        )),
        ms: None,
        ps: Some(ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Pixel,
            ps_spv,
            0x7761_726D_0002,
            None,
        )),
        gs: None,
        stage0_schema: records::schema(),
        ps_schema: records::schema(),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc {
            fill_mode: 3,
            cull_mode: 3,
            depth_clip_enable: 1,
            ..RasterizerDesc::default()
        },
        depth_stencil: DepthStencilDesc1::default(),
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: SampleDesc::default(),
        quad_mask: None,
        cache_key: 0x7761_726D_0001,
    };

    pipelines
        .warm_graphics_pipeline(&desc)
        .expect("warm_graphics_pipeline 1 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));
    assert_eq!(pipelines.pipeline_count(), 0);

    // Repeat warm with different dynamic cull mode and normalized 1x MSAA sample_mask (0x1 vs u32::MAX).
    let mut desc2 = desc.clone();
    desc2.rasterizer.cull_mode = 2;
    desc2.sample_mask = 0x1;
    pipelines
        .warm_graphics_pipeline(&desc2)
        .expect("warm_graphics_pipeline 2 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));
    assert_eq!(pipelines.pipeline_count(), 0);

    // Subsequent create_graphics_pipeline reuses warmed stage libraries and draws cleanly.
    let p = pipelines
        .create_graphics_pipeline(&desc2)
        .expect("create_graphics_pipeline after warm failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));
    assert_eq!(pipelines.pipeline_count(), 1);

    let rt_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let rt_img = resources
        .create_image(
            MemoryPool::Textures,
            &rt_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create rt_img failed");
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };
    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_clear_rtv(cmd, rt_img, &rtv, [0.0, 0.0, 0.0, 1.0], &[]);
    cmd_mgr.cmd_set_render_targets(cmd, &[(rt_img, rtv)], None);
    cmd_mgr.cmd_bind_records(cmd, &records::graphics_bind(p, &records::graphics_words([0; 3], &[], &[]))).expect("bind");
    cmd_mgr.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    cmd_mgr.close_cmd_list(cmd).expect("close_cmd_list failed");
    let fence = device.create_fence(0).expect("create_fence failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("fence_wait_cpu failed")
    );

    device.destroy_fence(fence);
    cmd_mgr.destroy_cmd_list(cmd);
    resources.destroy_image(rt_img);
    pipelines.destroy_pipeline(p);
    assert_eq!(pipelines.pipeline_count(), 0);
}

#[test]
fn vk_pipeline_cache_preserves_larger_file_on_shrink() {
    run_app_cache_child(CACHE_SHRINK_CHILD);
}

#[test]
#[ignore]
// Private devices: recreates backends against one on-disk pipeline cache file.
fn vk_pipeline_cache_preserves_larger_file_on_shrink_child() {
    if !set0_child_active(CACHE_SHRINK_CHILD) {
        return;
    }
    let dir = std::path::PathBuf::from(format!(
        "/opt/vesuvite-lab/cache-shrink-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cs_spv = include_bytes!("../../src/shaders/indirect_clamp.comp.spv");
    let desc = ComputePipelineDesc {
        cs: ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            Arc::from(cs_spv.as_slice()),
            0xCACE_CAFE_0099,
            None,
        ),
        schema: records::schema(),
        cache_key: 0xCACE_CAFE_0099,
    };

    let uuid_hex = {
        let Some(backend) = records::own() else { return set0_child_done(ChildOutcome::Skipped(NO_SET.into())) };
        backend.pipeline_cache_set_dir(&dir);
        let p = backend
            .create_compute_pipeline(&desc)
            .expect("create_compute_pipeline failed");
        backend.pipeline_cache_flush();
        backend.destroy_pipeline(p);
        backend.pipeline_cache_uuid_hex().expect("uuid hex")
    };

    let cache_file = app_cache_file(&uuid_hex, &dir);
    let mut blob = std::fs::read(&cache_file).expect("vk-pipeline-cache-<uuid>.bin missing");
    assert!(blob.len() >= 32, "cache blob too small: {}", blob.len());
    blob.resize(blob.len() + 65536, 0);
    let padded_len = blob.len() as u64;
    std::fs::write(&cache_file, &blob).expect("failed to write padded cache");

    {
        let backend = records::own().expect("the backend that filled the cache had a final set 0");
        backend.pipeline_cache_set_dir(&dir);
        backend.pipeline_cache_flush();
        let after_len = std::fs::metadata(&cache_file)
            .expect("vk-pipeline-cache.bin missing after guarded flush")
            .len();
        assert_eq!(after_len, padded_len, "flush shrunk larger pipeline cache on disk");

        std::fs::remove_file(&cache_file).expect("failed to remove cache file");
        backend.pipeline_cache_flush();
        let recreated_len = std::fs::metadata(&cache_file)
            .expect("vk-pipeline-cache.bin not recreated after removal")
            .len();
        assert!(recreated_len >= 32, "recreated cache too small: {recreated_len}");
    }

    let _ = std::fs::remove_dir_all(&dir);
    set0_child_done(ChildOutcome::Ran);
}
