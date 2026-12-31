use ash::vk;
use ash::vk::Handle as _;
use vesuvite_gpu_abi::identity::{
    CacheModeBit, CacheModeSet, CacheTail, DepthClip, Fill, FragId, FragOutId, GraphicsId,
    IdentityCaps, PreRastId, RasterId, RtBlendId, full_subgroups, spirv_requires_sample_shading,
    spirv_workgroup_size,
};
use vesuvite_gpu_abi::{
    BackendError, BlendDesc, DeviceCapabilities, DxgiFormat, GraphicsPipelineDesc, IndexStripCut,
    InputElement, PrimitiveTopologyType, RasterizerDesc, RenderTargetBlendDesc, ShaderBytecode,
    ShaderStage, ShaderTarget, StaticSamplerDesc,
};

use super::binary_store::{ContentKey, capture_flags2, strip_probe_fail};
use super::compile::gpl_link_from_binary;
use super::helpers::{
    apply_stage_subgroup, build_blend_attachments, build_color_blend_state, build_depth_stencil,
    build_input_assembly, build_multisample, build_rasterization, build_rendering_formats,
    build_vertex_input, color_attachment_limit_for, conservative_state, d3d12_compare_op,
    depth_clamp_enable, depth_clip_from_id, identity_caps_from_internal, initial_lto_state,
    polygon_mode_from_fill, resolve_stage_subgroup_caps, uuid_hex, with_conservative,
    with_depth_bias_representation,
};
use super::lto::{
    DEFAULT_LTO_BINDS, EnqueueOutcome, LtoWorker, SyncClaim, UpgradeJob, UpgradeQueue, claim_lto,
    install_lto, lto_worker_count, offer_lto, parse_lto_binds, run_flight, try_claim,
};
use super::{
    CompileScope, DynamicGraphicsState, FxHashMap, IDLE_LIB_LIMIT, IDLE_LIB_LIMIT_BINARY, LTO_DONE,
    LTO_FAILED, LTO_INELIGIBLE, LTO_PENDING, LTO_QUEUED, MonoSource, OwnedPipeline, Pinnable,
    PipelineEntry, PipelineHandle, PipelineId, Residency, ShutdownCoordinator, SingleFlightCache,
    compile_limit, create_flags_for, default_compile_limit, desc_create_flags_for, gpl_lib_flags,
    idle_lib_limit_from, in_memory_cache_policy, load_initial_pipeline_cache, lto_link_flags,
    make_pipeline_id, pipeline_cache_path, pipeline_id_parts, should_mark_dirty,
    should_skip_cache_shrink, vk_cache_header_valid, vk_err,
};
use crate::cmd::CmdManager;
use crate::device::pipeline_binary::CAPTURE_DATA_BIT_KHR;
use crate::device::{
    DepthBiasControlCaps, Eds3Caps, StageSubgroupPlan, SubgroupSizeControlCaps,
    depth_bias_representation_info,
};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const fn mode_full(
    maintenance8: bool,
    descriptor_buffer: bool,
    eds3_depth_clip: bool,
    eds3_polygon_mode: bool,
    gpl_lto: bool,
    depth_bias_control: bool,
    depth_clamp_zero_one: bool,
    robust_buffer_access: bool,
    robust_buffer_access2: bool,
    robust_image_access2: bool,
    pipeline_robustness_ssbo2: bool,
) -> CacheModeSet {
    CacheModeSet::from_flags(
        [
            maintenance8,
            descriptor_buffer,
            eds3_depth_clip,
            eds3_polygon_mode,
            gpl_lto,
            depth_bias_control,
            depth_clamp_zero_one,
            robust_buffer_access,
            robust_buffer_access2,
            robust_image_access2,
            pipeline_robustness_ssbo2,
        ],
        false,
        true,
    )
}

const fn mode_ext(
    maintenance8: bool,
    descriptor_buffer: bool,
    eds3_depth_clip: bool,
    eds3_polygon_mode: bool,
    gpl_lto: bool,
    depth_bias_control: bool,
    depth_clamp_zero_one: bool,
) -> CacheModeSet {
    mode_full(
        maintenance8,
        descriptor_buffer,
        eds3_depth_clip,
        eds3_polygon_mode,
        gpl_lto,
        depth_bias_control,
        depth_clamp_zero_one,
        false,
        false,
        false,
        false,
    )
}

const fn mode(
    maintenance8: bool,
    descriptor_buffer: bool,
    eds3_depth_clip: bool,
    eds3_polygon_mode: bool,
    gpl_lto: bool,
) -> CacheModeSet {
    mode_ext(
        maintenance8,
        descriptor_buffer,
        eds3_depth_clip,
        eds3_polygon_mode,
        gpl_lto,
        false,
        false,
    )
}

const MODE_PLAIN: CacheModeSet = mode(false, false, false, false, false);
const MODE_MAINT8: CacheModeSet = mode(true, false, false, false, false);
const MODE_DESCBUF: CacheModeSet = mode(false, true, false, false, false);
const MODE_MAINT8_DESCBUF: CacheModeSet = mode(true, true, false, false, false);
const MODE_ALL: CacheModeSet = mode(true, true, true, true, true);

fn pipeline_cache_key(uuid: &[u8; 16], mode: CacheModeSet) -> String {
    mode.cache_key(&uuid_hex(uuid))
}

fn make_cache_header(
    header_size: u32,
    ver: u32,
    vendor: u32,
    device: u32,
    uuid: [u8; 16],
) -> [u8; 32] {
    let mut h = [0u8; 32];
    h[0..4].copy_from_slice(&header_size.to_le_bytes());
    h[4..8].copy_from_slice(&ver.to_le_bytes());
    h[8..12].copy_from_slice(&vendor.to_le_bytes());
    h[12..16].copy_from_slice(&device.to_le_bytes());
    h[16..32].copy_from_slice(&uuid);
    h
}

#[test]
fn pipeline_cache_header_validation() {
    let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let valid = make_cache_header(32, 1, 0x10DE, 0x2684, uuid);
    assert!(vk_cache_header_valid(&valid, 64, 0x10DE, 0x2684, &uuid));
    assert!(vk_cache_header_valid(&valid, 32, 0x10DE, 0x2684, &uuid));
    let bad_size = make_cache_header(16, 1, 0x10DE, 0x2684, uuid);
    assert!(!vk_cache_header_valid(&bad_size, 64, 0x10DE, 0x2684, &uuid));
    let oversize = make_cache_header(128, 1, 0x10DE, 0x2684, uuid);
    assert!(!vk_cache_header_valid(&oversize, 64, 0x10DE, 0x2684, &uuid));
    let bad_ver = make_cache_header(32, 2, 0x10DE, 0x2684, uuid);
    assert!(!vk_cache_header_valid(&bad_ver, 64, 0x10DE, 0x2684, &uuid));
    assert!(!vk_cache_header_valid(&valid, 64, 0x1002, 0x2684, &uuid));
    assert!(!vk_cache_header_valid(&valid, 64, 0x10DE, 0x2685, &uuid));
    let mut other_uuid = uuid;
    other_uuid[15] ^= 0xFF;
    assert!(!vk_cache_header_valid(&valid, 64, 0x10DE, 0x2684, &other_uuid));
}

#[test]
fn desc_create_flags_follow_the_descriptor_buffer_decision() {
    assert_eq!(
        desc_create_flags_for(false),
        vk::PipelineCreateFlags::empty()
    );
    assert_eq!(
        desc_create_flags_for(true),
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    );
}

#[test]
fn pipeline_cache_shrink_guard() {
    assert!(should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 98_000_000));
    assert!(should_skip_cache_shrink(1_500_000_000, 1_600_000_000, 1_550_000_000));
    assert!(!should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 1_500_000_000));
    assert!(!should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 1_600_000_000));
    assert!(!should_skip_cache_shrink(0, 1_500_000_000, 98_000_000));
    assert!(!should_skip_cache_shrink(1_500_000_000, 0, 98_000_000));
    assert!(!should_skip_cache_shrink(0, 0, 98_000_000));
}

#[test]
fn pipeline_id_slot_mapping_preserves_nonzero_index() {
    let id = make_pipeline_id(0, 1);
    assert_eq!(id.index(), 1);
    assert_eq!(pipeline_id_parts(id), (0, 1));
    let recycled = make_pipeline_id(42, 7);
    assert_eq!(recycled.index(), 43);
    assert_eq!(pipeline_id_parts(recycled), (42, 7));
    let sentinel = PipelineId::from_parts(0, 1);
    assert_eq!(pipeline_id_parts(sentinel), (u32::MAX, 0));
}

#[test]
fn fx_hashmap_roundtrip() {
    let mut map: FxHashMap<PipelineId, u32> = FxHashMap::default();
    for slot in 0..64u32 {
        let id = make_pipeline_id(slot, 1);
        map.insert(id, slot * 10);
    }
    assert_eq!(map.len(), 64);
    for slot in 0..64u32 {
        let id = make_pipeline_id(slot, 1);
        assert_eq!(map.get(&id), Some(&(slot * 10)));
    }
    let removed = make_pipeline_id(7, 1);
    assert_eq!(map.remove(&removed), Some(70));
    assert_eq!(map.get(&removed), None);
}

#[test]
fn pipeline_cache_maint8_isolates_filename_and_blocks_legacy_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "vesuvite-vk-maint8-cache-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let uuid = [0x10u8, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0, 0x01];
    let path_m0 = pipeline_cache_path(&dir, &uuid, MODE_PLAIN);
    let path_m1 = pipeline_cache_path(&dir, &uuid, MODE_MAINT8);
    assert_ne!(path_m0, path_m1);
    assert!(path_m1.file_name().unwrap().to_str().unwrap().contains("maint8"));
    assert!(!path_m0.file_name().unwrap().to_str().unwrap().contains("maint8"));

    let mut legacy_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy_blob.extend_from_slice(b"legacy-non-maint8");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy_blob).unwrap();

    let (got_path_m1, got_data_m1) =
        load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_MAINT8);
    assert_eq!(got_path_m1, path_m1);
    assert!(got_data_m1.is_none());

    let (got_path_m0, got_data_m0) =
        load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_PLAIN);
    assert_eq!(got_path_m0, path_m0);
    assert_eq!(got_data_m0.as_deref(), Some(legacy_blob.as_slice()));

    let mut maint8_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    maint8_blob.extend_from_slice(b"maint8-cache");
    std::fs::write(&path_m1, &maint8_blob).unwrap();

    let (_, loaded_m1) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_MAINT8);
    assert_eq!(loaded_m1.as_deref(), Some(maint8_blob.as_slice()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pipeline_cache_key_appends_mode_suffixes_in_fixed_order() {
    let uuid = [0xabu8; 16];
    let hex = "ab".repeat(16);
    assert_eq!(pipeline_cache_key(&uuid, MODE_PLAIN), hex);
    assert_eq!(pipeline_cache_key(&uuid, MODE_MAINT8), format!("{hex}-maint8"));
    assert_eq!(pipeline_cache_key(&uuid, MODE_DESCBUF), format!("{hex}-descbuf"));
    assert_eq!(
        pipeline_cache_key(&uuid, MODE_MAINT8_DESCBUF),
        format!("{hex}-maint8-descbuf")
    );
}

#[test]
fn pipeline_cache_descbuf_isolates_path_and_refuses_legacy_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "vesuvite-vk-descbuf-cache-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let uuid = [0x11u8; 16];
    let hex = "11".repeat(16);
    let path_d = pipeline_cache_path(&dir, &uuid, MODE_DESCBUF);
    let path_md = pipeline_cache_path(&dir, &uuid, MODE_MAINT8_DESCBUF);
    assert_eq!(
        path_d.file_name().unwrap().to_str().unwrap(),
        format!("vk-pipeline-cache-{hex}-descbuf.bin")
    );
    assert_eq!(
        path_md.file_name().unwrap().to_str().unwrap(),
        format!("vk-pipeline-cache-{hex}-maint8-descbuf.bin")
    );
    assert_ne!(path_d, path_md);

    let mut legacy_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy_blob.extend_from_slice(b"legacy-plain");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy_blob).unwrap();

    for mode in [MODE_DESCBUF, MODE_MAINT8_DESCBUF] {
        let (_, data) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, mode);
        assert!(data.is_none());
    }
    let (_, plain) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_PLAIN);
    assert_eq!(plain.as_deref(), Some(legacy_blob.as_slice()));

    let mut blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    blob.extend_from_slice(b"descbuf-cache");
    std::fs::write(&path_d, &blob).unwrap();
    let (_, loaded) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_DESCBUF);
    assert_eq!(loaded.as_deref(), Some(blob.as_slice()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn in_memory_cache_policy_truth_table() {
    let nv = vk::DriverId::NVIDIA_PROPRIETARY;
    let radv = vk::DriverId::MESA_RADV;
    let other = vk::DriverId::MESA_LLVMPIPE;
    assert!(in_memory_cache_policy(Some("1"), nv, Some("1"), None));
    assert!(in_memory_cache_policy(Some(" 1 "), radv, None, None));
    assert!(!in_memory_cache_policy(Some("0"), other, None, None));
    assert!(!in_memory_cache_policy(Some(" 0 "), other, Some("0"), Some("1")));
    assert!(!in_memory_cache_policy(None, nv, None, None));
    assert!(!in_memory_cache_policy(None, nv, Some("1"), None));
    assert!(in_memory_cache_policy(None, nv, Some(" 0 "), None));
    assert!(in_memory_cache_policy(None, other, None, None));
    assert!(in_memory_cache_policy(None, other, Some("1"), None));
    assert!(in_memory_cache_policy(None, other, Some("0"), Some("0")));
    assert!(!in_memory_cache_policy(Some("yes"), nv, None, None));
    assert!(in_memory_cache_policy(Some("yes"), other, None, None));
}

#[test]
fn in_memory_cache_policy_radv_follows_mesa_disk_cache() {
    let radv = vk::DriverId::MESA_RADV;
    assert!(!in_memory_cache_policy(None, radv, None, None));
    assert!(!in_memory_cache_policy(None, radv, Some("0"), Some("0")));
    assert!(!in_memory_cache_policy(None, radv, None, Some("")));
    assert!(in_memory_cache_policy(None, radv, None, Some("1")));
    assert!(in_memory_cache_policy(None, radv, None, Some(" 1 ")));
    assert!(in_memory_cache_policy(None, radv, None, Some("true")));
    assert!(in_memory_cache_policy(None, radv, None, Some("TRUE")));
    assert!(in_memory_cache_policy(Some("1"), radv, None, None));
    assert!(!in_memory_cache_policy(Some("0"), radv, None, Some("1")));
}

#[test]
fn in_memory_cache_policy_mesa_disable_values_and_driver_scope() {
    let radv = vk::DriverId::MESA_RADV;
    for off in [None, Some("0"), Some("false"), Some("FALSE"), Some("yes"), Some("")] {
        assert!(!in_memory_cache_policy(None, radv, None, off), "{off:?}");
    }
    for on in [Some("1"), Some("true"), Some("TRUE"), Some(" true "), Some(" 1 ")] {
        assert!(in_memory_cache_policy(None, radv, None, on), "{on:?}");
    }
    for mesa in [None, Some("0"), Some("1"), Some("true")] {
        assert!(in_memory_cache_policy(Some("1"), radv, None, mesa), "{mesa:?}");
        assert!(!in_memory_cache_policy(Some("0"), radv, None, mesa), "{mesa:?}");
        assert!(!in_memory_cache_policy(None, vk::DriverId::NVIDIA_PROPRIETARY, None, mesa));
        for other in [
            vk::DriverId::MESA_LLVMPIPE,
            vk::DriverId::AMD_PROPRIETARY,
            vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        ] {
            assert!(in_memory_cache_policy(None, other, None, mesa), "{other:?} {mesa:?}");
        }
    }
}

struct Dummy(AtomicBool);

impl Pinnable for Dummy {
    fn is_pinned(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[test]
fn retain_shared_or_pinned_evicts_only_unpinned_unshared() {
    let cache = SingleFlightCache::<u32, Arc<Dummy>>::new();
    let mut held = Vec::new();
    for k in 0..4u32 {
        let v = cache
            .get_or_try_init(k, || Ok::<_, ()>(Arc::new(Dummy(AtomicBool::new(k == 1)))))
            .unwrap();
        if k >= 2 {
            held.push(v);
        }
    }
    assert_eq!(cache.retain_shared_or_pinned(), (1, 3));
    assert_eq!(cache.len(), 3);
    held.pop();
    assert_eq!(cache.retain_shared_or_pinned(), (1, 2));
    assert_eq!(cache.retain_shared_or_pinned(), (0, 2));
    held.clear();
    assert_eq!(cache.retain_shared_or_pinned(), (1, 1));
}

fn lib(cache: &SingleFlightCache<u32, Arc<Dummy>>, k: u32, pinned: bool) -> Arc<Dummy> {
    cache
        .get_or_try_init(k, || Ok::<_, ()>(Arc::new(Dummy(AtomicBool::new(pinned)))))
        .unwrap()
}

fn resident(cache: &SingleFlightCache<u32, Arc<Dummy>>, k: u32) -> bool {
    cache.get_or_try_init(k, || Err(())).is_ok()
}

#[test]
fn a_bounded_cache_evicts_the_least_recently_used_idle_libraries() {
    let cache = SingleFlightCache::<u32, Arc<Dummy>>::bounded(4);
    for k in 0..5 {
        lib(&cache, k, false);
    }
    assert_eq!((cache.len(), cache.evicted()), (5, 0));
    lib(&cache, 0, false);
    lib(&cache, 5, false);
    assert_eq!((cache.len(), cache.evicted()), (5, 1));
    assert!(!resident(&cache, 1));
    assert!(resident(&cache, 0));
    lib(&cache, 1, false);
    assert_eq!((cache.evicted(), cache.rebuilt()), (2, 1));
    assert!(!resident(&cache, 2));
}

#[test]
fn a_bounded_cache_never_evicts_pinned_or_held_libraries() {
    let cache = SingleFlightCache::<u32, Arc<Dummy>>::bounded(2);
    let held = lib(&cache, 0, false);
    lib(&cache, 1, true);
    for k in 2..10 {
        lib(&cache, k, false);
    }
    assert_eq!(cache.residency(), Residency { live: 5, pinned: 1, idle: 3 });
    assert_eq!(cache.evicted(), 5);
    assert!(resident(&cache, 0) && resident(&cache, 1));
    drop(held);
    assert_eq!(cache.residency(), Residency { live: 5, pinned: 1, idle: 4 });
}

#[test]
fn an_unbounded_cache_never_evicts_on_insert() {
    let cache = SingleFlightCache::<u32, Arc<Dummy>>::new();
    for k in 0..64 {
        lib(&cache, k, false);
    }
    assert_eq!((cache.len(), cache.evicted()), (64, 0));
}

#[test]
fn compute_pipelines_are_trimmed_once_no_pipeline_holds_them() {
    let cache = SingleFlightCache::<u32, Arc<Dummy>>::bounded(IDLE_LIB_LIMIT);
    let entry = lib(&cache, 7, false);
    lib(&cache, 8, false);
    assert_eq!(cache.retain_shared_or_pinned(), (1, 1));
    drop(entry);
    assert_eq!(cache.retain_shared_or_pinned(), (1, 0));
    assert_eq!(cache.evicted(), 2);
    lib(&cache, 7, false);
    assert_eq!(cache.rebuilt(), 1);
}

#[test]
fn retain_shared_or_pinned_drops_evicted_outside_write_lock() {
    struct Probe(Arc<SingleFlightCache<u32, Arc<Probe>>>, Arc<AtomicBool>);
    impl Pinnable for Probe {
        fn is_pinned(&self) -> bool {
            false
        }
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            let free = self.0.ready.try_write().is_ok();
            self.1.store(free, Ordering::Release);
        }
    }
    let cache = Arc::new(SingleFlightCache::<u32, Arc<Probe>>::new());
    let lock_free_at_drop = Arc::new(AtomicBool::new(false));
    let probe = Arc::new(Probe(Arc::clone(&cache), Arc::clone(&lock_free_at_drop)));
    cache.get_or_try_init(0, || Ok::<_, ()>(probe)).unwrap();
    assert_eq!(cache.retain_shared_or_pinned(), (1, 0));
    assert!(lock_free_at_drop.load(Ordering::Acquire));
}

#[test]
fn initial_lto_state_depends_on_worker_and_mono_source_only() {
    assert_eq!(initial_lto_state(true, true), LTO_PENDING);
    assert_eq!(initial_lto_state(true, false), LTO_INELIGIBLE);
    assert_eq!(initial_lto_state(false, true), LTO_INELIGIBLE);
    assert_eq!(initial_lto_state(false, false), LTO_INELIGIBLE);
}

/// Beside the memo of final code, the second holder of it: 339 MB in the game.
#[test]
fn a_pipeline_keeps_its_code_only_for_a_background_link() {
    use vesuvite_gpu_abi::{ShaderBytecode, ShaderStage, ShaderTarget};
    let code: Arc<[u8]> = Arc::from([1u8, 2, 3, 4].as_slice());
    let mut desc = base_desc();
    desc.vs = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Vertex, Arc::clone(&code), 1, None));
    assert_eq!(Arc::strong_count(&code), 2);
    let stats = Arc::new(super::PipelineStats::default());
    assert!(LtoWorker::disabled(Arc::clone(&stats)).source_of(&desc, content_key(1)).is_none());
    assert_eq!(Arc::strong_count(&code), 2, "nothing links it later, nothing holds it");
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let linking = LtoWorker::spawn(1, table, stats, |_, _| unreachable!("nothing is queued"));
    let source = linking.source_of(&desc, content_key(1)).expect("the background link reads it");
    assert_eq!(Arc::strong_count(&code), 3);
    drop(source);
    linking.shutdown();
    assert!(linking.source_of(&desc, content_key(1)).is_none(), "a worker that has stopped links nothing");
}

#[test]
fn gpl_link_from_binary_truth_table() {
    let cases = [
        (true, true, true, true),
        (true, false, true, false),
        (false, true, true, false),
        (false, false, true, false),
        (true, true, false, true),
        (true, false, false, true),
        (false, true, false, false),
        (false, false, false, false),
    ];
    for (pre_rast, frag, has_ps, expected) in cases {
        assert_eq!(
            gpl_link_from_binary(pre_rast, frag, has_ps),
            expected,
            "pre_rast={pre_rast} frag={frag} has_ps={has_ps}"
        );
    }
}

#[test]
fn disabled_lto_worker_never_claims_or_enqueues_live_compiles() {
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let worker = LtoWorker::disabled(Arc::clone(&stats));
    assert!(!worker.is_enabled());

    let src = Arc::new(MonoSource {
        desc: base_desc(),
        key: content_key(95),
    });
    let state = initial_lto_state(worker.is_enabled(), true);
    assert_eq!(state, LTO_INELIGIBLE);

    let mut entry = lto_entry(0x300, state);
    entry.mono = Some(Arc::clone(&src));
    let id = table.insert(make_pipeline_id, entry);

    for threshold in [1, DEFAULT_LTO_BINDS] {
        for _ in 0..32 {
            let claimed = table
                .with(id, pipeline_id_parts, |e| claim_lto(e, id, threshold))
                .unwrap();
            assert!(claimed.is_none());
        }
    }
    table
        .with(id, pipeline_id_parts, |e| {
            assert_eq!(e.lto.load(Ordering::Acquire), LTO_INELIGIBLE);
            assert_eq!(e.binds.load(Ordering::Relaxed), 0);
        })
        .expect("entry present");
    assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 0);
    assert_eq!(stats.lto_in_flight(), 0);

    assert_eq!(
        worker.try_enqueue(UpgradeJob {
            id,
            src: Arc::clone(&src),
            layout: vk::PipelineLayout::null(),
        }),
        EnqueueOutcome::Stopped
    );
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 0);
    assert_eq!(stats.lto_in_flight(), 0);

    let restored_id = table.insert(make_pipeline_id, lto_entry(0x301, LTO_DONE));
    let restored_compiles = AtomicUsize::new(0);
    worker
        .upgrade_sync(&table, &stats, restored_id, |_, _| {
            restored_compiles.fetch_add(1, Ordering::AcqRel);
            Ok(test_owned(0x302, Arc::new(Mutex::new(Vec::new()))))
        })
        .expect("already-restored monolithic entry is a no-op");
    assert_eq!(restored_compiles.load(Ordering::Acquire), 0);
    assert_eq!(lto_state(&table, restored_id), LTO_DONE);

    let sync_compiles = AtomicUsize::new(0);
    worker
        .upgrade_sync(&table, &stats, id, |_, _| {
            sync_compiles.fetch_add(1, Ordering::AcqRel);
            Ok(test_owned(0x303, Arc::new(Mutex::new(Vec::new()))))
        })
        .expect("synchronous upgrade still works with mono source");
    assert_eq!(sync_compiles.load(Ordering::Acquire), 1);
    assert_eq!(lto_state(&table, id), LTO_DONE);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 0);
    assert_eq!(stats.lto_in_flight(), 0);
}

#[test]
fn unpinned_fast_link_libs_survive_linking_then_evict_at_binary_limit_and_trim() {
    let cache = SingleFlightCache::<u32, Arc<Dummy>>::bounded(IDLE_LIB_LIMIT_BINARY);
    let pinned_warm = lib(&cache, 0, true);
    drop(pinned_warm);

    let linked_hold: Vec<Arc<Dummy>> = (1..=4).map(|k| lib(&cache, k, false)).collect();
    assert_eq!(cache.retain_shared_or_pinned(), (0, 5));

    let total_unpinned = IDLE_LIB_LIMIT_BINARY as u32 + 128;
    for k in 5..=total_unpinned {
        lib(&cache, k, false);
    }
    for k in 0..=4 {
        assert!(resident(&cache, k), "pinned or held lib {k} must survive linking");
    }
    assert!(cache.evicted() > 0, "idle unpinned libs above binary limit must evict");

    drop(linked_hold);
    let (evicted, remaining) = cache.retain_shared_or_pinned();
    assert!(evicted > 0);
    assert_eq!(remaining, 1);
    assert!(resident(&cache, 0));
    for k in 1..=4 {
        assert!(!resident(&cache, k), "released fast-link lib {k} must trim");
    }
}

#[test]
fn apply_stage_subgroup_chains_pnext_and_full_subgroups_flag_only_when_planned() {
    let base = || {
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .name(c"main")
    };

    let mut storage = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let none = apply_stage_subgroup(base(), &mut storage, StageSubgroupPlan::default());
    assert!(none.p_next.is_null());
    assert!(!none.flags.contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS));

    let mut storage = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let sized_only = apply_stage_subgroup(
        base(),
        &mut storage,
        StageSubgroupPlan {
            required_subgroup_size: Some(32),
            require_full_subgroups: false,
        },
    );
    assert!(!sized_only.p_next.is_null());
    assert!(!sized_only.flags.contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS));
    let next = unsafe { &*sized_only.p_next.cast::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>() };
    assert_eq!(
        next.s_type,
        vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    );
    assert_eq!(next.required_subgroup_size, 32);

    let mut storage = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let full = apply_stage_subgroup(
        base(),
        &mut storage,
        StageSubgroupPlan {
            required_subgroup_size: Some(64),
            require_full_subgroups: true,
        },
    );
    assert!(!full.p_next.is_null());
    assert!(full.flags.contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS));
    let next = unsafe { &*full.p_next.cast::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>() };
    assert_eq!(next.required_subgroup_size, 64);
}

#[test]
fn spirv_workgroup_size_extracts_xyz_for_local_size_and_shared_local_size_id() {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
    const MODE_LOCAL_SIZE: u32 = 17;
    const MODE_LOCAL_SIZE_ID: u32 = 38;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_TASK_EXT: u32 = 5364;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;
    const DECORATION_BUILTIN: u32 = 11;
    const BUILTIN_WORKGROUP_SIZE: u32 = 25;
    let cs = ShaderStage::Compute;
    let main_w0 = u32::from_le_bytes(*b"main");
    let main_w1 = 0u32;
    let aux_w0 = u32::from_le_bytes(*b"aux\0");

    let no_entry = spirv_stream(&[&[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 64, 2, 1]]);
    assert_eq!(spirv_workgroup_size(&no_entry, cs), None);

    let local_size = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, main_w1],
        &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 64, 2, 1],
    ]);
    assert_eq!(spirv_workgroup_size(&local_size, cs), Some([64, 2, 1]));
    assert_eq!(spirv_workgroup_size(&local_size, ShaderStage::Vertex), None);
    assert_eq!(spirv_workgroup_size(&local_size, ShaderStage::Pixel), None);

    let multi_stage = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_FRAGMENT, 1, main_w0, main_w1],
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 2, main_w0, main_w1],
        &[OP_EXECUTION_MODE, 2, MODE_LOCAL_SIZE, 64, 1, 1],
    ]);
    assert_eq!(spirv_workgroup_size(&multi_stage, cs), Some([64, 1, 1]));
    assert_eq!(spirv_workgroup_size(&multi_stage, ShaderStage::Pixel), None);
    assert_eq!(spirv_workgroup_size(&multi_stage, ShaderStage::Mesh), None);

    let mesh_and_task = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_TASK_EXT, 1, main_w0, main_w1],
        &[OP_ENTRY_POINT, EXEC_MODEL_MESH_EXT, 2, main_w0, main_w1],
        &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 32, 1, 1],
        &[OP_EXECUTION_MODE, 2, MODE_LOCAL_SIZE, 128, 1, 1],
    ]);
    assert_eq!(
        spirv_workgroup_size(&mesh_and_task, ShaderStage::Amplification),
        Some([32, 1, 1])
    );
    assert_eq!(
        spirv_workgroup_size(&mesh_and_task, ShaderStage::Mesh),
        Some([128, 1, 1])
    );
    assert_eq!(spirv_workgroup_size(&mesh_and_task, cs), None);

    let multi_entry = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, aux_w0],
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 2, main_w0, main_w1],
        &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 32, 1, 1],
        &[OP_EXECUTION_MODE, 2, MODE_LOCAL_SIZE, 48, 1, 1],
    ]);
    assert_eq!(spirv_workgroup_size(&multi_entry, cs), Some([48, 1, 1]));

    let builtin_overrides = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, main_w1],
        &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 32, 1, 1],
        &[OP_DECORATE, 20, DECORATION_BUILTIN, BUILTIN_WORKGROUP_SIZE],
        &[OP_CONSTANT, 2, 10, 64],
        &[OP_CONSTANT, 2, 11, 2],
        &[OP_CONSTANT, 2, 12, 1],
        &[OP_CONSTANT_COMPOSITE, 3, 20, 10, 11, 12],
    ]);
    assert_eq!(spirv_workgroup_size(&builtin_overrides, cs), Some([64, 2, 1]));

    let builtin_spec_composite = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, main_w1],
        &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, 32, 1, 1],
        &[OP_DECORATE, 20, DECORATION_BUILTIN, BUILTIN_WORKGROUP_SIZE],
        &[OP_CONSTANT, 2, 10, 64],
        &[OP_SPEC_CONSTANT_COMPOSITE, 3, 20, 10, 10, 10],
    ]);
    assert_eq!(spirv_workgroup_size(&builtin_spec_composite, cs), None);

    let local_size_id = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, main_w1],
        &[OP_EXECUTION_MODE_ID, 1, MODE_LOCAL_SIZE_ID, 10, 11, 11],
        &[OP_CONSTANT, 2, 10, 32],
        &[OP_CONSTANT, 2, 11, 4],
    ]);
    assert_eq!(spirv_workgroup_size(&local_size_id, cs), Some([32, 4, 4]));

    let local_size_spec = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, main_w1],
        &[OP_EXECUTION_MODE_ID, 1, MODE_LOCAL_SIZE_ID, 10, 11, 11],
        &[OP_SPEC_CONSTANT, 2, 10, 32],
        &[OP_CONSTANT, 2, 11, 1],
    ]);
    let spec_wg = spirv_workgroup_size(&local_size_spec, cs);
    assert_eq!(spec_wg, None);
    let caps = SubgroupSizeControlCaps {
        subgroup_size_control: true,
        compute_full_subgroups: true,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        max_compute_workgroup_subgroups: 16,
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::MESH_EXT,
    };
    assert_eq!(
        caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), spec_wg, false),
        StageSubgroupPlan::default()
    );
    assert_eq!(
        caps.resolve_stage(vk::ShaderStageFlags::MESH_EXT, Some(32), spec_wg, false),
        StageSubgroupPlan::default()
    );

    let missing_const = spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_GL_COMPUTE, 1, main_w0, main_w1],
        &[OP_EXECUTION_MODE_ID, 1, MODE_LOCAL_SIZE_ID, 10, 11, 12],
        &[OP_CONSTANT, 2, 10, 32],
        &[OP_CONSTANT, 2, 11, 1],
    ]);
    assert_eq!(spirv_workgroup_size(&missing_const, cs), None);

    assert_eq!(spirv_workgroup_size(&[], cs), None);
    assert_eq!(spirv_workgroup_size(&local_size[..16], cs), None);
    assert_eq!(spirv_workgroup_size(&local_size[..local_size.len() - 1], cs), None);

    let mut bad_magic = local_size.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(spirv_workgroup_size(&bad_magic, cs), None);

    let mut zero_wc = local_size.clone();
    zero_wc[20..24].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(spirv_workgroup_size(&zero_wc, cs), None);

    let mut oob_wc = local_size.clone();
    oob_wc[20..24].copy_from_slice(&((20u32 << 16) | OP_EXECUTION_MODE).to_le_bytes());
    assert_eq!(spirv_workgroup_size(&oob_wc, cs), None);
}

#[test]
fn create_flags_for_combines_descbuf_and_compile_probe() {
    assert_eq!(create_flags_for(false, false), vk::PipelineCreateFlags::empty());
    assert_eq!(
        create_flags_for(true, false),
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    );
    assert_eq!(
        create_flags_for(false, true),
        vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    );
    assert_eq!(
        create_flags_for(true, true),
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
            | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    );
}

#[test]
fn should_mark_dirty_gates_on_in_memory_scope_and_probe() {
    for scope in [
        CompileScope::Default,
        CompileScope::Foreground,
        CompileScope::Prewarm,
    ] {
        assert!(!should_mark_dirty(false, scope, false));
        assert!(!should_mark_dirty(false, scope, true));
        assert!(!should_mark_dirty(true, scope, true));
    }
    assert!(!should_mark_dirty(true, CompileScope::Prewarm, false));
    assert!(should_mark_dirty(true, CompileScope::Default, false));
    assert!(should_mark_dirty(true, CompileScope::Foreground, false));
}

#[test]
fn single_flight_probe_miss_does_not_poison_subsequent_compile() {
    let cache: SingleFlightCache<u64, u32> = SingleFlightCache::new();
    let miss = cache.get_or_try_init(7, || {
        Err(vk_err(
            "create compute pipeline",
            vk::Result::PIPELINE_COMPILE_REQUIRED,
        ))
    });
    assert!(miss.expect_err("probe miss").is_compile_required());
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.get_or_try_init(7, || Ok::<u32, ()>(42)), Ok(42));
    assert_eq!(cache.len(), 1);
}

#[test]
fn probe_miss_latches_only_compile_required_until_reset() {
    use super::{PROBE, ProbeState, note_probe_error, probe_active, probe_missed};
    use vesuvite_gpu_abi::BackendError;

    PROBE.with(|p| p.set(ProbeState::Active));
    assert!(probe_active());
    assert!(!probe_missed());
    note_probe_error(&BackendError::Other("non-compile failure".into()));
    assert!(!probe_missed());
    note_probe_error(&vk_err(
        "warm graphics pipeline",
        vk::Result::PIPELINE_COMPILE_REQUIRED,
    ));
    assert!(probe_active());
    assert!(probe_missed());
    PROBE.with(|p| p.set(ProbeState::Off));
    assert!(!probe_active());
    assert!(!probe_missed());
}

#[test]
fn compile_limit_defaults_clamp_to_4_32() {
    assert_eq!(default_compile_limit(1), 4);
    assert_eq!(default_compile_limit(2), 4);
    assert_eq!(default_compile_limit(24), 24);
    assert_eq!(default_compile_limit(32), 32);
    assert_eq!(default_compile_limit(64), 32);
    assert_eq!(compile_limit(None, 2), 4);
    assert_eq!(compile_limit(None, 24), 24);
    assert_eq!(compile_limit(None, 64), 32);
}

#[test]
fn compile_limit_env_override_rules() {
    assert_eq!(compile_limit(Some("6"), 24), 6);
    assert_eq!(compile_limit(Some(" 48 "), 24), 48);
    assert_eq!(compile_limit(Some("1"), 24), 1);
    assert_eq!(compile_limit(Some("0"), 24), 24);
    assert_eq!(compile_limit(Some("-3"), 24), 24);
    assert_eq!(compile_limit(Some("abc"), 24), 24);
    assert_eq!(compile_limit(Some(""), 2), 4);
}

#[test]
fn pipeline_cache_key_suffix_order_covers_eds3_and_lto() {
    let uuid = [0xabu8; 16];
    let hex = "ab".repeat(16);
    assert_eq!(
        pipeline_cache_key(&uuid, MODE_ALL),
        format!("{hex}-maint8-descbuf-eds3dc-eds3pm-lto")
    );
    assert_eq!(
        pipeline_cache_key(&uuid, mode(false, false, true, false, false)),
        format!("{hex}-eds3dc")
    );
    assert_eq!(
        pipeline_cache_key(&uuid, mode(false, false, false, true, true)),
        format!("{hex}-eds3pm-lto")
    );
}

#[test]
fn every_new_cache_flag_blocks_legacy_fallback() {
    let dir = std::env::temp_dir().join(format!("vesuvite-vk-flags-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let uuid = [0x22u8; 16];
    let mut legacy = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy.extend_from_slice(b"legacy");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy).unwrap();

    let (_, plain) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_PLAIN);
    assert_eq!(plain.as_deref(), Some(legacy.as_slice()));
    for m in [
        mode(false, false, true, false, false),
        mode(false, false, false, true, false),
        mode(false, false, false, false, true),
        MODE_ALL,
    ] {
        let (path, data) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, m);
        assert!(data.is_none());
        assert_eq!(path, pipeline_cache_path(&dir, &uuid, m));
        assert_ne!(path, pipeline_cache_path(&dir, &uuid, MODE_PLAIN));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn base_desc() -> GraphicsPipelineDesc {
    GraphicsPipelineDesc {
        vs: None,
        ms: None,
        ps: None,
        gs: None,
        stage0_schema: Default::default(),
        ps_schema: Default::default(),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc::default(),
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats: Default::default(),
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: Default::default(),
        quad_mask: None,
        cache_key: 0,
    }
}

fn spirv_stream(instrs: &[&[u32]]) -> Vec<u8> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, 64, 0];
    for ins in instrs {
        let op = ins[0];
        words.push(((ins.len() as u32) << 16) | op);
        words.extend_from_slice(&ins[1..]);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

const OP_CAPABILITY: u32 = 17;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_FUNCTION: u32 = 54;

fn plain_ps_bytes() -> Vec<u8> {
    spirv_stream(&[&[OP_CAPABILITY, 1], &[OP_DECORATE, 5, 30, 0]])
}

fn shader(bytes: Vec<u8>, hash: u64, sg: Option<u32>) -> ShaderBytecode {
    ShaderBytecode::new(Default::default(), ShaderStage::Pixel, bytes.into(), hash, sg)
}

fn ps_desc(bytes: Vec<u8>) -> GraphicsPipelineDesc {
    let mut d = base_desc();
    d.ps = Some(shader(bytes, 0xABCD, None));
    d
}

const EDS3_NONE: Eds3Caps = Eds3Caps {
    depth_clip: false,
    polygon_mode: false,
};
const EDS3_ALL: Eds3Caps = Eds3Caps {
    depth_clip: true,
    polygon_mode: true,
};

#[test]
fn spirv_sample_shading_detection() {
    assert!(!spirv_requires_sample_shading(&plain_ps_bytes()));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_CAPABILITY, 35]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 11, 40]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 11, 41]])));
    assert!(!spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 11, 15]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 17]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 7, 0, 17]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 7, 0, 11, 40]])));
    assert!(!spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 7, 0, 11, 0]])));
}

#[test]
fn spirv_sample_shading_stops_at_first_function_and_rejects_malformed() {
    let after_fn = spirv_stream(&[&[OP_FUNCTION, 1, 2, 0, 3], &[OP_CAPABILITY, 35]]);
    assert!(!spirv_requires_sample_shading(&after_fn));

    let good = spirv_stream(&[&[OP_CAPABILITY, 35]]);
    assert!(spirv_requires_sample_shading(&good));
    assert!(!spirv_requires_sample_shading(&good[..good.len() - 1]));
    assert!(!spirv_requires_sample_shading(&good[..16]));
    assert!(!spirv_requires_sample_shading(&[]));

    let mut bad_magic = good.clone();
    bad_magic[0] ^= 0xFF;
    assert!(!spirv_requires_sample_shading(&bad_magic));

    let mut zero_wc = good.clone();
    zero_wc[20..24].copy_from_slice(&0u32.to_le_bytes());
    assert!(!spirv_requires_sample_shading(&zero_wc));

    let mut oob = good.clone();
    oob[20..24].copy_from_slice(&((9u32 << 16) | OP_CAPABILITY).to_le_bytes());
    assert!(!spirv_requires_sample_shading(&oob));

    let short_cap = spirv_stream(&[&[OP_CAPABILITY, 35]]);
    let mut truncated_wc = short_cap.clone();
    truncated_wc[20..24].copy_from_slice(&((1u32 << 16) | OP_CAPABILITY).to_le_bytes());
    assert!(!spirv_requires_sample_shading(&truncated_wc));
}

fn caps_for(eds3: Eds3Caps, conservative_tier: u32) -> IdentityCaps {
    IdentityCaps {
        eds3_polygon_mode: eds3.polygon_mode,
        eds3_depth_clip: eds3.depth_clip,
        conservative_tier,
        dual_src_attachments: 1,
        depth_bounds: false,
    }
}

fn frag_out_key(desc: &GraphicsPipelineDesc) -> FragOutId {
    FragOutId::of(
        desc,
        &IdentityCaps {
            dual_src_attachments: 1,
            ..Default::default()
        },
    )
}

#[test]
fn pre_rast_key_normalizes_zero_subgroup() {
    let make = |vs_sg: Option<u32>, gs_sg: Option<u32>| {
        let mut d = base_desc();
        d.vs = Some(ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Vertex,
            plain_ps_bytes().into(),
            1,
            vs_sg,
        ));
        d.gs = Some(ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Geometry,
            plain_ps_bytes().into(),
            2,
            gs_sg,
        ));
        PreRastId::of(&d, &caps_for(EDS3_NONE, 0))
    };
    let a = make(Some(0), Some(0));
    let b = make(None, None);
    let c = make(Some(32), None);
    let d = make(None, Some(32));
    assert_eq!(a, b);
    assert_ne!(b, c);
    assert_ne!(b, d);
    assert_ne!(c, d);

    let caps = SubgroupSizeControlCaps {
        subgroup_size_control: true,
        compute_full_subgroups: true,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        max_compute_workgroup_subgroups: 16,
        required_subgroup_size_stages: vk::ShaderStageFlags::GEOMETRY,
    };
    let gs_plan = caps.resolve_stage(vk::ShaderStageFlags::GEOMETRY, Some(32), None, false);
    assert_eq!(
        gs_plan,
        StageSubgroupPlan {
            required_subgroup_size: Some(32),
            require_full_subgroups: false,
        }
    );
    let mut storage = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let gs_stage = apply_stage_subgroup(
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::GEOMETRY)
            .name(c"main"),
        &mut storage,
        gs_plan,
    );
    assert!(!gs_stage.p_next.is_null());
    assert!(!gs_stage.flags.contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS));
    let next = unsafe { &*gs_stage.p_next.cast::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>() };
    assert_eq!(next.required_subgroup_size, 32);
}

#[test]
fn pre_rast_key_eds3_strips_dynamic_rasterizer_state() {
    let solid = RasterizerDesc { fill_mode: 3, depth_clip_enable: 1, ..Default::default() };
    let default_fill = RasterizerDesc { fill_mode: 0, depth_clip_enable: 1, ..Default::default() };
    let wire = RasterizerDesc { fill_mode: 2, depth_clip_enable: 0, ..Default::default() };
    let key = |r: &RasterizerDesc, e| {
        let mut d = base_desc();
        d.rasterizer = *r;
        PreRastId::of(&d, &caps_for(e, 0))
    };

    assert_eq!(key(&solid, EDS3_NONE), key(&default_fill, EDS3_NONE));
    assert_ne!(key(&solid, EDS3_NONE), key(&wire, EDS3_NONE));
    assert_eq!(key(&solid, EDS3_ALL), key(&wire, EDS3_ALL));

    let pm = Eds3Caps { depth_clip: false, polygon_mode: true };
    let dc = Eds3Caps { depth_clip: true, polygon_mode: false };
    let wire_clip = RasterizerDesc { fill_mode: 2, depth_clip_enable: 1, ..Default::default() };
    assert_eq!(key(&solid, pm), key(&wire_clip, pm));
    assert_ne!(key(&solid, pm), key(&wire, pm));
    let solid_noclip = RasterizerDesc { fill_mode: 3, depth_clip_enable: 0, ..Default::default() };
    assert_eq!(key(&solid, dc), key(&solid_noclip, dc));
    assert_ne!(key(&solid, dc), key(&wire, dc));
}

#[test]
fn rasterizer_key_distinguishes_conservative_raster() {
    let off = RasterizerDesc::default();
    let on = RasterizerDesc { conservative_raster: 1, ..Default::default() };
    assert_ne!(
        RasterId::of(&off, &caps_for(EDS3_NONE, 3)),
        RasterId::of(&on, &caps_for(EDS3_NONE, 3))
    );
    assert_eq!(
        RasterId::of(&off, &caps_for(EDS3_NONE, 3)),
        RasterId::of(&off, &caps_for(EDS3_NONE, 0))
    );
    let key = |r: &RasterizerDesc, tier| {
        let mut d = base_desc();
        d.rasterizer = *r;
        PreRastId::of(&d, &caps_for(EDS3_NONE, tier))
    };
    assert_ne!(key(&off, 3), key(&on, 3));
    assert_eq!(key(&off, 3), key(&on, 0));
}

#[test]
fn conservative_state_is_chained_only_when_requested_and_supported() {
    let off = RasterizerDesc::default();
    let on = RasterizerDesc { conservative_raster: 1, ..Default::default() };
    assert!(RasterId::of(&on, &caps_for(EDS3_NONE, 1)).conservative);
    assert!(!RasterId::of(&on, &caps_for(EDS3_NONE, 0)).conservative);
    assert!(!RasterId::of(&off, &caps_for(EDS3_NONE, 3)).conservative);

    let chained = |r: &RasterizerDesc, tier| {
        let mut state = conservative_state();
        let rast = with_conservative(
            vk::PipelineRasterizationStateCreateInfo::default(),
            &mut state,
            RasterId::of(r, &caps_for(EDS3_NONE, tier)).conservative,
        );
        let next = rast.p_next.cast::<vk::BaseInStructure>();
        if next.is_null() {
            return None;
        }
        // SAFETY: p_next points at `state`, alive for this closure body.
        Some(unsafe { (*next).s_type })
    };
    assert_eq!(
        chained(&on, 3),
        Some(vk::StructureType::PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT)
    );
    assert_eq!(chained(&on, 0), None);
    assert_eq!(chained(&off, 3), None);
    assert_eq!(
        conservative_state().conservative_rasterization_mode,
        vk::ConservativeRasterizationModeEXT::OVERESTIMATE
    );
}

fn test_static_sampler() -> StaticSamplerDesc {
    StaticSamplerDesc {
        filter: 21,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod: 0.0,
        max_lod: 12.0,
        shader_register: 0,
        register_space: 0,
        shader_visibility: 5,
    }
}

#[test]
fn frag_shader_key_without_sample_shading_ignores_ms_and_dsv() {
    let a = ps_desc(plain_ps_bytes());
    let mut b = ps_desc(plain_ps_bytes());
    b.dsv_format = DxgiFormat::D32_FLOAT;
    b.sample_desc.count = 4;
    b.sample_mask = 0x5;
    b.blend.alpha_to_coverage_enable = 1;
    let ka = FragId::of(&a);
    assert_eq!(ka, FragId::of(&b));
    assert_eq!(ka.ms, None);

    let mut diff_sampler = a.clone();
    diff_sampler.ps_schema.static_samplers.push(test_static_sampler());
    assert_ne!(ka, FragId::of(&diff_sampler));
}

#[test]
fn frag_shader_key_with_sample_shading_keys_ms_but_not_dsv() {
    let variants = [
        spirv_stream(&[&[OP_CAPABILITY, 35]]),
        spirv_stream(&[&[OP_DECORATE, 7, 11, 40]]),
        spirv_stream(&[&[OP_DECORATE, 7, 17]]),
    ];
    for bytes in variants {
        let a = ps_desc(bytes.clone());
        let mut dsv = a.clone();
        dsv.dsv_format = DxgiFormat::D32_FLOAT;
        assert_eq!(FragId::of(&a), FragId::of(&dsv));
        assert!(FragId::of(&a).ms.is_some());

        let mut count = a.clone();
        count.sample_desc.count = 4;
        assert_ne!(FragId::of(&a), FragId::of(&count));

        let mut mask = count.clone();
        mask.sample_mask = 0x3;
        assert_ne!(FragId::of(&count), FragId::of(&mask));

        let mut a2c = a.clone();
        a2c.blend.alpha_to_coverage_enable = 1;
        assert_ne!(FragId::of(&a), FragId::of(&a2c));
    }
}

#[test]
fn frag_shader_key_normalizes_subgroup_and_no_ps() {
    let mut d0 = ps_desc(plain_ps_bytes());
    d0.ps = Some(shader(plain_ps_bytes(), 0xABCD, Some(0)));
    let mut d_none_sg = ps_desc(plain_ps_bytes());
    d_none_sg.ps = Some(shader(plain_ps_bytes(), 0xABCD, None));
    let mut d64 = ps_desc(plain_ps_bytes());
    d64.ps = Some(shader(plain_ps_bytes(), 0xABCD, Some(64)));
    assert_eq!(FragId::of(&d0), FragId::of(&d_none_sg));
    assert_ne!(FragId::of(&d0), FragId::of(&d64));
    let none = FragId::of(&base_desc());
    assert_eq!((none.ps, none.ms), (None, None));
}

fn rt_blend() -> RenderTargetBlendDesc {
    RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 5,
        dest_blend: 6,
        blend_op: 1,
        src_blend_alpha: 2,
        dest_blend_alpha: 1,
        blend_op_alpha: 1,
        render_target_write_mask: 0xF,
        ..Default::default()
    }
}

fn out_desc(num_rts: u32) -> GraphicsPipelineDesc {
    let mut d = base_desc();
    d.rt_formats.num_render_targets = num_rts;
    for i in 0..num_rts as usize {
        d.rt_formats.rt_formats[i] = DxgiFormat::R8G8B8A8_UNORM;
    }
    d.blend.render_target[0] = rt_blend();
    d
}

#[test]
fn frag_out_key_ignores_state_above_num_rts() {
    let a = out_desc(2);
    let mut b = a.clone();
    b.rt_formats.rt_formats[2] = DxgiFormat::R16G16B16A16_FLOAT;
    b.rt_formats.rt_formats[7] = DxgiFormat::R32_FLOAT;
    b.blend.independent_blend_enable = 1;
    b.blend.render_target[1] = rt_blend();
    b.blend.render_target[2] = rt_blend();
    b.blend.render_target[7].blend_enable = 1;
    let mut a_indep = a.clone();
    a_indep.blend.independent_blend_enable = 1;
    a_indep.blend.render_target[1] = rt_blend();
    assert_eq!(frag_out_key(&a_indep), frag_out_key(&b));
    let k = frag_out_key(&b);
    assert_eq!(k.blend.count, 2);
    assert_eq!(k.color[2], DxgiFormat::UNKNOWN);
    assert_eq!(k.blend.rts[2], RtBlendId::default());
}

#[test]
fn frag_out_key_non_independent_blend_expands_rt0() {
    let a = out_desc(3);
    let mut garbage = a.clone();
    garbage.blend.render_target[1].src_blend = 9;
    garbage.blend.render_target[2].blend_enable = 0;
    assert_eq!(frag_out_key(&a), frag_out_key(&garbage));

    let mut indep = a.clone();
    indep.blend.independent_blend_enable = 1;
    indep.blend.render_target[1] = rt_blend();
    indep.blend.render_target[2] = rt_blend();
    assert_eq!(frag_out_key(&a), frag_out_key(&indep));

    indep.blend.render_target[2].dest_blend = 2;
    assert_ne!(frag_out_key(&a), frag_out_key(&indep));
}

#[test]
fn frag_out_key_blend_factors_ignored_when_disabled_and_write_mask_masked() {
    let mut a = out_desc(1);
    a.blend.render_target[0].blend_enable = 0;
    let mut b = a.clone();
    b.blend.render_target[0].src_blend = 11;
    b.blend.render_target[0].dest_blend = 3;
    b.blend.render_target[0].blend_op = 5;
    b.blend.render_target[0].src_blend_alpha = 4;
    b.blend.render_target[0].dest_blend_alpha = 7;
    b.blend.render_target[0].blend_op_alpha = 3;
    assert_eq!(frag_out_key(&a), frag_out_key(&b));

    let mut enabled = a.clone();
    enabled.blend.render_target[0].blend_enable = 7;
    assert!(frag_out_key(&enabled).blend.rts[0].enable);
    assert_ne!(frag_out_key(&a), frag_out_key(&enabled));

    let mut hi = out_desc(1);
    hi.blend.render_target[0].render_target_write_mask = 0xFF;
    assert_eq!(frag_out_key(&hi), frag_out_key(&out_desc(1)));
    hi.blend.render_target[0].render_target_write_mask = 0xA;
    assert_ne!(frag_out_key(&hi), frag_out_key(&out_desc(1)));
}

#[test]
fn frag_out_key_logic_op_only_counts_when_enabled_on_rt0() {
    let a = out_desc(2);
    let mut disabled = a.clone();
    disabled.blend.render_target[0].logic_op = 6;
    disabled.blend.render_target[1].logic_op_enable = 1;
    disabled.blend.render_target[1].logic_op = 3;
    assert_eq!(frag_out_key(&a), frag_out_key(&disabled));

    let mut on = a.clone();
    on.blend.render_target[0].logic_op_enable = 1;
    on.blend.render_target[0].logic_op = 6;
    assert_ne!(frag_out_key(&a), frag_out_key(&on));
    let mut on_other = on.clone();
    on_other.blend.render_target[0].logic_op = 7;
    assert_ne!(frag_out_key(&on), frag_out_key(&on_other));
}

#[test]
fn frag_out_key_dsv_ms_and_a2c() {
    let a = out_desc(1);
    let mut invalid_dsv = a.clone();
    invalid_dsv.dsv_format = DxgiFormat::R8G8B8A8_UNORM;
    assert_eq!(frag_out_key(&a), frag_out_key(&invalid_dsv));
    let mut dsv = a.clone();
    dsv.dsv_format = DxgiFormat::D32_FLOAT;
    assert_eq!(frag_out_key(&dsv).dsv, DxgiFormat::D32_FLOAT);
    assert_ne!(frag_out_key(&a), frag_out_key(&dsv));

    let mut a2c = a.clone();
    a2c.blend.alpha_to_coverage_enable = 1;
    assert!(frag_out_key(&a2c).ms.alpha_to_coverage);
    assert_ne!(frag_out_key(&a), frag_out_key(&a2c));

    let mut ms = a.clone();
    ms.sample_desc.count = 4;
    ms.sample_mask = 0xFFFF_FFF3;
    assert_eq!(frag_out_key(&ms).ms.mask, 0x3);
    assert_ne!(frag_out_key(&a), frag_out_key(&ms));
}

#[test]
fn dynamic_state_from_desc_gates_eds3_fields() {
    let mut d = base_desc();
    d.rasterizer.fill_mode = 2;
    d.rasterizer.depth_clip_enable = 0;
    let off = DynamicGraphicsState::from_desc(&d, false, EDS3_NONE);
    assert!(off.depth_clip_enable);
    assert_eq!(off.polygon_mode, vk::PolygonMode::FILL);
    let on = DynamicGraphicsState::from_desc(&d, false, EDS3_ALL);
    assert!(!on.depth_clip_enable);
    assert_eq!(on.polygon_mode, vk::PolygonMode::LINE);
    d.rasterizer.depth_clip_enable = 1;
    d.rasterizer.fill_mode = 3;
    let on = DynamicGraphicsState::from_desc(&d, false, EDS3_ALL);
    assert!(on.depth_clip_enable);
    assert_eq!(on.polygon_mode, vk::PolygonMode::FILL);
    let default = DynamicGraphicsState::default();
    assert!(default.depth_clip_enable);
    assert_eq!(default.polygon_mode, vk::PolygonMode::FILL);
    assert_eq!(polygon_mode_from_fill(Fill::Line), vk::PolygonMode::LINE);
    assert_eq!(polygon_mode_from_fill(Fill::Solid), vk::PolygonMode::FILL);
    assert_eq!(polygon_mode_from_fill(Fill::Dynamic), vk::PolygonMode::FILL);
}

#[test]
fn gpl_lib_and_lto_link_flags() {
    use vk::PipelineCreateFlags as F;
    for descbuf in [false, true] {
        for probe in [false, true] {
            for retain in [false, true] {
                let f = gpl_lib_flags(descbuf, probe, retain);
                assert!(f.contains(F::LIBRARY_KHR));
                assert_eq!(f.contains(F::DESCRIPTOR_BUFFER_EXT), descbuf);
                assert_eq!(f.contains(F::FAIL_ON_PIPELINE_COMPILE_REQUIRED), probe);
                assert_eq!(f.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT), retain);
                assert!(!f.contains(F::LINK_TIME_OPTIMIZATION_EXT));
            }
        }
        let link = lto_link_flags(descbuf);
        assert!(link.contains(F::LINK_TIME_OPTIMIZATION_EXT));
        assert_eq!(link.contains(F::DESCRIPTOR_BUFFER_EXT), descbuf);
        assert!(!link.contains(F::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
        assert!(!link.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT));
        assert!(!link.contains(F::LIBRARY_KHR));
    }
}

#[test]
fn capture_flags2_keeps_legacy_bits_strips_probe_and_sets_capture() {
    use vk::PipelineCreateFlags as F;
    use vk::PipelineCreateFlags2KHR as F2;
    for descbuf in [false, true] {
        for probe in [false, true] {
            for retain in [false, true] {
                let lib = capture_flags2(gpl_lib_flags(descbuf, probe, retain));
                assert!(lib.contains(F2::LIBRARY));
                assert_eq!(lib.contains(F2::DESCRIPTOR_BUFFER_EXT), descbuf);
                assert_eq!(lib.contains(F2::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT), retain);
                assert!(!lib.contains(F2::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
                assert!(!lib.contains(F2::LINK_TIME_OPTIMIZATION_EXT));
                assert_eq!(lib.as_raw() & CAPTURE_DATA_BIT_KHR, CAPTURE_DATA_BIT_KHR);
            }
        }
        let link = capture_flags2(lto_link_flags(descbuf));
        assert!(link.contains(F2::LINK_TIME_OPTIMIZATION_EXT));
        assert_eq!(link.contains(F2::DESCRIPTOR_BUFFER_EXT), descbuf);
        assert!(!link.contains(F2::LIBRARY));
        assert_eq!(link.as_raw() & CAPTURE_DATA_BIT_KHR, CAPTURE_DATA_BIT_KHR);
    }
    let all = F::LIBRARY_KHR
        | F::DESCRIPTOR_BUFFER_EXT
        | F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT
        | F::LINK_TIME_OPTIMIZATION_EXT
        | F::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    let expected = u64::from((all & !F::FAIL_ON_PIPELINE_COMPILE_REQUIRED).as_raw());
    assert_eq!(capture_flags2(all).as_raw(), expected | CAPTURE_DATA_BIT_KHR);
    assert_eq!(capture_flags2(F::empty()).as_raw(), CAPTURE_DATA_BIT_KHR);
}

#[test]
fn helper_libs_drop_probe_fail_only_with_pipeline_binaries() {
    use vk::PipelineCreateFlags as F;
    let probing = gpl_lib_flags(true, true, true);
    assert_eq!(strip_probe_fail(probing, false), probing);
    let stripped = strip_probe_fail(probing, true);
    assert!(!stripped.contains(F::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
    assert_eq!(stripped | F::FAIL_ON_PIPELINE_COMPILE_REQUIRED, probing);
    assert_eq!(strip_probe_fail(create_flags_for(false, true), true), F::empty());
    assert_eq!(strip_probe_fail(lto_link_flags(true), true), lto_link_flags(true));
}

#[test]
fn gpl_lib_flags_retain_only_for_pinned_libraries() {
    use vk::PipelineCreateFlags as F;
    let pinned = gpl_lib_flags(false, false, true);
    let unpinned = gpl_lib_flags(false, false, false);
    assert!(pinned.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT));
    assert!(!unpinned.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT));
    assert_eq!(pinned & !F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT, unpinned);
}

#[test]
fn lto_claim_is_single_winner_from_pending_only() {
    let state = AtomicU8::new(LTO_PENDING);
    assert!(try_claim(&state));
    assert_eq!(state.load(Ordering::Acquire), LTO_QUEUED);
    assert!(!try_claim(&state));
    let ineligible = AtomicU8::new(LTO_INELIGIBLE);
    assert!(!try_claim(&ineligible));
    assert_eq!(ineligible.load(Ordering::Acquire), LTO_INELIGIBLE);
    assert_eq!(lto_worker_count(4), 1);
    assert_eq!(lto_worker_count(15), 1);
    assert_eq!(lto_worker_count(16), 2);
}

fn test_owned(raw: u64, destroyed: Arc<Mutex<Vec<u64>>>) -> Arc<OwnedPipeline> {
    Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(raw), move |p| {
        destroyed.lock().unwrap().push(p.as_raw());
    }))
}

#[test]
fn install_lto_swaps_pipeline_and_retires_old() {
    let table = super::HandleTable::<PipelineEntry>::new();
    let destroyed = Arc::new(Mutex::new(Vec::new()));
    let entry = PipelineEntry {
        handle: PipelineHandle::Graphics(test_owned(0x11, Arc::clone(&destroyed))),
        layout: vk::PipelineLayout::null(),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        set1: None,
        set2: None,
        is_mesh: false,
        dual_src_blend: false,
        color_attachment_limit: 8,
        strip_cut: IndexStripCut::Disabled,
        dyn_state: None,
        stored: Mutex::new(Vec::new()),
        mono: None,
        lto: AtomicU8::new(LTO_QUEUED),
        binds: AtomicU32::new(0),
        parity: None,
    };
    let id = table.insert(make_pipeline_id, entry);
    let bound = table
        .with(id, pipeline_id_parts, PipelineEntry::bound_pipeline)
        .expect("entry present");
    assert_eq!(bound.info.pipeline.as_raw(), 0x11);
    assert!(install_lto(&table, id, test_owned(0x22, Arc::clone(&destroyed))).is_ok());
    table
        .with(id, pipeline_id_parts, |e| {
            assert_eq!(e.handle.raw().as_raw(), 0x22);
            assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
        })
        .expect("entry present");
    assert!(destroyed.lock().unwrap().is_empty());
    drop(bound);
    assert_eq!(destroyed.lock().unwrap().as_slice(), &[0x11]);
    let stale = PipelineId::from_parts(id.index(), id.generation() + 1);
    let rejected =
        install_lto(&table, stale, test_owned(0x33, Arc::clone(&destroyed))).expect_err("stale id");
    assert_eq!(rejected.raw().as_raw(), 0x33);
    drop(rejected);
    assert_eq!(destroyed.lock().unwrap().as_slice(), &[0x11, 0x33]);
}

fn lto_entry_with(raw: u64, state: u8, destroyed: Arc<Mutex<Vec<u64>>>) -> PipelineEntry {
    PipelineEntry {
        handle: PipelineHandle::Graphics(test_owned(raw, destroyed)),
        layout: vk::PipelineLayout::null(),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        set1: None,
        set2: None,
        is_mesh: false,
        dual_src_blend: false,
        color_attachment_limit: 8,
        strip_cut: IndexStripCut::Disabled,
        dyn_state: None,
        stored: Mutex::new(Vec::new()),
        mono: None,
        lto: AtomicU8::new(state),
        binds: AtomicU32::new(0),
        parity: None,
    }
}

fn lto_entry(raw: u64, state: u8) -> PipelineEntry {
    lto_entry_with(raw, state, Arc::new(Mutex::new(Vec::new())))
}

fn lto_state(table: &super::HandleTable<PipelineEntry>, id: PipelineId) -> u8 {
    table
        .with(id, pipeline_id_parts, |e| e.lto.load(Ordering::Acquire))
        .expect("entry present")
}

fn content_key(tag: u32) -> ContentKey {
    let mut bytes = [0u8; 32];
    bytes[..4].copy_from_slice(&tag.to_le_bytes());
    ContentKey(bytes)
}

fn content_key_tag(key: ContentKey) -> u32 {
    u32::from_le_bytes(key.0[..4].try_into().unwrap())
}

fn upgrade_job(id: PipelineId, key_tag: u32) -> UpgradeJob {
    UpgradeJob {
        id,
        src: Arc::new(MonoSource {
            desc: base_desc(),
            key: content_key(key_tag),
        }),
        layout: vk::PipelineLayout::null(),
    }
}

fn claimed_job(table: &super::HandleTable<PipelineEntry>, id: PipelineId) -> UpgradeJob {
    let claimed = table.with(id, pipeline_id_parts, |e| try_claim(&e.lto));
    assert_eq!(claimed, Some(true), "entry must be claimable");
    upgrade_job(id, id.index())
}

#[cfg(target_os = "linux")]
fn thread_cpu_ns(clock: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    assert_eq!(unsafe { libc::clock_gettime(clock, &mut ts) }, 0);
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[cfg(target_os = "linux")]
#[test]
fn lto_workers_sleep_while_the_queue_is_empty() {
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let ids: Vec<PipelineId> = (0..2u32)
        .map(|i| table.insert(make_pipeline_id, lto_entry(0x10 + u64::from(i), LTO_QUEUED)))
        .collect();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let (clock_tx, clock_rx) = std::sync::mpsc::channel::<libc::clockid_t>();
    let clock_tx = Mutex::new(clock_tx);
    let worker = LtoWorker::spawn(2, Arc::clone(&table), Arc::clone(&stats), move |src, _| {
        barrier.wait();
        let mut clock: libc::clockid_t = 0;
        assert_eq!(unsafe { libc::pthread_getcpuclockid(libc::pthread_self(), &mut clock) }, 0);
        clock_tx.lock().unwrap().send(clock).unwrap();
        Ok(Arc::new(OwnedPipeline::for_test(
            vk::Pipeline::from_raw(100 + u64::from(content_key_tag(src.key))),
            |_| {},
        )))
    });
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(
            worker.try_enqueue(upgrade_job(id, i as u32)),
            EnqueueOutcome::Queued
        );
    }
    let clocks: Vec<libc::clockid_t> = (0..2).map(|_| clock_rx.recv().unwrap()).collect();
    let before: Vec<u64> = clocks.iter().map(|&c| thread_cpu_ns(c)).collect();
    std::thread::sleep(std::time::Duration::from_millis(300));
    for (&c, b) in clocks.iter().zip(before) {
        let burned_ms = (thread_cpu_ns(c) - b) / 1_000_000;
        assert!(burned_ms < 30, "idle LTO worker burned {burned_ms} ms of CPU in 300 ms");
    }
    worker.shutdown();
}

#[test]
fn unbounded_upgrade_queue_accepts_all_offers_and_stopped_worker_hands_back() {
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let ids: Vec<PipelineId> =
        (0..3).map(|i| table.insert(make_pipeline_id, lto_entry(0x100 + i, LTO_PENDING))).collect();
    let (started_tx, started_rx) = std::sync::mpsc::channel::<u32>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let gate = Mutex::new((started_tx, release_rx));
    let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |src, _| {
        let tag = content_key_tag(src.key);
        let g = gate.lock().unwrap();
        g.0.send(tag).unwrap();
        g.1.recv().unwrap();
        Ok(Arc::new(OwnedPipeline::for_test(
            vk::Pipeline::from_raw(0x900 + u64::from(tag)),
            |_| {},
        )))
    });
    offer_lto(&worker, &table, &stats, claimed_job(&table, ids[0]));
    assert_eq!(started_rx.recv().unwrap(), ids[0].index());
    offer_lto(&worker, &table, &stats, claimed_job(&table, ids[1]));
    offer_lto(&worker, &table, &stats, claimed_job(&table, ids[2]));
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 3);
    assert_eq!(stats.lto_dropped_full.load(Ordering::Relaxed), 0);
    assert_eq!(lto_state(&table, ids[1]), LTO_QUEUED);
    assert_eq!(lto_state(&table, ids[2]), LTO_QUEUED);
    release_tx.send(()).unwrap();
    assert_eq!(started_rx.recv().unwrap(), ids[1].index());
    release_tx.send(()).unwrap();
    assert_eq!(started_rx.recv().unwrap(), ids[2].index());
    release_tx.send(()).unwrap();
    worker.shutdown();
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 3);
    assert_eq!(stats.lto_dropped_full.load(Ordering::Relaxed), 0);
    for &id in &ids {
        assert_eq!(lto_state(&table, id), LTO_DONE);
    }
    let stopped_id = table.insert(make_pipeline_id, lto_entry(0x200, LTO_PENDING));
    offer_lto(&worker, &table, &stats, claimed_job(&table, stopped_id));
    assert_eq!(lto_state(&table, stopped_id), LTO_PENDING);
    assert_eq!(stats.lto_dropped_full.load(Ordering::Relaxed), 0);
}

#[test]
fn done_failed_and_ineligible_entries_are_never_queued_again() {
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let ids: Vec<PipelineId> =
        (0..4).map(|i| table.insert(make_pipeline_id, lto_entry(0x100 + i, LTO_PENDING))).collect();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<u32>();
    let done_tx = Mutex::new(done_tx);
    let worker = LtoWorker::spawn(2, Arc::clone(&table), Arc::clone(&stats), move |src, _| {
        let tag = content_key_tag(src.key);
        let res = if tag % 2 == 0 {
            Ok(Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(0x900), |_| {})))
        } else {
            Err(vesuvite_gpu_abi::BackendError::Other("compile failed".into()))
        };
        done_tx.lock().unwrap().send(tag).unwrap();
        res
    });
    for &id in &ids {
        offer_lto(&worker, &table, &stats, claimed_job(&table, id));
    }
    for _ in &ids {
        done_rx.recv().unwrap();
    }
    worker.shutdown();
    let ineligible = table.insert(make_pipeline_id, lto_entry(0x200, LTO_PENDING));
    for _ in 0..100 {
        for &id in ids.iter().chain([&ineligible]) {
            let job = table.with(id, pipeline_id_parts, |e| claim_lto(e, id, 1)).unwrap();
            assert!(job.is_none(), "entry {} must not be queued again", id.index());
        }
    }
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 4);
    assert!(done_rx.try_recv().is_err(), "the worker must run each link once");
    for (i, &id) in ids.iter().enumerate() {
        let want = if id.index() % 2 == 0 { LTO_DONE } else { LTO_FAILED };
        assert_eq!(lto_state(&table, id), want, "entry {i}");
    }
    assert_eq!(lto_state(&table, ineligible), LTO_INELIGIBLE);
}

#[test]
fn lto_link_ms_sums_the_time_spent_in_links() {
    assert_eq!(LtoWorker::disabled(Arc::new(super::PipelineStats::default())).link_ms(), 0);
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let ids: Vec<PipelineId> = (0..3u32)
        .map(|i| table.insert(make_pipeline_id, lto_entry(0x10 + u64::from(i), LTO_QUEUED)))
        .collect();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let done_tx = Mutex::new(done_tx);
    let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |src, _| {
        std::thread::sleep(std::time::Duration::from_millis(15));
        done_tx.lock().unwrap().send(()).unwrap();
        Ok(Arc::new(OwnedPipeline::for_test(
            vk::Pipeline::from_raw(100 + u64::from(content_key_tag(src.key))),
            |_| {},
        )))
    });
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(
            worker.try_enqueue(upgrade_job(id, i as u32)),
            EnqueueOutcome::Queued
        );
    }
    for _ in 0..3 {
        done_rx.recv().unwrap();
    }
    worker.shutdown();
    assert!(worker.link_ms() >= 45, "link_ms={}", worker.link_ms());
}

#[test]
fn upgrade_queue_dedups_by_key_and_never_drops() {
    let table = super::HandleTable::<PipelineEntry>::new();
    let stats = super::PipelineStats::default();
    let queue = UpgradeQueue::new();
    let mut queued = 0usize;
    let mut attached = 0usize;
    let mut stopped = 0usize;
    for i in 0..10_000u32 {
        let key_tag = i % 50;
        let job = upgrade_job(make_pipeline_id(i, 1), key_tag);
        match queue.try_enqueue(job.id, job.src, job.layout) {
            EnqueueOutcome::Queued => queued += 1,
            EnqueueOutcome::Attached => attached += 1,
            EnqueueOutcome::AlreadyDone => {}
            EnqueueOutcome::Stopped => stopped += 1,
        }
    }
    assert_eq!(queued, 50);
    assert_eq!(attached, 9_950);
    assert_eq!(stopped, 0);
    let mut popped = std::collections::HashSet::new();
    while let Some((key, _, _)) = queue.try_pop() {
        assert!(popped.insert(key), "duplicate key popped");
        queue.finish_flight(
            key,
            &table,
            &stats,
            Ok(super::lto::LtoCompiled {
                pipe: Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(1), |_| {})),
                observed_output: None,
                caps: super::IdentityCaps::default(),
            }),
        );
    }
    assert_eq!(popped.len(), 50);
    assert!(queue.try_pop().is_none());
    let fresh = upgrade_job(make_pipeline_id(99_999, 1), 0);
    assert_eq!(
        queue.try_enqueue(fresh.id, fresh.src, fresh.layout),
        EnqueueOutcome::Queued
    );
    assert!(queue.try_pop().is_some());
}

#[test]
fn dedup_attaches_second_pipeline_and_upgrades_both_in_one_compile() {
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let destroyed = Arc::new(Mutex::new(Vec::new()));
    let shared_src = Arc::new(MonoSource {
        desc: base_desc(),
        key: content_key(77),
    });
    let mut entry_a = lto_entry_with(0x100, LTO_PENDING, Arc::clone(&destroyed));
    entry_a.mono = Some(Arc::clone(&shared_src));
    let mut entry_b = lto_entry_with(0x101, LTO_PENDING, Arc::clone(&destroyed));
    entry_b.mono = Some(shared_src);
    let id_a = table.insert(make_pipeline_id, entry_a);
    let id_b = table.insert(make_pipeline_id, entry_b);

    let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let compiles = Arc::new(AtomicUsize::new(0));
    let compiles_in = Arc::clone(&compiles);
    let destroyed_in = Arc::clone(&destroyed);
    let gate = Mutex::new((started_tx, release_rx));
    let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |_, _| {
        compiles_in.fetch_add(1, Ordering::AcqRel);
        let g = gate.lock().unwrap();
        g.0.send(()).unwrap();
        g.1.recv().unwrap();
        Ok(test_owned(0x900, Arc::clone(&destroyed_in)))
    });

    let job_a = table
        .with(id_a, pipeline_id_parts, |e| claim_lto(e, id_a, 1))
        .unwrap()
        .expect("id_a claimable");
    offer_lto(&worker, &table, &stats, job_a);
    started_rx.recv().unwrap();

    let job_b = table
        .with(id_b, pipeline_id_parts, |e| claim_lto(e, id_b, 1))
        .unwrap()
        .expect("id_b claimable");
    offer_lto(&worker, &table, &stats, job_b);
    assert_eq!(lto_state(&table, id_b), LTO_QUEUED);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 1);
    assert_eq!(stats.lto_dropped_full.load(Ordering::Relaxed), 0);

    release_tx.send(()).unwrap();
    worker.shutdown();

    assert_eq!(compiles.load(Ordering::Acquire), 1);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 1);
    assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 2);
    for id in [id_a, id_b] {
        table
            .with(id, pipeline_id_parts, |e| {
                assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
                assert_eq!(e.handle.raw().as_raw(), 0x900);
            })
            .expect("entry present");
    }
    let mut dead = destroyed.lock().unwrap().clone();
    dead.sort_unstable();
    assert_eq!(dead, vec![0x100, 0x101]);
}

#[test]
fn delayed_stale_lto_claim_after_done_skips_compile_completely() {
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let src = Arc::new(MonoSource {
        desc: base_desc(),
        key: content_key(88),
    });
    let mut entry = lto_entry(0x100, LTO_PENDING);
    entry.mono = Some(Arc::clone(&src));
    let id = table.insert(make_pipeline_id, entry);

    let bg_compiles = Arc::new(AtomicUsize::new(0));
    let bg_compiles_in = Arc::clone(&bg_compiles);
    let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |_, _| {
        bg_compiles_in.fetch_add(1, Ordering::AcqRel);
        Ok(test_owned(0x700, Arc::new(Mutex::new(Vec::new()))))
    });

    let delayed_job = table
        .with(id, pipeline_id_parts, |e| claim_lto(e, id, 1))
        .unwrap()
        .expect("initial claim succeeds");
    let sync_compiles = AtomicUsize::new(0);
    worker
        .upgrade_sync(&table, &stats, id, |_, _| {
            sync_compiles.fetch_add(1, Ordering::AcqRel);
            Ok(test_owned(0x800, Arc::new(Mutex::new(Vec::new()))))
        })
        .expect("sync upgrade succeeds");
    assert_eq!(sync_compiles.load(Ordering::Acquire), 1);
    assert_eq!(lto_state(&table, id), LTO_DONE);

    offer_lto(&worker, &table, &stats, delayed_job);
    worker.shutdown();
    assert_eq!(bg_compiles.load(Ordering::Acquire), 0);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 0);

    let queue = UpgradeQueue::new();
    assert!(matches!(
        queue.claim_sync(id, Arc::clone(&src), vk::PipelineLayout::null(), &table),
        SyncClaim::AlreadyDone
    ));
    assert!(!queue.has_in_flight(src.key));

    let mut entry2 = lto_entry(0x101, LTO_QUEUED);
    entry2.mono = Some(Arc::clone(&src));
    let id2 = table.insert(make_pipeline_id, entry2);
    let claim = queue.claim_sync(id2, Arc::clone(&src), vk::PipelineLayout::null(), &table);
    let SyncClaim::Execute { src: exec_src, layout } = claim else {
        panic!("expected Execute for live queued waiter");
    };
    assert!(install_lto(&table, id2, test_owned(0x801, Arc::new(Mutex::new(Vec::new())))).is_ok());
    let late_compiles = AtomicUsize::new(0);
    run_flight(&queue, &table, &stats, exec_src.key, &exec_src, layout, |_, _| {
        late_compiles.fetch_add(1, Ordering::AcqRel);
        Ok(test_owned(0x802, Arc::new(Mutex::new(Vec::new()))))
    })
    .expect("stale execute cancels cleanly");
    assert_eq!(late_compiles.load(Ordering::Acquire), 0);
    assert!(!queue.has_in_flight(src.key));
}

#[test]
fn idle_lib_limit_bounded_with_store() {
    assert_eq!(idle_lib_limit_from(true, None), IDLE_LIB_LIMIT_BINARY);
    assert_eq!(idle_lib_limit_from(false, None), IDLE_LIB_LIMIT);
    assert_eq!(idle_lib_limit_from(true, Some("512")), 512);
    assert_eq!(idle_lib_limit_from(false, Some(" 1024 ")), 1024);
    assert_eq!(idle_lib_limit_from(true, Some("0")), 0);
    assert_eq!(idle_lib_limit_from(true, Some("invalid")), IDLE_LIB_LIMIT_BINARY);
    assert_eq!(idle_lib_limit_from(false, Some("")), IDLE_LIB_LIMIT);
}

#[test]
fn destroy_device_at_exit_env_defaults_on() {
    use crate::vk_backend::destroy_device_at_exit_env;
    assert!(destroy_device_at_exit_env(None));
    for on in ["1", "true", "TRUE", "on", "yes", "", "anything"] {
        assert!(destroy_device_at_exit_env(Some(on)), "expected true for {on:?}");
    }
    for off in ["0", " 0 ", "false", "FALSE", "off", "OFF", "no", "No"] {
        assert!(!destroy_device_at_exit_env(Some(off)), "expected false for {off:?}");
    }
}

#[test]
fn shutdown_gate_waits_for_inflight_and_rejects_new() {
    let gate = Arc::new(super::ShutdownGate::new());
    let guard = gate.try_enter().expect("active before stop");
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let gate_bg = Arc::clone(&gate);
    let waiter = std::thread::spawn(move || {
        gate_bg.stop_and_drain();
        let _ = done_tx.send(());
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while gate.try_enter().is_some() {
        assert!(std::time::Instant::now() < deadline, "stop_and_drain did not set stopped");
        std::thread::yield_now();
    }
    assert!(done_rx.try_recv().is_err(), "must not return while op guard is held");
    drop(guard);
    done_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("stop_and_drain must unblock when last guard drops");
    waiter.join().unwrap();
    assert!(gate.try_enter().is_none());
}

#[test]
fn shutdown_coordinator_blocks_concurrent_flush_and_destroy_until_workers_joined() {
    let coord = Arc::new(ShutdownCoordinator::new());
    let flush_done = Arc::new(AtomicBool::new(false));
    let destroy_done = Arc::new(AtomicBool::new(false));
    let (flush_entered_tx, flush_entered_rx) = std::sync::mpsc::channel::<()>();
    let (flush_release_tx, flush_release_rx) = std::sync::mpsc::channel::<()>();
    let (destroy_entered_tx, destroy_entered_rx) = std::sync::mpsc::channel::<()>();
    let (destroy_release_tx, destroy_release_rx) = std::sync::mpsc::channel::<()>();
    let (f2_done_tx, f2_done_rx) = std::sync::mpsc::channel::<bool>();
    let (d1_done_tx, d1_done_rx) = std::sync::mpsc::channel::<bool>();
    let (d2_done_tx, d2_done_rx) = std::sync::mpsc::channel::<bool>();

    let c1 = Arc::clone(&coord);
    let fd1 = Arc::clone(&flush_done);
    let t_flush1 = std::thread::spawn(move || {
        assert!(c1.run_flush(|| {
            flush_entered_tx.send(()).unwrap();
            flush_release_rx.recv().unwrap();
            fd1.store(true, Ordering::Release);
        }));
    });
    flush_entered_rx.recv().unwrap();

    let c2 = Arc::clone(&coord);
    let fd2 = Arc::clone(&flush_done);
    let t_flush2 = std::thread::spawn(move || {
        let flushed = c2.run_flush(|| panic!("concurrent flush must not run twice"));
        f2_done_tx
            .send(flushed && fd2.load(Ordering::Acquire))
            .unwrap();
    });

    let c3 = Arc::clone(&coord);
    let fd3 = Arc::clone(&flush_done);
    let dd3 = Arc::clone(&destroy_done);
    let t_destroy1 = std::thread::spawn(move || {
        c3.run_destroy(|| {
            assert!(fd3.load(Ordering::Acquire), "destroy ran before flush completed");
            destroy_entered_tx.send(()).unwrap();
            destroy_release_rx.recv().unwrap();
            dd3.store(true, Ordering::Release);
        });
        d1_done_tx.send(dd3.load(Ordering::Acquire)).unwrap();
    });

    std::thread::sleep(std::time::Duration::from_millis(25));
    assert!(f2_done_rx.try_recv().is_err(), "second flush returned before first finished");
    assert!(destroy_entered_rx.try_recv().is_err(), "destroy started before flush finished");

    flush_release_tx.send(()).unwrap();
    assert!(f2_done_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap());
    destroy_entered_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();

    let c4 = Arc::clone(&coord);
    let dd4 = Arc::clone(&destroy_done);
    let t_destroy2 = std::thread::spawn(move || {
        c4.run_destroy(|| panic!("concurrent destroy must not run twice"));
        d2_done_tx.send(dd4.load(Ordering::Acquire)).unwrap();
    });

    std::thread::sleep(std::time::Duration::from_millis(25));
    assert!(d2_done_rx.try_recv().is_err(), "second destroy returned before first finished");

    destroy_release_tx.send(()).unwrap();
    assert!(d1_done_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap());
    assert!(d2_done_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap());

    t_flush1.join().unwrap();
    t_flush2.join().unwrap();
    t_destroy1.join().unwrap();
    t_destroy2.join().unwrap();
    assert!(coord.run_flush(|| panic!("already flushed must not rerun")));

    let panic_coord = Arc::new(ShutdownCoordinator::new());
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (woke_flush_tx, woke_flush_rx) = std::sync::mpsc::channel::<bool>();
    let (woke_destroy_tx, woke_destroy_rx) = std::sync::mpsc::channel::<()>();
    let flush2_ran = Arc::new(AtomicBool::new(false));
    let destroy_ran = Arc::new(AtomicBool::new(false));

    let pc1 = Arc::clone(&panic_coord);
    let t_panic_flush = std::thread::spawn(move || {
        let _ = pc1.run_flush(|| {
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            panic!("flush panic");
        });
    });
    entered_rx.recv().unwrap();

    let pc2 = Arc::clone(&panic_coord);
    let f2 = Arc::clone(&flush2_ran);
    let t_wait_flush = std::thread::spawn(move || {
        let flushed = pc2.run_flush(|| f2.store(true, Ordering::Release));
        woke_flush_tx.send(flushed).unwrap();
    });

    let pc3 = Arc::clone(&panic_coord);
    let d1 = Arc::clone(&destroy_ran);
    let t_wait_destroy = std::thread::spawn(move || {
        pc3.run_destroy(|| d1.store(true, Ordering::Release));
        woke_destroy_tx.send(()).unwrap();
    });

    std::thread::sleep(std::time::Duration::from_millis(25));
    assert!(woke_flush_rx.try_recv().is_err());
    assert!(woke_destroy_rx.try_recv().is_err());

    release_tx.send(()).unwrap();
    assert!(t_panic_flush.join().is_err());
    assert!(
        !woke_flush_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("concurrent flush must wake on flush panic"),
        "run_flush must return false on FlushFailed"
    );
    woke_destroy_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("concurrent destroy must wake on flush panic");
    t_wait_flush.join().unwrap();
    t_wait_destroy.join().unwrap();
    assert!(!flush2_ran.load(Ordering::Acquire));
    assert!(!destroy_ran.load(Ordering::Acquire));
    assert!(!panic_coord.run_flush(|| panic!("failed flush must return false without rerunning")));

    let after_destroy = AtomicBool::new(false);
    panic_coord.run_destroy(|| after_destroy.store(true, Ordering::Release));
    assert!(!after_destroy.load(Ordering::Acquire));
}

#[test]
fn depth_clamp_enable_respects_core_feature_and_depth_clip_extension() {
    assert!(!depth_clamp_enable(false, false, false));
    assert!(!depth_clamp_enable(false, true, true));
    assert!(depth_clamp_enable(true, true, true));
    assert!(depth_clamp_enable(true, true, false));
    assert!(!depth_clamp_enable(true, false, true));
    assert!(depth_clamp_enable(true, false, false));

    let clip_on = RasterId::of(
        &RasterizerDesc { depth_clip_enable: 1, ..Default::default() },
        &IdentityCaps::default(),
    );
    let clip_off = RasterId::of(
        &RasterizerDesc { depth_clip_enable: 0, ..Default::default() },
        &IdentityCaps::default(),
    );
    assert_eq!(build_rasterization(&clip_on, true, true).depth_clamp_enable, vk::TRUE);
    assert_eq!(build_rasterization(&clip_on, true, false).depth_clamp_enable, vk::FALSE);
    assert_eq!(build_rasterization(&clip_off, true, false).depth_clamp_enable, vk::TRUE);
    assert_eq!(build_rasterization(&clip_off, false, true).depth_clamp_enable, vk::FALSE);
}

#[test]
fn depth_bias_representation_chains_only_when_supported() {
    let caps = DepthBiasControlCaps {
        depth_bias_control: true,
        force_unorm: true,
        float_representation: true,
        exact: true,
    };
    let mut storage = vk::DepthBiasRepresentationInfoEXT::default();
    let unchained = with_depth_bias_representation(
        vk::PipelineRasterizationStateCreateInfo::default(),
        &mut storage,
        depth_bias_representation_info(DepthBiasControlCaps::default(), false),
    );
    assert!(unchained.p_next.is_null());

    let mut storage = vk::DepthBiasRepresentationInfoEXT::default();
    let chained = with_depth_bias_representation(
        vk::PipelineRasterizationStateCreateInfo::default(),
        &mut storage,
        depth_bias_representation_info(caps, true),
    );
    assert!(!chained.p_next.is_null());
    let next = unsafe { &*chained.p_next.cast::<vk::DepthBiasRepresentationInfoEXT<'_>>() };
    assert_eq!(next.s_type, vk::StructureType::DEPTH_BIAS_REPRESENTATION_INFO_EXT);
    assert_eq!(
        next.depth_bias_representation,
        vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM
    );
    assert_eq!(next.depth_bias_exact, vk::TRUE);
}

#[test]
fn cache_mode_isolates_depth_bias_control_depth_clamp_zero_one_and_robustness() {
    let uuid = [0x55u8; 16];
    let hex = "55".repeat(16);
    let dbc = mode_ext(false, false, false, false, false, true, false);
    let dczo = mode_ext(false, false, false, false, false, false, true);
    let rba = mode_full(false, false, false, false, false, false, false, true, false, false, false);
    let rba2 = mode_full(false, false, false, false, false, false, false, false, true, false, false);
    let ria2 = mode_full(false, false, false, false, false, false, false, false, false, true, false);
    let prba2ssbo = mode_full(false, false, false, false, false, false, false, false, false, false, true);
    let all = mode_full(true, true, true, true, true, true, true, true, true, true, true);
    assert_eq!(dbc.bits(), 1 << 5);
    assert_eq!(dczo.bits(), 1 << 6);
    assert_eq!(rba.bits(), 1 << 7);
    assert_eq!(rba2.bits(), 1 << 8);
    assert_eq!(ria2.bits(), 1 << 9);
    assert_eq!(prba2ssbo.bits(), 1 << 10);
    assert_eq!(all.bits(), 0x7ff);
    assert_eq!(pipeline_cache_key(&uuid, dbc), format!("{hex}-dbc"));
    assert_eq!(pipeline_cache_key(&uuid, dczo), format!("{hex}-dczo"));
    assert_eq!(pipeline_cache_key(&uuid, rba), format!("{hex}-rba"));
    assert_eq!(pipeline_cache_key(&uuid, rba2), format!("{hex}-rba2"));
    assert_eq!(pipeline_cache_key(&uuid, ria2), format!("{hex}-ria2"));
    assert_eq!(pipeline_cache_key(&uuid, prba2ssbo), format!("{hex}-prba2ssbo"));
    assert_eq!(
        pipeline_cache_key(&uuid, all),
        format!("{hex}-maint8-descbuf-eds3dc-eds3pm-lto-dbc-dczo-rba-rba2-ria2-prba2ssbo")
    );

    let singles = [
        mode(true, false, false, false, false),
        mode(false, true, false, false, false),
        mode(false, false, true, false, false),
        mode(false, false, false, true, false),
        mode(false, false, false, false, true),
        dbc,
        dczo,
        rba,
        rba2,
        ria2,
        prba2ssbo,
    ];
    let mut seen_bits = std::collections::HashSet::new();
    let mut seen_keys = std::collections::HashSet::new();
    for (i, m) in singles.into_iter().enumerate() {
        assert_eq!(m.bits(), 1u16 << i);
        assert!(seen_bits.insert(m.bits()));
        assert!(seen_keys.insert(pipeline_cache_key(&uuid, m)));
    }

    let dir = std::env::temp_dir().join(format!("vesuvite-vk-visual-acc-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut legacy = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy.extend_from_slice(b"legacy");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy).unwrap();
    for m in [dbc, dczo, rba, rba2, ria2, prba2ssbo, all] {
        let (_, data) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, m);
        assert!(data.is_none());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d3_ssbo_robustness_info_and_cache_mode_are_isolated_from_device_wide_rba() {
    let info = super::helpers::ssbo_pipeline_robustness_info();
    assert_eq!(info.s_type, vk::StructureType::PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
    assert!(info.p_next.is_null());
    assert_eq!(info.storage_buffers, vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2);
    assert_eq!(info.uniform_buffers, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
    assert_eq!(info.vertex_inputs, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
    assert_eq!(info.images, vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT);

    let uuid = [0x3cu8; 16];
    let hex = uuid_hex(&uuid);
    let off = mode_full(true, true, false, false, true, false, false, false, false, false, false);
    let d3 = mode_full(true, true, false, false, true, false, false, false, false, false, true);
    let rba = mode_full(true, true, false, false, true, false, false, true, true, true, false);
    assert!(d3.has(CacheModeBit::Prba2Ssbo) && !off.has(CacheModeBit::Prba2Ssbo));
    assert!(!d3.has(CacheModeBit::Rba) && !d3.has(CacheModeBit::Rba2) && !rba.has(CacheModeBit::Prba2Ssbo));
    assert_eq!(d3.key(&hex), format!("{hex}-maint8-descbuf-lto-prba2ssbo"));
    let d3_pbin = d3.with_tail(CacheTail::Pbin);
    assert_eq!(d3_pbin.key(&hex), format!("{hex}-maint8-descbuf-lto-prba2ssbo-pbin"));
    assert_eq!(vesuvite_gpu_abi::parse_vk_cache_uuid(&d3_pbin.key(&hex)), Some(uuid));

    let desc = base_desc();
    let caps = IdentityCaps::default();
    let pre = PreRastId::of(&desc, &caps);
    let frag = FragId::of(&desc);
    let gfx = GraphicsId::of(&desc, &caps);
    let cs = vesuvite_gpu_abi::identity::ComputeId::of(&vesuvite_gpu_abi::ComputePipelineDesc {
        cs: ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Compute,
            Arc::from(b"cs-d3".as_slice()),
            0x3030,
            Some(32),
        ),
        schema: vesuvite_gpu_abi::StageBindingSchema::default(),
        cache_key: 0,
    });
    for keys in [
        [off, d3, rba, d3_pbin].map(|m| super::binary_store::pre_rast_key(&pre, m)),
        [off, d3, rba, d3_pbin].map(|m| super::binary_store::frag_key(&frag, m)),
        [off, d3, rba, d3_pbin].map(|m| super::binary_store::monolithic_key(&gfx, m)),
        [off, d3, rba, d3_pbin].map(|m| super::binary_store::compute_key(&cs, m)),
    ] {
        assert_ne!(keys[0], keys[1]);
        assert_ne!(keys[1], keys[2]);
        assert_ne!(keys[0], keys[2]);
        assert_eq!(keys[1], keys[3], "pbin tail is not part of the content key");
    }
}

#[test]
fn parse_vk_cache_uuid_matches_pipeline_cache_key_for_all_modes() {
    let uuid = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let all_modes = mode_full(true, true, true, true, true, true, true, true, true, true, true);
    let key = pipeline_cache_key(&uuid, all_modes);
    assert_eq!(vesuvite_gpu_abi::parse_vk_cache_uuid(&key), Some(uuid));
    assert_eq!(
        vesuvite_gpu_abi::parse_vk_cache_uuid(&format!(
            "{key}{}",
            vesuvite_gpu_abi::identity::CacheModeBit::DriverCache.suffix()
        )),
        Some(uuid)
    );
    assert_eq!(
        vesuvite_gpu_abi::parse_vk_cache_uuid(&format!(
            "{key}{}",
            vesuvite_gpu_abi::identity::CacheModeBit::PipelineBinary.suffix()
        )),
        Some(uuid)
    );
    assert_eq!(vesuvite_gpu_abi::parse_vk_cache_uuid(&format!("{key}-unexpected")), None);
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn test_subgroup_caps() -> SubgroupSizeControlCaps {
    SubgroupSizeControlCaps {
        subgroup_size_control: true,
        compute_full_subgroups: true,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        max_compute_workgroup_subgroups: 16,
        required_subgroup_size_stages: vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::GEOMETRY
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::MESH_EXT
            | vk::ShaderStageFlags::COMPUTE,
    }
}

fn push_stage_ci(
    out: &mut Vec<u8>,
    vk_stage: vk::ShaderStageFlags,
    bc: Option<&ShaderBytecode>,
    sg_caps: SubgroupSizeControlCaps,
) {
    let Some(bc) = bc else {
        out.push(0);
        return;
    };
    out.push(1);
    let requested = bc.required_subgroup_size().filter(|&s| s > 0);
    let wg = requested.and_then(|_| spirv_workgroup_size(bc.bytes(), bc.stage()));
    let plan = sg_caps.resolve_stage(vk_stage, requested, wg, full_subgroups(bc));
    let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let stage_ci = apply_stage_subgroup(
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk_stage)
            .name(c"main"),
        &mut req_sg,
        plan,
    );
    push_u32(out, stage_ci.stage.as_raw());
    push_u32(out, stage_ci.flags.as_raw());
    if stage_ci.p_next.is_null() {
        out.push(0);
    } else {
        out.push(1);
        push_u32(out, req_sg.required_subgroup_size);
    }
    out.push(match bc.target() {
        ShaderTarget::Dxil => 0,
        ShaderTarget::Spirv => 1,
    });
    out.push(match bc.stage() {
        ShaderStage::Vertex => 0,
        ShaderStage::Pixel => 1,
        ShaderStage::Geometry => 2,
        ShaderStage::Compute => 3,
        ShaderStage::Mesh => 4,
        ShaderStage::Amplification => 5,
    });
    push_u32(out, bc.bytes().len() as u32);
    out.extend_from_slice(bc.bytes());
}

fn build_static_sampler_ci(
    s: &StaticSamplerDesc,
) -> (vk::SamplerCreateInfo<'static>, vk::SamplerReductionMode) {
    let reduction_bits = (s.filter >> 7) & 3;
    let (compare_enable, reduction) = match reduction_bits {
        1 => (true, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        2 => (false, vk::SamplerReductionMode::MIN),
        3 => (false, vk::SamplerReductionMode::MAX),
        _ => (false, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
    };
    let aniso = (s.filter & 0x40) != 0;
    let mag = if aniso || (s.filter & 0x04) != 0 {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    let min = if aniso || (s.filter & 0x10) != 0 {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    let mip = if aniso || (s.filter & 0x01) != 0 {
        vk::SamplerMipmapMode::LINEAR
    } else {
        vk::SamplerMipmapMode::NEAREST
    };
    let addr = |m: u32| match m {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let border = match s.border_color {
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
    };
    let ci = vk::SamplerCreateInfo::default()
        .mag_filter(mag)
        .min_filter(min)
        .mipmap_mode(mip)
        .address_mode_u(addr(s.address_u))
        .address_mode_v(addr(s.address_v))
        .address_mode_w(addr(s.address_w))
        .mip_lod_bias(s.mip_lod_bias)
        .anisotropy_enable(aniso && s.max_anisotropy > 1)
        .max_anisotropy(s.max_anisotropy.clamp(1, 16) as f32)
        .compare_enable(compare_enable)
        .compare_op(d3d12_compare_op(s.comparison_func))
        .min_lod(s.min_lod)
        .max_lod(s.max_lod.max(s.min_lod))
        .border_color(border);
    (ci, reduction)
}

fn push_static_samplers_ci(out: &mut Vec<u8>, samplers: &[StaticSamplerDesc]) {
    let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
    ordered.sort_by_key(|s| s.shader_register);
    ordered.dedup_by_key(|s| s.shader_register);
    push_u32(out, ordered.len() as u32);
    for s in ordered {
        let (ci, reduction) = build_static_sampler_ci(s);
        push_u32(out, s.shader_register);
        push_u32(out, ci.mag_filter.as_raw() as u32);
        push_u32(out, ci.min_filter.as_raw() as u32);
        push_u32(out, ci.mipmap_mode.as_raw() as u32);
        push_u32(out, ci.address_mode_u.as_raw() as u32);
        push_u32(out, ci.address_mode_v.as_raw() as u32);
        push_u32(out, ci.address_mode_w.as_raw() as u32);
        push_u32(out, ci.mip_lod_bias.to_bits());
        push_u32(out, ci.anisotropy_enable);
        push_u32(out, ci.max_anisotropy.to_bits());
        push_u32(out, ci.compare_enable);
        push_u32(out, ci.compare_op.as_raw() as u32);
        push_u32(out, ci.min_lod.to_bits());
        push_u32(out, ci.max_lod.to_bits());
        push_u32(out, ci.border_color.as_raw() as u32);
        push_u32(out, reduction.as_raw() as u32);
    }
}

fn push_raster_ci(
    out: &mut Vec<u8>,
    raster: &RasterId,
    has_depth_clamp: bool,
    has_depth_clip: bool,
) {
    let rast = build_rasterization(raster, has_depth_clamp, has_depth_clip);
    push_u32(out, rast.depth_clamp_enable);
    push_u32(out, rast.rasterizer_discard_enable);
    push_u32(out, rast.polygon_mode.as_raw() as u32);
    push_u32(out, rast.cull_mode.as_raw());
    push_u32(out, rast.front_face.as_raw() as u32);
    push_u32(out, rast.depth_bias_enable);
    push_u32(out, rast.depth_bias_constant_factor.to_bits());
    push_u32(out, rast.depth_bias_clamp.to_bits());
    push_u32(out, rast.depth_bias_slope_factor.to_bits());
    push_u32(out, rast.line_width.to_bits());
    if has_depth_clip && !matches!(raster.depth_clip, DepthClip::Dynamic) {
        out.push(1);
        out.push(u8::from(depth_clip_from_id(raster.depth_clip)));
    } else {
        out.push(0);
    }
    let mut conservative = conservative_state();
    let rast_c = with_conservative(rast, &mut conservative, raster.conservative);
    out.push(u8::from(!rast_c.p_next.is_null()));
}

fn push_multisample_ci(out: &mut Vec<u8>, ms: &vesuvite_gpu_abi::identity::MsId) {
    let mask = [ms.mask];
    let ci = build_multisample(ms, &mask);
    push_u32(out, ci.rasterization_samples.as_raw());
    push_u32(out, ci.alpha_to_coverage_enable);
    push_u32(out, mask[0]);
}

fn push_frag_out_ci(out: &mut Vec<u8>, frag_out: &FragOutId) {
    push_multisample_ci(out, &frag_out.ms);
    let blend_atts = build_blend_attachments(&frag_out.blend);
    let blend_ci = build_color_blend_state(&frag_out.blend, &blend_atts);
    push_u32(out, blend_ci.logic_op_enable);
    push_u32(out, blend_ci.logic_op.as_raw() as u32);
    push_u32(out, blend_atts.len() as u32);
    for att in &blend_atts {
        push_u32(out, att.blend_enable);
        push_u32(out, att.src_color_blend_factor.as_raw() as u32);
        push_u32(out, att.dst_color_blend_factor.as_raw() as u32);
        push_u32(out, att.color_blend_op.as_raw() as u32);
        push_u32(out, att.src_alpha_blend_factor.as_raw() as u32);
        push_u32(out, att.dst_alpha_blend_factor.as_raw() as u32);
        push_u32(out, att.alpha_blend_op.as_raw() as u32);
        push_u32(out, att.color_write_mask.as_raw());
    }
    let (colors, depth, stencil) = build_rendering_formats(frag_out);
    push_u32(out, colors.len() as u32);
    for c in &colors {
        push_u32(out, c.as_raw() as u32);
    }
    push_u32(out, depth.as_raw() as u32);
    push_u32(out, stencil.as_raw() as u32);
}

fn serialize_vk_create_info(
    desc: &GraphicsPipelineDesc,
    id: &GraphicsId,
    has_depth_clamp: bool,
    has_depth_clip: bool,
    has_vertex_attr_divisor: bool,
    sg_caps: SubgroupSizeControlCaps,
) -> Vec<u8> {
    let mut out = Vec::new();
    let is_mesh = desc.ms.is_some();
    let (stage0_flag, stage0_bc) = if is_mesh {
        (vk::ShaderStageFlags::MESH_EXT, desc.ms.as_ref())
    } else {
        (vk::ShaderStageFlags::VERTEX, desc.vs.as_ref())
    };
    push_stage_ci(&mut out, stage0_flag, stage0_bc, sg_caps);
    push_stage_ci(&mut out, vk::ShaderStageFlags::GEOMETRY, desc.gs.as_ref(), sg_caps);
    push_stage_ci(&mut out, vk::ShaderStageFlags::FRAGMENT, desc.ps.as_ref(), sg_caps);
    push_static_samplers_ci(&mut out, &desc.stage0_schema.static_samplers);
    push_static_samplers_ci(&mut out, &desc.ps_schema.static_samplers);

    if !is_mesh {
        let (bindings, attrs, divisors) = build_vertex_input(&id.baked.input);
        push_u32(&mut out, bindings.len() as u32);
        for b in &bindings {
            push_u32(&mut out, b.binding);
            push_u32(&mut out, b.stride);
            push_u32(&mut out, b.input_rate.as_raw() as u32);
        }
        push_u32(&mut out, attrs.len() as u32);
        for a in &attrs {
            push_u32(&mut out, a.location);
            push_u32(&mut out, a.binding);
            push_u32(&mut out, a.format.as_raw() as u32);
            push_u32(&mut out, a.offset);
        }
        if has_vertex_attr_divisor {
            push_u32(&mut out, divisors.len() as u32);
            for d in &divisors {
                push_u32(&mut out, d.binding);
                push_u32(&mut out, d.divisor);
            }
        }
        let ia = build_input_assembly(id.baked.topology, id.baked.strip_cut);
        push_u32(&mut out, ia.topology.as_raw() as u32);
        push_u32(&mut out, ia.primitive_restart_enable);
    }

    push_raster_ci(&mut out, &id.pre.raster, has_depth_clamp, has_depth_clip);
    out.push(u8::from(id.baked.depth_bias_enabled));

    let ds = build_depth_stencil();
    push_u32(&mut out, ds.depth_test_enable);
    push_u32(&mut out, ds.depth_write_enable);
    push_u32(&mut out, ds.depth_bounds_test_enable);
    push_u32(&mut out, ds.stencil_test_enable);

    push_frag_out_ci(&mut out, &id.out);
    out
}

fn serialize_gpl_pre_rast_vk_create_info(
    desc: &GraphicsPipelineDesc,
    pre: &PreRastId,
    has_depth_clamp: bool,
    has_depth_clip: bool,
    sg_caps: SubgroupSizeControlCaps,
) -> Vec<u8> {
    let mut out = Vec::new();
    let is_mesh = desc.ms.is_some();
    let (stage0_flag, stage0_bc) = if is_mesh {
        (vk::ShaderStageFlags::MESH_EXT, desc.ms.as_ref())
    } else {
        (vk::ShaderStageFlags::VERTEX, desc.vs.as_ref())
    };
    push_stage_ci(&mut out, stage0_flag, stage0_bc, sg_caps);
    push_stage_ci(&mut out, vk::ShaderStageFlags::GEOMETRY, desc.gs.as_ref(), sg_caps);
    push_static_samplers_ci(&mut out, &desc.stage0_schema.static_samplers);
    push_raster_ci(&mut out, &pre.raster, has_depth_clamp, has_depth_clip);
    out
}

fn serialize_gpl_frag_vk_create_info(
    desc: &GraphicsPipelineDesc,
    frag: &FragId,
    sg_caps: SubgroupSizeControlCaps,
) -> Vec<u8> {
    let mut out = Vec::new();
    push_stage_ci(&mut out, vk::ShaderStageFlags::FRAGMENT, desc.ps.as_ref(), sg_caps);
    push_static_samplers_ci(&mut out, &desc.ps_schema.static_samplers);
    match &frag.ms {
        Some(ms) => {
            out.push(1);
            push_multisample_ci(&mut out, ms);
        }
        None => out.push(0),
    }
    out
}

fn serialize_gpl_frag_out_vk_create_info(frag_out: &FragOutId) -> Vec<u8> {
    let mut out = Vec::new();
    push_frag_out_ci(&mut out, frag_out);
    out
}

fn mesh_shader_bytes(local_x: u32) -> Vec<u8> {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;
    let main_w0 = u32::from_le_bytes(*b"main");
    spirv_stream(&[
        &[OP_ENTRY_POINT, EXEC_MODEL_MESH_EXT, 1, main_w0, 0],
        &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, local_x, 1, 1],
    ])
}

fn rich_gfx_desc() -> GraphicsPipelineDesc {
    let mut d = out_desc(2);
    d.vs = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Vertex,
        plain_ps_bytes().into(),
        0x1111,
        None,
    ));
    d.ps = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Pixel,
        plain_ps_bytes().into(),
        0x2222,
        None,
    ));
    d.stage0_schema.static_samplers.push(test_static_sampler());
    d.ps_schema.static_samplers.push(test_static_sampler());
    d.blend.independent_blend_enable = 1;
    d.blend.render_target[1] = RenderTargetBlendDesc {
        blend_enable: 0,
        render_target_write_mask: 0xF,
        ..Default::default()
    };
    d.rasterizer = RasterizerDesc {
        fill_mode: 3,
        cull_mode: 3,
        front_counter_clockwise: 0,
        depth_bias: 0,
        depth_bias_clamp: 0.0,
        slope_scaled_depth_bias: 0.0,
        depth_clip_enable: 1,
        multisample_enable: 0,
        antialiased_line_enable: 0,
        forced_sample_count: 0,
        conservative_raster: 0,
    };
    d.depth_stencil.base.depth_enable = 1;
    d.depth_stencil.base.depth_write_mask = 1;
    d.depth_stencil.base.depth_func = 4;
    d.depth_stencil.base.stencil_read_mask = 0xFF;
    d.depth_stencil.base.stencil_write_mask = 0xFF;
    d.depth_stencil.base.front_face.stencil_fail_op = 1;
    d.depth_stencil.base.front_face.stencil_depth_fail_op = 1;
    d.depth_stencil.base.front_face.stencil_pass_op = 1;
    d.depth_stencil.base.front_face.stencil_func = 8;
    d.depth_stencil.base.back_face = d.depth_stencil.base.front_face;
    d.input_layout = vec![
        InputElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            format: DxgiFormat::R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        InputElement {
            semantic_name: "INST".into(),
            semantic_index: 0,
            format: DxgiFormat::R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 2,
        },
    ];
    d.dsv_format = DxgiFormat::D32_FLOAT;
    d.sample_desc.count = 4;
    d.sample_mask = 0xF;
    d
}

#[test]
fn t1_graphics_id_field_sensitivity_matches_vk_create_info() {
    let sg_caps = test_subgroup_caps();
    let mut cap_profiles = Vec::with_capacity(32);
    for eds3_polygon_mode in [false, true] {
        for eds3_depth_clip in [false, true] {
            for conservative_tier in [0u32, 1] {
                for dual_src_attachments in [0u32, 1] {
                    for depth_bounds in [false, true] {
                        cap_profiles.push(IdentityCaps {
                            eds3_polygon_mode,
                            eds3_depth_clip,
                            conservative_tier,
                            dual_src_attachments,
                            depth_bounds,
                        });
                    }
                }
            }
        }
    }

    type Case = (&'static str, Box<dyn Fn(&mut GraphicsPipelineDesc)>);
    let cases: Vec<Case> = vec![
        ("vs.bytes", Box::new(|d| d.vs = Some(d.vs.as_ref().unwrap().with_bytes(spirv_stream(&[&[OP_CAPABILITY, 2]]).into())))),
        ("vs.subgroup", Box::new(|d| d.vs = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Vertex, plain_ps_bytes().into(), 0x1111, Some(32))))),
        ("vs.subgroup_zero", Box::new(|d| d.vs = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Vertex, plain_ps_bytes().into(), 0x1111, Some(0))))),
        ("vs.title_hash", Box::new(|d| d.vs = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Vertex, plain_ps_bytes().into(), 0x9999, None)))),
        ("ms.present", Box::new(|d| d.ms = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Mesh, mesh_shader_bytes(64).into(), 0x4444, Some(32))))),
        ("ps.bytes_plain", Box::new(|d| d.ps = Some(d.ps.as_ref().unwrap().with_bytes(spirv_stream(&[&[OP_CAPABILITY, 2]]).into())))),
        ("ps.bytes_sample_shading", Box::new(|d| d.ps = Some(d.ps.as_ref().unwrap().with_bytes(spirv_stream(&[&[OP_CAPABILITY, 35]]).into())))),
        ("ps.subgroup", Box::new(|d| d.ps = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Pixel, plain_ps_bytes().into(), 0x2222, Some(32))))),
        ("ps.none", Box::new(|d| d.ps = None)),
        ("gs.present", Box::new(|d| d.gs = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Geometry, plain_ps_bytes().into(), 0x3333, None)))),
        ("gs.subgroup", Box::new(|d| d.gs = Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Geometry, plain_ps_bytes().into(), 0x3333, Some(32))))),
        ("stage0_schema.static_samplers_add", Box::new(|d| { let mut s = test_static_sampler(); s.shader_register = 1; d.stage0_schema.static_samplers.push(s); })),
        ("stage0_schema.sampler_filter", Box::new(|d| d.stage0_schema.static_samplers[0].filter = 0)),
        ("stage0_schema.sampler_address_u", Box::new(|d| d.stage0_schema.static_samplers[0].address_u = 3)),
        ("stage0_schema.sampler_address_v", Box::new(|d| d.stage0_schema.static_samplers[0].address_v = 4)),
        ("stage0_schema.sampler_address_w", Box::new(|d| d.stage0_schema.static_samplers[0].address_w = 2)),
        ("stage0_schema.sampler_mip_lod_bias", Box::new(|d| d.stage0_schema.static_samplers[0].mip_lod_bias = 0.5)),
        ("stage0_schema.sampler_max_aniso", Box::new(|d| d.stage0_schema.static_samplers[0].max_anisotropy = 8)),
        ("stage0_schema.sampler_compare", Box::new(|d| d.stage0_schema.static_samplers[0].comparison_func = 4)),
        ("stage0_schema.sampler_border", Box::new(|d| d.stage0_schema.static_samplers[0].border_color = 2)),
        ("stage0_schema.sampler_min_lod", Box::new(|d| d.stage0_schema.static_samplers[0].min_lod = 1.0)),
        ("stage0_schema.sampler_max_lod", Box::new(|d| d.stage0_schema.static_samplers[0].max_lod = 6.0)),
        ("stage0_schema.sampler_register", Box::new(|d| d.stage0_schema.static_samplers[0].shader_register = 3)),
        ("stage0_schema.user_data_dwords", Box::new(|d| d.stage0_schema.user_data_dwords = 16)),
        ("stage0_schema.uses_bda_user_data", Box::new(|d| d.stage0_schema.uses_bda_user_data = true)),
        ("stage0_schema.root_cbv_slots", Box::new(|d| d.stage0_schema.root_cbv_slots.push(0))),
        ("stage0_schema.root_srv_slots", Box::new(|d| d.stage0_schema.root_srv_slots.push(1))),
        ("stage0_schema.root_uav_slots", Box::new(|d| d.stage0_schema.root_uav_slots.push(2))),
        ("stage0_schema.rtas_slots", Box::new(|d| d.stage0_schema.rtas_slots.push(3))),
        ("stage0_schema.uses_rt_instances", Box::new(|d| d.stage0_schema.uses_rt_instances = true)),
        ("ps_schema.static_samplers_add", Box::new(|d| { let mut s = test_static_sampler(); s.shader_register = 2; d.ps_schema.static_samplers.push(s); })),
        ("ps_schema.sampler_filter", Box::new(|d| d.ps_schema.static_samplers[0].filter = 0)),
        ("ps_schema.user_data_dwords", Box::new(|d| d.ps_schema.user_data_dwords = 8)),
        ("ps_schema.uses_bda_user_data", Box::new(|d| d.ps_schema.uses_bda_user_data = true)),
        ("ps_schema.root_cbv_slots", Box::new(|d| d.ps_schema.root_cbv_slots.push(0))),
        ("ps_schema.root_srv_slots", Box::new(|d| d.ps_schema.root_srv_slots.push(1))),
        ("ps_schema.root_uav_slots", Box::new(|d| d.ps_schema.root_uav_slots.push(2))),
        ("ps_schema.rtas_slots", Box::new(|d| d.ps_schema.rtas_slots.push(3))),
        ("ps_schema.uses_rt_instances", Box::new(|d| d.ps_schema.uses_rt_instances = true)),
        ("rasterizer.fill_mode", Box::new(|d| d.rasterizer.fill_mode = 2)),
        ("rasterizer.cull_mode", Box::new(|d| d.rasterizer.cull_mode = 2)),
        ("rasterizer.front_ccw", Box::new(|d| d.rasterizer.front_counter_clockwise = 1)),
        ("rasterizer.depth_bias", Box::new(|d| d.rasterizer.depth_bias = -2)),
        ("rasterizer.depth_bias_clamp", Box::new(|d| d.rasterizer.depth_bias_clamp = 0.05)),
        ("rasterizer.slope_bias", Box::new(|d| d.rasterizer.slope_scaled_depth_bias = 1.25)),
        ("rasterizer.depth_clip_enable", Box::new(|d| d.rasterizer.depth_clip_enable = 0)),
        ("rasterizer.multisample_enable", Box::new(|d| d.rasterizer.multisample_enable = 1)),
        ("rasterizer.antialiased_line_enable", Box::new(|d| d.rasterizer.antialiased_line_enable = 1)),
        ("rasterizer.forced_sample_count", Box::new(|d| d.rasterizer.forced_sample_count = 4)),
        ("rasterizer.conservative_raster", Box::new(|d| d.rasterizer.conservative_raster = 1)),
        ("ds.depth_enable", Box::new(|d| d.depth_stencil.base.depth_enable = 0)),
        ("ds.depth_write", Box::new(|d| d.depth_stencil.base.depth_write_mask = 0)),
        ("ds.depth_func", Box::new(|d| d.depth_stencil.base.depth_func = 2)),
        ("ds.stencil_enable", Box::new(|d| d.depth_stencil.base.stencil_enable = 1)),
        ("ds.stencil_read_mask", Box::new(|d| d.depth_stencil.base.stencil_read_mask = 0x0F)),
        ("ds.stencil_write_mask", Box::new(|d| d.depth_stencil.base.stencil_write_mask = 0x0F)),
        ("ds.front_fail_op", Box::new(|d| d.depth_stencil.base.front_face.stencil_fail_op = 3)),
        ("ds.front_depth_fail_op", Box::new(|d| d.depth_stencil.base.front_face.stencil_depth_fail_op = 3)),
        ("ds.front_pass_op", Box::new(|d| d.depth_stencil.base.front_face.stencil_pass_op = 3)),
        ("ds.front_func", Box::new(|d| d.depth_stencil.base.front_face.stencil_func = 3)),
        ("ds.back_fail_op", Box::new(|d| d.depth_stencil.base.back_face.stencil_fail_op = 3)),
        ("ds.back_depth_fail_op", Box::new(|d| d.depth_stencil.base.back_face.stencil_depth_fail_op = 3)),
        ("ds.back_pass_op", Box::new(|d| d.depth_stencil.base.back_face.stencil_pass_op = 3)),
        ("ds.back_func", Box::new(|d| d.depth_stencil.base.back_face.stencil_func = 3)),
        ("ds.depth_bounds_test_enable", Box::new(|d| d.depth_stencil.depth_bounds_test_enable = 1)),
        ("input.semantic_name", Box::new(|d| d.input_layout[0].semantic_name = "COLOR".into())),
        ("input.semantic_index", Box::new(|d| d.input_layout[0].semantic_index = 4)),
        ("input.format", Box::new(|d| d.input_layout[0].format = DxgiFormat::R32G32B32A32_FLOAT)),
        ("input.slot", Box::new(|d| d.input_layout[0].input_slot = 2)),
        ("input.offset", Box::new(|d| d.input_layout[0].aligned_byte_offset = 16)),
        ("input.slot_class", Box::new(|d| d.input_layout[0].input_slot_class = 1)),
        ("input.per_vertex_step_rate", Box::new(|d| d.input_layout[0].instance_data_step_rate = 9)),
        ("input.per_instance_step_rate", Box::new(|d| d.input_layout[1].instance_data_step_rate = 4)),
        ("topology_type", Box::new(|d| d.topology_type = PrimitiveTopologyType::Line)),
        ("strip_cut", Box::new(|d| d.strip_cut = IndexStripCut::Ffff)),
        ("rt_formats.num_rts", Box::new(|d| d.rt_formats.num_render_targets = 1)),
        ("rt_formats.rt0", Box::new(|d| d.rt_formats.rt_formats[0] = DxgiFormat::R16G16B16A16_FLOAT)),
        ("rt_formats.oob_rt2", Box::new(|d| d.rt_formats.rt_formats[2] = DxgiFormat::R32_FLOAT)),
        ("dsv_format.depth", Box::new(|d| d.dsv_format = DxgiFormat::D24_UNORM_S8_UINT)),
        ("sample_desc.count", Box::new(|d| d.sample_desc.count = 8)),
        ("sample_mask.low_bit", Box::new(|d| d.sample_mask = 0x7)),
        ("sample_mask.high_bits", Box::new(|d| d.sample_mask = 0xFFFF_FFF0 | 0xF)),
        ("blend.alpha_to_coverage", Box::new(|d| d.blend.alpha_to_coverage_enable = 1)),
        ("blend.independent", Box::new(|d| d.blend.independent_blend_enable = 0)),
        ("blend.rt0_disable", Box::new(|d| d.blend.render_target[0].blend_enable = 0)),
        ("blend.rt0_src", Box::new(|d| d.blend.render_target[0].src_blend = 2)),
        ("blend.rt0_dst", Box::new(|d| d.blend.render_target[0].dest_blend = 2)),
        ("blend.rt0_op", Box::new(|d| d.blend.render_target[0].blend_op = 2)),
        ("blend.rt0_src_alpha", Box::new(|d| d.blend.render_target[0].src_blend_alpha = 5)),
        ("blend.rt0_dst_alpha", Box::new(|d| d.blend.render_target[0].dest_blend_alpha = 6)),
        ("blend.rt0_op_alpha", Box::new(|d| d.blend.render_target[0].blend_op_alpha = 3)),
        ("blend.rt0_write_mask_low", Box::new(|d| d.blend.render_target[0].render_target_write_mask = 0x7)),
        ("blend.rt0_write_mask_high", Box::new(|d| d.blend.render_target[0].render_target_write_mask = 0xFF)),
        ("blend.rt0_disabled_logic_op", Box::new(|d| d.blend.render_target[0].logic_op = 6)),
        ("blend.rt0_enabled_logic_op", Box::new(|d| { d.blend.render_target[0].logic_op_enable = 1; d.blend.render_target[0].logic_op = 6; })),
        ("blend.rt1_disabled_factors", Box::new(|d| { d.blend.render_target[1].src_blend = 11; d.blend.render_target[1].dest_blend = 9; })),
        ("blend.rt0_dual_src", Box::new(|d| d.blend.render_target[0].dest_blend = 17)),
        ("cache_key", Box::new(|d| d.cache_key = 0xCAFE_BABE)),
    ];

    let base = rich_gfx_desc();
    for &caps in &cap_profiles {
        let base_id = GraphicsId::of(&base, &caps);
        let base_ci = serialize_vk_create_info(&base, &base_id, true, true, true, sg_caps);
        let base_pre_ci = serialize_gpl_pre_rast_vk_create_info(&base, &base_id.pre, true, true, sg_caps);
        let base_frag_ci = serialize_gpl_frag_vk_create_info(&base, &base_id.frag, sg_caps);
        let base_out_ci = serialize_gpl_frag_out_vk_create_info(&base_id.out);

        for (name, mutate) in &cases {
            let mut mutated = base.clone();
            mutate(&mut mutated);
            let next_id = GraphicsId::of(&mutated, &caps);
            let next_ci = serialize_vk_create_info(&mutated, &next_id, true, true, true, sg_caps);
            let next_pre_ci = serialize_gpl_pre_rast_vk_create_info(&mutated, &next_id.pre, true, true, sg_caps);
            let next_frag_ci = serialize_gpl_frag_vk_create_info(&mutated, &next_id.frag, sg_caps);
            let next_out_ci = serialize_gpl_frag_out_vk_create_info(&next_id.out);

            let id_changed = next_id != base_id;
            let ci_changed = next_ci != base_ci;
            assert_eq!(
                id_changed, ci_changed,
                "monolithic field {name} mismatch under {caps:?}: id={id_changed}, ci={ci_changed}"
            );
            assert_eq!(
                next_id.pre != base_id.pre,
                next_pre_ci != base_pre_ci,
                "gpl pre-rast field {name} mismatch under {caps:?}"
            );
            assert_eq!(
                next_id.frag != base_id.frag,
                next_frag_ci != base_frag_ci,
                "gpl frag field {name} mismatch under {caps:?}"
            );
            assert_eq!(
                next_id.out != base_id.out,
                next_out_ci != base_out_ci,
                "gpl frag-out field {name} mismatch under {caps:?}"
            );

            match *name {
                "vs.subgroup_zero"
                | "vs.title_hash"
                | "rasterizer.forced_sample_count"
                | "rasterizer.multisample_enable"
                | "rasterizer.antialiased_line_enable"
                | "cache_key"
                | "stage0_schema.user_data_dwords"
                | "stage0_schema.uses_bda_user_data"
                | "stage0_schema.root_cbv_slots"
                | "stage0_schema.root_srv_slots"
                | "stage0_schema.root_uav_slots"
                | "stage0_schema.rtas_slots"
                | "stage0_schema.uses_rt_instances"
                | "ps_schema.user_data_dwords"
                | "ps_schema.uses_bda_user_data"
                | "ps_schema.root_cbv_slots"
                | "ps_schema.root_srv_slots"
                | "ps_schema.root_uav_slots"
                | "ps_schema.rtas_slots"
                | "ps_schema.uses_rt_instances"
                | "input.semantic_name"
                | "input.semantic_index"
                | "input.per_vertex_step_rate"
                | "rt_formats.oob_rt2"
                | "sample_mask.high_bits"
                | "blend.rt0_write_mask_high"
                | "blend.rt0_disabled_logic_op"
                | "blend.rt1_disabled_factors"
                | "rasterizer.cull_mode"
                | "rasterizer.front_ccw"
                | "rasterizer.depth_bias_clamp"
                | "ds.depth_enable"
                | "ds.depth_write"
                | "ds.depth_func"
                | "ds.stencil_enable"
                | "ds.stencil_read_mask"
                | "ds.stencil_write_mask"
                | "ds.front_fail_op"
                | "ds.front_depth_fail_op"
                | "ds.front_pass_op"
                | "ds.front_func"
                | "ds.back_fail_op"
                | "ds.back_depth_fail_op"
                | "ds.back_pass_op"
                | "ds.back_func"
                | "ds.depth_bounds_test_enable" => {
                    assert!(!id_changed && !ci_changed, "{name} must change neither id nor create-info");
                }
                "rasterizer.fill_mode" => {
                    assert_eq!(id_changed, !caps.eds3_polygon_mode, "{name} under {caps:?}");
                }
                "rasterizer.depth_clip_enable" => {
                    assert_eq!(id_changed, !caps.eds3_depth_clip, "{name} under {caps:?}");
                }
                "rasterizer.conservative_raster" => {
                    assert_eq!(id_changed, caps.conservative_tier > 0, "{name} under {caps:?}");
                }
                _ => {
                    assert!(id_changed && ci_changed, "{name} must change both id and create-info");
                }
            }
        }

        // Frozen S0 BakedState records sample_quality and quad_mask conservatively without monolithic VkCreateInfo reads.
        for (name, mutate) in [
            ("sample_desc.quality", (|d: &mut GraphicsPipelineDesc| d.sample_desc.quality = 1) as fn(&mut GraphicsPipelineDesc)),
            ("quad_mask", (|d: &mut GraphicsPipelineDesc| d.quad_mask = Some(0x0F)) as fn(&mut GraphicsPipelineDesc)),
        ] {
            let mut mutated = base.clone();
            mutate(&mut mutated);
            let next_id = GraphicsId::of(&mutated, &caps);
            let next_ci = serialize_vk_create_info(&mutated, &next_id, true, true, true, sg_caps);
            assert_ne!(next_id, base_id, "{name} must change GraphicsId under frozen S0 BakedState");
            assert_eq!(next_ci, base_ci, "{name} leaves monolithic Vulkan create-info unchanged");
            assert_eq!(next_id.pre, base_id.pre, "{name} must not perturb PreRastId");
            assert_eq!(next_id.frag, base_id.frag, "{name} must not perturb FragId");
            assert_eq!(next_id.out, base_id.out, "{name} must not perturb FragOutId");
        }

        // Dual-source clamp gates rt_formats[1] visibility on dual_src_attachments 0 vs 1.
        let mut dual_base = base.clone();
        dual_base.blend.render_target[0].dest_blend = 17;
        let dual_base_id = GraphicsId::of(&dual_base, &caps);
        let dual_base_ci = serialize_vk_create_info(&dual_base, &dual_base_id, true, true, true, sg_caps);
        let dual_base_out_ci = serialize_gpl_frag_out_vk_create_info(&dual_base_id.out);
        let mut dual_rt1 = dual_base.clone();
        dual_rt1.rt_formats.rt_formats[1] = DxgiFormat::R16G16B16A16_FLOAT;
        let dual_rt1_id = GraphicsId::of(&dual_rt1, &caps);
        let dual_rt1_ci = serialize_vk_create_info(&dual_rt1, &dual_rt1_id, true, true, true, sg_caps);
        let dual_rt1_out_ci = serialize_gpl_frag_out_vk_create_info(&dual_rt1_id.out);
        let rt1_visible = caps.dual_src_attachments == 0;
        assert_eq!(dual_rt1_id != dual_base_id, rt1_visible, "dual-src rt1 id under {caps:?}");
        assert_eq!(dual_rt1_ci != dual_base_ci, rt1_visible, "dual-src rt1 mono ci under {caps:?}");
        assert_eq!(dual_rt1_id.out != dual_base_id.out, rt1_visible, "dual-src rt1 out id under {caps:?}");
        assert_eq!(dual_rt1_out_ci != dual_base_out_ci, rt1_visible, "dual-src rt1 out ci under {caps:?}");
    }

    // GPL fragment-library MS sensitivity depends on whether the PS requests sample shading.
    let plain_frag = FragId::of(&base);
    let plain_frag_ci = serialize_gpl_frag_vk_create_info(&base, &plain_frag, sg_caps);
    assert!(plain_frag.ms.is_none());
    let mut ss_base = base.clone();
    ss_base.ps = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Pixel,
        spirv_stream(&[&[OP_CAPABILITY, 35]]).into(),
        0x2222,
        None,
    ));
    let ss_frag = FragId::of(&ss_base);
    let ss_frag_ci = serialize_gpl_frag_vk_create_info(&ss_base, &ss_frag, sg_caps);
    assert!(ss_frag.ms.is_some());
    for (name, mutate) in [
        ("sample_desc.count", (|d: &mut GraphicsPipelineDesc| d.sample_desc.count = 8) as fn(&mut GraphicsPipelineDesc)),
        ("sample_mask.low_bit", (|d: &mut GraphicsPipelineDesc| d.sample_mask = 0x7) as fn(&mut GraphicsPipelineDesc)),
        ("blend.alpha_to_coverage", (|d: &mut GraphicsPipelineDesc| d.blend.alpha_to_coverage_enable = 1) as fn(&mut GraphicsPipelineDesc)),
    ] {
        let mut m_plain = base.clone();
        mutate(&mut m_plain);
        let next_plain = FragId::of(&m_plain);
        assert_eq!(next_plain, plain_frag, "plain PS FragId ignores {name}");
        assert_eq!(serialize_gpl_frag_vk_create_info(&m_plain, &next_plain, sg_caps), plain_frag_ci);

        let mut m_ss = ss_base.clone();
        mutate(&mut m_ss);
        let next_ss = FragId::of(&m_ss);
        assert_ne!(next_ss, ss_frag, "sample-shading PS FragId tracks {name}");
        assert_ne!(serialize_gpl_frag_vk_create_info(&m_ss, &next_ss, sg_caps), ss_frag_ci);
    }

    // Mesh full_subgroups flag sensitivity on workgroup X alignment.
    let mut mesh_aligned = base.clone();
    mesh_aligned.ms = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Mesh,
        mesh_shader_bytes(64).into(),
        0x4444,
        Some(32),
    ));
    let mut mesh_unaligned = base.clone();
    mesh_unaligned.ms = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Mesh,
        mesh_shader_bytes(48).into(),
        0x4444,
        Some(32),
    ));
    let mesh_caps = IdentityCaps::default();
    let aligned_id = GraphicsId::of(&mesh_aligned, &mesh_caps);
    let unaligned_id = GraphicsId::of(&mesh_unaligned, &mesh_caps);
    assert!(full_subgroups(mesh_aligned.ms.as_ref().unwrap()));
    assert!(!full_subgroups(mesh_unaligned.ms.as_ref().unwrap()));
    assert_ne!(aligned_id.pre, unaligned_id.pre);
    assert_ne!(
        serialize_gpl_pre_rast_vk_create_info(&mesh_aligned, &aligned_id.pre, true, true, sg_caps),
        serialize_gpl_pre_rast_vk_create_info(&mesh_unaligned, &unaligned_id.pre, true, true, sg_caps),
    );
}

#[test]
fn t5_id4_backend_internal_caps_agree_with_identity_caps() {
    for eds3_polygon_mode in [false, true] {
        for eds3_depth_clip in [false, true] {
            for conservative_tier in [0u32, 1, 2, 3] {
                for has_dual_src_blend in [false, true] {
                    for max_dual in [0u32, 1, 2, 4] {
                        for depth_bounds in [false, true] {
                            let eds3 = Eds3Caps {
                                depth_clip: eds3_depth_clip,
                                polygon_mode: eds3_polygon_mode,
                            };
                            let internal = identity_caps_from_internal(
                                eds3,
                                conservative_tier,
                                has_dual_src_blend,
                                max_dual,
                                depth_bounds,
                            );
                            let dev_caps = DeviceCapabilities {
                                eds3_polygon_mode,
                                eds3_depth_clip,
                                conservative_raster_tier: conservative_tier,
                                dual_src_attachments: if has_dual_src_blend {
                                    if max_dual == 0 { 1 } else { max_dual.min(1) }
                                } else {
                                    0
                                },
                                depth_bounds,
                                ..Default::default()
                            };
                            assert_eq!(internal, IdentityCaps::of(&dev_caps));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn t6_cache_mode_bits_exhaustive_and_three_exclusive_tails() {
    let uuid = [
        0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
        0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
    ];
    let hex = uuid_hex(&uuid);
    let suffixes = [
        CacheModeBit::Maint8.suffix(),
        CacheModeBit::Descbuf.suffix(),
        CacheModeBit::Eds3DepthClip.suffix(),
        CacheModeBit::Eds3PolygonMode.suffix(),
        CacheModeBit::Lto.suffix(),
        CacheModeBit::DepthBiasControl.suffix(),
        CacheModeBit::DepthClampZeroOne.suffix(),
        CacheModeBit::Rba.suffix(),
        CacheModeBit::Rba2.suffix(),
        CacheModeBit::Ria2.suffix(),
        CacheModeBit::Prba2Ssbo.suffix(),
    ];

    for raw in 0u16..(1 << 11) {
        let mut flags = [false; 11];
        let mut expected_base = hex.clone();
        for (i, suffix) in suffixes.iter().enumerate() {
            let on = (raw & (1u16 << i)) != 0;
            flags[i] = on;
            if on {
                expected_base.push_str(suffix);
            }
        }

        let none_tail = CacheModeSet::from_flags(flags, false, true);
        assert_eq!(none_tail.bits(), raw);
        assert_eq!(none_tail.tail(), CacheTail::None);
        assert_eq!(none_tail.cache_key(&hex), expected_base);
        assert_eq!(none_tail.key(&hex), expected_base);
        assert_eq!(vesuvite_gpu_abi::parse_vk_cache_uuid(&none_tail.key(&hex)), Some(uuid));

        let drv_tail = CacheModeSet::from_flags(flags, false, false);
        assert_eq!(drv_tail.bits(), raw);
        assert_eq!(drv_tail.tail(), CacheTail::Drv);
        assert_eq!(drv_tail.key(&hex), format!("{expected_base}-drv"));
        assert_eq!(vesuvite_gpu_abi::parse_vk_cache_uuid(&drv_tail.key(&hex)), Some(uuid));

        for in_memory in [false, true] {
            let pbin_tail = CacheModeSet::from_flags(flags, true, in_memory);
            assert_eq!(pbin_tail.bits(), raw);
            assert_eq!(pbin_tail.tail(), CacheTail::Pbin);
            assert_eq!(pbin_tail.key(&hex), format!("{expected_base}-pbin"));
            assert_eq!(vesuvite_gpu_abi::parse_vk_cache_uuid(&pbin_tail.key(&hex)), Some(uuid));
        }
    }
}

#[test]
fn t9_full_subgroups_compute_and_mesh_agreement() {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_TASK_EXT: u32 = 5364;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;
    let main_w0 = u32::from_le_bytes(*b"main");

    let make = |exec_model: u32, stage: ShaderStage, lx: u32, sg: Option<u32>| {
        let bytes = spirv_stream(&[
            &[OP_ENTRY_POINT, exec_model, 1, main_w0, 0],
            &[OP_EXECUTION_MODE, 1, MODE_LOCAL_SIZE, lx, 1, 1],
        ]);
        ShaderBytecode::new(ShaderTarget::Spirv, stage, bytes.into(), 0x5555, sg)
    };

    let make_non_workgroup = |exec_model: u32, stage: ShaderStage, sg: Option<u32>| {
        let bytes = spirv_stream(&[&[OP_ENTRY_POINT, exec_model, 1, main_w0, 0]]);
        ShaderBytecode::new(ShaderTarget::Spirv, stage, bytes.into(), 0x5555, sg)
    };

    let caps_enabled = SubgroupSizeControlCaps {
        subgroup_size_control: true,
        compute_full_subgroups: true,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        max_compute_workgroup_subgroups: 16,
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::MESH_EXT
            | vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::VERTEX,
    };
    let caps_disabled = SubgroupSizeControlCaps {
        compute_full_subgroups: false,
        ..caps_enabled
    };

    let workgroup_stages = [
        (EXEC_MODEL_GL_COMPUTE, ShaderStage::Compute, vk::ShaderStageFlags::COMPUTE),
        (EXEC_MODEL_MESH_EXT, ShaderStage::Mesh, vk::ShaderStageFlags::MESH_EXT),
        (EXEC_MODEL_TASK_EXT, ShaderStage::Amplification, vk::ShaderStageFlags::TASK_EXT),
    ];

    for (lx, sg, want_full) in [
        (64, Some(32), true),
        (64, Some(64), true),
        (48, Some(32), false),
        (64, Some(0), false),
        (64, None, false),
    ] {
        let expected_size = sg.filter(|&s| s > 0);
        let mut prev_plan: Option<StageSubgroupPlan> = None;

        for (exec_model, shader_stage, vk_stage) in workgroup_stages {
            let shader = make(exec_model, shader_stage, lx, sg);
            assert_eq!(
                full_subgroups(&shader),
                want_full,
                "stage={vk_stage:?} lx={lx} sg={sg:?}"
            );

            let plan_enabled = resolve_stage_subgroup_caps(&caps_enabled, vk_stage, &shader)
                .expect("enabled caps must resolve");
            assert_eq!(plan_enabled.required_subgroup_size, expected_size);
            assert_eq!(plan_enabled.require_full_subgroups, want_full);
            if let Some(prev) = prev_plan {
                assert_eq!(plan_enabled, prev);
            }
            prev_plan = Some(plan_enabled);

            let mut storage = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let stage_ci = apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default().stage(vk_stage),
                &mut storage,
                plan_enabled,
            );
            assert_eq!(
                stage_ci
                    .flags
                    .contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS),
                want_full
            );
            if let Some(req_sz) = expected_size {
                assert!(!stage_ci.p_next.is_null());
                let next = unsafe {
                    &*(stage_ci.p_next
                        as *const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>)
                };
                assert_eq!(next.required_subgroup_size, req_sz);
            } else {
                assert!(stage_ci.flags.is_empty());
                assert!(stage_ci.p_next.is_null());
            }

            if want_full {
                let err = resolve_stage_subgroup_caps(&caps_disabled, vk_stage, &shader)
                    .expect_err("aligned workgroup stage must fail closed without computeFullSubgroups");
                match err {
                    BackendError::Unsupported(msg) => {
                        assert!(msg.contains("REQUIRE_FULL_SUBGROUPS"), "msg={msg}");
                        assert!(msg.contains("computeFullSubgroups=false"), "msg={msg}");
                        assert!(msg.contains("0x0000000000005555"), "msg={msg}");
                        assert!(
                            msg.contains(&format!("required_subgroup_size={}", expected_size.unwrap())),
                            "msg={msg}"
                        );
                        assert!(msg.contains(&format!("[{lx}, 1, 1]")), "msg={msg}");
                    }
                    other => panic!("expected Unsupported, got {other:?}"),
                }
            } else {
                let plan_disabled = resolve_stage_subgroup_caps(&caps_disabled, vk_stage, &shader)
                    .expect("non-full workgroup stage must remain size-only or unpinned");
                assert_eq!(
                    plan_disabled,
                    StageSubgroupPlan {
                        required_subgroup_size: expected_size,
                        require_full_subgroups: false,
                    }
                );
                let mut storage_dis =
                    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
                let stage_ci_dis = apply_stage_subgroup(
                    vk::PipelineShaderStageCreateInfo::default().stage(vk_stage),
                    &mut storage_dis,
                    plan_disabled,
                );
                assert!(!stage_ci_dis
                    .flags
                    .contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS));
                assert_eq!(!stage_ci_dis.p_next.is_null(), expected_size.is_some());
            }
        }
    }

    for (exec_model, shader_stage, vk_stage) in [
        (EXEC_MODEL_FRAGMENT, ShaderStage::Pixel, vk::ShaderStageFlags::FRAGMENT),
        (EXEC_MODEL_VERTEX, ShaderStage::Vertex, vk::ShaderStageFlags::VERTEX),
    ] {
        for sg in [Some(32), Some(0), None] {
            let shader = make_non_workgroup(exec_model, shader_stage, sg);
            let expected_size = sg.filter(|&s| s > 0);
            for caps in [&caps_enabled, &caps_disabled] {
                let plan = resolve_stage_subgroup_caps(caps, vk_stage, &shader)
                    .expect("fragment/vertex stage must not require full subgroups");
                assert_eq!(
                    plan,
                    StageSubgroupPlan {
                        required_subgroup_size: expected_size,
                        require_full_subgroups: false,
                    }
                );
                let mut storage = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
                let stage_ci = apply_stage_subgroup(
                    vk::PipelineShaderStageCreateInfo::default().stage(vk_stage),
                    &mut storage,
                    plan,
                );
                assert!(!stage_ci
                    .flags
                    .contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS));
                assert_eq!(!stage_ci.p_next.is_null(), expected_size.is_some());
            }
        }
    }

    let caps_no_size_control = SubgroupSizeControlCaps {
        subgroup_size_control: false,
        compute_full_subgroups: false,
        ..caps_enabled
    };
    let aligned_cs = make(EXEC_MODEL_GL_COMPUTE, ShaderStage::Compute, 64, Some(32));
    let err = resolve_stage_subgroup_caps(
        &caps_no_size_control,
        vk::ShaderStageFlags::COMPUTE,
        &aligned_cs,
    )
    .expect_err("unsupported subgroup size must fail first");
    match err {
        BackendError::Unsupported(msg) => {
            assert!(msg.contains("unsupported required_subgroup_size=32"), "msg={msg}");
            assert!(!msg.contains("REQUIRE_FULL_SUBGROUPS"), "msg={msg}");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn t12_dual_src_color_attachment_limit_rendering_seam_and_lto_preservation() {
    let state_desired_count = |rt_len: usize, info: super::PipelineBindingInfo| -> usize {
        if info.dual_src_blend {
            rt_len.min(1)
        } else {
            rt_len
        }
    };
    let make_entry = |desc: &GraphicsPipelineDesc,
                      caps: &IdentityCaps,
                      raw: u64,
                      destroyed: Arc<Mutex<Vec<u64>>>| {
        let gfx_id = GraphicsId::of(desc, caps);
        PipelineEntry {
            handle: PipelineHandle::Graphics(test_owned(raw, destroyed)),
            layout: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1: None,
            set2: None,
            is_mesh: false,
            dual_src_blend: gfx_id.out.blend.dual_source,
            color_attachment_limit: color_attachment_limit_for(&gfx_id.out.blend),
            strip_cut: desc.strip_cut,
            dyn_state: None,
            stored: Mutex::new(Vec::new()),
            mono: None,
            lto: AtomicU8::new(LTO_QUEUED),
            binds: AtomicU32::new(0),
            parity: None,
        }
    };

    let caps = IdentityCaps {
        dual_src_attachments: 1,
        ..Default::default()
    };
    let destroyed = Arc::new(Mutex::new(Vec::new()));

    // 2 bound RTs: rebinding 2-RT -> 1-RT non-dual-source keeps active_rt_len == 2, matching cmd/state.rs.
    let info_2rt = make_entry(&out_desc(2), &caps, 0x10, Arc::clone(&destroyed)).binding_info();
    let info_1rt = make_entry(&out_desc(1), &caps, 0x11, Arc::clone(&destroyed)).binding_info();
    assert!(!info_2rt.dual_src_blend);
    assert_eq!(info_2rt.color_attachment_limit, 8);
    assert_eq!(CmdManager::active_rendering_rt_len(2, Some(info_2rt)), 2);
    assert_eq!(CmdManager::active_rendering_rt_len(2, Some(info_2rt)), state_desired_count(2, info_2rt));
    assert!(!info_1rt.dual_src_blend);
    assert_eq!(info_1rt.color_attachment_limit, 8);
    assert_eq!(CmdManager::active_rendering_rt_len(2, Some(info_1rt)), 2);
    assert_eq!(CmdManager::active_rendering_rt_len(2, Some(info_1rt)), state_desired_count(2, info_1rt));

    // 3 bound RTs: 3-RT non-dual-source -> dual-source transition and LTO swap preservation.
    let info_3rt = make_entry(&out_desc(3), &caps, 0x12, Arc::clone(&destroyed)).binding_info();
    assert!(!info_3rt.dual_src_blend);
    assert_eq!(info_3rt.color_attachment_limit, 8);
    assert_eq!(CmdManager::active_rendering_rt_len(3, Some(info_3rt)), 3);
    assert_eq!(CmdManager::active_rendering_rt_len(3, Some(info_3rt)), state_desired_count(3, info_3rt));

    let mut dual_desc = out_desc(3);
    dual_desc.blend.render_target[0].src_blend = 2;
    dual_desc.blend.render_target[0].dest_blend = 17;
    dual_desc.blend.render_target[0].src_blend_alpha = 2;
    dual_desc.blend.render_target[0].dest_blend_alpha = 19;

    let gfx_id = GraphicsId::of(&dual_desc, &caps);
    assert!(gfx_id.out.blend.dual_source);
    assert_eq!(gfx_id.out.blend.count, 1);
    assert_eq!(color_attachment_limit_for(&gfx_id.out.blend), 1);

    let table = super::HandleTable::<PipelineEntry>::new();
    let id = table.insert(
        make_pipeline_id,
        make_entry(&dual_desc, &caps, 0x101, Arc::clone(&destroyed)),
    );
    let before = table
        .with(id, pipeline_id_parts, PipelineEntry::bound_pipeline)
        .expect("entry present");
    assert!(before.info.dual_src_blend);
    assert_eq!(before.info.color_attachment_limit, 1);
    assert_eq!(CmdManager::active_rendering_rt_len(3, Some(before.info)), 1);
    assert_eq!(
        CmdManager::active_rendering_rt_len(3, Some(before.info)),
        state_desired_count(3, before.info)
    );
    assert_eq!(CmdManager::active_rendering_rt_len(3, None), 3);

    assert!(install_lto(&table, id, test_owned(0x202, Arc::clone(&destroyed))).is_ok());
    let after = table
        .with(id, pipeline_id_parts, PipelineEntry::bound_pipeline)
        .expect("entry present after lto");
    assert_eq!(after.info.pipeline.as_raw(), 0x202);
    assert!(after.info.dual_src_blend);
    assert_eq!(after.info.color_attachment_limit, 1);
    assert_eq!(CmdManager::active_rendering_rt_len(3, Some(after.info)), 1);
    assert_eq!(
        CmdManager::active_rendering_rt_len(3, Some(after.info)),
        state_desired_count(3, after.info)
    );

    // Exhaustive agreement across all RT counts, pipeline RT counts, and dual-source caps.
    for dual_cap in [0u32, 1] {
        let c = IdentityCaps {
            dual_src_attachments: dual_cap,
            ..Default::default()
        };
        for num_rts in 0..=8u32 {
            for is_dual in [false, true] {
                let mut d = out_desc(num_rts);
                if is_dual {
                    d.blend.render_target[0].src_blend = 2;
                    d.blend.render_target[0].dest_blend = 17;
                }
                let info = make_entry(&d, &c, 0x300, Arc::clone(&destroyed)).binding_info();
                assert_eq!(info.color_attachment_limit, if info.dual_src_blend { 1 } else { 8 });
                for rt_len in 0..=8usize {
                    assert_eq!(
                        CmdManager::active_rendering_rt_len(rt_len, Some(info)),
                        state_desired_count(rt_len, info),
                        "mismatch for dual_cap={dual_cap} num_rts={num_rts} is_dual={is_dual} rt_len={rt_len}"
                    );
                }
            }
        }
    }

    drop(before);
    drop(after);
}

#[test]
fn owned_pipeline_retains_gpl_libs_across_trim_lru_and_lto_and_destroys_linked_first() {
    use vesuvite_gpu_abi::RecordingRetain;

    let destroyed = Arc::new(Mutex::new(Vec::<u64>::new()));
    let mk_lib = |raw: u64| {
        let log = Arc::clone(&destroyed);
        Arc::new(super::GplLib::for_test(
            vk::Pipeline::from_raw(raw),
            false,
            move |p| log.lock().unwrap().push(p.as_raw()),
        ))
    };

    let cache = SingleFlightCache::<u32, Arc<super::GplLib>>::bounded(1);
    let pre = cache.get_or_try_init(1, || Ok::<_, ()>(mk_lib(0x11))).unwrap();
    let frag = cache.get_or_try_init(2, || Ok::<_, ()>(mk_lib(0x22))).unwrap();
    let out = cache.get_or_try_init(3, || Ok::<_, ()>(mk_lib(0x33))).unwrap();

    let log = Arc::clone(&destroyed);
    let linked = Arc::new(OwnedPipeline::for_test_with_libs(
        vk::Pipeline::from_raw(0x100),
        vec![pre, frag, out],
        move |p| log.lock().unwrap().push(p.as_raw()),
    ));

    let table = super::HandleTable::<PipelineEntry>::new();
    let id = table.insert(
        make_pipeline_id,
        PipelineEntry {
            handle: PipelineHandle::Graphics(linked),
            layout: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1: None,
            set2: None,
            is_mesh: true,
            dual_src_blend: false,
            color_attachment_limit: 8,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: None,
            stored: Mutex::new(Vec::new()),
            mono: None,
            lto: AtomicU8::new(LTO_QUEUED),
            binds: AtomicU32::new(0),
            parity: None,
        },
    );

    let (evicted, remaining) = cache.retain_shared_or_pinned();
    assert_eq!((evicted, remaining), (0, 3));

    for key in 10u32..18 {
        let _ = cache.get_or_try_init(key, || Ok::<_, ()>(mk_lib(0x1000 + u64::from(key))));
    }
    assert!(cache.evicted() > 0, "bounded LRU sweep must evict idle keys");
    assert!(cache.hit(&10).is_none(), "oldest idle key must be evicted by LRU sweep");
    assert!(cache.hit(&1).is_some());
    assert!(cache.hit(&2).is_some());
    assert!(cache.hit(&3).is_some());

    let mut retain = RecordingRetain::new();
    let in_flight = table
        .with(id, pipeline_id_parts, PipelineEntry::bound_pipeline)
        .expect("entry present");
    retain.retain(&in_flight.keep_alive);
    let flight = retain.flight_ref();
    retain.reset();
    drop(in_flight);

    assert!(install_lto(&table, id, test_owned(0x200, Arc::clone(&destroyed))).is_ok());

    let _ = cache.retain_shared_or_pinned();
    assert!(cache.hit(&1).is_some());
    assert!(cache.hit(&2).is_some());
    assert!(cache.hit(&3).is_some());
    assert!(!destroyed.lock().unwrap().contains(&0x100));
    assert!(!destroyed.lock().unwrap().contains(&0x11));
    assert!(!destroyed.lock().unwrap().contains(&0x22));
    assert!(!destroyed.lock().unwrap().contains(&0x33));

    drop(flight);
    {
        let log = destroyed.lock().unwrap();
        assert!(log.contains(&0x100));
        assert!(!log.contains(&0x11));
        assert!(!log.contains(&0x22));
        assert!(!log.contains(&0x33));
    }

    let (evicted_after, remaining_after) = cache.retain_shared_or_pinned();
    assert_eq!((evicted_after, remaining_after), (3, 0));
    let log = destroyed.lock().unwrap().clone();
    let linked_pos = log.iter().position(|&r| r == 0x100).expect("linked destroyed");
    for lib_raw in [0x11u64, 0x22, 0x33] {
        let pos = log.iter().position(|&r| r == lib_raw).expect("lib destroyed");
        assert!(linked_pos < pos, "linked pipeline must be destroyed before lib {lib_raw:#x}: {log:?}");
    }
}

#[test]
fn owned_pipeline_destroys_linked_handle_before_last_gpl_lib_on_direct_drop() {
    let destroyed = Arc::new(Mutex::new(Vec::<u64>::new()));
    let mk_lib = |raw: u64| {
        let log = Arc::clone(&destroyed);
        Arc::new(super::GplLib::for_test(
            vk::Pipeline::from_raw(raw),
            false,
            move |p| log.lock().unwrap().push(p.as_raw()),
        ))
    };

    let libs = vec![mk_lib(0xA1), mk_lib(0xA2), mk_lib(0xA3), mk_lib(0xA4)];
    let log = Arc::clone(&destroyed);
    let linked = OwnedPipeline::for_test_with_libs(
        vk::Pipeline::from_raw(0xF00),
        libs,
        move |p| log.lock().unwrap().push(p.as_raw()),
    );
    drop(linked);

    let log = destroyed.lock().unwrap().clone();
    assert_eq!(log.len(), 5);
    assert_eq!(log[0], 0xF00);
    let mut lib_drops = log[1..].to_vec();
    lib_drops.sort_unstable();
    assert_eq!(lib_drops, vec![0xA1, 0xA2, 0xA3, 0xA4]);
}

#[test]
fn compute_pipeline_keep_alive_defers_destroy_across_entry_drop_and_trim() {
    use vesuvite_gpu_abi::RecordingRetain;

    let destroyed = Arc::new(Mutex::new(Vec::<u64>::new()));
    let log = Arc::clone(&destroyed);
    let cache = SingleFlightCache::<u32, Arc<super::GplLib>>::bounded(1);
    let shared = cache
        .get_or_try_init(7, || {
            Ok::<_, ()>(Arc::new(super::GplLib::for_test(
                vk::Pipeline::from_raw(0xC0DE),
                false,
                move |p| log.lock().unwrap().push(p.as_raw()),
            )))
        })
        .unwrap();

    let entry = PipelineEntry {
        handle: PipelineHandle::Compute(shared),
        layout: vk::PipelineLayout::null(),
        bind_point: vk::PipelineBindPoint::COMPUTE,
        set1: None,
        set2: None,
        is_mesh: false,
        dual_src_blend: false,
        color_attachment_limit: 0,
        strip_cut: IndexStripCut::Disabled,
        dyn_state: None,
        stored: Mutex::new(Vec::new()),
        mono: None,
        lto: AtomicU8::new(LTO_INELIGIBLE),
        binds: AtomicU32::new(0),
        parity: None,
    };

    let mut retain = RecordingRetain::new();
    let bound = entry.bound_pipeline();
    retain.retain(&bound.keep_alive);
    let flight = retain.flight_ref();
    retain.reset();
    drop(bound);
    drop(entry);

    let (evicted, remaining) = cache.retain_shared_or_pinned();
    assert_eq!((evicted, remaining), (1, 0));
    assert!(destroyed.lock().unwrap().is_empty());

    drop(flight);
    assert_eq!(*destroyed.lock().unwrap(), vec![0xC0DE]);
}

#[test]
fn restore_failure_counts_vk_pbin_restore_failed() {
    let before = super::faults::PBIN_RESTORE_FAILED.get();
    let nth = super::faults::restore_failed("create test pipeline", &"synthetic restore failure");
    assert!(nth > before);
    assert!(super::faults::PBIN_RESTORE_FAILED.get() > before);
    let rows = vesuvite_core::faults::snapshot_nonzero();
    let row = rows
        .iter()
        .find(|r| r.subsystem == "vk.pbin" && r.name == "restore_failed")
        .expect("vk.pbin restore_failed must be in the nonzero snapshot");
    assert_eq!(row.kind, vesuvite_core::faults::FaultKind::Fault);
    assert!(row.count > before);
}

fn parity_iface(
    model: u32,
    variables: Vec<vesuvite_gpu_abi::parity::InterfaceVariable>,
    primitive_id_write: vesuvite_gpu_abi::parity::PrimitiveIdWriteStatus,
) -> vesuvite_gpu_abi::parity::ProgramInterface {
    let entry_interface_ids = variables
        .iter()
        .filter(|v| v.in_entry_interface)
        .map(|v| v.id)
        .collect();
    vesuvite_gpu_abi::parity::ProgramInterface {
        version: 0x0001_0600,
        execution_model: model,
        entry_function_id: 1,
        entry_name: "main".to_owned(),
        entry_interface_ids,
        capabilities: Vec::new(),
        execution_modes: Vec::new(),
        reachable_functions: vec![1],
        variables,
        push_constants: Vec::new(),
        image_decls: Vec::new(),
        image_uses: Vec::new(),
        primitive_id_write,
    }
}

fn parity_var(
    id: u32,
    storage_class: u32,
    ty: vesuvite_gpu_abi::parity::InterfaceType,
    decorations: vesuvite_gpu_abi::parity::Decorations,
) -> vesuvite_gpu_abi::parity::InterfaceVariable {
    vesuvite_gpu_abi::parity::InterfaceVariable {
        id,
        storage_class,
        ty,
        decorations,
        in_entry_interface: true,
    }
}

fn parity_loc(location: u32, component: Option<u32>) -> vesuvite_gpu_abi::parity::Decorations {
    vesuvite_gpu_abi::parity::Decorations {
        location: Some(location),
        component,
        ..Default::default()
    }
}

fn parity_f32() -> vesuvite_gpu_abi::parity::InterfaceType {
    vesuvite_gpu_abi::parity::InterfaceType::Float { width: 32 }
}

fn parity_vec(
    elem: vesuvite_gpu_abi::parity::InterfaceType,
    count: u32,
) -> vesuvite_gpu_abi::parity::InterfaceType {
    vesuvite_gpu_abi::parity::InterfaceType::Vector {
        elem: Box::new(elem),
        count,
    }
}

fn parity_arr(
    elem: vesuvite_gpu_abi::parity::InterfaceType,
    len: u32,
) -> vesuvite_gpu_abi::parity::InterfaceType {
    vesuvite_gpu_abi::parity::InterfaceType::Array {
        elem: Box::new(elem),
        len: Some(len),
        stride: None,
    }
}

fn parity_mesh_prim_id_spirv(write_prim_id: bool) -> Vec<u8> {
    use vesuvite_gpu_abi::parity::spv;
    let main_w0 = u32::from_le_bytes(*b"main");
    let main_w1 = 0u32;
    let ep = [15, spv::exec_model::MESH_EXT, 10, main_w0, main_w1, 30];
    let mut insts: Vec<&[u32]> = vec![
        &ep,
        &[72, 25, 0, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID],
        &[71, 30, spv::dec::PER_PRIMITIVE_EXT],
        &[19, 1],
        &[33, 2, 1],
        &[21, 4, 32, 0],
        &[43, 4, 22, 0],
        &[43, 4, 23, 1],
        &[30, 25, 4],
        &[28, 26, 25, 23],
        &[32, 27, spv::storage::OUTPUT, 26],
        &[32, 28, spv::storage::OUTPUT, 4],
        &[59, 27, 30, spv::storage::OUTPUT],
        &[54, 1, 10, 0, 2],
        &[248, 11],
    ];
    if write_prim_id {
        insts.push(&[65, 28, 31, 30, 22, 22]);
        insts.push(&[62, 31, 22]);
    }
    insts.push(&[253]);
    insts.push(&[56]);
    spirv_stream(&insts)
}

fn parity_frag_prim_id_spirv() -> Vec<u8> {
    use vesuvite_gpu_abi::parity::spv;
    let main_w0 = u32::from_le_bytes(*b"main");
    let main_w1 = 0u32;
    spirv_stream(&[
        &[15, spv::exec_model::FRAGMENT, 10, main_w0, main_w1, 30],
        &[71, 30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID],
        &[19, 1],
        &[33, 2, 1],
        &[21, 4, 32, 0],
        &[32, 28, spv::storage::INPUT, 4],
        &[59, 28, 30, spv::storage::INPUT],
        &[54, 1, 10, 0, 2],
        &[248, 11],
        &[253],
        &[56],
    ])
}

#[test]
fn parity_linkage_disabled_gate_never_evaluates_closure() {
    use vesuvite_gpu_abi::parity::{ParityGate, TestSink, Validator};

    let gate = ParityGate::with_env("VSV_PARITY_TEST_NEVER_SET_LINKAGE");
    let sink = TestSink::new();
    assert!(!gate.is_enabled());
    gate.run_if_enabled(
        || panic!("counter registration must not run when disabled"),
        || panic!("linkage validation closure must not run when disabled"),
    );
    assert_eq!(
        (
            sink.witness(Validator::Linkage),
            sink.fault_count(Validator::Linkage),
        ),
        (0, 0)
    );
    assert_eq!(sink.incomplete_count(Validator::Linkage), 0);
}

#[test]
fn parity_linkage_valid_vs_ms_gs_fixtures_pass_cleanly() {
    use super::api::linkage::{select_last_pre_rast_stage, validate_stage_linkage};
    use vesuvite_gpu_abi::parity::{
        CreationPath, Decorations, InterfaceType, LinkCaps, Member, PrimitiveIdWriteStatus,
        TestSink, Validator, reflect_spirv_bytes, spv,
    };

    let caps_default = LinkCaps::default();
    let caps_m4 = LinkCaps {
        maintenance4: true,
        independent_interpolation: false,
    };

    let vs_packed = parity_iface(
        spv::exec_model::VERTEX,
        vec![
            parity_var(10, spv::storage::OUTPUT, parity_vec(parity_f32(), 2), parity_loc(0, None)),
            parity_var(11, spv::storage::OUTPUT, parity_vec(parity_f32(), 2), parity_loc(0, Some(2))),
            parity_var(12, spv::storage::OUTPUT, parity_vec(parity_f32(), 4), parity_loc(1, None)),
        ],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let ps_packed = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![
            parity_var(20, spv::storage::INPUT, parity_vec(parity_f32(), 2), parity_loc(0, Some(0))),
            parity_var(21, spv::storage::INPUT, parity_vec(parity_f32(), 2), parity_loc(0, Some(2))),
            parity_var(
                22,
                spv::storage::INPUT,
                parity_vec(parity_f32(), 4),
                Decorations {
                    builtin: Some(15),
                    ..Default::default()
                },
            ),
            parity_var(
                23,
                spv::storage::INPUT,
                InterfaceType::Int { width: 32, signed: false },
                Decorations {
                    builtin: Some(spv::builtin::PRIMITIVE_ID),
                    ..Default::default()
                },
            ),
        ],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let sink = TestSink::new();
    validate_stage_linkage(
        &vs_packed,
        spv::exec_model::VERTEX,
        &ps_packed,
        CreationPath::GraphicsLibraries,
        caps_default,
        &sink,
    );
    assert!(sink.witness(Validator::Linkage) > 0);
    assert_eq!(sink.fault_count(Validator::Linkage), 0);
    assert_eq!(sink.incomplete_count(Validator::Linkage), 0);

    let ms_iface = parity_iface(
        spv::exec_model::MESH_EXT,
        vec![
            parity_var(10, spv::storage::OUTPUT, parity_arr(parity_vec(parity_f32(), 4), 64), parity_loc(0, None)),
            parity_var(
                11,
                spv::storage::OUTPUT,
                parity_arr(InterfaceType::Int { width: 32, signed: false }, 64),
                Decorations {
                    location: Some(1),
                    per_primitive: true,
                    flat: true,
                    ..Default::default()
                },
            ),
            parity_var(
                12,
                spv::storage::OUTPUT,
                parity_arr(
                    InterfaceType::Struct {
                        members: vec![
                            Member {
                                index: 0,
                                ty: parity_vec(parity_f32(), 4),
                                decorations: Decorations {
                                    builtin: Some(spv::builtin::POSITION),
                                    ..Default::default()
                                },
                            },
                            Member {
                                index: 1,
                                ty: parity_vec(parity_f32(), 2),
                                decorations: parity_loc(2, None),
                            },
                        ],
                    },
                    64,
                ),
                Decorations::default(),
            ),
        ],
        PrimitiveIdWriteStatus::ProvenWritten,
    );
    let ps_from_ms = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![
            parity_var(20, spv::storage::INPUT, parity_vec(parity_f32(), 4), parity_loc(0, None)),
            parity_var(
                21,
                spv::storage::INPUT,
                InterfaceType::Int { width: 32, signed: false },
                Decorations {
                    location: Some(1),
                    per_primitive: true,
                    flat: true,
                    ..Default::default()
                },
            ),
            parity_var(22, spv::storage::INPUT, parity_vec(parity_f32(), 2), parity_loc(2, None)),
            parity_var(
                23,
                spv::storage::INPUT,
                InterfaceType::Int { width: 32, signed: false },
                Decorations {
                    builtin: Some(spv::builtin::PRIMITIVE_ID),
                    ..Default::default()
                },
            ),
        ],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let sink = TestSink::new();
    validate_stage_linkage(
        &ms_iface,
        spv::exec_model::MESH_EXT,
        &ps_from_ms,
        CreationPath::GraphicsLibraries,
        caps_default,
        &sink,
    );
    assert!(sink.witness(Validator::Linkage) > 0);
    assert_eq!(sink.fault_count(Validator::Linkage), 0);

    let ps_per_vertex = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(
            20,
            spv::storage::INPUT,
            parity_arr(parity_vec(parity_f32(), 4), 3),
            Decorations {
                location: Some(1),
                per_vertex: true,
                ..Default::default()
            },
        )],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let sink = TestSink::new();
    validate_stage_linkage(
        &vs_packed,
        spv::exec_model::VERTEX,
        &ps_per_vertex,
        CreationPath::Monolithic,
        caps_default,
        &sink,
    );
    assert!(sink.witness(Validator::Linkage) > 0);
    assert_eq!(sink.fault_count(Validator::Linkage), 0);

    let ps_narrower = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_vec(parity_f32(), 2), parity_loc(1, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let sink = TestSink::new();
    validate_stage_linkage(
        &vs_packed,
        spv::exec_model::VERTEX,
        &ps_narrower,
        CreationPath::GraphicsLibraries,
        caps_m4,
        &sink,
    );
    assert!(sink.witness(Validator::Linkage) > 0);
    assert_eq!(sink.fault_count(Validator::Linkage), 0);

    let ms_spv = parity_mesh_prim_id_spirv(true);
    let ps_spv = parity_frag_prim_id_spirv();
    let ms_reflected = reflect_spirv_bytes(&ms_spv, spv::exec_model::MESH_EXT, Some("main")).unwrap();
    let ps_reflected = reflect_spirv_bytes(&ps_spv, spv::exec_model::FRAGMENT, Some("main")).unwrap();
    let sink = TestSink::new();
    validate_stage_linkage(
        &ms_reflected,
        spv::exec_model::MESH_EXT,
        &ps_reflected,
        CreationPath::GraphicsLibraries,
        caps_default,
        &sink,
    );
    assert!(sink.witness(Validator::Linkage) > 0);
    assert_eq!(sink.fault_count(Validator::Linkage), 0);

    let gs_prim = parity_iface(
        spv::exec_model::GEOMETRY,
        vec![parity_var(10, spv::storage::OUTPUT, parity_vec(parity_f32(), 4), parity_loc(0, None))],
        PrimitiveIdWriteStatus::ProvenWritten,
    );
    let sink = TestSink::new();
    validate_stage_linkage(
        &gs_prim,
        spv::exec_model::GEOMETRY,
        &ps_reflected,
        CreationPath::Monolithic,
        caps_default,
        &sink,
    );
    assert!(sink.witness(Validator::Linkage) > 0);
    assert_eq!(sink.fault_count(Validator::Linkage), 0);

    let stages = vec![
        (spv::exec_model::VERTEX, Arc::new(vs_packed)),
        (spv::exec_model::GEOMETRY, Arc::new(gs_prim)),
    ];
    let (chosen_model, _) = select_last_pre_rast_stage(&stages).expect("pre-rast stage");
    assert_eq!(chosen_model, spv::exec_model::GEOMETRY);
}

#[test]
fn parity_linkage_injected_violations_and_path_rules_fault_or_incomplete() {
    use super::api::linkage::{reflect_graphics_stages, validate_stage_linkage};
    use vesuvite_gpu_abi::parity::{
        CreationPath, Decorations, IncompleteReason, InterfaceType, LinkCaps, Member,
        PrimitiveIdWriteStatus, RowStatus, TestSink, Validator, reflect_spirv_bytes, spv,
    };

    let caps_off = LinkCaps::default();
    let caps_m4 = LinkCaps {
        maintenance4: true,
        independent_interpolation: false,
    };
    let caps_indep = LinkCaps {
        maintenance4: false,
        independent_interpolation: true,
    };

    let assert_fault = |prod: &vesuvite_gpu_abi::parity::ProgramInterface,
                        model: u32,
                        cons: &vesuvite_gpu_abi::parity::ProgramInterface,
                        path: CreationPath,
                        caps: LinkCaps,
                        expected_code: &str| {
        let sink = TestSink::new();
        validate_stage_linkage(prod, model, cons, path, caps, &sink);
        assert!(sink.witness(Validator::Linkage) > 0, "witness missing for {expected_code}");
        assert!(sink.fault_count(Validator::Linkage) > 0, "fault missing for {expected_code}");
        let faults = sink.faults(Validator::Linkage);
        assert!(
            faults.iter().any(|(code, _)| *code == expected_code),
            "expected {expected_code}, got {faults:?}"
        );
    };

    let vs_loc0 = parity_iface(
        spv::exec_model::VERTEX,
        vec![parity_var(10, spv::storage::OUTPUT, parity_vec(parity_f32(), 4), parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let ps_loc1 = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_vec(parity_f32(), 4), parity_loc(1, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_loc0, spv::exec_model::VERTEX, &ps_loc1, CreationPath::Monolithic, caps_off, "missing_location");

    let vs_comp0 = parity_iface(
        spv::exec_model::VERTEX,
        vec![parity_var(10, spv::storage::OUTPUT, parity_vec(parity_f32(), 2), parity_loc(0, Some(0)))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let ps_comp2 = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_vec(parity_f32(), 2), parity_loc(0, Some(2)))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_comp0, spv::exec_model::VERTEX, &ps_comp2, CreationPath::Monolithic, caps_off, "component_mismatch");

    let vs_vec3 = parity_iface(
        spv::exec_model::VERTEX,
        vec![parity_var(10, spv::storage::OUTPUT, parity_vec(parity_f32(), 3), parity_loc(0, Some(0)))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let ps_overlap = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_f32(), parity_loc(0, Some(2)))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_vec3, spv::exec_model::VERTEX, &ps_overlap, CreationPath::Monolithic, caps_off, "component_overlap");

    let ps_f16 = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_vec(InterfaceType::Float { width: 16 }, 4), parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_loc0, spv::exec_model::VERTEX, &ps_f16, CreationPath::Monolithic, caps_off, "type_mismatch");

    let vs_i32 = parity_iface(
        spv::exec_model::VERTEX,
        vec![parity_var(10, spv::storage::OUTPUT, InterfaceType::Int { width: 32, signed: true }, parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let ps_u32 = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, InterfaceType::Int { width: 32, signed: false }, parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_i32, spv::exec_model::VERTEX, &ps_u32, CreationPath::Monolithic, caps_off, "type_mismatch");

    let vs_struct = parity_iface(
        spv::exec_model::VERTEX,
        vec![parity_var(
            10,
            spv::storage::OUTPUT,
            InterfaceType::Struct {
                members: vec![
                    Member { index: 0, ty: parity_f32(), decorations: Decorations::default() },
                    Member { index: 1, ty: parity_vec(parity_f32(), 2), decorations: Decorations::default() },
                ],
            },
            parity_loc(0, None),
        )],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let ps_struct_bad = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(
            20,
            spv::storage::INPUT,
            InterfaceType::Struct {
                members: vec![
                    Member { index: 0, ty: parity_f32(), decorations: Decorations::default() },
                    Member { index: 1, ty: parity_vec(parity_f32(), 3), decorations: Decorations::default() },
                ],
            },
            parity_loc(0, None),
        )],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_struct, spv::exec_model::VERTEX, &ps_struct_bad, CreationPath::Monolithic, caps_off, "type_mismatch");

    let ms_nested_arr = parity_iface(
        spv::exec_model::MESH_EXT,
        vec![parity_var(10, spv::storage::OUTPUT, parity_arr(parity_arr(parity_vec(parity_f32(), 4), 2), 64), parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotWritten,
    );
    let ps_vec4 = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_vec(parity_f32(), 4), parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&ms_nested_arr, spv::exec_model::MESH_EXT, &ps_vec4, CreationPath::Monolithic, caps_m4, "type_mismatch");

    let ps_bad_pv = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(
            20,
            spv::storage::INPUT,
            parity_arr(parity_vec(parity_f32(), 4), 4),
            Decorations {
                location: Some(0),
                per_vertex: true,
                ..Default::default()
            },
        )],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_loc0, spv::exec_model::VERTEX, &ps_bad_pv, CreationPath::Monolithic, caps_off, "invalid_per_vertex_array");

    let ms_per_prim = parity_iface(
        spv::exec_model::MESH_EXT,
        vec![parity_var(
            10,
            spv::storage::OUTPUT,
            parity_arr(parity_vec(parity_f32(), 4), 64),
            Decorations {
                location: Some(0),
                per_primitive: true,
                ..Default::default()
            },
        )],
        PrimitiveIdWriteStatus::NotWritten,
    );
    assert_fault(&ms_per_prim, spv::exec_model::MESH_EXT, &ps_vec4, CreationPath::Monolithic, caps_off, "per_primitive_mismatch");

    let ps_flat = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(
            20,
            spv::storage::INPUT,
            parity_vec(parity_f32(), 4),
            Decorations {
                location: Some(0),
                flat: true,
                ..Default::default()
            },
        )],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_loc0, spv::exec_model::VERTEX, &ps_flat, CreationPath::GraphicsLibraries, caps_off, "interpolation_mismatch");

    for (path, caps) in [
        (CreationPath::MonolithicRestore, caps_off),
        (CreationPath::Monolithic, caps_off),
        (CreationPath::GraphicsLibraries, caps_indep),
    ] {
        let sink = TestSink::new();
        validate_stage_linkage(&vs_loc0, spv::exec_model::VERTEX, &ps_flat, path, caps, &sink);
        assert_eq!(sink.witness(Validator::Linkage), 1);
        assert_eq!(sink.fault_count(Validator::Linkage), 0, "expected pass on path={path:?} caps={caps:?}");
    }

    let ps_vec2 = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_vec(parity_f32(), 2), parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_loc0, spv::exec_model::VERTEX, &ps_vec2, CreationPath::GraphicsLibraries, caps_off, "type_mismatch");

    let ps_scalar = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, parity_f32(), parity_loc(0, None))],
        PrimitiveIdWriteStatus::NotRequired,
    );
    assert_fault(&vs_loc0, spv::exec_model::VERTEX, &ps_scalar, CreationPath::GraphicsLibraries, caps_m4, "type_mismatch");

    let ms_no_prim = reflect_spirv_bytes(&parity_mesh_prim_id_spirv(false), spv::exec_model::MESH_EXT, Some("main")).unwrap();
    let ps_prim = reflect_spirv_bytes(&parity_frag_prim_id_spirv(), spv::exec_model::FRAGMENT, Some("main")).unwrap();
    assert_fault(&ms_no_prim, spv::exec_model::MESH_EXT, &ps_prim, CreationPath::GraphicsLibraries, caps_off, "primitive_id_not_written");

    let ms_unprovable = parity_iface(
        spv::exec_model::MESH_EXT,
        Vec::new(),
        PrimitiveIdWriteStatus::Unprovable,
    );
    let sink = TestSink::new();
    validate_stage_linkage(
        &ms_unprovable,
        spv::exec_model::MESH_EXT,
        &ps_prim,
        CreationPath::GraphicsLibraries,
        caps_off,
        &sink,
    );
    assert_eq!(sink.witness(Validator::Linkage), 1);
    assert_eq!(sink.fault_count(Validator::Linkage), 0);
    assert_eq!(sink.incomplete_count(Validator::Linkage), 1);
    assert_eq!(sink.incompletes(Validator::Linkage)[0].0, IncompleteReason::UnprovableWrite);
    assert_eq!(sink.report().row(Validator::Linkage).unwrap().status, RowStatus::Incomplete);

    let mut bad_desc = base_desc();
    bad_desc.vs = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Vertex,
        Arc::from([0u8, 1, 2, 3].as_slice()),
        0x1,
        None,
    ));
    bad_desc.ps = Some(ShaderBytecode::new(
        ShaderTarget::Spirv,
        ShaderStage::Pixel,
        Arc::from(parity_frag_prim_id_spirv()),
        0x2,
        None,
    ));
    let sink = TestSink::new();
    let (_, malformed) = reflect_graphics_stages(&bad_desc, false, &sink);
    assert!(malformed);
    assert_eq!(sink.incomplete_count(Validator::Linkage), 1);
    assert_eq!(sink.incompletes(Validator::Linkage)[0].0, IncompleteReason::MalformedSpirv);
}

fn observe_pso_from_desc(
    desc: &GraphicsPipelineDesc,
    caps: IdentityCaps,
) -> super::ObservedGraphicsState {
    let frag_id = FragOutId::of(desc, &caps);
    let blend_atts = build_blend_attachments(&frag_id.blend);
    let blend_ci = build_color_blend_state(&frag_id.blend, &blend_atts);
    let mask = [frag_id.ms.mask];
    let ms_ci = build_multisample(&frag_id.ms, &mask);
    let frag_out = Arc::new(super::ObservedFragmentOutput::from_vk_states(
        &blend_ci,
        &blend_atts,
        &ms_ci,
    ));
    let dyn_state = DynamicGraphicsState::from_desc(desc, caps.depth_bounds, Eds3Caps::default());
    super::ObservedGraphicsState::from_dynamic(Some(frag_out), Some(&dyn_state), desc.topology_type)
}

#[test]
fn parity_pso_disabled_gate_never_evaluates_closure() {
    use vesuvite_gpu_abi::parity::{ParityGate, TestSink, Validator};

    let gate = ParityGate::with_env("VSV_PARITY_TEST_NEVER_SET_PSO");
    let sink = TestSink::new();
    assert!(!gate.is_enabled());
    gate.run_if_enabled(
        || panic!("counter registration must not run when disabled"),
        || panic!("pso validation closure must not run when disabled"),
    );
    assert_eq!(
        (
            sink.witness(Validator::Pso),
            sink.fault_count(Validator::Pso),
        ),
        (0, 0)
    );
}

#[test]
fn parity_pso_valid_fixtures_pass_cleanly() {
    use super::helpers::validate_pso_state;
    use vesuvite_gpu_abi::DepthStencilOpDesc;
    use vesuvite_gpu_abi::parity::{TestSink, Validator};

    let caps_full = IdentityCaps {
        dual_src_attachments: 1,
        depth_bounds: true,
        ..Default::default()
    };

    let mut indep = out_desc(3);
    indep.blend.independent_blend_enable = 1;
    indep.blend.render_target[0] = RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 5,
        dest_blend: 6,
        blend_op: 1,
        src_blend_alpha: 2,
        dest_blend_alpha: 1,
        blend_op_alpha: 4,
        render_target_write_mask: 0xF,
        ..Default::default()
    };
    indep.blend.render_target[1] = RenderTargetBlendDesc {
        blend_enable: 0,
        render_target_write_mask: 0x5,
        ..Default::default()
    };
    indep.blend.render_target[2] = RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 14,
        dest_blend: 15,
        blend_op: 3,
        src_blend_alpha: 20,
        dest_blend_alpha: 21,
        blend_op_alpha: 5,
        render_target_write_mask: 0x7,
        ..Default::default()
    };
    let sink = TestSink::new();
    validate_pso_state(&indep, &observe_pso_from_desc(&indep, caps_full), caps_full, &sink);
    assert_eq!((sink.witness(Validator::Pso), sink.fault_count(Validator::Pso)), (1, 0));

    let mut dual = out_desc(2);
    dual.blend.render_target[0] = RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 2,
        dest_blend: 17,
        blend_op: 1,
        src_blend_alpha: 2,
        dest_blend_alpha: 19,
        blend_op_alpha: 2,
        render_target_write_mask: 0xF,
        ..Default::default()
    };
    for caps in [caps_full, IdentityCaps::default()] {
        let sink = TestSink::new();
        validate_pso_state(&dual, &observe_pso_from_desc(&dual, caps), caps, &sink);
        assert_eq!((sink.witness(Validator::Pso), sink.fault_count(Validator::Pso)), (1, 0));
    }

    let mut full = out_desc(1);
    full.blend.alpha_to_coverage_enable = 1;
    full.sample_desc.count = 4;
    full.rasterizer.cull_mode = 2;
    full.rasterizer.front_counter_clockwise = 1;
    full.depth_stencil.depth_bounds_test_enable = 1;
    full.depth_stencil.base.depth_enable = 1;
    full.depth_stencil.base.depth_write_mask = 1;
    full.depth_stencil.base.depth_func = 4;
    full.depth_stencil.base.stencil_enable = 1;
    full.depth_stencil.base.stencil_read_mask = 0x3F;
    full.depth_stencil.base.stencil_write_mask = 0x0F;
    full.depth_stencil.base.front_face = DepthStencilOpDesc {
        stencil_fail_op: 1,
        stencil_depth_fail_op: 2,
        stencil_pass_op: 3,
        stencil_func: 3,
    };
    full.depth_stencil.base.back_face = DepthStencilOpDesc {
        stencil_fail_op: 4,
        stencil_depth_fail_op: 5,
        stencil_pass_op: 7,
        stencil_func: 6,
    };
    let sink = TestSink::new();
    validate_pso_state(&full, &observe_pso_from_desc(&full, caps_full), caps_full, &sink);
    assert_eq!((sink.witness(Validator::Pso), sink.fault_count(Validator::Pso)), (1, 0));

    let caps_no_bounds = IdentityCaps {
        depth_bounds: false,
        ..caps_full
    };
    let obs_no_bounds = observe_pso_from_desc(&full, caps_no_bounds);
    assert!(!obs_no_bounds.depth_bounds_test_enable);
    let sink = TestSink::new();
    validate_pso_state(&full, &obs_no_bounds, caps_no_bounds, &sink);
    assert_eq!((sink.witness(Validator::Pso), sink.fault_count(Validator::Pso)), (1, 0));
}

#[test]
fn parity_pso_injected_violations_detect_each_field_independently() {
    use super::helpers::validate_pso_state;
    use vesuvite_gpu_abi::DepthStencilOpDesc;
    use vesuvite_gpu_abi::parity::{TestSink, Validator};

    let caps = IdentityCaps {
        dual_src_attachments: 1,
        depth_bounds: true,
        ..Default::default()
    };
    let mut desc = out_desc(1);
    desc.blend.alpha_to_coverage_enable = 1;
    desc.sample_desc.count = 4;
    desc.rasterizer.cull_mode = 3;
    desc.rasterizer.front_counter_clockwise = 1;
    desc.depth_stencil.depth_bounds_test_enable = 1;
    desc.depth_stencil.base.depth_enable = 1;
    desc.depth_stencil.base.depth_write_mask = 1;
    desc.depth_stencil.base.depth_func = 2;
    desc.depth_stencil.base.stencil_enable = 1;
    desc.depth_stencil.base.stencil_read_mask = 0xAA;
    desc.depth_stencil.base.stencil_write_mask = 0x55;
    desc.depth_stencil.base.front_face = DepthStencilOpDesc {
        stencil_fail_op: 1,
        stencil_depth_fail_op: 3,
        stencil_pass_op: 4,
        stencil_func: 3,
    };
    desc.depth_stencil.base.back_face = DepthStencilOpDesc {
        stencil_fail_op: 2,
        stencil_depth_fail_op: 6,
        stencil_pass_op: 8,
        stencil_func: 7,
    };
    let clean = observe_pso_from_desc(&desc, caps);

    let check_mutation = |expected_code: &str, mutate: fn(&mut super::ObservedGraphicsState)| {
        let mut obs = clean.clone();
        mutate(&mut obs);
        let sink = TestSink::new();
        validate_pso_state(&desc, &obs, caps, &sink);
        assert_eq!(sink.witness(Validator::Pso), 1, "witness missing for {expected_code}");
        assert!(sink.fault_count(Validator::Pso) > 0, "fault missing for {expected_code}");
        let faults = sink.faults(Validator::Pso);
        assert!(
            faults.iter().any(|(c, _)| *c == expected_code),
            "expected {expected_code}, got {faults:?}"
        );
    };

    check_mutation("blend_factor_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).attachments[0].src_color_blend_factor =
            vk::BlendFactor::ZERO;
    });
    check_mutation("blend_factor_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).attachments[0].dst_alpha_blend_factor =
            vk::BlendFactor::SRC_ALPHA;
    });
    check_mutation("blend_op_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).attachments[0].color_blend_op =
            vk::BlendOp::MAX;
    });
    check_mutation("blend_op_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).attachments[0].alpha_blend_op =
            vk::BlendOp::SUBTRACT;
    });
    check_mutation("color_write_mask_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).attachments[0].color_write_mask =
            vk::ColorComponentFlags::R;
    });
    check_mutation("blend_enable_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).attachments[0].blend_enable = false;
    });
    check_mutation("rt_attachment_count_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).attachments.clear();
    });
    check_mutation("depth_test_mismatch", |o| o.depth_test_enable = false);
    check_mutation("depth_write_mismatch", |o| o.depth_write_enable = false);
    check_mutation("depth_compare_mismatch", |o| o.depth_compare_op = vk::CompareOp::GREATER);
    check_mutation("depth_bounds_mismatch", |o| o.depth_bounds_test_enable = false);
    check_mutation("stencil_test_mismatch", |o| o.stencil_test_enable = false);
    check_mutation("stencil_front_op_mismatch", |o| o.stencil_front.pass_op = vk::StencilOp::ZERO);
    check_mutation("stencil_back_op_mismatch", |o| o.stencil_back.compare_op = vk::CompareOp::NEVER);
    check_mutation("stencil_mask_mismatch", |o| o.stencil_compare_mask = 0xFF);
    check_mutation("stencil_mask_mismatch", |o| o.stencil_write_mask = 0xFF);
    check_mutation("cull_mode_mismatch", |o| o.cull_mode = vk::CullModeFlags::FRONT);
    check_mutation("cull_mode_mismatch", |o| o.cull_mode = vk::CullModeFlags::FRONT_AND_BACK);
    check_mutation("front_face_mismatch", |o| o.front_face = vk::FrontFace::CLOCKWISE);
    check_mutation("alpha_to_coverage_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).alpha_to_coverage_enable = false;
    });
    check_mutation("sample_count_mismatch", |o| {
        Arc::make_mut(o.fragment_output.as_mut().unwrap()).rasterization_samples =
            vk::SampleCountFlags::TYPE_1;
    });
    check_mutation("missing_fragment_output", |o| o.fragment_output = None);
    check_mutation("missing_dynamic_state", |o| o.dynamic_state_present = false);
}

#[test]
fn parity_gpl_evict_rebuild_same_key_keeps_observed_value() {
    use super::helpers::validate_pso_state;
    use vesuvite_gpu_abi::parity::{TestSink, Validator};
    use std::sync::Barrier;

    let caps = IdentityCaps::default();
    let desc_a = out_desc(1);
    let mut desc_b = out_desc(2);
    desc_b.blend.alpha_to_coverage_enable = 1;
    let key_a = FragOutId::of(&desc_a, &caps);
    let key_b = FragOutId::of(&desc_b, &caps);
    assert_ne!(key_a, key_b);

    let make_obs = |src: vk::BlendFactor,
                    dst: vk::BlendFactor,
                    samples: vk::SampleCountFlags,
                    a2c: bool| {
        let atts = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(src)
            .dst_color_blend_factor(dst)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend_ci = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
        let ms_ci = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples)
            .alpha_to_coverage_enable(a2c);
        Arc::new(super::ObservedFragmentOutput::from_vk_states(
            &blend_ci,
            &atts,
            &ms_ci,
        ))
    };

    let obs_v1 = make_obs(
        vk::BlendFactor::SRC_ALPHA,
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        vk::SampleCountFlags::TYPE_1,
        false,
    );
    let obs_v2 = make_obs(
        vk::BlendFactor::ONE,
        vk::BlendFactor::ZERO,
        vk::SampleCountFlags::TYPE_4,
        true,
    );
    let obs_v3 = make_obs(
        vk::BlendFactor::DST_COLOR,
        vk::BlendFactor::ONE_MINUS_DST_COLOR,
        vk::SampleCountFlags::TYPE_2,
        false,
    );

    let destroyed = Arc::new(Mutex::new(Vec::<u64>::new()));
    let mk_lib = |raw: u64, obs: Arc<super::ObservedFragmentOutput>| {
        let log = Arc::clone(&destroyed);
        Arc::new(
            super::GplLib::for_test(vk::Pipeline::from_raw(raw), false, move |p| {
                log.lock().unwrap().push(p.as_raw());
            })
            .with_observed_output(Some(obs)),
        )
    };

    let cache = Arc::new(SingleFlightCache::<FragOutId, Arc<super::GplLib>>::bounded(1));

    // Step (a): normal eviction checks Arc::strong_count == 1 and preserves a held GplLib.
    let held_v1 = cache
        .get_or_try_init(key_a, || Ok::<_, ()>(mk_lib(0x101, Arc::clone(&obs_v1))))
        .unwrap();
    let _idle_b = cache
        .get_or_try_init(key_b, || Ok::<_, ()>(mk_lib(0x201, Arc::clone(&obs_v1))))
        .unwrap();
    drop(_idle_b);
    assert_eq!(Arc::strong_count(&held_v1), 2);
    let (evicted, remaining) = cache.retain_shared_or_pinned();
    assert_eq!((evicted, remaining), (1, 1));
    assert!(destroyed.lock().unwrap().contains(&0x201));
    assert!(!destroyed.lock().unwrap().contains(&0x101));
    let hit_v1 = cache.hit(&key_a).expect("held lib must remain resident");
    assert!(Arc::ptr_eq(&hit_v1, &held_v1));
    assert_eq!(hit_v1.observed_output.as_deref(), Some(&*obs_v1));
    drop(hit_v1);

    // Step (b): drop hold, evict cleanly, rebuild under the same FragOutId key with new observed values.
    drop(held_v1);
    let (evicted, remaining) = cache.retain_shared_or_pinned();
    assert_eq!((evicted, remaining), (1, 0));
    assert!(destroyed.lock().unwrap().contains(&0x101));
    let rebuilt_v2 = cache
        .get_or_try_init(key_a, || Ok::<_, ()>(mk_lib(0x102, Arc::clone(&obs_v2))))
        .unwrap();
    assert_eq!(cache.rebuilt(), 1);
    assert_eq!(rebuilt_v2.observed_output.as_deref(), Some(&*obs_v2));
    assert_ne!(rebuilt_v2.observed_output.as_deref(), Some(&*obs_v1));
    let consumer_v2 = cache
        .get_or_try_init(key_a, || -> Result<_, ()> {
            panic!("same key must hit rebuilt v2")
        })
        .unwrap();
    assert!(Arc::ptr_eq(&consumer_v2, &rebuilt_v2));
    assert_eq!(consumer_v2.observed_output.as_deref(), Some(&*obs_v2));
    drop(consumer_v2);

    // Step (c): clear_shared while holding v2 lets old and newly rebuilt Arcs coexist concurrently.
    let start = Arc::new(Barrier::new(2));
    let reader_v2 = Arc::clone(&rebuilt_v2);
    let obs_v2_expected = Arc::clone(&obs_v2);
    let start_bg = Arc::clone(&start);
    let reader = std::thread::spawn(move || {
        start_bg.wait();
        assert_eq!(reader_v2.pipeline().as_raw(), 0x102);
        assert_eq!(reader_v2.observed_output.as_deref(), Some(&*obs_v2_expected));
        reader_v2
    });
    cache.clear_shared();
    assert_eq!(cache.len(), 0);
    assert!(!destroyed.lock().unwrap().contains(&0x102));
    let rebuilt_v3 = cache
        .get_or_try_init(key_a, || Ok::<_, ()>(mk_lib(0x103, Arc::clone(&obs_v3))))
        .unwrap();
    start.wait();
    let returned_v2 = reader.join().unwrap();

    assert!(!Arc::ptr_eq(&rebuilt_v2, &rebuilt_v3));
    assert_eq!(rebuilt_v2.observed_output.as_deref(), Some(&*obs_v2));
    assert_eq!(rebuilt_v3.observed_output.as_deref(), Some(&*obs_v3));

    let dyn_a = DynamicGraphicsState::from_desc(&desc_a, caps.depth_bounds, Eds3Caps::default());
    let sink_v2 = TestSink::new();
    let state_v2 = super::ObservedGraphicsState::from_dynamic(
        rebuilt_v2.observed_output.clone(),
        Some(&dyn_a),
        desc_a.topology_type,
    );
    validate_pso_state(&desc_a, &state_v2, caps, &sink_v2);
    assert!(sink_v2.fault_count(Validator::Pso) > 0);
    assert!(sink_v2.faults(Validator::Pso).iter().any(|(c, _)| *c == "alpha_to_coverage_mismatch"));

    let sink_v3 = TestSink::new();
    let state_v3 = super::ObservedGraphicsState::from_dynamic(
        rebuilt_v3.observed_output.clone(),
        Some(&dyn_a),
        desc_a.topology_type,
    );
    validate_pso_state(&desc_a, &state_v3, caps, &sink_v3);
    assert!(sink_v3.fault_count(Validator::Pso) > 0);
    assert!(sink_v3.faults(Validator::Pso).iter().any(|(c, _)| *c == "sample_count_mismatch"));
    assert!(!sink_v3.faults(Validator::Pso).iter().any(|(c, _)| *c == "alpha_to_coverage_mismatch"));

    drop(returned_v2);
    drop(rebuilt_v2);
    assert!(destroyed.lock().unwrap().contains(&0x102));
    assert!(!destroyed.lock().unwrap().contains(&0x103));
    cache.clear_shared();
    drop(rebuilt_v3);
    assert!(destroyed.lock().unwrap().contains(&0x103));
}

#[test]
fn parity_linkage_member_per_vertex_not_unwrapped_and_lto_updates_parity() {
    use super::api::linkage::validate_stage_linkage;
    use vesuvite_gpu_abi::parity::{
        CreationPath, Decorations, InterfaceType, LinkCaps, Member, PrimitiveIdWriteStatus,
        TestSink, Validator, spv,
    };

    let vs_struct = InterfaceType::Struct {
        members: vec![Member {
            index: 0,
            ty: parity_f32(),
            decorations: Decorations {
                location: Some(0),
                ..Default::default()
            },
        }],
    };
    let ps_struct_per_vertex_member = InterfaceType::Struct {
        members: vec![Member {
            index: 0,
            ty: parity_arr(parity_f32(), 3),
            decorations: Decorations {
                location: Some(0),
                per_vertex: true,
                ..Default::default()
            },
        }],
    };
    let vs = parity_iface(
        spv::exec_model::VERTEX,
        vec![parity_var(10, spv::storage::OUTPUT, vs_struct, Decorations {
            block: true,
            ..Default::default()
        })],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let ps = parity_iface(
        spv::exec_model::FRAGMENT,
        vec![parity_var(20, spv::storage::INPUT, ps_struct_per_vertex_member, Decorations {
            block: true,
            ..Default::default()
        })],
        PrimitiveIdWriteStatus::NotRequired,
    );
    let sink = TestSink::new();
    validate_stage_linkage(
        &vs,
        spv::exec_model::VERTEX,
        &ps,
        CreationPath::Monolithic,
        LinkCaps::default(),
        &sink,
    );
    assert!(
        sink.faults(Validator::Linkage).iter().any(|(c, _)| *c == "type_mismatch"),
        "member-level PerVertexKHR array must not be unwrapped to match a scalar member"
    );

    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let desc = out_desc(1);
    let caps = IdentityCaps::default();
    let dyn_state = DynamicGraphicsState::from_desc(&desc, caps.depth_bounds, Eds3Caps::default());
    let gpl_parity = Arc::new(super::ObservedPipelineParity {
        creation_path: CreationPath::GraphicsLibraries,
        stages: Vec::new(),
        observed_graphics: None,
        static_samplers: Vec::new(),
    });
    let mut entry = lto_entry(0xA0, LTO_QUEUED);
    entry.dyn_state = Some(dyn_state);
    entry.parity = Some(gpl_parity);
    let id = table.insert(make_pipeline_id, entry);

    let pre_lto_bound = table
        .with(id, pipeline_id_parts, |e| e.bound_pipeline())
        .expect("pre-LTO bound pipeline");
    assert_eq!(pre_lto_bound.info.pipeline.as_raw(), 0xA0);
    assert_eq!(
        pre_lto_bound.parity.as_ref().map(|p| p.creation_path),
        Some(CreationPath::GraphicsLibraries)
    );

    let queue = UpgradeQueue::new();
    let src = Arc::new(MonoSource { desc: desc.clone(), key: content_key(55) });
    assert_eq!(queue.try_enqueue(id, src, vk::PipelineLayout::null()), EnqueueOutcome::Queued);
    let (key, _, _) = queue.try_pop().expect("queued job");
    let mono_out = observe_pso_from_desc(&desc, caps).fragment_output.expect("fragment output");
    queue.finish_flight(
        key,
        &table,
        &stats,
        Ok(super::lto::LtoCompiled {
            pipe: Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(0xB0), |_| {})),
            observed_output: Some(Arc::clone(&mono_out)),
            caps,
        }),
    );
    assert_eq!(pre_lto_bound.info.pipeline.as_raw(), 0xA0);
    assert_eq!(
        pre_lto_bound.parity.as_ref().map(|p| p.creation_path),
        Some(CreationPath::GraphicsLibraries)
    );
    let post_lto_bound = table
        .with(id, pipeline_id_parts, |e| e.bound_pipeline())
        .expect("post-LTO bound pipeline");
    assert_eq!(post_lto_bound.info.pipeline.as_raw(), 0xB0);
    let updated = post_lto_bound.parity.expect("updated parity after LTO");
    assert_eq!(updated.creation_path, CreationPath::Monolithic);
    assert_eq!(
        updated.observed_graphics.as_ref().and_then(|g| g.fragment_output.as_deref()),
        Some(&*mono_out)
    );
}

#[test]
fn lto_binds_env_parsing_defaults_and_edge_cases() {
    assert_eq!(DEFAULT_LTO_BINDS, 8);
    assert_eq!(parse_lto_binds(None), 8);
    assert_eq!(parse_lto_binds(Some("1")), 1);
    assert_eq!(parse_lto_binds(Some("8")), 8);
    assert_eq!(parse_lto_binds(Some(" 16 ")), 16);
    assert_eq!(parse_lto_binds(Some("4294967295")), u32::MAX);
    for invalid in ["0", " 0 ", "-1", "-8", "", "   ", "abc", "8x", "4294967296"] {
        assert_eq!(parse_lto_binds(Some(invalid)), DEFAULT_LTO_BINDS, "input={invalid:?}");
    }
}

#[test]
fn lto_threshold_gates_claim_until_k_binds_and_stops_mutating_after_claim() {
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let mut entry = lto_entry(0x100, LTO_PENDING);
    entry.mono = Some(Arc::new(MonoSource {
        desc: base_desc(),
        key: content_key(91),
    }));
    stats.lto_pending_enter();
    let id = table.insert(make_pipeline_id, entry);

    let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let gate = Mutex::new((started_tx, release_rx));
    let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |_, _| {
        let g = gate.lock().unwrap();
        g.0.send(()).unwrap();
        g.1.recv().unwrap();
        Ok(test_owned(0x900, Arc::new(Mutex::new(Vec::new()))))
    });
    assert_eq!(worker.min_binds(), DEFAULT_LTO_BINDS);

    for bind in 1..DEFAULT_LTO_BINDS {
        let job = table.with(id, pipeline_id_parts, |e| claim_lto(e, id, DEFAULT_LTO_BINDS)).unwrap();
        assert!(job.is_none(), "bind {bind} must not claim before K={DEFAULT_LTO_BINDS}");
        table.with(id, pipeline_id_parts, |e| {
            assert_eq!(e.lto.load(Ordering::Acquire), LTO_PENDING);
            assert_eq!(e.binds.load(Ordering::Relaxed), bind);
        });
    }
    assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 1);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 0);

    let claimed = table
        .with(id, pipeline_id_parts, |e| claim_lto(e, id, DEFAULT_LTO_BINDS))
        .unwrap()
        .expect("K-th bind must claim LTO");
    table.with(id, pipeline_id_parts, |e| {
        assert_eq!(e.lto.load(Ordering::Acquire), LTO_QUEUED);
        assert_eq!(e.binds.load(Ordering::Relaxed), DEFAULT_LTO_BINDS);
    });
    offer_lto(&worker, &table, &stats, claimed);
    started_rx.recv().unwrap();
    assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 1);

    for _ in 0..100 {
        assert!(table.with(id, pipeline_id_parts, |e| claim_lto(e, id, DEFAULT_LTO_BINDS)).unwrap().is_none());
    }
    assert_eq!(
        table.with(id, pipeline_id_parts, |e| e.binds.load(Ordering::Relaxed)),
        Some(DEFAULT_LTO_BINDS)
    );

    release_tx.send(()).unwrap();
    worker.shutdown();
    assert_eq!(lto_state(&table, id), LTO_DONE);
    assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 1);

    for _ in 0..100 {
        assert!(table.with(id, pipeline_id_parts, |e| claim_lto(e, id, DEFAULT_LTO_BINDS)).unwrap().is_none());
    }
    assert_eq!(
        table.with(id, pipeline_id_parts, |e| e.binds.load(Ordering::Relaxed)),
        Some(DEFAULT_LTO_BINDS)
    );

    for non_pending in [LTO_INELIGIBLE, LTO_QUEUED, LTO_DONE, LTO_FAILED] {
        let e = lto_entry(0x200, non_pending);
        for _ in 0..20 {
            assert!(claim_lto(&e, id, DEFAULT_LTO_BINDS).is_none());
        }
        assert_eq!(e.binds.load(Ordering::Relaxed), 0, "state {non_pending} must never mutate binds");
        assert_eq!(e.lto.load(Ordering::Acquire), non_pending);
    }
}

#[test]
fn lto_threshold_one_matches_immediate_promotion_behavior() {
    let k = parse_lto_binds(Some("1"));
    assert_eq!(k, 1);
    let table = Arc::new(super::HandleTable::<PipelineEntry>::new());
    let stats = Arc::new(super::PipelineStats::default());
    let mut entry = lto_entry(0x100, LTO_PENDING);
    entry.mono = Some(Arc::new(MonoSource {
        desc: base_desc(),
        key: content_key(92),
    }));
    stats.lto_pending_enter();
    let id = table.insert(make_pipeline_id, entry);

    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let done_tx = Mutex::new(done_tx);
    let worker = LtoWorker::spawn(1, Arc::clone(&table), Arc::clone(&stats), move |_, _| {
        done_tx.lock().unwrap().send(()).unwrap();
        Ok(test_owned(0x901, Arc::new(Mutex::new(Vec::new()))))
    });
    let job = table
        .with(id, pipeline_id_parts, |e| claim_lto(e, id, k))
        .unwrap()
        .expect("K=1 must claim on first bind");
    table.with(id, pipeline_id_parts, |e| {
        assert_eq!(e.lto.load(Ordering::Acquire), LTO_QUEUED);
        assert_eq!(e.binds.load(Ordering::Relaxed), 1);
    });
    for _ in 0..16 {
        assert!(table.with(id, pipeline_id_parts, |e| claim_lto(e, id, k)).unwrap().is_none());
    }
    assert_eq!(table.with(id, pipeline_id_parts, |e| e.binds.load(Ordering::Relaxed)), Some(1));

    offer_lto(&worker, &table, &stats, job);
    done_rx.recv().unwrap();
    worker.shutdown();
    assert_eq!(lto_state(&table, id), LTO_DONE);
    assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);
    assert_eq!(stats.lto_queued.load(Ordering::Relaxed), 1);
    assert_eq!(stats.lto_swapped.load(Ordering::Relaxed), 1);
}

#[test]
fn lto_threshold_concurrent_binds_claim_exactly_once_at_threshold() {
    let k = DEFAULT_LTO_BINDS;
    let id = make_pipeline_id(1, 1);

    let mut below = lto_entry(0x100, LTO_PENDING);
    below.mono = Some(Arc::new(MonoSource {
        desc: base_desc(),
        key: content_key(93),
    }));
    let below_barrier = std::sync::Barrier::new((k - 1) as usize);
    let below_winners = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..(k - 1) {
            s.spawn(|| {
                below_barrier.wait();
                if claim_lto(&below, id, k).is_some() {
                    below_winners.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    assert_eq!(below_winners.load(Ordering::Relaxed), 0);
    assert_eq!(below.lto.load(Ordering::Acquire), LTO_PENDING);
    assert_eq!(below.binds.load(Ordering::Relaxed), k - 1);
    assert!(claim_lto(&below, id, k).is_some());
    assert_eq!(below.lto.load(Ordering::Acquire), LTO_QUEUED);
    assert_eq!(below.binds.load(Ordering::Relaxed), k);

    for _ in 0..32 {
        let mut entry = lto_entry(0x101, LTO_PENDING);
        entry.mono = Some(Arc::new(MonoSource {
            desc: base_desc(),
            key: content_key(94),
        }));
        let barrier = std::sync::Barrier::new(16);
        let winners = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..16 {
                s.spawn(|| {
                    barrier.wait();
                    if claim_lto(&entry, id, k).is_some() {
                        winners.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(winners.load(Ordering::Relaxed), 1);
        assert_eq!(entry.lto.load(Ordering::Acquire), LTO_QUEUED);
        let settled_binds = entry.binds.load(Ordering::Relaxed);
        assert!(settled_binds >= k);
        for _ in 0..32 {
            assert!(claim_lto(&entry, id, k).is_none());
        }
        assert_eq!(entry.binds.load(Ordering::Relaxed), settled_binds);
    }
}
