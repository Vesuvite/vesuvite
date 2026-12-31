use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ash::vk;
use vesuvite_shader::RootType;
use vesuvite_shader::emit::UserData;
use vesuvite_shader::emit_spirv::types::dim;
use vesuvite_shader::emit_spirv::{BIND_SAMPLED_IMAGE, RootBinding, RootDescKind};
use vesuvite_perf_format::v1::{
    self, BindingSourceKind, BoundResourceInput, DispatchKind, PipelineInputBlob,
    PipelineInputSample, ResourceKind, ShaderStageKind, StageInputSnapshot, StringEntry,
};
use vesuvite_perf_format::{
    BLOB_DIR_ENV, BlobStore, CaptureField, CaptureWriter, ReadError, StrictReadLimits, content_hash,
};

use super::abi::build_replay_plan_for_mode;
use super::admit::{
    ENV_INDIRECT_DIRECT, NATIVE_LAYOUT_TABLE, stage1_filter_captures_for_mode,
    stage2_finalize_coverage_for_mode,
};
use super::capture::{
    CaptureCensus, LoadedCapture, load_capture_strict, load_capture_strict_with_blob_store,
};
use super::catalog::{PIPELINES_TAG, PipelineCatalog, SHADERS_TAG, ShaderCatalog, blake3_shader_hash};
use super::translate::fixtures::profile as base_profile;
use super::types::{
    CaseId, FormatUsageSupport, LoopCapProvenance, ProvenSlot, REQUIRED_TARGETS,
    ReflectedImageAccess, ReplayMode, Set0Access, StageRole, TargetDeviceProfile, TargetId,
    TranslatedStageModule, TranslatedStageRequirements, TranslatedStageSet, TranslationOutcome,
};

const TEST_CS_BYTES: &[u8] = b"DXBC_EXTERNAL_BLOB_TEST_CS";
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "veprof_replay_blob_{tag}_{}_{nonce}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cs_hash() -> u64 {
    blake3_shader_hash(TEST_CS_BYTES)
}

fn test_catalogs() -> (ShaderCatalog, PipelineCatalog) {
    let mut shader_bytes = Vec::from(SHADERS_TAG.as_slice());
    shader_bytes.extend_from_slice(&(TEST_CS_BYTES.len() as u32).to_le_bytes());
    shader_bytes.extend_from_slice(TEST_CS_BYTES);
    let shaders = ShaderCatalog::from_bytes(shader_bytes).expect("shader catalog");
    let pipelines = PipelineCatalog::from_bytes(PIPELINES_TAG).expect("pipeline catalog");
    (shaders, pipelines)
}

fn test_profiles() -> BTreeMap<TargetId, TargetDeviceProfile> {
    let full = FormatUsageSupport {
        sampled: true,
        storage: true,
        color_attachment: true,
        depth_stencil_attachment: false,
        transfer_src: true,
        transfer_dst: true,
        uniform_texel: true,
        storage_texel: true,
    };
    REQUIRED_TARGETS
        .into_iter()
        .map(|target| {
            let mut p = base_profile(target);
            p.format_support.insert(vk::Format::R8G8B8A8_UNORM.as_raw(), full);
            (target, p)
        })
        .collect()
}

fn test_translated_set() -> TranslatedStageSet {
    let reflected = ReflectedImageAccess {
        binding: BIND_SAMPLED_IMAGE,
        dim: dim::DIM_2D,
        arrayed: false,
        multisampled: false,
        sampled: 1,
    };
    let req = TranslatedStageRequirements {
        stage: StageRole::Compute,
        shader_hash: cs_hash(),
        user_data: vec![UserData {
            index: 0,
            slot: 1,
            root: RootType::Table,
            dword: 0,
        }],
        user_data_dwords: 1,
        uses_bda_user_data: false,
        uses_root_table: true,
        uses_globals_table: false,
        push_plan: None,
        native_layout_indices: BTreeMap::from([((NATIVE_LAYOUT_TABLE, 1, 0), 0)]),
        host_word_base: 0,
        root_bindings: vec![RootBinding {
            kind: RootDescKind::Uav,
            slot: 0,
        }],
        required_table_slots: BTreeSet::from([(1, 0)]),
        half_views: BTreeSet::new(),
        required_sampler_table_slots: BTreeSet::new(),
        sampler_table_root_slots: BTreeSet::new(),
        sampler_heap_const_slots: BTreeSet::new(),
        sampler_heap_dynamic: false,
        unused_native_layout_dwords: BTreeSet::new(),
        raw_buffer_table_slots: BTreeSet::new(),
        structured_strides: BTreeMap::new(),
        set0_accesses: vec![Set0Access {
            binding: BIND_SAMPLED_IMAGE,
            slot: ProvenSlot::Table {
                root_slot: 1,
                table_slot: 0,
            },
            image: Some(reflected),
            stored: false,
        }],
        proven_set0_slots: Vec::new(),
        reflected_images: vec![reflected],
        table_image_usages: BTreeMap::new(),
        dynamic_heap_unsafe: false,
        diff_heap_compat: Default::default(),
        uses_dynamic_sampler_heap: false,
        uses_rtas: false,
        uses_global_memory_or_pool: false,
        uses_shifts_table: false,
        uses_strides_table: false,
        input_semantics: Vec::new(),
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
        required_subgroup_size: None,
        compute_workgroup_size: Some([64, 1, 1]),
        shared_memory_bytes: 0,
        mesh_output_vertices: None,
        mesh_output_primitives: None,
        loop_report_store_emitted: false,
        has_loop_backedge: false,
        verified_loop_cap_guards: BTreeSet::new(),
        loop_caps: LoopCapProvenance::Scanned,
    };
    TranslatedStageSet {
        stages: vec![TranslatedStageModule {
            role: StageRole::Compute,
            shader_hash: cs_hash(),
            spirv_words: vec![0x0723_0203],
            static_samplers: Vec::new(),
            required_subgroup_size: None,
            requirements: req,
        }],
        rect_list_gs_words: None,
        stage_waves: BTreeMap::new(),
    }
}

fn translated_map(case_id: &CaseId) -> BTreeMap<(CaseId, TargetId), TranslationOutcome> {
    let set = test_translated_set();
    REQUIRED_TARGETS
        .into_iter()
        .map(|t| ((case_id.clone(), t), TranslationOutcome::Ok(set.clone())))
        .collect()
}

fn sample_payloads() -> (Vec<u8>, Vec<u8>) {
    let buf: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(3).wrapping_add(1)).collect();
    let tex: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(5).wrapping_add(7)).collect();
    (buf, tex)
}

fn write_test_capture(
    path: &Path,
    buf_payload: &[u8],
    tex_payload: &[u8],
    inline_blobs: bool,
    extra_bindings: Vec<BoundResourceInput>,
    dispatch_kind: DispatchKind,
    dispatch_args: Vec<u32>,
) {
    let buf_sha = content_hash(buf_payload).to_vec();
    let tex_sha = content_hash(tex_payload).to_vec();
    let mut bindings = vec![
        BoundResourceInput {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::RootUav as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 0,
            table_slot_offset: 0,
            writable_uav: true,
            title_gpu_va: 0x1000_0000,
            byte_len: buf_payload.len() as u64,
            blob_sha256: buf_sha,
            ..Default::default()
        },
        BoundResourceInput {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::TableSrv as i32,
            resource_kind: ResourceKind::Texture2d as i32,
            root_slot: 1,
            table_slot_offset: 0,
            writable_uav: false,
            title_gpu_va: 0x2000_0000,
            byte_len: tex_payload.len() as u64,
            blob_sha256: tex_sha,
            dxgi_format: 28,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            mip_level: 0,
            array_slice: 0,
            row_pitch: 16,
            sample_count: 1,
            view_mip_count: 1,
            view_layer_count: 1,
            ..Default::default()
        },
    ];
    bindings.extend(extra_bindings);
    let pass_captured_bytes: u64 = bindings.iter().map(|b| b.byte_len).sum();
    let sample = PipelineInputSample {
        pipeline_id: 7,
        sample_index: 0,
        dispatch_kind: dispatch_kind as i32,
        dispatch_args,
        pass_captured_bytes,
        stages: vec![StageInputSnapshot {
            stage: ShaderStageKind::Compute as i32,
            shader_hash_id: 1,
            user_data: vec![0],
            inline_dwords: 1,
        }],
        bindings,
        ..Default::default()
    };

    let mut writer = CaptureWriter::new(Vec::new()).expect("create capture writer");
    writer
        .write(CaptureField::Header(v1::RunHeader {
            git_commit: "test".into(),
            env_flags: [(ENV_INDIRECT_DIRECT.into(), "1".into())].into_iter().collect(),
            ..Default::default()
        }))
        .expect("write header");
    writer
        .write(CaptureField::String(StringEntry {
            id: 1,
            value: format!("{:016x}", cs_hash()),
        }))
        .expect("write string");
    if inline_blobs {
        writer
            .write(CaptureField::InputBlob(PipelineInputBlob::from_bytes(buf_payload.to_vec())))
            .expect("write inline buf blob");
        writer
            .write(CaptureField::InputBlob(PipelineInputBlob::from_bytes(tex_payload.to_vec())))
            .expect("write inline tex blob");
    }
    writer
        .write(CaptureField::PipelineInput(sample))
        .expect("write sample");
    writer
        .write(CaptureField::Footer(v1::RunFooter {
            stop_reason: "test".into(),
            ..Default::default()
        }))
        .expect("write footer");
    let bytes = writer.finish().expect("finish capture");
    fs::write(path, bytes).expect("write veprof file");
}

fn assert_admits_and_plans_exact_bytes(
    loaded: &LoadedCapture,
    buf_payload: &[u8],
    tex_payload: &[u8],
) {
    let (shaders, pipelines) = test_catalogs();
    let profiles = test_profiles();
    let census = CaptureCensus::from_captures("test", &[loaded], &shaders, &pipelines);
    assert_eq!(census.total_input_blobs, 2);
    assert_eq!(census.unique_input_blobs, 2);
    assert_eq!(census.total_retained_blob_bytes, (buf_payload.len() + tex_payload.len()) as u64);
    assert_eq!(loaded.total_blob_count(), 2);

    let stage1 = stage1_filter_captures_for_mode(
        &[("cap0", loaded)],
        &shaders,
        &pipelines,
        ReplayMode::Acceptance,
    );
    assert_eq!(stage1.candidates.len(), 1);
    assert!(stage1.pre_excluded.is_empty());

    let translated = translated_map(&stage1.candidates[0].case_id);
    let plan_cov = stage2_finalize_coverage_for_mode(
        &stage1,
        &[("cap0", loaded)],
        &pipelines,
        &translated,
        &profiles,
        ReplayMode::Acceptance,
    )
    .expect("stage 2 admits sample");
    assert_eq!(plan_cov.admitted.len(), 1);

    let validated = loaded.validated_inputs().expect("validated inputs");
    assert_eq!(validated.total_blob_count(), 2);
    let set = test_translated_set();
    let replay_plan = build_replay_plan_for_mode(
        &plan_cov.admitted[0],
        &set,
        &validated,
        &profiles[&TargetId::RadvW64],
        ReplayMode::Acceptance,
    )
    .expect("build replay plan");
    assert_eq!(replay_plan.buffers.len(), 1);
    assert_eq!(replay_plan.buffers[0].bytes, buf_payload);
    assert_eq!(replay_plan.textures.len(), 1);
    assert_eq!(replay_plan.textures[0].subresources.len(), 1);
    assert_eq!(replay_plan.textures[0].subresources[0].bytes, tex_payload);
}

#[test]
fn external_blob_capture_admits_and_builds_plan_via_sibling_dir_and_explicit_store() {
    let (buf_payload, tex_payload) = sample_payloads();

    let explicit_dir = TempDir::new("explicit");
    let store_dir = explicit_dir.path().join("custom_store");
    let store = BlobStore::new(&store_dir);
    store.put_bytes(&buf_payload).expect("put buf");
    store.put_bytes(&tex_payload).expect("put tex");
    let explicit_veprof = explicit_dir.path().join("capture.veprof");
    write_test_capture(
        &explicit_veprof,
        &buf_payload,
        &tex_payload,
        false,
        Vec::new(),
        DispatchKind::Dispatch,
        vec![1, 1, 1],
    );
    let loaded_explicit = load_capture_strict_with_blob_store(
        &explicit_veprof,
        None,
        StrictReadLimits::default(),
        Some(store.clone()),
    )
    .expect("load with explicit store");
    assert!(loaded_explicit.read.capture.input_blobs.is_empty());
    assert_eq!(loaded_explicit.validated_inputs().unwrap().external_blob_count(), 2);
    assert_admits_and_plans_exact_bytes(&loaded_explicit, &buf_payload, &tex_payload);

    if std::env::var_os(BLOB_DIR_ENV).is_none() {
        let sibling_dir = TempDir::new("sibling");
        let sibling_blobs = sibling_dir.path().join("blobs");
        let sibling_store = BlobStore::new(&sibling_blobs);
        sibling_store.put_bytes(&buf_payload).expect("put sibling buf");
        sibling_store.put_bytes(&tex_payload).expect("put sibling tex");
        let sibling_veprof = sibling_dir.path().join("capture.veprof");
        write_test_capture(
            &sibling_veprof,
            &buf_payload,
            &tex_payload,
            false,
            Vec::new(),
            DispatchKind::Dispatch,
            vec![1, 1, 1],
        );
        let loaded_sibling = load_capture_strict(&sibling_veprof, None, StrictReadLimits::default())
            .expect("load via sibling blobs dir");
        assert_eq!(loaded_sibling.blob_store, Some(sibling_store));
        assert!(loaded_sibling.read.capture.input_blobs.is_empty());
        assert_admits_and_plans_exact_bytes(&loaded_sibling, &buf_payload, &tex_payload);
    }
}

#[test]
fn inline_blob_capture_remains_compatible_through_admit_and_plan() {
    let (buf_payload, tex_payload) = sample_payloads();
    let dir = TempDir::new("inline");
    let veprof = dir.path().join("inline.veprof");
    write_test_capture(
        &veprof,
        &buf_payload,
        &tex_payload,
        true,
        Vec::new(),
        DispatchKind::Dispatch,
        vec![1, 1, 1],
    );
    let loaded = load_capture_strict_with_blob_store(&veprof, None, StrictReadLimits::default(), None)
        .expect("load inline capture");
    assert_eq!(loaded.read.capture.input_blobs.len(), 2);
    assert_eq!(loaded.validated_inputs().unwrap().external_blob_count(), 0);
    assert_admits_and_plans_exact_bytes(&loaded, &buf_payload, &tex_payload);
}

#[test]
fn missing_and_corrupted_external_blobs_fail_closed() {
    let (buf_payload, tex_payload) = sample_payloads();
    let dir = TempDir::new("corrupt");
    let store = BlobStore::new(dir.path().join("blobs"));
    let (buf_sha, _) = store.put_bytes(&buf_payload).expect("put buf");
    let (tex_sha, _) = store.put_bytes(&tex_payload).expect("put tex");

    let indirect_bytes: Vec<u8> = [4u32, 1, 1].into_iter().flat_map(u32::to_le_bytes).collect();
    let (ind_sha, _) = store.put_bytes(&indirect_bytes).expect("put indirect");
    let ind_binding = BoundResourceInput {
        stage: ShaderStageKind::Compute as i32,
        source: BindingSourceKind::IndirectArgs as i32,
        resource_kind: ResourceKind::Buffer as i32,
        title_gpu_va: 0x3000_0000,
        byte_len: indirect_bytes.len() as u64,
        blob_sha256: ind_sha.to_vec(),
        ..Default::default()
    };
    let veprof = dir.path().join("capture.veprof");
    write_test_capture(
        &veprof,
        &buf_payload,
        &tex_payload,
        false,
        vec![ind_binding],
        DispatchKind::DispatchIndirect,
        vec![2, 12, 1, 0, 1],
    );

    let err_no_store = load_capture_strict_with_blob_store(
        &veprof,
        None,
        StrictReadLimits::default(),
        None,
    )
    .err()
    .expect("missing store must fail closed");
    assert!(err_no_store.contains("missing input blob"), "{err_no_store}");

    let loaded = load_capture_strict_with_blob_store(
        &veprof,
        None,
        StrictReadLimits::default(),
        Some(store.clone()),
    )
    .expect("valid external capture");
    let (shaders, pipelines) = test_catalogs();
    let profiles = test_profiles();
    let stage1 = stage1_filter_captures_for_mode(
        &[("cap0", &loaded)],
        &shaders,
        &pipelines,
        ReplayMode::Acceptance,
    );
    let translated = translated_map(&stage1.candidates[0].case_id);
    let plan_cov = stage2_finalize_coverage_for_mode(
        &stage1,
        &[("cap0", &loaded)],
        &pipelines,
        &translated,
        &profiles,
        ReplayMode::Acceptance,
    )
    .expect("valid indirect capture admits");
    let validated = loaded.validated_inputs().expect("validated before tamper");

    // Flipping a byte while keeping file length intact must fail closed during replay plan build.
    let mut corrupt_tex = tex_payload.clone();
    corrupt_tex[0] ^= 0xff;
    fs::write(store.sharded_path(&tex_sha), &corrupt_tex).expect("tamper tex");
    let plan_err = build_replay_plan_for_mode(
        &plan_cov.admitted[0],
        &test_translated_set(),
        &validated,
        &profiles[&TargetId::RadvW64],
        ReplayMode::Acceptance,
    )
    .unwrap_err();
    assert!(plan_err.contains("sha256 mismatch"), "{plan_err}");
    fs::write(store.sharded_path(&tex_sha), &tex_payload).expect("restore tex");

    // Flipping an indirect-args byte must fail closed in Stage 2 admission (never silently exclude).
    let mut corrupt_ind = indirect_bytes.clone();
    corrupt_ind[0] ^= 0xff;
    fs::write(store.sharded_path(&ind_sha), &corrupt_ind).expect("tamper indirect");
    let stage2_err = stage2_finalize_coverage_for_mode(
        &stage1,
        &[("cap0", &loaded)],
        &pipelines,
        &translated,
        &profiles,
        ReplayMode::Acceptance,
    )
    .unwrap_err();
    assert!(
        stage2_err.iter().any(|e| e.contains("sha256 mismatch")),
        "{stage2_err:?}"
    );
    fs::write(store.sharded_path(&ind_sha), &indirect_bytes).expect("restore indirect");

    // Truncating an external blob must fail closed on validation with InvalidBlob.
    fs::write(store.sharded_path(&buf_sha), &buf_payload[..4]).expect("truncate buf");
    assert!(matches!(
        loaded.validated_inputs(),
        Err(ReadError::InvalidBlob { .. })
    ));

    // Removing an external blob must fail closed on both validation and replay plan build.
    fs::remove_file(store.sharded_path(&buf_sha)).expect("remove buf");
    assert!(matches!(
        loaded.validated_inputs(),
        Err(ReadError::MissingBlob { .. })
    ));
    let missing_plan_err = build_replay_plan_for_mode(
        &plan_cov.admitted[0],
        &test_translated_set(),
        &validated,
        &profiles[&TargetId::RadvW64],
        ReplayMode::Acceptance,
    )
    .unwrap_err();
    assert!(missing_plan_err.contains("missing input blob"), "{missing_plan_err}");
}
