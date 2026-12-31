use std::time::Duration;

use vesuvite_gpu_abi::{BufferId, CmdListHandle, DxgiFormat, ImageId, ImageShape, ResourceDesc, SampleDesc};
use vesuvite_perf_format::{
    BlobPutOutcome, BlobStore, StrictReadLimits, content_hash, read_capture_strict_bytes,
    read_capture_strict_bytes_with_blob_store, recorder, resolve_blob_dir, v1,
    validate_pipeline_inputs_with_store,
};

use super::super::{Host, HostList, InFlightSubmit};
use super::hang_drain::PUBLISH_WAIT_TIMEOUT;
use super::test_support::{MockMicroCaptureBackend, SessionTestGuard};
use super::*;

struct TempVeprofFile {
    dir: std::path::PathBuf,
    path: std::path::PathBuf,
    guard: Option<recorder::RecorderGuard>,
}

struct TempBlobHandle {
    dir: std::path::PathBuf,
    store: BlobStore,
}

impl Drop for TempBlobHandle {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl TempVeprofFile {
    fn start(tag: &str, cfg: v1::PipelineInputConfig) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vesuvite-mc-par-{tag}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp veprof dir");
        let path = dir.join("capture.veprof");
        let header = v1::RunHeader { pipeline_inputs: Some(cfg), ..Default::default() };
        let guard = recorder::init_path(&path, header).expect("start temp veprof session");
        Self { dir, path, guard: Some(guard) }
    }

    fn session_id(&self) -> u64 {
        self.guard.as_ref().map_or(0, recorder::RecorderGuard::session_id)
    }

    fn blob_store(&self) -> BlobStore {
        BlobStore::new(resolve_blob_dir(Some(&self.path)).expect("blob dir"))
    }

    fn finish_bytes(mut self) -> (Vec<u8>, TempBlobHandle) {
        let store = self.blob_store();
        if let Some(guard) = self.guard.take() {
            let _ = recorder::finish_for(guard.session_id(), "test_done");
        }
        let bytes = std::fs::read(&self.path).expect("read veprof bytes");
        let dir = std::mem::take(&mut self.dir);
        (bytes, TempBlobHandle { dir, store })
    }
}

impl Drop for TempVeprofFile {
    fn drop(&mut self) {
        if let Some(guard) = self.guard.take() {
            let _ = recorder::finish_for(guard.session_id(), "test_drop");
        }
        if !self.dir.as_os_str().is_empty() {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

fn tex_desc(width: u64, height: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    }
}

fn dispatch_meta() -> DispatchCaptureMeta {
    DispatchCaptureMeta {
        dispatch_kind: v1::DispatchKind::Dispatch,
        dispatch_args: vec![1, 1, 1],
        topology: 0,
        quad_bits: 0,
        stencil_ref: 0,
        blend_constants: Vec::new(),
        pso_state_hash: 0x77,
        graphics_state: None,
    }
}

fn build_mixed_64_bindings(
    host: &Host,
    mock: &'static MockMicroCaptureBackend,
    session_id: u64,
    pipeline_name: &str,
    shader_hash: &str,
) -> (HostList, Vec<[u8; 32]>, Vec<Vec<u8>>, Vec<BufferId>) {
    let list = HostList::new(CmdListHandle::from_parts(5100, 1));
    let mut plan = ObservedBindPlan {
        op_token: next_op_token(),
        session_id,
        pipeline_id: test_pipeline_id(pipeline_name),
        pipeline_name: pipeline_name.to_owned(),
        stages: vec![ObservedStageSnapshot {
            stage: v1::ShaderStageKind::Compute,
            shader_hash: shader_hash.to_owned(),
        }],
        buffers: Vec::new(),
        textures: Vec::new(),
        samplers: Vec::new(),
        unsupported: Vec::new(),
        depth_bounds: None,
        raster_area: None,
        pair: None,
        records: None,
    };
    let mut expected_hashes = Vec::with_capacity(64);
    let mut payloads = Vec::with_capacity(64);
    let mut tracked_bufs = Vec::new();
    let tracker = crate::resource::buffer_dirty_tracker();

    for i in 0..32u32 {
        let buf_id = BufferId::from_parts(5200 + i, 1);
        tracker.retire(buf_id);
        tracker.register_tracked(buf_id);
        tracked_bufs.push(buf_id);
        // Intentionally make indices 30 and 31 share identical bytes and length to test parallel dedup.
        let canonical = if i == 31 { 30 } else { i };
        let len = 256 + (canonical as usize % 5) * 64;
        let seed = canonical as u8;
        let payload: Vec<u8> = (0..len).map(|j| seed.wrapping_mul(31).wrapping_add(j as u8)).collect();
        expected_hashes.push(content_hash(&payload));
        payloads.push(payload);
        plan.buffers.push(ObservedBufferBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::ResourceHeap,
            root_slot: 0,
            table_slot_offset: i,
            writable_uav: false,
            title_gpu_va: 0x10_0000 + u64::from(i) * 0x1000,
            buffer: buf_id,
            byte_offset: 0,
            byte_len: len as u64,
            dxgi_format: 0,
            alias_barrier_needed: false,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
        });
    }

    for i in 0..32u32 {
        let img_id = ImageId::from_parts(5300 + i, 1);
        let desc = tex_desc(13, 9);
        mock.register_image(img_id, desc);
        let tex = crate::resource::HostTexture::test_with_shape_and_flags(
            img_id,
            ImageShape::of(&desc, false),
            crate::barriers::LAYOUT_COMMON,
            0,
            false,
        );
        let seed = 100u8.wrapping_add(if i == 31 { 30 } else { i as u8 });
        let row_bytes = 13 * 4;
        let payload: Vec<u8> = (0..row_bytes * 9)
            .map(|j| seed.wrapping_mul(17).wrapping_add((j % 251) as u8))
            .collect();
        expected_hashes.push(content_hash(&payload));
        payloads.push(payload);
        plan.textures.push(ObservedTextureBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::ResourceHeap,
            root_slot: 0,
            table_slot_offset: 32 + i,
            writable_uav: false,
            title_gpu_va: 0x20_0000 + u64::from(i) * 0x1000,
            texture: CapturedTexture::Host(tex),
            first_mip: 0,
            mip_count: 1,
            first_slice: 0,
            slice_count: 1,
            plane: 0,
            metadata_only: false,
            view_dxgi_format: DxgiFormat::R8G8B8A8_UNORM.0,
            component_mapping: 0,
        });
    }

    assert!(record_claimed_for_test(host, mock, &list, list.unnamed(), plan, dispatch_meta()));
    (list, expected_hashes, payloads, tracked_bufs)
}

fn fill_staging_from_mock(
    mock: &MockMicroCaptureBackend,
    staging: BufferId,
    payloads: &[Vec<u8>],
) {
    let buf_copies = mock.buf_copies.lock().unwrap().clone();
    assert_eq!(buf_copies.len(), 32);
    for (i, (_, dst_off, ..)) in buf_copies.into_iter().enumerate() {
        mock.write_buffer(staging, dst_off as usize, &payloads[i]);
    }
    let tex_copies = mock.tex_copies.lock().unwrap().clone();
    assert_eq!(tex_copies.len(), 32);
    for (i, (dst, ..)) in tex_copies.into_iter().enumerate() {
        let TextureCopyLocation::PlacedFootprint { footprint, .. } = dst else {
            panic!("expected PlacedFootprint");
        };
        let row_bytes = 13 * 4;
        let pitch = footprint.footprint.row_pitch as usize;
        assert!(pitch > row_bytes, "test expects padded staging row pitch");
        let payload = &payloads[32 + i];
        for y in 0..9usize {
            let src = &payload[y * row_bytes..(y + 1) * row_bytes];
            mock.write_buffer(staging, footprint.offset as usize + y * pitch, src);
        }
    }
}

#[test]
fn parallel_publish_external_blob_store_64_bindings_deterministic_and_verified() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprofFile::start(
        "ext64",
        v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 4,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
            max_host_backlog_bytes: 0,
            hash_filter: vec!["5cf00dc39042edaf".to_owned()],
            pair_selection: String::new(),
        },
    );
    let sid = session.session_id();
    let store = session.blob_store();
    let (list, expected_hashes, payloads, tracked_bufs) =
        build_mixed_64_bindings(&host, mock, sid, "par_ext_64", "5cf00dc39042edaf");

    // Pre-seed binding 0 so parallel persistence hits AlreadyPresent cleanly.
    let (seeded_hash, outcome) = store.put_bytes(&payloads[0]).expect("seed blob 0");
    assert_eq!(seeded_hash, expected_hashes[0]);
    assert_eq!(outcome, BlobPutOutcome::Written);

    let mut flight = InFlightSubmit { submission: 9, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight);
    list.note_submitted(9);
    let staging = flight.micro_captures[0].staging.as_ref().expect("staging").buffer();
    fill_staging_from_mock(mock, staging, &payloads);

    host.finish_entry_work(&mut flight);
    assert_eq!(host.micro_capture_hub().blob_cache().len(), 64, "all 64 eligible entries cached");
    for buf_id in tracked_bufs {
        crate::resource::buffer_dirty_tracker().retire(buf_id);
    }

    let (bytes, blobs) = session.finish_bytes();
    let store = &blobs.store;
    let read = read_capture_strict_bytes_with_blob_store(
        &bytes,
        StrictReadLimits::default(),
        Some(store.clone()),
    )
    .expect("strict read with blob store");
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(store.clone())).expect("valid store");

    assert_eq!(validated.samples.len(), 1);
    assert_eq!(validated.external_blob_count(), 62, "2 duplicate pairs collapse to 62 unique blobs");
    let sample = &validated.samples[0];
    assert_eq!(sample.bindings.len(), 64);
    for (i, want_hash) in expected_hashes.iter().enumerate() {
        let b = &sample.bindings[i];
        assert_eq!(b.source, v1::BindingSourceKind::ResourceHeap as i32);
        assert_eq!(b.table_slot_offset, i as u32, "binding {i} order preserved");
        assert_eq!(b.blob_sha256.as_slice(), want_hash.as_slice(), "binding {i} sha256 mismatch");
        assert_eq!(store.stat(want_hash).expect("stat"), Some(payloads[i].len() as u64));
    }
}

#[test]
fn parallel_publish_inline_64_bindings_deterministic_and_verified() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprofFile::start(
        "inline64",
        v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 4,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
            max_host_backlog_bytes: 0,
            hash_filter: vec!["5cf00dc39042edaf".to_owned()],
            pair_selection: String::new(),
        },
    );
    let sid = session.session_id();
    let (list, expected_hashes, payloads, tracked_bufs) =
        build_mixed_64_bindings(&host, mock, sid, "par_inline_64", "5cf00dc39042edaf");

    let mut flight = InFlightSubmit { submission: 11, ..Default::default() };
    list.attach_micro_captures_for_flight(&mut flight);
    list.note_submitted(11);
    flight.micro_captures[0].blob_dir = None;
    let staging = flight.micro_captures[0].staging.as_ref().expect("staging").buffer();
    fill_staging_from_mock(mock, staging, &payloads);

    host.finish_entry_work(&mut flight);
    for buf_id in tracked_bufs {
        crate::resource::buffer_dirty_tracker().retire(buf_id);
    }

    let (bytes, _) = session.finish_bytes();
    let read = read_capture_strict_bytes(&bytes).expect("strict read inline veprof");
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, None).expect("validate inline");
    assert_eq!(validated.samples.len(), 1);
    assert_eq!(read.capture.input_blobs.len(), 62);
    let sample = &validated.samples[0];
    assert_eq!(sample.bindings.len(), 64);
    let mut expected_unique = Vec::new();
    for hash in &expected_hashes {
        if !expected_unique.contains(hash) {
            expected_unique.push(*hash);
        }
    }
    let got_unique: Vec<[u8; 32]> = read
        .capture
        .input_blobs
        .iter()
        .map(|b| b.sha256.as_slice().try_into().expect("32-byte sha256"))
        .collect();
    assert_eq!(got_unique, expected_unique, "inline blob order must remain deterministic");
    for (i, want_hash) in expected_hashes.iter().enumerate() {
        assert_eq!(sample.bindings[i].table_slot_offset, i as u32);
        assert_eq!(sample.bindings[i].blob_sha256.as_slice(), want_hash.as_slice());
    }
}

#[test]
fn hang_drain_timeout_and_parallel_64_binding_finalize() {
    assert!(PUBLISH_WAIT_TIMEOUT >= Duration::from_secs(20));
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprofFile::start(
        "hang64",
        v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 4,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
            max_host_backlog_bytes: 0,
            hash_filter: vec!["5cf00dc39042edaf".to_owned()],
            pair_selection: String::new(),
        },
    );
    let sid = session.session_id();
    let (list, expected_hashes, payloads, tracked_bufs) =
        build_mixed_64_bindings(&host, mock, sid, "par_hang_64", "5cf00dc39042edaf");

    let mut flight = InFlightSubmit { fence_val: 77, submission: 13, ..Default::default() };
    list.take_micro_captures_for_failed_submit(&mut flight);
    let staging = flight.micro_captures[0].staging.as_ref().expect("staging").buffer();
    fill_staging_from_mock(mock, staging, &payloads);
    host.in_flight.lock().unwrap().entries.push_back(flight);

    host.hang_drain_micro_captures();
    assert_eq!(recorder::session_id(), 0, "hang_drain must finalize veprof session");
    for buf_id in tracked_bufs {
        crate::resource::buffer_dirty_tracker().retire(buf_id);
    }

    let (bytes, blobs) = session.finish_bytes();
    let read = read_capture_strict_bytes_with_blob_store(
        &bytes,
        StrictReadLimits::default(),
        Some(blobs.store.clone()),
    )
    .expect("strict read hang-drained veprof");
    let validated =
        validate_pipeline_inputs_with_store(&read.capture, Some(blobs.store.clone())).expect("validate hang-drained");
    assert_eq!(validated.samples.len(), 1);
    assert_eq!(validated.external_blob_count(), 62);
    assert_eq!(read.capture.footers.last().expect("footer").stop_reason, "hang_drain");
    for (i, want_hash) in expected_hashes.iter().enumerate() {
        assert_eq!(validated.samples[0].bindings[i].blob_sha256.as_slice(), want_hash.as_slice());
    }
    host.in_flight.lock().unwrap().entries.clear();
    drop(host);
}

#[test]
fn uncapped_override_falls_back_to_unpooled_staging_when_pool_contended() {
    let _guard = SessionTestGuard::new();
    let mock = MockMicroCaptureBackend::new_leaked();
    let host = Host::create_with_backend(mock).expect("mock host");
    let session = TempVeprofFile::start(
        "uncapped_contend",
        v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: 4,
            max_pass_bytes: MAX_PASS_CAPTURE_BYTES,
            max_staging_pool_bytes: MAX_GPU_STAGING_POOL_BYTES,
            max_host_backlog_bytes: 0,
            hash_filter: vec!["5cf00dc39042edaf".to_owned()],
            pair_selection: String::new(),
        },
    );
    let sid = session.session_id();
    let hog = host
        .try_allocate_micro_capture_staging(mock, MAX_GPU_STAGING_POOL_BYTES - 4 * 1024 * 1024)
        .expect("hog staging pool");

    let list = HostList::new(CmdListHandle::from_parts(5400, 1));
    let plan = ObservedBindPlan {
        op_token: next_op_token(),
        session_id: sid,
        pipeline_id: test_pipeline_id("uncapped_contend"),
        pipeline_name: "uncapped_contend".to_owned(),
        stages: vec![ObservedStageSnapshot {
            stage: v1::ShaderStageKind::Compute,
            shader_hash: "5cf00dc39042edaf".to_owned(),
        }],
        buffers: vec![ObservedBufferBinding {
            stage: v1::ShaderStageKind::Compute,
            source: v1::BindingSourceKind::ResourceHeap,
            root_slot: 0,
            table_slot_offset: 0,
            writable_uav: false,
            title_gpu_va: 0x30_0000,
            buffer: BufferId::from_parts(5401, 1),
            byte_offset: 0,
            byte_len: 16 * 1024 * 1024,
            dxgi_format: 0,
            alias_barrier_needed: false,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
        }],
        textures: Vec::new(),
        samplers: Vec::new(),
        unsupported: Vec::new(),
        depth_bounds: None,
        raster_area: None,
        pair: None,
        records: None,
    };
    assert!(
        record_claimed_for_test(&host, mock, &list, list.unnamed(), plan, dispatch_meta()),
        "uncapped targeted ResourceHeap pass must fall back to unpooled staging under pool contention"
    );
    let staging = list.deferred.lock().unwrap().micro_captures[0]
        .staging
        .as_ref()
        .expect("unpooled staging")
        .buffer();
    assert_eq!(mock.destroy_count(staging), 0);
    list.reset();
    assert_eq!(mock.destroy_count(staging), 1, "unpooled staging destroyed immediately");
    drop(hog);
    let _ = session.finish_bytes();
}
