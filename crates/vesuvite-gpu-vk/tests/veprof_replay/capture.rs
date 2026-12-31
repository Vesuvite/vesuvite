use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use vesuvite_shader::{Container, FourCC, native_programs};
use serde::{Deserialize, Serialize};
use vesuvite_perf_format::pair::is_depth_contents;
use vesuvite_perf_format::v1::{
    BindingSourceKind, DispatchKind, ResourceKind, ShaderStageKind, UnsupportedBindingReason,
};
use vesuvite_perf_format::{
    BlobStore, ReadCapture, ReadError, StrictReadLimits, ValidatedPipelineInputs,
    read_capture_strict_bytes_with_blob_store, resolve_blob_dir,
    validate_pipeline_inputs_with_store,
};

use super::catalog::{
    ExpectedFile, PipelineCatalog, ShaderCatalog, canonical_stage_key, read_pinned_file,
};

#[derive(Clone, Copy, Debug)]
pub struct PinnedCapture {
    pub name: &'static str,
    pub path: &'static str,
    pub byte_len: u64,
    pub sha256: &'static str,
}

pub const LIVE_CAPTURE_1797237485: PinnedCapture = PinnedCapture {
    name: "vesuvite-1797237485.veprof",
    path: "/opt/vesuvite-lab/target/logs/vesuvite-1797237485.veprof",
    byte_len: 92_939_059,
    sha256: "6883dea778bdc612a654c06543175508d4068da71c011d1ddad3028239da8f98",
};

pub const LIVE_CAPTURE_1797237527: PinnedCapture = PinnedCapture {
    name: "vesuvite-1797237527.veprof",
    path: "/opt/vesuvite-lab/target/logs/vesuvite-1797237527.veprof",
    byte_len: 269_234_092,
    sha256: "b1cc578a1b06c50cd1a590bd8c1817108dc0642d88b0563515484cbae78b32b1",
};

pub const PINNED_SHADERS_CATALOG_BYTES: u64 = 197_246_440;
pub const PINNED_SHADERS_CATALOG_SHA256: &str =
    "78f5528a0e9160ddfcbb53f4e33f51ddcf1bcc93f6d8b270c7eae029c99d1cd4";

pub const PINNED_PIPELINES_CATALOG_BYTES: u64 = 57_518_238;
pub const PINNED_PIPELINES_CATALOG_SHA256: &str =
    "1bddb48815680ea951dbbafa4cdc1c6c5d4329b7b3458ba86b4af485dddfcace";

pub const LIVE_CAPTURE_STRICT_LIMITS: StrictReadLimits = StrictReadLimits {
    max_compressed_bytes: 512 * 1024 * 1024,
    max_inflated_bytes: 2 * 1024 * 1024 * 1024,
    max_retained_blob_bytes: 2 * 1024 * 1024 * 1024,
    max_decoded_mem_bytes: 2 * 1024 * 1024 * 1024,
    max_total_records: 2_000_000,
    max_input_blobs: 65_536,
    max_pipeline_inputs: 16_384,
    max_stages_per_sample: 16,
    max_bindings_per_sample: 65_536,
    max_unsupported_per_sample: 65_536,
    max_user_data_dwords_per_stage: 4_096,
    max_dispatch_args_per_sample: 64,
    max_sampler_words_per_binding: 64,
    require_footer: true,
};

const GIB: u64 = 1024 * 1024 * 1024;

/// Raises memory/size ceilings for opt-in unpinned sweeps without altering `LIVE_CAPTURE_STRICT_LIMITS`.
pub fn unpinned_sweep_limits(max_gib: Option<u64>) -> StrictReadLimits {
    let Some(gib) = max_gib else {
        return LIVE_CAPTURE_STRICT_LIMITS;
    };
    let base = LIVE_CAPTURE_STRICT_LIMITS;
    let bytes = gib.saturating_mul(GIB);
    StrictReadLimits {
        max_compressed_bytes: base.max_compressed_bytes.max(bytes / 4),
        max_inflated_bytes: base.max_inflated_bytes.max(bytes),
        max_retained_blob_bytes: base.max_retained_blob_bytes.max(bytes),
        max_decoded_mem_bytes: base.max_decoded_mem_bytes.max(bytes),
        ..base
    }
}

impl PinnedCapture {
    pub fn expected(&self) -> ExpectedFile<'static> {
        ExpectedFile {
            byte_len: self.byte_len,
            sha256: self.sha256,
        }
    }
}

pub const PINNED_SHADERS_CATALOG: ExpectedFile<'static> = ExpectedFile {
    byte_len: PINNED_SHADERS_CATALOG_BYTES,
    sha256: PINNED_SHADERS_CATALOG_SHA256,
};

pub const PINNED_PIPELINES_CATALOG: ExpectedFile<'static> = ExpectedFile {
    byte_len: PINNED_PIPELINES_CATALOG_BYTES,
    sha256: PINNED_PIPELINES_CATALOG_SHA256,
};

pub struct LoadedCapture {
    pub path: PathBuf,
    pub byte_len: u64,
    pub sha256: String,
    pub read: ReadCapture,
    pub blob_store: Option<BlobStore>,
    /// What the depth target of a sample held before its draw, by the sample's position; no shader input, so taken out of `read`.
    pub depth_before: BTreeMap<usize, Vec<vesuvite_perf_format::v1::BoundResourceInput>>,
}

impl LoadedCapture {
    pub fn validated_inputs(&self) -> Result<ValidatedPipelineInputs<'_>, ReadError> {
        validate_pipeline_inputs_with_store(&self.read.capture, self.blob_store.clone())
    }

    pub fn total_blob_count(&self) -> usize {
        let c = &self.read.capture;
        let mut unique: HashSet<&[u8]> = c.input_blobs.iter().map(|b| b.sha256.as_slice()).collect();
        for sample in &c.pipeline_inputs {
            for b in &sample.bindings {
                if b.byte_len > 0 && !b.blob_sha256.is_empty() {
                    unique.insert(b.blob_sha256.as_slice());
                }
            }
        }
        unique.len()
    }
}

pub fn load_capture_strict(
    path: &Path,
    expected: Option<ExpectedFile<'_>>,
    limits: StrictReadLimits,
) -> Result<LoadedCapture, String> {
    let blob_store = resolve_blob_dir(Some(path))
        .filter(|d| d.is_dir())
        .map(BlobStore::new);
    load_capture_strict_with_blob_store(path, expected, limits, blob_store)
}

pub fn load_capture_strict_with_blob_store(
    path: &Path,
    expected: Option<ExpectedFile<'_>>,
    limits: StrictReadLimits,
    blob_store: Option<BlobStore>,
) -> Result<LoadedCapture, String> {
    let (bytes, sha256) = read_pinned_file(path, limits.max_compressed_bytes, expected)
        .map_err(|e| format!("capture {e}"))?;
    let mut read = read_capture_strict_bytes_with_blob_store(&bytes, limits, blob_store.clone())
        .map_err(|e| format!("strict read failed for {}: {e}", path.display()))?;
    let depth_before = take_depth_contents(&mut read.capture.pipeline_inputs);
    if !depth_before.is_empty() {
        let n = depth_before.len();
        println!("NOTE: {}: {n} draw(s) recorded what the depth target held; only the benchmark loads it, other replays clear the target", path.display());
    }
    Ok(LoadedCapture {
        path: path.to_path_buf(),
        byte_len: bytes.len() as u64,
        sha256,
        read,
        blob_store,
        depth_before,
    })
}

fn take_depth_contents(samples: &mut [vesuvite_perf_format::v1::PipelineInputSample]) -> BTreeMap<usize, Vec<vesuvite_perf_format::v1::BoundResourceInput>> {
    let mut found = BTreeMap::new();
    for (i, s) in samples.iter_mut().enumerate() {
        s.unsupported_bindings.retain(|u| !is_depth_contents(u.source));
        let taken: Vec<_> = s.bindings.extract_if(.., |b| is_depth_contents(b.source)).collect();
        if !taken.is_empty() {
            found.insert(i, taken);
        }
    }
    found
}

pub fn proto_stage_to_catalog_idx(stage: ShaderStageKind) -> Option<u8> {
    match stage {
        ShaderStageKind::Vertex => Some(0),
        ShaderStageKind::Pixel => Some(1),
        ShaderStageKind::Geometry => Some(4),
        ShaderStageKind::Compute => Some(5),
        ShaderStageKind::Mesh => Some(7),
        ShaderStageKind::Unspecified | ShaderStageKind::Other => None,
    }
}

pub fn stage_label(stage: ShaderStageKind) -> &'static str {
    match stage {
        ShaderStageKind::Compute => "Compute",
        ShaderStageKind::Vertex => "Vertex",
        ShaderStageKind::Pixel => "Pixel",
        ShaderStageKind::Mesh => "Mesh",
        ShaderStageKind::Geometry => "Geometry",
        ShaderStageKind::Other => "Other",
        ShaderStageKind::Unspecified => "Unspecified",
    }
}

pub fn dispatch_kind_label(kind: DispatchKind) -> &'static str {
    match kind {
        DispatchKind::Unspecified => "Unspecified",
        DispatchKind::Dispatch => "Dispatch",
        DispatchKind::DispatchIndirect => "DispatchIndirect",
        DispatchKind::Draw => "Draw",
        DispatchKind::DrawIndexed => "DrawIndexed",
        DispatchKind::DrawIndirect => "DrawIndirect",
        DispatchKind::DrawIndexedIndirect => "DrawIndexedIndirect",
        DispatchKind::DispatchMesh => "DispatchMesh",
        DispatchKind::DispatchMeshIndirect => "DispatchMeshIndirect",
    }
}

pub fn binding_source_label(src: BindingSourceKind) -> &'static str {
    match src {
        BindingSourceKind::Unspecified => "Unspecified",
        BindingSourceKind::RootCbv => "RootCbv",
        BindingSourceKind::RootSrv => "RootSrv",
        BindingSourceKind::RootUav => "RootUav",
        BindingSourceKind::TableCbv => "TableCbv",
        BindingSourceKind::TableSrv => "TableSrv",
        BindingSourceKind::TableUav => "TableUav",
        BindingSourceKind::TableUavCounter => "TableUavCounter",
        BindingSourceKind::TableSampler => "TableSampler",
        BindingSourceKind::VertexBuffer => "VertexBuffer",
        BindingSourceKind::IndexBuffer => "IndexBuffer",
        BindingSourceKind::IndirectArgs => "IndirectArgs",
        BindingSourceKind::IndirectCount => "IndirectCount",
        BindingSourceKind::RenderTarget => "RenderTarget",
        BindingSourceKind::DepthTarget => "DepthTarget",
        BindingSourceKind::ResourceHeap => "resource_heap",
        BindingSourceKind::DepthBeforeDraw => "depth_before_draw",
        BindingSourceKind::SamplerHeap => "sampler_heap",
    }
}

pub fn resource_kind_label(kind: ResourceKind) -> &'static str {
    match kind {
        ResourceKind::Unspecified => "Unspecified",
        ResourceKind::Buffer => "Buffer",
        ResourceKind::Texture1d => "Texture1D",
        ResourceKind::Texture2d => "Texture2D",
        ResourceKind::Texture3d => "Texture3D",
        ResourceKind::Sampler => "Sampler",
    }
}

pub fn unsupported_reason_label(reason: UnsupportedBindingReason) -> &'static str {
    match reason {
        UnsupportedBindingReason::Unspecified => "Unspecified",
        UnsupportedBindingReason::PassCapExceeded => "PassCapExceeded",
        UnsupportedBindingReason::StagingPoolExhausted => "StagingPoolExhausted",
        UnsupportedBindingReason::MsaaImage => "MsaaImage",
        UnsupportedBindingReason::UnsupportedImageFormat => "UnsupportedImageFormat",
        UnsupportedBindingReason::ImageLayoutUndefined => "ImageLayoutUndefined",
        UnsupportedBindingReason::UnresolvedBacking => "UnresolvedBacking",
        UnsupportedBindingReason::DynamicHeapIndexing => "DynamicHeapIndexing",
        UnsupportedBindingReason::AccelerationStructure => "AccelerationStructure",
        UnsupportedBindingReason::GlobalAddressSpace => "GlobalAddressSpace",
        UnsupportedBindingReason::UnsupportedDimension => "UnsupportedDimension",
        UnsupportedBindingReason::ImageLayoutAmbiguous => "ImageLayoutAmbiguous",
        UnsupportedBindingReason::UnprovenBufferBacking => "UnprovenBufferBacking",
        UnsupportedBindingReason::MultiSubresourceView => "MultiSubresourceView",
    }
}

pub fn parse_shader_hash(raw: &str) -> Option<u64> {
    let trimmed = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
    if trimmed.is_empty() {
        return None;
    }
    u64::from_str_radix(trimmed, 16).ok()
}

#[derive(Default, Debug)]
pub struct ShaderPropsCensus {
    pub inspected_shaders: usize,
    pub valid_dxbc: usize,
    pub invalid_dxbc: usize,
    pub with_dxil_part: usize,
    pub native_parse_ok: usize,
    pub native_parse_err: usize,
    pub total_native_programs: usize,
    pub by_hw_stage: BTreeMap<String, usize>,
    pub wave64_programs: usize,
    pub wave32_programs: usize,
    pub max_vgprs: u16,
    pub max_root_params: usize,
    pub max_used_resources: usize,
    pub dynamic_heap_modes: BTreeMap<String, usize>,
}

#[derive(Default, Debug)]
pub struct CaptureCensus {
    pub label: String,
    pub total_samples: usize,
    pub unique_pipeline_ids: usize,
    pub unique_stage_hash_tuples: usize,
    pub unique_shader_hashes: usize,
    pub unparseable_shader_hash_refs: usize,
    pub total_input_blobs: usize,
    pub unique_input_blobs: usize,
    pub total_retained_blob_bytes: u64,
    pub unique_retained_blob_bytes: u64,
    pub max_bindings_per_sample: usize,
    pub max_stages_per_sample: usize,
    pub max_unsupported_per_sample: usize,
    pub max_user_data_dwords_per_stage: usize,
    pub max_dispatch_args_per_sample: usize,
    pub max_sampler_words_per_binding: usize,
    pub by_dispatch_kind: BTreeMap<String, usize>,
    pub by_stage_combo: BTreeMap<String, usize>,
    pub truncated_by_pass_cap: usize,
    pub samples_zero_unsupported: usize,
    pub samples_with_unsupported: usize,
    pub by_unsupported_reason: BTreeMap<String, usize>,
    pub by_unsupported_detail: BTreeMap<(String, String, String), usize>,
    pub by_binding_source_and_resource: BTreeMap<(String, String), usize>,
    pub unique_dxgi_formats: BTreeMap<u32, usize>,
    pub resolved_shader_hashes: usize,
    pub missing_shader_hashes: Vec<u64>,
    pub pipeline_matches_zero: usize,
    pub pipeline_matches_one: usize,
    pub pipeline_matches_multi: usize,
    pub pipeline_unmappable_stage_tuples: usize,
    pub clean_samples_total: usize,
    pub clean_by_stage_combo: BTreeMap<String, usize>,
    pub clean_fully_resolved_by_stage_combo: BTreeMap<String, usize>,
    pub shader_props: ShaderPropsCensus,
}

impl CaptureCensus {
    pub fn from_captures(
        label: impl Into<String>,
        captures: &[&LoadedCapture],
        shaders: &ShaderCatalog,
        pipelines: &PipelineCatalog,
    ) -> Self {
        let mut census = Self {
            label: label.into(),
            ..Self::default()
        };
        let mut pipeline_ids: BTreeSet<u64> = BTreeSet::new();
        let mut stage_tuples: BTreeSet<Vec<(i32, Option<u64>)>> = BTreeSet::new();
        let mut shader_hashes: BTreeSet<u64> = BTreeSet::new();
        let mut unique_blobs: BTreeMap<Vec<u8>, u64> = BTreeMap::new();

        for cap in captures {
            let c = &cap.read.capture;
            let strings = &cap.read.strings;
            let mut inline_hashes: HashSet<&[u8]> = HashSet::with_capacity(c.input_blobs.len());
            census.total_input_blobs += c.input_blobs.len();
            for blob in &c.input_blobs {
                inline_hashes.insert(blob.sha256.as_slice());
                census.total_retained_blob_bytes += blob.byte_len;
                unique_blobs.entry(blob.sha256.clone()).or_insert(blob.byte_len);
            }
            let mut external_blobs: BTreeMap<&[u8], u64> = BTreeMap::new();
            for sample in &c.pipeline_inputs {
                for b in &sample.bindings {
                    if b.byte_len > 0
                        && !b.blob_sha256.is_empty()
                        && !inline_hashes.contains(b.blob_sha256.as_slice())
                    {
                        external_blobs.entry(b.blob_sha256.as_slice()).or_insert(b.byte_len);
                    }
                }
            }
            census.total_input_blobs += external_blobs.len();
            for (sha, byte_len) in external_blobs {
                census.total_retained_blob_bytes += byte_len;
                unique_blobs.entry(sha.to_vec()).or_insert(byte_len);
            }

            for sample in &c.pipeline_inputs {
                census.total_samples += 1;
                pipeline_ids.insert(sample.pipeline_id);
                census.max_bindings_per_sample =
                    census.max_bindings_per_sample.max(sample.bindings.len());
                census.max_stages_per_sample =
                    census.max_stages_per_sample.max(sample.stages.len());
                census.max_unsupported_per_sample = census
                    .max_unsupported_per_sample
                    .max(sample.unsupported_bindings.len());
                census.max_dispatch_args_per_sample = census
                    .max_dispatch_args_per_sample
                    .max(sample.dispatch_args.len());

                let dk = DispatchKind::try_from(sample.dispatch_kind)
                    .unwrap_or(DispatchKind::Unspecified);
                *census
                    .by_dispatch_kind
                    .entry(dispatch_kind_label(dk).to_owned())
                    .or_insert(0) += 1;

                if sample.truncated_by_pass_cap {
                    census.truncated_by_pass_cap += 1;
                }
                if sample.unsupported_bindings.is_empty() {
                    census.samples_zero_unsupported += 1;
                } else {
                    census.samples_with_unsupported += 1;
                }

                let mut stage_names = Vec::with_capacity(sample.stages.len());
                let mut tuple_key = Vec::with_capacity(sample.stages.len());
                let mut catalog_stages = Vec::with_capacity(sample.stages.len());
                let mut all_shaders_resolved = !sample.stages.is_empty();
                let mut all_stages_mappable = !sample.stages.is_empty();

                for st in &sample.stages {
                    census.max_user_data_dwords_per_stage =
                        census.max_user_data_dwords_per_stage.max(st.user_data.len());
                    let sk = ShaderStageKind::try_from(st.stage)
                        .unwrap_or(ShaderStageKind::Unspecified);
                    stage_names.push(stage_label(sk));
                    let parsed_hash = strings
                        .resolve(st.shader_hash_id)
                        .and_then(parse_shader_hash);
                    match parsed_hash {
                        Some(h) => {
                            shader_hashes.insert(h);
                            if shaders.get(h).is_none() {
                                all_shaders_resolved = false;
                            }
                            if let Some(idx) = proto_stage_to_catalog_idx(sk) {
                                catalog_stages.push((idx, h));
                            } else {
                                all_stages_mappable = false;
                            }
                        }
                        None => {
                            census.unparseable_shader_hash_refs += 1;
                            all_shaders_resolved = false;
                            all_stages_mappable = false;
                        }
                    }
                    tuple_key.push((st.stage, parsed_hash));
                }
                tuple_key.sort_unstable();
                stage_tuples.insert(tuple_key);

                let combo = if stage_names.is_empty() {
                    "(none)".to_owned()
                } else {
                    stage_names.join("+")
                };
                *census.by_stage_combo.entry(combo.clone()).or_insert(0) += 1;

                let is_clean = !sample.truncated_by_pass_cap
                    && sample.unsupported_bindings.is_empty();
                if is_clean {
                    census.clean_samples_total += 1;
                    *census.clean_by_stage_combo.entry(combo.clone()).or_insert(0) += 1;
                    let pipeline_resolved = all_stages_mappable
                        && !pipelines.lookup(&catalog_stages).is_empty();
                    if all_shaders_resolved && pipeline_resolved {
                        *census
                            .clean_fully_resolved_by_stage_combo
                            .entry(combo)
                            .or_insert(0) += 1;
                    }
                }

                for b in &sample.bindings {
                    census.max_sampler_words_per_binding = census
                        .max_sampler_words_per_binding
                        .max(b.sampler_words.len());
                    let src = BindingSourceKind::try_from(b.source)
                        .unwrap_or(BindingSourceKind::Unspecified);
                    let rk = ResourceKind::try_from(b.resource_kind)
                        .unwrap_or(ResourceKind::Unspecified);
                    *census
                        .by_binding_source_and_resource
                        .entry((
                            binding_source_label(src).to_owned(),
                            resource_kind_label(rk).to_owned(),
                        ))
                        .or_insert(0) += 1;
                    if b.dxgi_format != 0 {
                        *census.unique_dxgi_formats.entry(b.dxgi_format).or_insert(0) += 1;
                    }
                }

                for u in &sample.unsupported_bindings {
                    let src = BindingSourceKind::try_from(u.source)
                        .unwrap_or(BindingSourceKind::Unspecified);
                    let reason = UnsupportedBindingReason::try_from(u.reason)
                        .unwrap_or(UnsupportedBindingReason::Unspecified);
                    let detail = strings.resolve(u.detail_id).unwrap_or("").to_owned();
                    *census
                        .by_unsupported_reason
                        .entry(unsupported_reason_label(reason).to_owned())
                        .or_insert(0) += 1;
                    *census
                        .by_unsupported_detail
                        .entry((
                            binding_source_label(src).to_owned(),
                            unsupported_reason_label(reason).to_owned(),
                            detail,
                        ))
                        .or_insert(0) += 1;
                }
            }
        }

        census.unique_pipeline_ids = pipeline_ids.len();
        census.unique_stage_hash_tuples = stage_tuples.len();
        census.unique_shader_hashes = shader_hashes.len();
        census.unique_input_blobs = unique_blobs.len();
        census.unique_retained_blob_bytes = unique_blobs.values().sum();

        for &h in &shader_hashes {
            if let Some(bytes) = shaders.get(h) {
                census.resolved_shader_hashes += 1;
                inspect_shader_props(bytes, &mut census.shader_props);
            } else {
                census.missing_shader_hashes.push(h);
            }
        }

        for tuple in &stage_tuples {
            let mut key = Vec::with_capacity(tuple.len());
            let mut mappable = !tuple.is_empty();
            for &(stage_raw, hash_opt) in tuple {
                let sk = ShaderStageKind::try_from(stage_raw)
                    .unwrap_or(ShaderStageKind::Unspecified);
                match (proto_stage_to_catalog_idx(sk), hash_opt) {
                    (Some(idx), Some(h)) => key.push((idx, h)),
                    _ => {
                        mappable = false;
                        break;
                    }
                }
            }
            if !mappable {
                census.pipeline_unmappable_stage_tuples += 1;
                continue;
            }
            let canon = canonical_stage_key(&key);
            let matches = pipelines.lookup(&canon).len();
            match matches {
                0 => census.pipeline_matches_zero += 1,
                1 => census.pipeline_matches_one += 1,
                _ => census.pipeline_matches_multi += 1,
            }
        }

        census
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== CaptureCensus: {} ===", self.label);
        let _ = writeln!(
            out,
            "samples={} unique_pipeline_ids={} unique_stage_tuples={} unique_shaders={} unparseable_shader_refs={}",
            self.total_samples,
            self.unique_pipeline_ids,
            self.unique_stage_hash_tuples,
            self.unique_shader_hashes,
            self.unparseable_shader_hash_refs
        );
        let _ = writeln!(
            out,
            "input_blobs={} (unique={}) retained_blob_bytes={} (unique={})",
            self.total_input_blobs,
            self.unique_input_blobs,
            self.total_retained_blob_bytes,
            self.unique_retained_blob_bytes
        );
        let _ = writeln!(
            out,
            "max_per_sample: bindings={} stages={} unsupported={} user_data_dwords={} dispatch_args={} sampler_words={}",
            self.max_bindings_per_sample,
            self.max_stages_per_sample,
            self.max_unsupported_per_sample,
            self.max_user_data_dwords_per_stage,
            self.max_dispatch_args_per_sample,
            self.max_sampler_words_per_binding
        );
        let _ = writeln!(
            out,
            "quality: truncated_by_pass_cap={} zero_unsupported={} with_unsupported={} clean_total={}",
            self.truncated_by_pass_cap,
            self.samples_zero_unsupported,
            self.samples_with_unsupported,
            self.clean_samples_total
        );

        let _ = writeln!(out, "dispatch_kinds:");
        for (k, v) in &self.by_dispatch_kind {
            let _ = writeln!(out, "  {k}: {v}");
        }

        let _ = writeln!(out, "stage_combos:");
        for (k, v) in &self.by_stage_combo {
            let clean = self.clean_by_stage_combo.get(k).copied().unwrap_or(0);
            let clean_resolved = self
                .clean_fully_resolved_by_stage_combo
                .get(k)
                .copied()
                .unwrap_or(0);
            let _ = writeln!(
                out,
                "  {k}: total={v} clean={clean} clean_and_catalog_resolved={clean_resolved}"
            );
        }

        let _ = writeln!(out, "unsupported_reasons:");
        for (k, v) in &self.by_unsupported_reason {
            let _ = writeln!(out, "  {k}: {v}");
        }

        let mut top_details: Vec<_> = self.by_unsupported_detail.iter().collect();
        top_details.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let _ = writeln!(out, "unsupported_top_entries (top 25):");
        for ((src, reason, detail), count) in top_details.into_iter().take(25) {
            let _ = writeln!(out, "  [{count}] {src} / {reason} / {detail:?}");
        }

        let _ = writeln!(out, "binding_source_x_resource:");
        for ((src, rk), count) in &self.by_binding_source_and_resource {
            let _ = writeln!(out, "  {src} x {rk}: {count}");
        }

        let _ = writeln!(
            out,
            "unique_dxgi_formats ({} distinct): {:?}",
            self.unique_dxgi_formats.len(),
            self.unique_dxgi_formats
        );

        let _ = writeln!(
            out,
            "catalog_resolution: shaders_resolved={}/{} (missing={}) pipelines_0={} pipelines_1={} pipelines_multi={} pipelines_unmappable={}",
            self.resolved_shader_hashes,
            self.unique_shader_hashes,
            self.missing_shader_hashes.len(),
            self.pipeline_matches_zero,
            self.pipeline_matches_one,
            self.pipeline_matches_multi,
            self.pipeline_unmappable_stage_tuples
        );
        if !self.missing_shader_hashes.is_empty() {
            let sample_missing: Vec<String> = self
                .missing_shader_hashes
                .iter()
                .take(10)
                .map(|h| format!("{h:016x}"))
                .collect();
            let _ = writeln!(out, "  missing_shader_hashes (up to 10): {sample_missing:?}");
        }

        let sp = &self.shader_props;
        let _ = writeln!(
            out,
            "resolved_shader_props: inspected={} valid_dxbc={} invalid_dxbc={} with_dxil={} native_ok={} native_err={} native_programs={} wave64={} wave32={} max_vgprs={} max_root_params={} max_used_resources={}",
            sp.inspected_shaders,
            sp.valid_dxbc,
            sp.invalid_dxbc,
            sp.with_dxil_part,
            sp.native_parse_ok,
            sp.native_parse_err,
            sp.total_native_programs,
            sp.wave64_programs,
            sp.wave32_programs,
            sp.max_vgprs,
            sp.max_root_params,
            sp.max_used_resources
        );
        let _ = writeln!(out, "  native_by_hw_stage: {:?}", sp.by_hw_stage);
        let _ = writeln!(out, "  dynamic_heap_modes: {:?}", sp.dynamic_heap_modes);
        out
    }
}

/// Unsupported-binding entries split by whether some translated stage reads the slot (Diff-required) or none does.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnsupportedReadSplit {
    pub total_unsupported_entries: usize,
    pub required_entries: usize,
    pub unread_entries: usize,
    pub required_by_reason: BTreeMap<String, usize>,
    pub unread_by_reason: BTreeMap<String, usize>,
    pub samples_with_only_unread_unsupported: usize,
    pub samples_with_required_unsupported: usize,
}

impl UnsupportedReadSplit {
    /// Folds one sample's unsupported entries as `(reason, required)`; a sample with none is not counted.
    pub fn add_sample(&mut self, entries: impl IntoIterator<Item = (UnsupportedBindingReason, bool)>) {
        let mut any = false;
        let mut any_required = false;
        for (reason, required) in entries {
            any = true;
            any_required |= required;
            self.total_unsupported_entries += 1;
            let (count, by_reason) = if required {
                (&mut self.required_entries, &mut self.required_by_reason)
            } else {
                (&mut self.unread_entries, &mut self.unread_by_reason)
            };
            *count += 1;
            *by_reason.entry(unsupported_reason_label(reason).to_owned()).or_insert(0) += 1;
        }
        match (any, any_required) {
            (false, _) => {}
            (true, true) => self.samples_with_required_unsupported += 1,
            (true, false) => self.samples_with_only_unread_unsupported += 1,
        }
    }

    pub fn format_report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== Unsupported read-slot vs unread-slot split ===");
        let _ = writeln!(
            out,
            "entries: total={} required(read)={} unread={}",
            self.total_unsupported_entries, self.required_entries, self.unread_entries
        );
        let _ = writeln!(
            out,
            "samples: with_required_unsupported={} only_unread_unsupported={}",
            self.samples_with_required_unsupported, self.samples_with_only_unread_unsupported
        );
        for (label, map) in [("required_by_reason", &self.required_by_reason), ("unread_by_reason", &self.unread_by_reason)] {
            let _ = writeln!(out, "{label}:");
            for (k, v) in map {
                let _ = writeln!(out, "  {k}: {v}");
            }
        }
        out
    }
}

fn inspect_shader_props(bytes: &[u8], props: &mut ShaderPropsCensus) {
    props.inspected_shaders += 1;
    let Ok(container) = Container::parse(bytes) else {
        props.invalid_dxbc += 1;
        return;
    };
    props.valid_dxbc += 1;
    let Some(dxil) = container.part(FourCC::DXIL) else {
        return;
    };
    props.with_dxil_part += 1;
    let Ok(progs) = native_programs(dxil.data) else {
        props.native_parse_err += 1;
        return;
    };
    props.native_parse_ok += 1;
    for p in &progs {
        props.total_native_programs += 1;
        *props
            .by_hw_stage
            .entry(format!("{:?}", p.stage))
            .or_insert(0) += 1;
        if p.wave64 {
            props.wave64_programs += 1;
        } else {
            props.wave32_programs += 1;
        }
        props.max_vgprs = props.max_vgprs.max(p.vgprs);
        props.max_root_params = props.max_root_params.max(p.layout.len());
        let used_count = p.resources().count();
        props.max_used_resources = props.max_used_resources.max(used_count);
        let dh = p.dynamic_heap();
        let mode = format!(
            "known={} uav_any={} read_buf={} read_img={} dyn_tbl_read={} dyn_tbl_uav={}",
            dh.known,
            dh.uav_any,
            dh.read_buffer,
            dh.read_image,
            dh.dynamic_table_read,
            dh.dynamic_table_uav
        );
        *props.dynamic_heap_modes.entry(mode).or_insert(0) += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpinned_sweep_limits_raises_caps_without_changing_strict_defaults() {
        let base = LIVE_CAPTURE_STRICT_LIMITS;
        assert_eq!(unpinned_sweep_limits(None), base);
        assert_eq!(unpinned_sweep_limits(Some(1)), base);
        assert_eq!(unpinned_sweep_limits(Some(2)), base);

        let raised = unpinned_sweep_limits(Some(4));
        let four_gib = 4 * 1024 * 1024 * 1024;
        assert_eq!(raised.max_inflated_bytes, four_gib);
        assert_eq!(raised.max_retained_blob_bytes, four_gib);
        assert_eq!(raised.max_decoded_mem_bytes, four_gib);
        assert_eq!(raised.max_compressed_bytes, four_gib / 4);
        assert_eq!(raised.max_total_records, base.max_total_records);
        assert_eq!(raised.max_input_blobs, base.max_input_blobs);
        assert_eq!(raised.max_pipeline_inputs, base.max_pipeline_inputs);
        assert_eq!(raised.max_stages_per_sample, base.max_stages_per_sample);
        assert_eq!(raised.max_bindings_per_sample, base.max_bindings_per_sample);
        assert_eq!(raised.max_unsupported_per_sample, base.max_unsupported_per_sample);
        assert_eq!(raised.max_user_data_dwords_per_stage, base.max_user_data_dwords_per_stage);
        assert_eq!(raised.max_dispatch_args_per_sample, base.max_dispatch_args_per_sample);
        assert_eq!(raised.max_sampler_words_per_binding, base.max_sampler_words_per_binding);
        assert_eq!(raised.require_footer, base.require_footer);

        assert_eq!(LIVE_CAPTURE_STRICT_LIMITS.max_compressed_bytes, 512 * 1024 * 1024);
        assert_eq!(LIVE_CAPTURE_STRICT_LIMITS.max_inflated_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(LIVE_CAPTURE_STRICT_LIMITS.max_retained_blob_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(LIVE_CAPTURE_STRICT_LIMITS.max_decoded_mem_bytes, 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn live_capture_strict_limits_match_resource_heap_defaults_and_label() {
        let defaults = StrictReadLimits::default();
        assert_eq!(LIVE_CAPTURE_STRICT_LIMITS.max_bindings_per_sample, 65_536);
        assert_eq!(LIVE_CAPTURE_STRICT_LIMITS.max_unsupported_per_sample, 65_536);
        assert_eq!(
            LIVE_CAPTURE_STRICT_LIMITS.max_bindings_per_sample,
            defaults.max_bindings_per_sample
        );
        assert_eq!(
            LIVE_CAPTURE_STRICT_LIMITS.max_unsupported_per_sample,
            defaults.max_unsupported_per_sample
        );
        assert_eq!(binding_source_label(BindingSourceKind::ResourceHeap), "resource_heap");
    }

    #[test]
    fn unsupported_read_split_counts_entries_and_samples_by_read_slot() {
        use UnsupportedBindingReason as R;
        let mut split = UnsupportedReadSplit::default();
        split.add_sample([(R::MsaaImage, false), (R::PassCapExceeded, false)]);
        split.add_sample([(R::MsaaImage, true), (R::DynamicHeapIndexing, false)]);
        split.add_sample(std::iter::empty());
        assert_eq!(
            (split.total_unsupported_entries, split.required_entries, split.unread_entries),
            (4, 1, 3)
        );
        assert_eq!(
            (split.samples_with_only_unread_unsupported, split.samples_with_required_unsupported),
            (1, 1)
        );
        assert_eq!(split.required_by_reason, BTreeMap::from([("MsaaImage".to_owned(), 1)]));
        assert_eq!(split.unread_by_reason.get("MsaaImage"), Some(&1));
        assert_eq!(split.unread_by_reason.get("PassCapExceeded"), Some(&1));
        let json = serde_json::to_string(&split).unwrap();
        assert_eq!(serde_json::from_str::<UnsupportedReadSplit>(&json).unwrap(), split);
        assert!(split.format_report().contains("required(read)=1 unread=3"));
    }
}
