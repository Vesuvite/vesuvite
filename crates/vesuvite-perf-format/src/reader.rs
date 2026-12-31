use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::mem::size_of;
use std::path::Path;

use flate2::{Crc, Decompress, FlushDecompress, Status};
use prost::Message;

use crate::blob_store::{BlobStore, resolve_blob_dir};
use crate::hash::{content_hash, format_hash_hex};
use crate::interner::StringTable;
use crate::v1::{self, Capture, FORMAT, FORMAT_PIECES};

mod pair_wire;
mod records_wire;

const GZIP_MAGIC: [u8; 3] = [0x1f, 0x8b, 0x08];
const STRICT_CHUNK_BYTES: usize = 16 * 1024;
const PAYLOAD_SCRATCH_RETAIN_CAP: usize = 64 * 1024;

pub const PROTO3_MAX_FIELD_NUMBER: u64 = (1 << 29) - 1;
pub(crate) const DEFAULT_MAX_INPUT_BLOBS: usize = 65_536;
pub(crate) const DEFAULT_MAX_PIPELINE_INPUTS: usize = 16_384;
pub(crate) const DEFAULT_MAX_STAGES_PER_SAMPLE: usize = 16;
pub(crate) const DEFAULT_MAX_BINDINGS_PER_SAMPLE: usize = 65_536;
pub(crate) const DEFAULT_MAX_UNSUPPORTED_PER_SAMPLE: usize = 65_536;
pub(crate) const DEFAULT_MAX_USER_DATA_DWORDS_PER_STAGE: usize = 4_096;
pub(crate) const DEFAULT_MAX_DISPATCH_ARGS_PER_SAMPLE: usize = 64;
pub(crate) const DEFAULT_MAX_SAMPLER_WORDS_PER_BINDING: usize = 64;
pub(crate) const MAX_BLEND_CONSTANTS_PER_SAMPLE: usize = 4;
pub(crate) const MAX_DEPTH_BOUNDS_PER_SAMPLE: usize = 2;
pub(crate) const MAX_GRAPHICS_RENDER_TARGETS: usize = 8;
pub(crate) const MAX_GRAPHICS_INPUT_LAYOUT_ELEMENTS: usize = 64;
pub(crate) const MAX_GRAPHICS_SEMANTIC_NAME_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrictReadLimits {
    pub max_compressed_bytes: u64,
    pub max_inflated_bytes: u64,
    pub max_retained_blob_bytes: u64,
    pub max_decoded_mem_bytes: u64,
    pub max_total_records: usize,
    pub max_input_blobs: usize,
    pub max_pipeline_inputs: usize,
    pub max_stages_per_sample: usize,
    pub max_bindings_per_sample: usize,
    pub max_unsupported_per_sample: usize,
    pub max_user_data_dwords_per_stage: usize,
    pub max_dispatch_args_per_sample: usize,
    pub max_sampler_words_per_binding: usize,
    pub require_footer: bool,
}

impl Default for StrictReadLimits {
    fn default() -> Self {
        Self {
            max_compressed_bytes: 256 * 1024 * 1024,
            max_inflated_bytes: 512 * 1024 * 1024,
            max_retained_blob_bytes: 256 * 1024 * 1024,
            max_decoded_mem_bytes: 512 * 1024 * 1024,
            max_total_records: 2_000_000,
            max_input_blobs: DEFAULT_MAX_INPUT_BLOBS,
            max_pipeline_inputs: DEFAULT_MAX_PIPELINE_INPUTS,
            max_stages_per_sample: DEFAULT_MAX_STAGES_PER_SAMPLE,
            max_bindings_per_sample: DEFAULT_MAX_BINDINGS_PER_SAMPLE,
            max_unsupported_per_sample: DEFAULT_MAX_UNSUPPORTED_PER_SAMPLE,
            max_user_data_dwords_per_stage: DEFAULT_MAX_USER_DATA_DWORDS_PER_STAGE,
            max_dispatch_args_per_sample: DEFAULT_MAX_DISPATCH_ARGS_PER_SAMPLE,
            max_sampler_words_per_binding: DEFAULT_MAX_SAMPLER_WORDS_PER_BINDING,
            require_footer: true,
        }
    }
}

#[derive(Debug)]
pub enum ReadError {
    Io(io::Error),
    InvalidMagic,
    CorruptGzip(String),
    UnsupportedFormat(u32),
    TruncatedStream(String),
    CorruptProtobuf(String),
    LimitExceeded {
        kind: &'static str,
        limit: u64,
    },
    IncompleteCapture(String),
    InvalidBlob {
        hash_hex: String,
        reason: String,
    },
    MissingBlob {
        sample_index: usize,
        binding_index: usize,
        hash_hex: String,
    },
    InvalidSample {
        sample_index: usize,
        reason: String,
    },
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::Io(err) => write!(f, "io error: {err}"),
            ReadError::InvalidMagic => write!(f, "invalid gzip magic header"),
            ReadError::CorruptGzip(msg) => write!(f, "corrupt gzip stream: {msg}"),
            ReadError::UnsupportedFormat(fmt_ver) => {
                write!(f, "unsupported veprof capture format version {fmt_ver}")
            }
            ReadError::TruncatedStream(msg) => write!(f, "truncated capture stream: {msg}"),
            ReadError::CorruptProtobuf(msg) => write!(f, "corrupt protobuf stream: {msg}"),
            ReadError::LimitExceeded { kind, limit } => {
                write!(f, "capture limit exceeded ({kind} > {limit})")
            }
            ReadError::IncompleteCapture(msg) => write!(f, "incomplete capture: {msg}"),
            ReadError::InvalidBlob { hash_hex, reason } => {
                write!(f, "invalid input blob {hash_hex}: {reason}")
            }
            ReadError::MissingBlob {
                sample_index,
                binding_index,
                hash_hex,
            } => write!(
                f,
                "missing input blob {hash_hex} referenced by sample {sample_index} binding {binding_index}"
            ),
            ReadError::InvalidSample {
                sample_index,
                reason,
            } => write!(f, "invalid pipeline input sample {sample_index}: {reason}"),
        }
    }
}

impl std::error::Error for ReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ReadError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ReadError {
    fn from(err: io::Error) -> Self {
        ReadError::Io(err)
    }
}

#[derive(Debug, Clone)]
pub struct ReadCapture {
    pub capture: Capture,
    pub strings: StringTable,
    pub truncated: bool,
    pub finished: bool,
    pub salvaged_fields: usize,
}

#[derive(Debug, Clone)]
pub struct ValidatedPipelineInputs<'a> {
    pub blobs_by_hash: HashMap<[u8; 32], &'a v1::PipelineInputBlob>,
    pub samples: &'a [v1::PipelineInputSample],
    external_blobs: HashMap<[u8; 32], u64>,
    blob_store: Option<BlobStore>,
}

impl<'a> ValidatedPipelineInputs<'a> {
    pub fn blob(&self, sha256: &[u8]) -> Option<&'a v1::PipelineInputBlob> {
        let key: [u8; 32] = sha256.try_into().ok()?;
        self.blobs_by_hash.get(&key).copied()
    }

    pub fn blob_bytes(&self, sha256: &[u8]) -> Option<&'a [u8]> {
        self.blob(sha256).map(|b| b.data.as_slice())
    }

    pub fn blob_len(&self, sha256: &[u8]) -> Option<u64> {
        let key: [u8; 32] = sha256.try_into().ok()?;
        if let Some(blob) = self.blobs_by_hash.get(&key) {
            Some(blob.data.len() as u64)
        } else {
            self.external_blobs.get(&key).copied()
        }
    }

    pub fn read_blob(&self, sha256: &[u8]) -> Result<Option<Cow<'a, [u8]>>, ReadError> {
        let Ok(key): Result<[u8; 32], _> = sha256.try_into() else {
            return Ok(None);
        };
        if let Some(blob) = self.blobs_by_hash.get(&key) {
            return Ok(Some(Cow::Borrowed(blob.data.as_slice())));
        }
        if let Some(&expected_len) = self.external_blobs.get(&key) {
            let Some(ref store) = self.blob_store else {
                return Err(ReadError::MissingBlob {
                    sample_index: 0,
                    binding_index: 0,
                    hash_hex: format_hash_hex(&key),
                });
            };
            return match store.get_verified(&key, expected_len) {
                Ok(bytes) => Ok(Some(Cow::Owned(bytes))),
                Err(err) => Err(self.with_all_it_spoils(store, &key, err)),
            };
        }
        Ok(None)
    }

    /// `err` of the blob `key`, and if a piece of it is damaged every sample that reads that piece, through whatever blob: draws share them.
    fn with_all_it_spoils(&self, store: &BlobStore, key: &[u8; 32], err: ReadError) -> ReadError {
        let ReadError::InvalidBlob { hash_hex, reason } = err else { return err };
        let damaged = store.damaged_pieces(key);
        if damaged.is_empty() {
            return ReadError::InvalidBlob { hash_hex, reason };
        }
        let spoilt: HashSet<&[u8; 32]> = self.external_blobs.keys().filter(|blob| *blob == key || store.has_any_of(blob, &damaged)).collect();
        let reads = |sample: &v1::PipelineInputSample| sample.bindings.iter().any(|b| b.blob_sha256.as_slice().try_into().is_ok_and(|hash: &[u8; 32]| spoilt.contains(hash)));
        let samples: Vec<String> = self.samples.iter().enumerate().filter(|(_, sample)| reads(sample)).map(|(at, sample)| format!("{at} (pipeline {})", sample.pipeline_id)).collect();
        ReadError::InvalidBlob { hash_hex, reason: format!("{reason}; {} damaged piece(s) spoil {} sample(s): {}", damaged.len(), samples.len(), samples.join(", ")) }
    }

    pub fn external_blob_count(&self) -> usize {
        self.external_blobs.len()
    }

    pub fn total_blob_count(&self) -> usize {
        self.blobs_by_hash.len() + self.external_blobs.len()
    }
}

/// Whether this reader knows captures of `format`.
fn reads(format: u32) -> bool {
    matches!(format, FORMAT | FORMAT_PIECES)
}

pub fn read_capture_file(path: &Path) -> Result<ReadCapture, ReadError> {
    let bytes = fs::read(path)?;
    read_capture_bytes(&bytes)
}

pub fn read_capture_bytes(bytes: &[u8]) -> Result<ReadCapture, ReadError> {
    if bytes.len() < GZIP_MAGIC.len() || bytes[..3] != GZIP_MAGIC {
        return Err(ReadError::InvalidMagic);
    }
    let (inflated, gz_truncated) = inflate_gzip_salvaging(bytes)?;
    parse_capture_fields(&inflated, gz_truncated)
}

pub fn read_capture_strict_bytes(bytes: &[u8]) -> Result<ReadCapture, ReadError> {
    read_capture_strict_bytes_with_limits(bytes, StrictReadLimits::default())
}

pub fn read_capture_strict_bytes_with_limits(
    bytes: &[u8],
    limits: StrictReadLimits,
) -> Result<ReadCapture, ReadError> {
    read_capture_strict_bytes_with_blob_store(bytes, limits, None)
}

pub fn read_capture_strict_bytes_with_blob_store(
    bytes: &[u8],
    limits: StrictReadLimits,
    blob_store: Option<BlobStore>,
) -> Result<ReadCapture, ReadError> {
    if bytes.len() as u64 > limits.max_compressed_bytes {
        return Err(ReadError::LimitExceeded {
            kind: "compressed_bytes",
            limit: limits.max_compressed_bytes,
        });
    }
    read_capture_strict_reader_with_stats_and_store(bytes, limits, blob_store)
}

pub fn read_capture_strict_file(path: &Path) -> Result<ReadCapture, ReadError> {
    read_capture_strict_file_with_limits(path, StrictReadLimits::default())
}

pub fn read_capture_strict_file_with_limits(
    path: &Path,
    limits: StrictReadLimits,
) -> Result<ReadCapture, ReadError> {
    let blob_store = resolve_blob_dir(Some(path))
        .filter(|dir| dir.is_dir())
        .map(BlobStore::new);
    read_capture_strict_file_with_blob_store(path, limits, blob_store)
}

pub fn read_capture_strict_file_with_blob_store(
    path: &Path,
    limits: StrictReadLimits,
    blob_store: Option<BlobStore>,
) -> Result<ReadCapture, ReadError> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if meta.is_file() && meta.len() > limits.max_compressed_bytes {
        return Err(ReadError::LimitExceeded {
            kind: "compressed_bytes",
            limit: limits.max_compressed_bytes,
        });
    }
    read_capture_strict_reader_with_stats_and_store(BufReader::new(file), limits, blob_store)
}

pub fn read_capture_strict_reader<R: Read>(
    reader: R,
    limits: StrictReadLimits,
) -> Result<ReadCapture, ReadError> {
    read_capture_strict_reader_with_stats_and_store(reader, limits, None)
}

pub fn read_capture_strict_reader_with_stats_and_store<R: Read>(
    reader: R,
    limits: StrictReadLimits,
    blob_store: Option<BlobStore>,
) -> Result<ReadCapture, ReadError> {
    read_capture_strict_reader_inner(reader, limits, blob_store).map(|(read, _)| read)
}

#[cfg(test)]
fn read_capture_strict_reader_with_stats<R: Read>(
    reader: R,
    limits: StrictReadLimits,
) -> Result<(ReadCapture, usize), ReadError> {
    read_capture_strict_reader_inner(reader, limits, None)
}

fn read_capture_strict_reader_inner<R: Read>(
    reader: R,
    limits: StrictReadLimits,
    blob_store: Option<BlobStore>,
) -> Result<(ReadCapture, usize), ReadError> {
    let mut stream = StrictInflatedStream::new(reader, limits);
    let mut capture = Capture::default();
    let mut strings = StringTable::new();
    let mut budget = DecodeBudget::default();
    let mut saw_format = false;
    let mut salvaged_fields = 0usize;
    let mut payload_buf: Vec<u8> = Vec::new();
    let mut peak_payload_buf_cap = 0usize;

    while let Some(tag) = stream.read_varint_opt()? {
        let field_number = tag >> 3;
        let wire_type = tag & 0x7;
        if field_number == 0 || field_number > PROTO3_MAX_FIELD_NUMBER {
            return Err(ReadError::CorruptProtobuf(
                "field number out of range".into(),
            ));
        }

        match field_number {
            1 => {
                if wire_type != 0 {
                    return Err(ReadError::CorruptProtobuf(
                        "wrong wire type for Capture.format".into(),
                    ));
                }
                let val = stream.read_varint_required()?;
                if val > u64::from(u32::MAX) {
                    return Err(ReadError::CorruptProtobuf("format overflows u32".into()));
                }
                let fmt_ver = val as u32;
                if !reads(fmt_ver) {
                    return Err(ReadError::UnsupportedFormat(fmt_ver));
                }
                capture.format = fmt_ver;
                saw_format = true;
                salvaged_fields = salvaged_fields.saturating_add(1);
            }
            2..=15 => {
                if wire_type != 2 {
                    return Err(ReadError::CorruptProtobuf(
                        "wrong wire type for known Capture field".into(),
                    ));
                }
                budget.charge_record(&limits)?;
                if field_number == 12 && capture.input_blobs.len() >= limits.max_input_blobs {
                    return Err(ReadError::LimitExceeded {
                        kind: "input_blobs",
                        limit: limits.max_input_blobs as u64,
                    });
                }
                if field_number == 13
                    && capture.pipeline_inputs.len() >= limits.max_pipeline_inputs
                {
                    return Err(ReadError::LimitExceeded {
                        kind: "pipeline_inputs",
                        limit: limits.max_pipeline_inputs as u64,
                    });
                }
                let len_u64 = stream.read_varint_required()?;
                if field_number == 12 {
                    let blob = decode_input_blob_strict_streaming(
                        &mut stream,
                        len_u64,
                        &capture,
                        &limits,
                        &mut budget,
                    )?;
                    capture.input_blobs.push(blob);
                    salvaged_fields = salvaged_fields.saturating_add(1);
                    continue;
                }
                let max_wire_cap = limits
                    .max_decoded_mem_bytes
                    .saturating_sub(budget.decoded_mem_bytes)
                    .saturating_mul(2)
                    .saturating_add(PAYLOAD_SCRATCH_RETAIN_CAP as u64);
                stream.read_exact_into_vec(
                    len_u64,
                    &mut payload_buf,
                    max_wire_cap,
                    limits.max_decoded_mem_bytes,
                )?;
                peak_payload_buf_cap = peak_payload_buf_cap.max(payload_buf.capacity());
                precheck_capture_field(field_number, &payload_buf, &capture, &limits, &mut budget)?;
                decode_submessage_strict(field_number, &payload_buf, &mut capture, &mut strings)?;
                if payload_buf.capacity() > PAYLOAD_SCRATCH_RETAIN_CAP {
                    payload_buf.clear();
                    payload_buf.shrink_to(PAYLOAD_SCRATCH_RETAIN_CAP);
                }
                salvaged_fields = salvaged_fields.saturating_add(1);
            }
            _ => match wire_type {
                0 => {
                    let _ = stream.read_varint_required()?;
                }
                1 => stream.skip_exact(8)?,
                2 => {
                    let len_u64 = stream.read_varint_required()?;
                    stream.skip_exact(len_u64)?;
                }
                5 => stream.skip_exact(4)?,
                _ => {
                    return Err(ReadError::CorruptProtobuf(
                        "unsupported protobuf wire type".into(),
                    ));
                }
            },
        }
    }

    if !saw_format || !reads(capture.format) {
        return Err(ReadError::UnsupportedFormat(capture.format));
    }

    let has_pipeline_inputs = capture
        .headers
        .iter()
        .any(|h| h.pipeline_inputs.as_ref().is_some_and(|c| c.enabled))
        || !capture.input_blobs.is_empty()
        || !capture.pipeline_inputs.is_empty();

    if (limits.require_footer || has_pipeline_inputs) && capture.headers.is_empty() {
        return Err(ReadError::IncompleteCapture("missing RunHeader".into()));
    }
    if (limits.require_footer || has_pipeline_inputs) && capture.footers.is_empty() {
        return Err(ReadError::IncompleteCapture("missing RunFooter".into()));
    }

    if !capture.pipeline_inputs.is_empty() {
        budget.charge_mem(
            hashmap_worst_case_bytes(capture.strings.len(), size_of::<(u32, &str)>()),
            &limits,
        )?;
    }

    let _ = validate_pipeline_inputs_with_store(&capture, blob_store)?;
    let finished = !capture.footers.is_empty();
    Ok((
        ReadCapture {
            capture,
            strings,
            truncated: false,
            finished,
            salvaged_fields,
        },
        peak_payload_buf_cap,
    ))
}

fn format_hash_hex_bounded(bytes: &[u8]) -> String {
    if bytes.len() <= 32 {
        format_hash_hex(bytes)
    } else {
        format!("{}...(len={})", format_hash_hex(&bytes[..32]), bytes.len())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BindingSourceError {
    InvalidSource,
    NonZeroResourceHeapRootSlot,
    NonZeroSamplerHeapRootSlot,
}

pub(crate) fn validate_binding_source_slot(
    source: i32,
    root_slot: u32,
) -> Result<(), BindingSourceError> {
    match v1::BindingSourceKind::try_from(source) {
        Ok(v1::BindingSourceKind::ResourceHeap) if root_slot != 0 => {
            Err(BindingSourceError::NonZeroResourceHeapRootSlot)
        }
        Ok(v1::BindingSourceKind::SamplerHeap) if root_slot != 0 => {
            Err(BindingSourceError::NonZeroSamplerHeapRootSlot)
        }
        Ok(k) if k != v1::BindingSourceKind::Unspecified => Ok(()),
        _ => Err(BindingSourceError::InvalidSource),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SamplerHeapBindingError {
    WrongResourceKind,
    EmptySamplerWords,
    TooManySamplerWords(usize),
    NonZeroByteLen(u64),
    NonEmptyBlobHash,
}

impl SamplerHeapBindingError {
    pub(crate) fn message(self, binding_idx: usize) -> String {
        match self {
            Self::WrongResourceKind => format!(
                "binding {binding_idx} has SamplerHeap source with non-Sampler resource_kind"
            ),
            Self::EmptySamplerWords => format!(
                "binding {binding_idx} has SamplerHeap source with empty sampler_words"
            ),
            Self::TooManySamplerWords(len) => format!(
                "binding {binding_idx} has SamplerHeap source with {len} sampler_words exceeding max {DEFAULT_MAX_SAMPLER_WORDS_PER_BINDING}"
            ),
            Self::NonZeroByteLen(byte_len) => format!(
                "binding {binding_idx} has SamplerHeap source with nonzero byte_len {byte_len}"
            ),
            Self::NonEmptyBlobHash => format!(
                "binding {binding_idx} has SamplerHeap source with non-empty blob_sha256"
            ),
        }
    }
}

pub(crate) fn validate_sampler_heap_binding(
    b: &v1::BoundResourceInput,
    rk: v1::ResourceKind,
) -> Result<(), SamplerHeapBindingError> {
    if b.source != v1::BindingSourceKind::SamplerHeap as i32 {
        return Ok(());
    }
    if rk != v1::ResourceKind::Sampler {
        return Err(SamplerHeapBindingError::WrongResourceKind);
    }
    if b.sampler_words.is_empty() {
        return Err(SamplerHeapBindingError::EmptySamplerWords);
    }
    if b.sampler_words.len() > DEFAULT_MAX_SAMPLER_WORDS_PER_BINDING {
        return Err(SamplerHeapBindingError::TooManySamplerWords(
            b.sampler_words.len(),
        ));
    }
    if b.byte_len != 0 {
        return Err(SamplerHeapBindingError::NonZeroByteLen(b.byte_len));
    }
    if !b.blob_sha256.is_empty() {
        return Err(SamplerHeapBindingError::NonEmptyBlobHash);
    }
    Ok(())
}

pub(crate) fn validate_depth_bounds(depth_bounds: &[f32]) -> Result<(), String> {
    if depth_bounds.is_empty() {
        return Ok(());
    }
    if depth_bounds.len() != MAX_DEPTH_BOUNDS_PER_SAMPLE {
        return Err(format!(
            "depth_bounds must have 0 or {MAX_DEPTH_BOUNDS_PER_SAMPLE} elements, got {}",
            depth_bounds.len()
        ));
    }
    if !depth_bounds.iter().all(|v| v.is_finite()) {
        return Err("depth_bounds must contain only finite floats".into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphicsStateError {
    TooManyRenderTargets(u32),
    TooManyRtFormats(usize),
    TooManyBlendTargets(usize),
    TooManyInputLayoutElements(usize),
    SemanticNameTooLong { index: usize, len: usize },
}

impl GraphicsStateError {
    pub(crate) fn message(self) -> String {
        match self {
            Self::TooManyRenderTargets(n) => format!(
                "graphics_state.num_render_targets {n} exceeds max {MAX_GRAPHICS_RENDER_TARGETS}"
            ),
            Self::TooManyRtFormats(n) => format!(
                "graphics_state.rt_formats len {n} exceeds max {MAX_GRAPHICS_RENDER_TARGETS}"
            ),
            Self::TooManyBlendTargets(n) => format!(
                "graphics_state.blend.targets len {n} exceeds max {MAX_GRAPHICS_RENDER_TARGETS}"
            ),
            Self::TooManyInputLayoutElements(n) => format!(
                "graphics_state.input_layout len {n} exceeds max {MAX_GRAPHICS_INPUT_LAYOUT_ELEMENTS}"
            ),
            Self::SemanticNameTooLong { index, len } => format!(
                "graphics_state.input_layout[{index}].semantic_name len {len} exceeds max {MAX_GRAPHICS_SEMANTIC_NAME_BYTES}"
            ),
        }
    }
}

pub(crate) fn validate_graphics_pipeline_state(
    gs: &v1::GraphicsPipelineStateSnapshot,
) -> Result<(), GraphicsStateError> {
    if (gs.num_render_targets as usize) > MAX_GRAPHICS_RENDER_TARGETS {
        return Err(GraphicsStateError::TooManyRenderTargets(
            gs.num_render_targets,
        ));
    }
    if gs.rt_formats.len() > MAX_GRAPHICS_RENDER_TARGETS {
        return Err(GraphicsStateError::TooManyRtFormats(gs.rt_formats.len()));
    }
    let blend_targets = gs.blend.as_ref().map_or(0, |b| b.targets.len());
    if blend_targets > MAX_GRAPHICS_RENDER_TARGETS {
        return Err(GraphicsStateError::TooManyBlendTargets(blend_targets));
    }
    if gs.input_layout.len() > MAX_GRAPHICS_INPUT_LAYOUT_ELEMENTS {
        return Err(GraphicsStateError::TooManyInputLayoutElements(
            gs.input_layout.len(),
        ));
    }
    for (index, el) in gs.input_layout.iter().enumerate() {
        if el.semantic_name.len() > MAX_GRAPHICS_SEMANTIC_NAME_BYTES {
            return Err(GraphicsStateError::SemanticNameTooLong {
                index,
                len: el.semantic_name.len(),
            });
        }
    }
    Ok(())
}

pub fn validate_pipeline_inputs(capture: &Capture) -> Result<ValidatedPipelineInputs<'_>, ReadError> {
    validate_pipeline_inputs_with_store(capture, None)
}

pub fn validate_pipeline_inputs_with_store<'a>(
    capture: &'a Capture,
    blob_store: Option<BlobStore>,
) -> Result<ValidatedPipelineInputs<'a>, ReadError> {
    if capture.input_blobs.is_empty() && capture.pipeline_inputs.is_empty() {
        return Ok(ValidatedPipelineInputs {
            blobs_by_hash: HashMap::new(),
            samples: &capture.pipeline_inputs,
            external_blobs: HashMap::new(),
            blob_store,
        });
    }

    let strings_by_id: HashMap<u32, &str> = if capture.pipeline_inputs.is_empty() {
        HashMap::new()
    } else {
        let mut map = HashMap::with_capacity(capture.strings.len());
        for entry in &capture.strings {
            if entry.id != 0 {
                map.insert(entry.id, entry.value.as_str());
            }
        }
        map
    };

    let mut blobs_by_hash: HashMap<[u8; 32], &v1::PipelineInputBlob> =
        HashMap::with_capacity(capture.input_blobs.len());
    for blob in &capture.input_blobs {
        if blob.sha256.len() != 32 {
            return Err(ReadError::InvalidBlob {
                hash_hex: format_hash_hex_bounded(&blob.sha256),
                reason: format!("expected 32-byte sha256, got {} bytes", blob.sha256.len()),
            });
        }
        let key: [u8; 32] = blob.sha256.as_slice().try_into().expect("32-byte sha256");
        let hash_hex = format_hash_hex(&key);
        if blob.byte_len != blob.data.len() as u64 {
            return Err(ReadError::InvalidBlob {
                hash_hex,
                reason: format!(
                    "byte_len {} does not match data length {}",
                    blob.byte_len,
                    blob.data.len()
                ),
            });
        }
        let computed = content_hash(&blob.data);
        if computed != key {
            return Err(ReadError::InvalidBlob {
                hash_hex,
                reason: format!("sha256 mismatch (computed {})", format_hash_hex(&computed)),
            });
        }
        if let Some(prev) = blobs_by_hash.insert(key, blob)
            && prev.data != blob.data
        {
            return Err(ReadError::InvalidBlob {
                hash_hex,
                reason: "conflicting duplicate blob for sha256".into(),
            });
        }
    }

    let mut external_blobs: HashMap<[u8; 32], u64> = HashMap::new();
    let mut expected_sample_index: HashMap<u64, u32> = HashMap::new();
    for (sample_idx, sample) in capture.pipeline_inputs.iter().enumerate() {
        if sample.pipeline_id == 0 {
            return Err(ReadError::InvalidSample {
                sample_index: sample_idx,
                reason: "pipeline_id must be nonzero".into(),
            });
        }
        match v1::DispatchKind::try_from(sample.dispatch_kind) {
            Ok(k) if k != v1::DispatchKind::Unspecified => {}
            _ => {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: format!("invalid dispatch_kind {}", sample.dispatch_kind),
                });
            }
        }
        if sample.stages.is_empty() {
            return Err(ReadError::InvalidSample {
                sample_index: sample_idx,
                reason: "stages must be non-empty".into(),
            });
        }
        for (stage_pos, st) in sample.stages.iter().enumerate() {
            match v1::ShaderStageKind::try_from(st.stage) {
                Ok(k) if k != v1::ShaderStageKind::Unspecified => {}
                _ => {
                    return Err(ReadError::InvalidSample {
                        sample_index: sample_idx,
                        reason: format!("stage {stage_pos} has invalid kind {}", st.stage),
                    });
                }
            }
            if st.shader_hash_id == 0 {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: format!("stage {stage_pos} has zero shader_hash_id"),
                });
            }
            let Some(&hash_str) = strings_by_id.get(&st.shader_hash_id) else {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: format!(
                        "stage {stage_pos} references missing string id {}",
                        st.shader_hash_id
                    ),
                });
            };
            if hash_str.is_empty() {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: format!("stage {stage_pos} has empty shader hash string"),
                });
            }
            if (st.inline_dwords as usize) > st.user_data.len() {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: format!(
                        "stage {stage_pos} inline_dwords {} exceeds user_data len {}",
                        st.inline_dwords,
                        st.user_data.len()
                    ),
                });
            }
        }

        let has_content = !sample.bindings.is_empty()
            || !sample.unsupported_bindings.is_empty()
            || sample.stages.iter().any(|s| !s.user_data.is_empty())
            || sample.records.is_some();
        if !has_content {
            return Err(ReadError::InvalidSample {
                sample_index: sample_idx,
                reason: "sample has no bindings, unsupported_bindings, stage user_data, or records".into(),
            });
        }
        if let Some(reason) = sample.records.as_ref().and_then(|records| crate::records::fault(records, &sample.stages)) {
            return Err(ReadError::InvalidSample { sample_index: sample_idx, reason });
        }

        if sample.pipeline_name_id != 0 {
            let Some(&name) = strings_by_id.get(&sample.pipeline_name_id) else {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: format!(
                        "pipeline_name_id {} not found in string table",
                        sample.pipeline_name_id
                    ),
                });
            };
            if name.is_empty() {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: "pipeline_name_id resolves to empty string".into(),
                });
            }
        }

        let next = expected_sample_index.entry(sample.pipeline_id).or_insert(0);
        if sample.sample_index != *next {
            return Err(ReadError::InvalidSample {
                sample_index: sample_idx,
                reason: format!(
                    "expected contiguous sample_index {}, got {}",
                    *next, sample.sample_index
                ),
            });
        }
        *next = next.checked_add(1).ok_or_else(|| ReadError::InvalidSample {
            sample_index: sample_idx,
            reason: "sample_index overflow".into(),
        })?;

        let mut any_nonzero_binding = false;
        for (binding_idx, b) in sample.bindings.iter().enumerate() {
            match v1::ShaderStageKind::try_from(b.stage) {
                Ok(k) if k != v1::ShaderStageKind::Unspecified => {}
                _ => {
                    return Err(ReadError::InvalidSample {
                        sample_index: sample_idx,
                        reason: format!("binding {binding_idx} has invalid stage {}", b.stage),
                    });
                }
            }
            if let Err(err) = validate_binding_source_slot(b.source, b.root_slot) {
                let reason = match err {
                    BindingSourceError::InvalidSource => {
                        format!("binding {binding_idx} has invalid source {}", b.source)
                    }
                    BindingSourceError::NonZeroResourceHeapRootSlot => format!(
                        "binding {binding_idx} has ResourceHeap source with nonzero root_slot {}",
                        b.root_slot
                    ),
                    BindingSourceError::NonZeroSamplerHeapRootSlot => format!(
                        "binding {binding_idx} has SamplerHeap source with nonzero root_slot {}",
                        b.root_slot
                    ),
                };
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason,
                });
            }
            let rk = match v1::ResourceKind::try_from(b.resource_kind) {
                Ok(k) if k != v1::ResourceKind::Unspecified => k,
                _ => {
                    return Err(ReadError::InvalidSample {
                        sample_index: sample_idx,
                        reason: format!(
                            "binding {binding_idx} has invalid resource_kind {}",
                            b.resource_kind
                        ),
                    });
                }
            };
            if let Err(err) = validate_sampler_heap_binding(b, rk) {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: err.message(binding_idx),
                });
            }
            if b.byte_len == 0 {
                if !b.blob_sha256.is_empty() {
                    return Err(ReadError::InvalidBlob {
                        hash_hex: format_hash_hex_bounded(&b.blob_sha256),
                        reason: "zero-length binding must have empty blob_sha256".into(),
                    });
                }
            } else {
                any_nonzero_binding = true;
                if b.blob_sha256.len() != 32 {
                    return Err(ReadError::InvalidBlob {
                        hash_hex: format_hash_hex_bounded(&b.blob_sha256),
                        reason: format!(
                            "expected 32-byte binding blob_sha256, got {} bytes",
                            b.blob_sha256.len()
                        ),
                    });
                }
                let key: [u8; 32] = b.blob_sha256.as_slice().try_into().expect("32-byte sha256");
                let hash_hex = format_hash_hex(&key);
                if let Some(blob) = blobs_by_hash.get(&key) {
                    if blob.byte_len != b.byte_len {
                        return Err(ReadError::InvalidBlob {
                            hash_hex,
                            reason: format!(
                                "binding byte_len {} does not match blob byte_len {}",
                                b.byte_len, blob.byte_len
                            ),
                        });
                    }
                } else if let Some(&ext_len) = external_blobs.get(&key) {
                    if ext_len != b.byte_len {
                        return Err(ReadError::InvalidBlob {
                            hash_hex,
                            reason: format!(
                                "binding byte_len {} does not match external blob length {}",
                                b.byte_len, ext_len
                            ),
                        });
                    }
                } else if let Some(ref store) = blob_store {
                    match store.stat(&key) {
                        Ok(Some(ext_len)) => {
                            if ext_len != b.byte_len {
                                return Err(ReadError::InvalidBlob {
                                    hash_hex,
                                    reason: format!(
                                        "binding byte_len {} does not match external blob length {}",
                                        b.byte_len, ext_len
                                    ),
                                });
                            }
                            external_blobs.insert(key, ext_len);
                        }
                        Ok(None) => {
                            return Err(ReadError::MissingBlob {
                                sample_index: sample_idx,
                                binding_index: binding_idx,
                                hash_hex,
                            });
                        }
                        Err(err) => {
                            return Err(ReadError::InvalidBlob {
                                hash_hex,
                                reason: format!("failed to stat external blob: {err}"),
                            });
                        }
                    }
                } else {
                    return Err(ReadError::MissingBlob {
                        sample_index: sample_idx,
                        binding_index: binding_idx,
                        hash_hex,
                    });
                }
                if matches!(
                    rk,
                    v1::ResourceKind::Texture1d
                        | v1::ResourceKind::Texture2d
                        | v1::ResourceKind::Texture3d
                ) && (b.width == 0
                    || b.height == 0
                    || b.depth_or_layers == 0
                    || b.row_pitch == 0)
                {
                    return Err(ReadError::InvalidSample {
                        sample_index: sample_idx,
                        reason: format!("texture binding {binding_idx} has zero geometry dimension"),
                    });
                }
            }
        }
        if any_nonzero_binding && sample.pass_captured_bytes == 0 {
            return Err(ReadError::InvalidSample {
                sample_index: sample_idx,
                reason: "pass_captured_bytes must be nonzero when bindings capture bytes".into(),
            });
        }

        for (unsup_idx, u) in sample.unsupported_bindings.iter().enumerate() {
            match v1::ShaderStageKind::try_from(u.stage) {
                Ok(k) if k != v1::ShaderStageKind::Unspecified => {}
                _ => {
                    return Err(ReadError::InvalidSample {
                        sample_index: sample_idx,
                        reason: format!(
                            "unsupported binding {unsup_idx} has invalid stage {}",
                            u.stage
                        ),
                    });
                }
            }
            if let Err(err) = validate_binding_source_slot(u.source, u.root_slot) {
                let reason = match err {
                    BindingSourceError::InvalidSource => format!(
                        "unsupported binding {unsup_idx} has invalid source {}",
                        u.source
                    ),
                    BindingSourceError::NonZeroResourceHeapRootSlot => format!(
                        "unsupported binding {unsup_idx} has ResourceHeap source with nonzero root_slot {}",
                        u.root_slot
                    ),
                    BindingSourceError::NonZeroSamplerHeapRootSlot => format!(
                        "unsupported binding {unsup_idx} has SamplerHeap source with nonzero root_slot {}",
                        u.root_slot
                    ),
                };
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason,
                });
            }
            match v1::UnsupportedBindingReason::try_from(u.reason) {
                Ok(k) if k != v1::UnsupportedBindingReason::Unspecified => {}
                _ => {
                    return Err(ReadError::InvalidSample {
                        sample_index: sample_idx,
                        reason: format!(
                            "unsupported binding {unsup_idx} has invalid reason {}",
                            u.reason
                        ),
                    });
                }
            }
            if u.detail_id != 0 && !strings_by_id.contains_key(&u.detail_id) {
                return Err(ReadError::InvalidSample {
                    sample_index: sample_idx,
                    reason: format!(
                        "unsupported binding {unsup_idx} references missing detail_id {}",
                        u.detail_id
                    ),
                });
            }
        }

        if let Some(gs) = sample.graphics_state.as_ref()
            && let Err(err) = validate_graphics_pipeline_state(gs)
        {
            return Err(ReadError::InvalidSample {
                sample_index: sample_idx,
                reason: err.message(),
            });
        }
        if let Err(reason) = validate_depth_bounds(&sample.depth_bounds) {
            return Err(ReadError::InvalidSample {
                sample_index: sample_idx,
                reason,
            });
        }
    }

    Ok(ValidatedPipelineInputs {
        blobs_by_hash,
        samples: &capture.pipeline_inputs,
        external_blobs,
        blob_store,
    })
}

enum GzipMemberState {
    BetweenMembers,
    InDeflate {
        decomp: Decompress,
        crc: Crc,
        isize: u32,
    },
    Done,
}

struct StrictInputBuf<R: Read> {
    inner: R,
    max_compressed_bytes: u64,
    compressed_read: u64,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    eof: bool,
}

impl<R: Read> StrictInputBuf<R> {
    fn new(inner: R, max_compressed_bytes: u64) -> Self {
        Self {
            inner,
            max_compressed_bytes,
            compressed_read: 0,
            buf: vec![0u8; STRICT_CHUNK_BYTES],
            pos: 0,
            len: 0,
            eof: false,
        }
    }

    fn fill(&mut self) -> Result<usize, ReadError> {
        if self.eof {
            return Ok(0);
        }
        if self.pos == self.len {
            self.pos = 0;
            self.len = 0;
        } else if self.pos > 0 {
            self.buf.copy_within(self.pos..self.len, 0);
            self.len -= self.pos;
            self.pos = 0;
        }
        let space = self.buf.len() - self.len;
        if space == 0 {
            return Ok(0);
        }
        let rem_cap = self
            .max_compressed_bytes
            .saturating_sub(self.compressed_read)
            .saturating_add(1);
        let want = (space as u64).min(rem_cap) as usize;
        loop {
            match self.inner.read(&mut self.buf[self.len..self.len + want]) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(0);
                }
                Ok(n) => {
                    self.len += n;
                    self.compressed_read = self.compressed_read.saturating_add(n as u64);
                    if self.compressed_read > self.max_compressed_bytes {
                        return Err(ReadError::LimitExceeded {
                            kind: "compressed_bytes",
                            limit: self.max_compressed_bytes,
                        });
                    }
                    return Ok(n);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(ReadError::Io(err)),
            }
        }
    }

    fn read_byte_opt(&mut self) -> Result<Option<u8>, ReadError> {
        if self.pos == self.len && self.fill()? == 0 {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_exact(
        &mut self,
        dst: &mut [u8],
        eof_err: impl FnOnce() -> ReadError,
    ) -> Result<(), ReadError> {
        let mut written = 0usize;
        while written < dst.len() {
            if self.pos == self.len && self.fill()? == 0 {
                return Err(eof_err());
            }
            let take = (self.len - self.pos).min(dst.len() - written);
            dst[written..written + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            written += take;
        }
        Ok(())
    }

    fn read_nul_terminated_into_crc(
        &mut self,
        hcrc: &mut Crc,
        eof_msg: &'static str,
    ) -> Result<(), ReadError> {
        loop {
            let Some(b) = self.read_byte_opt()? else {
                return Err(ReadError::TruncatedStream(eof_msg.into()));
            };
            hcrc.update(&[b]);
            if b == 0 {
                return Ok(());
            }
        }
    }
}

struct StrictGzipReader<R: Read> {
    input: StrictInputBuf<R>,
    max_inflated_bytes: u64,
    inflated_total: u64,
    member_count: u64,
    state: GzipMemberState,
}

impl<R: Read> StrictGzipReader<R> {
    fn new(inner: R, limits: StrictReadLimits) -> Self {
        Self {
            input: StrictInputBuf::new(inner, limits.max_compressed_bytes),
            max_inflated_bytes: limits.max_inflated_bytes,
            inflated_total: 0,
            member_count: 0,
            state: GzipMemberState::BetweenMembers,
        }
    }

    fn start_next_member(&mut self) -> Result<bool, ReadError> {
        let Some(b0) = self.input.read_byte_opt()? else {
            if self.member_count == 0 {
                return Err(ReadError::InvalidMagic);
            }
            self.state = GzipMemberState::Done;
            return Ok(false);
        };
        let magic_err = |is_first: bool| {
            if is_first {
                ReadError::InvalidMagic
            } else {
                ReadError::CorruptGzip("trailing non-gzip bytes".into())
            }
        };
        let is_first = self.member_count == 0;
        if b0 != GZIP_MAGIC[0] {
            return Err(magic_err(is_first));
        }
        let Some(b1) = self.input.read_byte_opt()? else {
            return Err(magic_err(is_first));
        };
        if b1 != GZIP_MAGIC[1] {
            return Err(magic_err(is_first));
        }
        let Some(b2) = self.input.read_byte_opt()? else {
            return Err(magic_err(is_first));
        };
        if b2 != GZIP_MAGIC[2] {
            return Err(magic_err(is_first));
        }

        let mut hdr = [0u8; 10];
        hdr[0] = b0;
        hdr[1] = b1;
        hdr[2] = b2;
        self.input.read_exact(&mut hdr[3..10], || {
            ReadError::TruncatedStream("truncated gzip header".into())
        })?;

        let flg = hdr[3];
        if flg & 0xE0 != 0 {
            return Err(ReadError::CorruptGzip(
                "reserved gzip header flags set".into(),
            ));
        }
        let mut hcrc = Crc::new();
        hcrc.update(&hdr);

        if flg & 0x04 != 0 {
            let mut xlen_buf = [0u8; 2];
            self.input.read_exact(&mut xlen_buf, || {
                ReadError::TruncatedStream("truncated gzip FEXTRA length".into())
            })?;
            hcrc.update(&xlen_buf);
            let mut rem = u16::from_le_bytes(xlen_buf) as usize;
            let mut scratch = [0u8; 256];
            while rem > 0 {
                let take = rem.min(scratch.len());
                self.input.read_exact(&mut scratch[..take], || {
                    ReadError::TruncatedStream("truncated gzip FEXTRA".into())
                })?;
                hcrc.update(&scratch[..take]);
                rem -= take;
            }
        }
        if flg & 0x08 != 0 {
            self.input
                .read_nul_terminated_into_crc(&mut hcrc, "unterminated gzip FNAME")?;
        }
        if flg & 0x10 != 0 {
            self.input
                .read_nul_terminated_into_crc(&mut hcrc, "unterminated gzip FCOMMENT")?;
        }
        if flg & 0x02 != 0 {
            let mut fhcrc_buf = [0u8; 2];
            self.input.read_exact(&mut fhcrc_buf, || {
                ReadError::TruncatedStream("truncated gzip FHCRC".into())
            })?;
            let expected_hcrc = u16::from_le_bytes(fhcrc_buf);
            let actual_hcrc = (hcrc.sum() & 0xffff) as u16;
            if actual_hcrc != expected_hcrc {
                return Err(ReadError::CorruptGzip("gzip FHCRC mismatch".into()));
            }
        }

        self.member_count = self.member_count.saturating_add(1);
        self.state = GzipMemberState::InDeflate {
            decomp: Decompress::new(false),
            crc: Crc::new(),
            isize: 0,
        };
        Ok(true)
    }

    fn read_inflated(&mut self, out: &mut [u8]) -> Result<usize, ReadError> {
        loop {
            match &mut self.state {
                GzipMemberState::Done => return Ok(0),
                GzipMemberState::BetweenMembers => {
                    if !self.start_next_member()? {
                        return Ok(0);
                    }
                }
                GzipMemberState::InDeflate { decomp, crc, isize } => {
                    if self.input.pos == self.input.len && !self.input.eof {
                        let _ = self.input.fill()?;
                    }
                    let avail_in = &self.input.buf[self.input.pos..self.input.len];
                    let before_in = decomp.total_in();
                    let before_out = decomp.total_out();
                    let status = decomp
                        .decompress(avail_in, out, FlushDecompress::None)
                        .map_err(|err| ReadError::CorruptGzip(err.to_string()))?;
                    let consumed = (decomp.total_in() - before_in) as usize;
                    let produced = (decomp.total_out() - before_out) as usize;
                    self.input.pos += consumed;

                    if produced > 0 {
                        self.inflated_total =
                            self.inflated_total.saturating_add(produced as u64);
                        if self.inflated_total > self.max_inflated_bytes {
                            return Err(ReadError::LimitExceeded {
                                kind: "inflated_bytes",
                                limit: self.max_inflated_bytes,
                            });
                        }
                        crc.update(&out[..produced]);
                        *isize = isize.wrapping_add(produced as u32);
                    }

                    if status == Status::StreamEnd {
                        let actual_crc = crc.sum();
                        let actual_isize = *isize;
                        self.state = GzipMemberState::BetweenMembers;
                        let mut trailer = [0u8; 8];
                        self.input.read_exact(&mut trailer, || {
                            ReadError::TruncatedStream("missing gzip trailer".into())
                        })?;
                        let expected_crc =
                            u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
                        let expected_isize =
                            u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
                        if actual_crc != expected_crc {
                            return Err(ReadError::CorruptGzip("gzip CRC32 mismatch".into()));
                        }
                        if actual_isize != expected_isize {
                            return Err(ReadError::CorruptGzip("gzip ISIZE mismatch".into()));
                        }
                        if produced > 0 {
                            return Ok(produced);
                        }
                        continue;
                    }

                    if produced > 0 {
                        return Ok(produced);
                    }
                    if consumed == 0 {
                        if self.input.pos == self.input.len {
                            if self.input.fill()? == 0 {
                                return Err(ReadError::TruncatedStream(
                                    "truncated deflate stream".into(),
                                ));
                            }
                        } else if self.input.eof || self.input.fill()? == 0 {
                            return Err(ReadError::TruncatedStream(
                                "truncated deflate stream".into(),
                            ));
                        }
                    }
                }
            }
        }
    }
}

struct StrictInflatedStream<R: Read> {
    gz: StrictGzipReader<R>,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
}

impl<R: Read> StrictInflatedStream<R> {
    fn new(reader: R, limits: StrictReadLimits) -> Self {
        Self {
            gz: StrictGzipReader::new(reader, limits),
            buf: vec![0u8; STRICT_CHUNK_BYTES],
            pos: 0,
            len: 0,
        }
    }

    fn refill(&mut self) -> Result<usize, ReadError> {
        self.pos = 0;
        self.len = self.gz.read_inflated(&mut self.buf)?;
        Ok(self.len)
    }

    fn next_byte(&mut self) -> Result<Option<u8>, ReadError> {
        if self.pos == self.len && self.refill()? == 0 {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_varint_opt(&mut self) -> Result<Option<u64>, ReadError> {
        let Some(first) = self.next_byte()? else {
            return Ok(None);
        };
        if first & 0x80 == 0 {
            return Ok(Some(u64::from(first)));
        }
        let mut val = u64::from(first & 0x7f);
        let mut shift = 7u32;
        while shift < 64 {
            let Some(b) = self.next_byte()? else {
                return Err(ReadError::TruncatedStream("truncated varint".into()));
            };
            if shift == 63 && b > 0x01 {
                return Err(ReadError::CorruptProtobuf("varint overflow".into()));
            }
            val |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(Some(val));
            }
            shift += 7;
        }
        Err(ReadError::CorruptProtobuf("varint overflow".into()))
    }

    fn read_varint_required(&mut self) -> Result<u64, ReadError> {
        self.read_varint_opt()?
            .ok_or_else(|| ReadError::TruncatedStream("truncated varint".into()))
    }

    fn read_exact_into_vec(
        &mut self,
        mut rem: u64,
        dst: &mut Vec<u8>,
        max_wire_cap: u64,
        decoded_mem_limit: u64,
    ) -> Result<(), ReadError> {
        dst.clear();
        if rem > max_wire_cap {
            return Err(ReadError::LimitExceeded {
                kind: "decoded_mem_bytes",
                limit: decoded_mem_limit,
            });
        }
        let max_cap_usize = usize::try_from(max_wire_cap).unwrap_or(usize::MAX);
        while rem > 0 {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(ReadError::TruncatedStream(
                    "truncated length-delimited field".into(),
                ));
            }
            let avail = (self.len - self.pos) as u64;
            let take = avail.min(rem) as usize;
            let needed = dst.len().saturating_add(take);
            if needed as u64 > max_wire_cap {
                return Err(ReadError::LimitExceeded {
                    kind: "decoded_mem_bytes",
                    limit: decoded_mem_limit,
                });
            }
            if dst.capacity() < needed {
                let target_cap = dst
                    .capacity()
                    .saturating_mul(2)
                    .max(needed)
                    .min(max_cap_usize);
                dst.reserve_exact(target_cap.saturating_sub(dst.len()));
            }
            dst.extend_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            rem -= take as u64;
        }
        Ok(())
    }

    fn skip_exact(&mut self, mut rem: u64) -> Result<(), ReadError> {
        while rem > 0 {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(ReadError::TruncatedStream(
                    "truncated unknown field".into(),
                ));
            }
            let avail = (self.len - self.pos) as u64;
            let take = avail.min(rem) as usize;
            self.pos += take;
            rem -= take as u64;
        }
        Ok(())
    }

    fn read_varint_bounded(&mut self, rem: &mut u64) -> Result<u64, ReadError> {
        let mut val = 0u64;
        let mut shift = 0u32;
        while shift < 64 {
            if *rem == 0 {
                return Err(ReadError::CorruptProtobuf("truncated varint".into()));
            }
            let Some(b) = self.next_byte()? else {
                return Err(ReadError::TruncatedStream(
                    "truncated length-delimited field".into(),
                ));
            };
            *rem -= 1;
            if shift == 63 && b > 0x01 {
                return Err(ReadError::CorruptProtobuf("varint overflow".into()));
            }
            val |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(val);
            }
            shift += 7;
        }
        Err(ReadError::CorruptProtobuf("varint overflow".into()))
    }

    fn read_exact_bounded_into_slice(
        &mut self,
        rem: &mut u64,
        dst: &mut [u8],
    ) -> Result<(), ReadError> {
        let mut written = 0usize;
        while written < dst.len() {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(ReadError::TruncatedStream(
                    "truncated length-delimited field".into(),
                ));
            }
            let take = (self.len - self.pos).min(dst.len() - written);
            dst[written..written + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            written += take;
            *rem -= take as u64;
        }
        Ok(())
    }

    fn remaining_inflated_budget(&self) -> u64 {
        self.gz
            .max_inflated_bytes
            .saturating_sub(self.gz.inflated_total)
            .saturating_add((self.len - self.pos) as u64)
    }

    fn skip_exact_bounded(&mut self, rem: &mut u64, mut count: u64) -> Result<(), ReadError> {
        if count > *rem {
            return Err(ReadError::CorruptProtobuf(
                "truncated length-delimited field in submessage".into(),
            ));
        }
        while count > 0 {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(ReadError::TruncatedStream(
                    "truncated length-delimited field".into(),
                ));
            }
            let take = ((self.len - self.pos) as u64).min(count) as usize;
            self.pos += take;
            count -= take as u64;
            *rem -= take as u64;
        }
        Ok(())
    }

    fn read_exact_bounded_into_vec(
        &mut self,
        rem: &mut u64,
        mut left: usize,
        dst: &mut Vec<u8>,
    ) -> Result<(), ReadError> {
        while left > 0 {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(ReadError::TruncatedStream(
                    "truncated length-delimited field".into(),
                ));
            }
            let take = (self.len - self.pos).min(left);
            dst.extend_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            left -= take;
            *rem -= take as u64;
        }
        Ok(())
    }
}

fn decode_input_blob_strict_streaming<R: Read>(
    stream: &mut StrictInflatedStream<R>,
    mut rem: u64,
    capture: &Capture,
    limits: &StrictReadLimits,
    budget: &mut DecodeBudget,
) -> Result<v1::PipelineInputBlob, ReadError> {
    budget.charge_mem(
        vec_push_delta_bytes(
            capture.input_blobs.len(),
            size_of::<v1::PipelineInputBlob>(),
        )
        .saturating_add(hashmap_insert_delta_bytes(
            capture.input_blobs.len(),
            size_of::<([u8; 32], &v1::PipelineInputBlob)>(),
        )),
        limits,
    )?;

    let mut sha256: Option<Vec<u8>> = None;
    let mut byte_len: Option<u64> = None;
    let mut data: Option<Vec<u8>> = None;

    while rem > 0 {
        let tag = stream.read_varint_bounded(&mut rem)?;
        let field_number = tag >> 3;
        let wire_type = tag & 0x7;
        if field_number == 0 || field_number > PROTO3_MAX_FIELD_NUMBER {
            return Err(ReadError::CorruptProtobuf(
                "nested field number out of range".into(),
            ));
        }
        match field_number {
            1 => {
                if wire_type != 2 {
                    return Err(ReadError::CorruptProtobuf(
                        "wrong wire type for PipelineInputBlob.sha256".into(),
                    ));
                }
                if sha256.is_some() {
                    return Err(ReadError::CorruptProtobuf(
                        "duplicate PipelineInputBlob.sha256".into(),
                    ));
                }
                let len_u64 = stream.read_varint_bounded(&mut rem)?;
                if len_u64 > rem {
                    return Err(ReadError::CorruptProtobuf(
                        "truncated length-delimited field in submessage".into(),
                    ));
                }
                if len_u64 != 32 {
                    let preview_len = len_u64.min(32) as usize;
                    let mut preview = [0u8; 32];
                    stream.read_exact_bounded_into_slice(&mut rem, &mut preview[..preview_len])?;
                    let hash_hex = if len_u64 <= 32 {
                        format_hash_hex(&preview[..preview_len])
                    } else {
                        format!("{}...(len={len_u64})", format_hash_hex(&preview))
                    };
                    return Err(ReadError::InvalidBlob {
                        hash_hex,
                        reason: format!("expected 32-byte sha256, got {len_u64} bytes"),
                    });
                }
                budget.charge_mem(32, limits)?;
                let mut buf = Vec::with_capacity(32);
                stream.read_exact_bounded_into_vec(&mut rem, 32, &mut buf)?;
                sha256 = Some(buf);
            }
            2 => {
                if wire_type != 0 {
                    return Err(ReadError::CorruptProtobuf(
                        "wrong wire type for PipelineInputBlob.byte_len".into(),
                    ));
                }
                if byte_len.is_some() {
                    return Err(ReadError::CorruptProtobuf(
                        "duplicate PipelineInputBlob.byte_len".into(),
                    ));
                }
                byte_len = Some(stream.read_varint_bounded(&mut rem)?);
            }
            3 => {
                if wire_type != 2 {
                    return Err(ReadError::CorruptProtobuf(
                        "wrong wire type for PipelineInputBlob.data".into(),
                    ));
                }
                if data.is_some() {
                    return Err(ReadError::CorruptProtobuf(
                        "duplicate PipelineInputBlob.data".into(),
                    ));
                }
                let data_len_u64 = stream.read_varint_bounded(&mut rem)?;
                if data_len_u64 > rem {
                    return Err(ReadError::CorruptProtobuf(
                        "truncated length-delimited field in submessage".into(),
                    ));
                }
                if data_len_u64 > stream.remaining_inflated_budget() {
                    return Err(ReadError::LimitExceeded {
                        kind: "inflated_bytes",
                        limit: limits.max_inflated_bytes,
                    });
                }
                budget.charge_blob_bytes(data_len_u64, limits)?;
                let data_len = usize::try_from(data_len_u64).map_err(|_| {
                    ReadError::LimitExceeded {
                        kind: "decoded_mem_bytes",
                        limit: limits.max_decoded_mem_bytes,
                    }
                })?;
                budget.charge_mem(bytes_vec_alloc(data_len), limits)?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(data_len).map_err(|_| ReadError::LimitExceeded {
                    kind: "decoded_mem_bytes",
                    limit: limits.max_decoded_mem_bytes,
                })?;
                stream.read_exact_bounded_into_vec(&mut rem, data_len, &mut buf)?;
                data = Some(buf);
            }
            _ => match wire_type {
                0 => {
                    let _ = stream.read_varint_bounded(&mut rem)?;
                }
                1 => {
                    stream.skip_exact_bounded(&mut rem, 8)?;
                }
                2 => {
                    let skip_len = stream.read_varint_bounded(&mut rem)?;
                    if skip_len > stream.remaining_inflated_budget() {
                        return Err(ReadError::LimitExceeded {
                            kind: "inflated_bytes",
                            limit: limits.max_inflated_bytes,
                        });
                    }
                    stream.skip_exact_bounded(&mut rem, skip_len)?;
                }
                5 => {
                    stream.skip_exact_bounded(&mut rem, 4)?;
                }
                _ => {
                    return Err(ReadError::CorruptProtobuf(format!(
                        "unsupported wire type {wire_type} for unknown field {field_number} in PipelineInputBlob"
                    )));
                }
            },
        }
    }

    let sha256 = sha256.unwrap_or_default();
    let byte_len = byte_len.unwrap_or(0);
    let data = data.unwrap_or_default();
    if sha256.len() != 32 {
        return Err(ReadError::InvalidBlob {
            hash_hex: format_hash_hex_bounded(&sha256),
            reason: format!("expected 32-byte sha256, got {} bytes", sha256.len()),
        });
    }
    if byte_len != data.len() as u64 {
        return Err(ReadError::InvalidBlob {
            hash_hex: format_hash_hex(&sha256),
            reason: format!(
                "byte_len {byte_len} does not match data length {}",
                data.len()
            ),
        });
    }
    Ok(v1::PipelineInputBlob {
        sha256,
        byte_len,
        data,
    })
}

#[derive(Default)]
struct DecodeBudget {
    total_records: usize,
    retained_blob_bytes: u64,
    decoded_mem_bytes: u64,
}

impl DecodeBudget {
    fn charge_record(&mut self, limits: &StrictReadLimits) -> Result<(), ReadError> {
        let next = self.total_records.saturating_add(1);
        if next > limits.max_total_records {
            return Err(ReadError::LimitExceeded {
                kind: "total_records",
                limit: limits.max_total_records as u64,
            });
        }
        self.total_records = next;
        Ok(())
    }

    fn charge_mem(&mut self, bytes: u64, limits: &StrictReadLimits) -> Result<(), ReadError> {
        let next = self.decoded_mem_bytes.saturating_add(bytes);
        if next > limits.max_decoded_mem_bytes {
            return Err(ReadError::LimitExceeded {
                kind: "decoded_mem_bytes",
                limit: limits.max_decoded_mem_bytes,
            });
        }
        self.decoded_mem_bytes = next;
        Ok(())
    }

    fn charge_blob_bytes(&mut self, bytes: u64, limits: &StrictReadLimits) -> Result<(), ReadError> {
        let next = self.retained_blob_bytes.saturating_add(bytes);
        if next > limits.max_retained_blob_bytes {
            return Err(ReadError::LimitExceeded {
                kind: "retained_blob_bytes",
                limit: limits.max_retained_blob_bytes,
            });
        }
        self.retained_blob_bytes = next;
        Ok(())
    }
}

enum WireValue<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32,
}

fn decode_varint_strict(buf: &[u8], start: usize) -> Result<(u64, usize), ReadError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    let mut pos = start;
    while shift < 64 {
        let b = *buf
            .get(pos)
            .ok_or_else(|| ReadError::CorruptProtobuf("truncated varint".into()))?;
        pos += 1;
        if shift == 63 && b > 0x01 {
            return Err(ReadError::CorruptProtobuf("varint overflow".into()));
        }
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok((val, pos));
        }
        shift += 7;
    }
    Err(ReadError::CorruptProtobuf("varint overflow".into()))
}

fn walk_message_strict<'a>(
    buf: &'a [u8],
    mut on_field: impl FnMut(u64, WireValue<'a>) -> Result<(), ReadError>,
) -> Result<(), ReadError> {
    let mut pos = 0usize;
    while pos < buf.len() {
        let (tag, next) = decode_varint_strict(buf, pos)?;
        pos = next;
        let field_number = tag >> 3;
        let wire_type = tag & 0x7;
        if field_number == 0 || field_number > PROTO3_MAX_FIELD_NUMBER {
            return Err(ReadError::CorruptProtobuf(
                "nested field number out of range".into(),
            ));
        }
        match wire_type {
            0 => {
                let (val, next) = decode_varint_strict(buf, pos)?;
                pos = next;
                on_field(field_number, WireValue::Varint(val))?;
            }
            1 => {
                if pos.saturating_add(8) > buf.len() {
                    return Err(ReadError::CorruptProtobuf(
                        "truncated fixed64 in submessage".into(),
                    ));
                }
                pos += 8;
                on_field(field_number, WireValue::Fixed64)?;
            }
            2 => {
                let (len_u64, next) = decode_varint_strict(buf, pos)?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| ReadError::CorruptProtobuf("submessage length overflow".into()))?;
                if next.saturating_add(len) > buf.len() {
                    return Err(ReadError::CorruptProtobuf(
                        "truncated length-delimited field in submessage".into(),
                    ));
                }
                let slice = &buf[next..next + len];
                pos = next + len;
                on_field(field_number, WireValue::Bytes(slice))?;
            }
            5 => {
                if pos.saturating_add(4) > buf.len() {
                    return Err(ReadError::CorruptProtobuf(
                        "truncated fixed32 in submessage".into(),
                    ));
                }
                pos += 4;
                on_field(field_number, WireValue::Fixed32)?;
            }
            _ => {
                return Err(ReadError::CorruptProtobuf(
                    "unsupported wire type in submessage".into(),
                ));
            }
        }
    }
    Ok(())
}

fn count_packed_varints_strict(buf: &[u8]) -> Result<usize, ReadError> {
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < buf.len() {
        let (_, next) = decode_varint_strict(buf, pos)?;
        pos = next;
        count = count
            .checked_add(1)
            .ok_or_else(|| ReadError::CorruptProtobuf("packed varint count overflow".into()))?;
    }
    Ok(count)
}

fn require_varint(val: WireValue<'_>, ctx: &'static str) -> Result<(), ReadError> {
    match val {
        WireValue::Varint(_) => Ok(()),
        _ => Err(ReadError::CorruptProtobuf(format!(
            "wrong wire type for {ctx}"
        ))),
    }
}

fn require_varint_value(val: WireValue<'_>, ctx: &'static str) -> Result<u64, ReadError> {
    match val {
        WireValue::Varint(v) => Ok(v),
        _ => Err(ReadError::CorruptProtobuf(format!(
            "wrong wire type for {ctx}"
        ))),
    }
}

fn require_fixed32(val: WireValue<'_>, ctx: &'static str) -> Result<(), ReadError> {
    match val {
        WireValue::Fixed32 => Ok(()),
        _ => Err(ReadError::CorruptProtobuf(format!(
            "wrong wire type for {ctx}"
        ))),
    }
}

fn require_bytes<'a>(val: WireValue<'a>, ctx: &'static str) -> Result<&'a [u8], ReadError> {
    match val {
        WireValue::Bytes(s) => Ok(s),
        _ => Err(ReadError::CorruptProtobuf(format!(
            "wrong wire type for {ctx}"
        ))),
    }
}

fn vec_worst_case_bytes(len: usize, elem_size: usize) -> u64 {
    if len == 0 || elem_size == 0 {
        return 0;
    }
    let min_cap = if elem_size == 1 {
        8usize
    } else if elem_size <= 1024 {
        4usize
    } else {
        1usize
    };
    let cap = len
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
        .max(min_cap);
    (cap as u64).saturating_mul(elem_size as u64)
}

fn vec_push_delta_bytes(current_len: usize, elem_size: usize) -> u64 {
    vec_worst_case_bytes(current_len.saturating_add(1), elem_size)
        .saturating_sub(vec_worst_case_bytes(current_len, elem_size))
}

fn vec_extend_delta_bytes(current_len: usize, add: usize, elem_size: usize) -> u64 {
    vec_worst_case_bytes(current_len.saturating_add(add), elem_size)
        .saturating_sub(vec_worst_case_bytes(current_len, elem_size))
}

fn hashmap_worst_case_bytes(len: usize, kv_size: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let raw = (len as u64).saturating_mul(8).saturating_add(6) / 7;
    let buckets = raw.checked_next_power_of_two().unwrap_or(u64::MAX).max(4);
    buckets
        .saturating_mul((kv_size as u64).saturating_add(1))
        .saturating_add(16)
}

fn hashmap_insert_delta_bytes(current_len: usize, kv_size: usize) -> u64 {
    hashmap_worst_case_bytes(current_len.saturating_add(1), kv_size)
        .saturating_sub(hashmap_worst_case_bytes(current_len, kv_size))
}

fn bytes_vec_alloc(len: usize) -> u64 {
    if len == 0 { 0 } else { len.max(8) as u64 }
}

fn precheck_string_map_entry(
    payload: &[u8],
    entry_index: usize,
    limits: &StrictReadLimits,
    budget: &mut DecodeBudget,
) -> Result<(), ReadError> {
    budget.charge_mem(
        hashmap_insert_delta_bytes(entry_index, size_of::<(String, String)>()),
        limits,
    )?;
    walk_message_strict(payload, |fnum, val| match fnum {
        1 | 2 => {
            let s = require_bytes(val, "map<string, string> entry")?;
            budget.charge_mem(bytes_vec_alloc(s.len()), limits)
        }
        _ => Ok(()),
    })
}

fn precheck_varint_only_message(
    payload: &[u8],
    max_field: u64,
    ctx: &'static str,
) -> Result<(), ReadError> {
    walk_message_strict(payload, |fnum, val| {
        if (1..=max_field).contains(&fnum) {
            require_varint(val, ctx)
        } else {
            Ok(())
        }
    })
}

fn precheck_frame_sample_body(payload: &[u8]) -> Result<(), ReadError> {
    walk_message_strict(payload, |fnum, val| match fnum {
        1..=14 | 16 | 17 => require_varint(val, "FrameSample"),
        15 => {
            let s = require_bytes(val, "FrameSample.prep_phases")?;
            precheck_varint_only_message(s, 14, "PrepPhaseBreakdown")
        }
        _ => Ok(()),
    })
}

fn precheck_capture_field(
    field_number: u64,
    payload: &[u8],
    capture: &Capture,
    limits: &StrictReadLimits,
    budget: &mut DecodeBudget,
) -> Result<(), ReadError> {
    match field_number {
        2 => {
            budget.charge_mem(
                vec_push_delta_bytes(capture.headers.len(), size_of::<v1::RunHeader>()),
                limits,
            )?;
            let mut env_entries = 0usize;
            let mut hash_filter_count = 0usize;
            walk_message_strict(payload, |fnum, val| match fnum {
                1 | 2 | 3 | 4 | 5 | 6 | 10 | 13 => {
                    let s = require_bytes(val, "RunHeader string")?;
                    budget.charge_mem(bytes_vec_alloc(s.len()), limits)
                }
                7 | 8 | 9 | 11 | 15..=17 => require_varint(val, "RunHeader scalar"),
                12 => {
                    let s = require_bytes(val, "RunHeader.env_flags")?;
                    precheck_string_map_entry(s, env_entries, limits, budget)?;
                    env_entries = env_entries.saturating_add(1);
                    Ok(())
                }
                14 => {
                    let s = require_bytes(val, "RunHeader.pipeline_inputs")?;
                    walk_message_strict(s, |cf, cval| match cf {
                        1..=5 => require_varint(cval, "PipelineInputConfig scalar"),
                        6 => {
                            let tok = require_bytes(cval, "PipelineInputConfig.hash_filter")?;
                            budget.charge_mem(
                                vec_push_delta_bytes(hash_filter_count, size_of::<String>())
                                    .saturating_add(bytes_vec_alloc(tok.len())),
                                limits,
                            )?;
                            hash_filter_count = hash_filter_count.saturating_add(1);
                            Ok(())
                        }
                        _ => Ok(()),
                    })
                }
                _ => Ok(()),
            })
        }
        3 => {
            budget.charge_mem(
                vec_push_delta_bytes(capture.strings.len(), size_of::<v1::StringEntry>())
                    .saturating_add(hashmap_insert_delta_bytes(
                        capture.strings.len(),
                        size_of::<(u32, String)>(),
                    )),
                limits,
            )?;
            walk_message_strict(payload, |fnum, val| match fnum {
                1 => require_varint(val, "StringEntry.id"),
                2 => {
                    let s = require_bytes(val, "StringEntry.value")?;
                    budget.charge_mem(bytes_vec_alloc(s.len()).saturating_mul(2), limits)
                }
                _ => Ok(()),
            })
        }
        4 => {
            budget.charge_mem(
                vec_push_delta_bytes(capture.counter_defs.len(), size_of::<v1::CounterDef>()),
                limits,
            )?;
            let mut label_entries = 0usize;
            walk_message_strict(payload, |fnum, val| match fnum {
                1..=4 => require_varint(val, "CounterDef scalar"),
                5 => {
                    let s = require_bytes(val, "CounterDef.labels")?;
                    precheck_string_map_entry(s, label_entries, limits, budget)?;
                    label_entries = label_entries.saturating_add(1);
                    Ok(())
                }
                _ => Ok(()),
            })
        }
        5 => {
            budget.charge_mem(
                vec_push_delta_bytes(
                    capture.counter_samples.len(),
                    size_of::<v1::CounterSample>(),
                ),
                limits,
            )?;
            let mut raw_values_count = 0usize;
            walk_message_strict(payload, |fnum, val| match fnum {
                1 => require_varint(val, "CounterSample.timestamp_ns"),
                2 => {
                    let add = match val {
                        WireValue::Bytes(s) => count_packed_varints_strict(s)?,
                        WireValue::Varint(_) => 1,
                        _ => {
                            return Err(ReadError::CorruptProtobuf(
                                "wrong wire type for CounterSample.raw_values".into(),
                            ));
                        }
                    };
                    let delta = vec_extend_delta_bytes(raw_values_count, add, size_of::<u64>());
                    raw_values_count = raw_values_count.saturating_add(add);
                    budget.charge_mem(delta, limits)
                }
                _ => Ok(()),
            })
        }
        6 => {
            budget.charge_mem(
                vec_push_delta_bytes(capture.frames.len(), size_of::<v1::FrameSample>()),
                limits,
            )?;
            precheck_frame_sample_body(payload)
        }
        7 => {
            budget.charge_mem(
                vec_push_delta_bytes(
                    capture.memory_snapshots.len(),
                    size_of::<v1::MemorySnapshot>(),
                ),
                limits,
            )?;
            walk_message_strict(payload, |fnum, val| match fnum {
                1..=8 | 10..=12 | 14 | 15 => require_varint(val, "MemorySnapshot scalar"),
                9 => {
                    let s = require_bytes(val, "MemorySnapshot.vkmem")?;
                    precheck_varint_only_message(s, 10, "VkMemPools")
                }
                13 => {
                    let s = require_bytes(val, "MemorySnapshot.placed")?;
                    precheck_varint_only_message(s, 8, "PlacedArenaStats")
                }
                _ => Ok(()),
            })
        }
        8 => {
            budget.charge_mem(
                vec_push_delta_bytes(
                    capture.subsystem_snapshots.len(),
                    size_of::<v1::SubsystemSnapshot>(),
                ),
                limits,
            )?;
            let mut barrier_count = 0usize;
            walk_message_strict(payload, |fnum, val| match fnum {
                1 => require_varint(val, "SubsystemSnapshot.timestamp_ns"),
                2 => {
                    let s = require_bytes(val, "SubsystemSnapshot.vk_set0_upload")?;
                    precheck_varint_only_message(s, 8, "Set0UploadStats")
                }
                3 => {
                    let s = require_bytes(val, "SubsystemSnapshot.lto")?;
                    precheck_varint_only_message(s, 5, "LtoStats")
                }
                4 => {
                    let s = require_bytes(val, "SubsystemSnapshot.barrier_sites")?;
                    budget.charge_mem(
                        vec_push_delta_bytes(barrier_count, size_of::<v1::BarrierSiteCount>()),
                        limits,
                    )?;
                    barrier_count = barrier_count.saturating_add(1);
                    precheck_varint_only_message(s, 8, "BarrierSiteCount")
                }
                5 => {
                    let s = require_bytes(val, "SubsystemSnapshot.transfers")?;
                    precheck_varint_only_message(s, 4, "TransferStats")
                }
                _ => Ok(()),
            })
        }
        9 => {
            budget.charge_mem(
                vec_push_delta_bytes(
                    capture.shader_timings.len(),
                    size_of::<v1::ShaderTimingBlock>(),
                ),
                limits,
            )?;
            let mut entries_count = 0usize;
            walk_message_strict(payload, |fnum, val| match fnum {
                1..=4 => require_varint(val, "ShaderTimingBlock scalar"),
                5 => {
                    let s = require_bytes(val, "ShaderTimingBlock.entries")?;
                    budget.charge_mem(
                        vec_push_delta_bytes(entries_count, size_of::<v1::ShaderTimingEntry>()),
                        limits,
                    )?;
                    entries_count = entries_count.saturating_add(1);
                    precheck_varint_only_message(s, 6, "ShaderTimingEntry")
                }
                _ => Ok(()),
            })
        }
        10 => {
            budget.charge_mem(
                vec_push_delta_bytes(
                    capture.slow_frames.len(),
                    size_of::<v1::SlowFrameRecord>(),
                ),
                limits,
            )?;
            walk_message_strict(payload, |fnum, val| match fnum {
                1..=5 | 7..=11 => require_varint(val, "SlowFrameRecord scalar"),
                6 => {
                    let s = require_bytes(val, "SlowFrameRecord.sample")?;
                    precheck_frame_sample_body(s)
                }
                _ => Ok(()),
            })
        }
        11 => {
            budget.charge_mem(
                vec_push_delta_bytes(capture.footers.len(), size_of::<v1::RunFooter>()),
                limits,
            )?;
            walk_message_strict(payload, |fnum, val| match fnum {
                1..=3 | 5..=14 => require_varint(val, "RunFooter scalar"),
                15 => pair_wire::precheck_pair_report(val, limits, budget),
                16 => precheck_varint_only_message(require_bytes(val, "RunFooter.records")?, 7, "RecordsCaptureReport"),
                4 => {
                    let s = require_bytes(val, "RunFooter.stop_reason")?;
                    budget.charge_mem(bytes_vec_alloc(s.len()), limits)
                }
                _ => Ok(()),
            })
        }
        12 => unreachable!("field 12 decoded directly by decode_input_blob_strict_streaming"),
        13 => precheck_pipeline_input_sample_wire(payload, capture, limits, budget),
        14 => {
            budget.charge_mem(
                vec_push_delta_bytes(
                    capture.cpu_profile.len(),
                    size_of::<v1::CpuProfileBlock>(),
                ),
                limits,
            )?;
            let mut entries_count = 0usize;
            walk_message_strict(payload, |fnum, val| match fnum {
                1..=6 => require_varint(val, "CpuProfileBlock scalar"),
                7 => {
                    let s = require_bytes(val, "CpuProfileBlock.entries")?;
                    budget.charge_mem(
                        vec_push_delta_bytes(entries_count, size_of::<v1::CpuProfileEntry>()),
                        limits,
                    )?;
                    entries_count = entries_count.saturating_add(1);
                    precheck_varint_only_message(s, 6, "CpuProfileEntry")
                }
                _ => Ok(()),
            })
        }
        15 => {
            budget.charge_mem(vec_push_delta_bytes(capture.stretches.len(), size_of::<v1::Stretch>()), limits)?;
            precheck_varint_only_message(payload, 7, "Stretch")
        }
        _ => Ok(()),
    }
}

fn precheck_pipeline_input_sample_wire(
    payload: &[u8],
    capture: &Capture,
    limits: &StrictReadLimits,
    budget: &mut DecodeBudget,
) -> Result<(), ReadError> {
    budget.charge_mem(
        vec_push_delta_bytes(
            capture.pipeline_inputs.len(),
            size_of::<v1::PipelineInputSample>(),
        )
        .saturating_add(hashmap_insert_delta_bytes(
            capture.pipeline_inputs.len(),
            size_of::<(u64, u32)>(),
        )),
        limits,
    )?;
    let mut dispatch_args_count = 0usize;
    let mut null_heap_slots_count = 0usize;
    let mut stages_count = 0usize;
    let mut bindings_count = 0usize;
    let mut unsupported_count = 0usize;
    let mut blend_count = 0usize;
    let mut depth_bounds_count = 0usize;
    let mut graphics_state_counts = GraphicsStatePrecheckCounts::default();

    walk_message_strict(payload, |fnum, val| match fnum {
        1..=8 | 10..=13 | 17 | 19 | 24 => require_varint(val, "PipelineInputSample scalar"),
        18 => {
            let add = match val {
                WireValue::Bytes(s) if s.len() % size_of::<f32>() == 0 => {
                    s.len() / size_of::<f32>()
                }
                WireValue::Fixed32 => 1,
                _ => {
                    return Err(ReadError::CorruptProtobuf(
                        "malformed PipelineInputSample.blend_constants".into(),
                    ));
                }
            };
            let next_count = blend_count.saturating_add(add);
            if next_count > MAX_BLEND_CONSTANTS_PER_SAMPLE {
                return Err(ReadError::LimitExceeded {
                    kind: "blend_constants_per_sample",
                    limit: MAX_BLEND_CONSTANTS_PER_SAMPLE as u64,
                });
            }
            let delta = vec_extend_delta_bytes(blend_count, add, size_of::<f32>());
            blend_count = next_count;
            budget.charge_mem(delta, limits)
        }
        9 => {
            let add = match val {
                WireValue::Bytes(s) => count_packed_varints_strict(s)?,
                WireValue::Varint(_) => 1,
                _ => {
                    return Err(ReadError::CorruptProtobuf(
                        "wrong wire type for PipelineInputSample.dispatch_args".into(),
                    ));
                }
            };
            let next_count = dispatch_args_count.saturating_add(add);
            if next_count > limits.max_dispatch_args_per_sample {
                return Err(ReadError::LimitExceeded {
                    kind: "dispatch_args_per_sample",
                    limit: limits.max_dispatch_args_per_sample as u64,
                });
            }
            let delta = vec_extend_delta_bytes(dispatch_args_count, add, size_of::<u32>());
            dispatch_args_count = next_count;
            budget.charge_mem(delta, limits)
        }
        26 => {
            let add = match val {
                WireValue::Bytes(s) => count_packed_varints_strict(s)?,
                WireValue::Varint(_) => 1,
                _ => return Err(ReadError::CorruptProtobuf("wrong wire type for PipelineInputSample.null_heap_slots".into())),
            };
            let next_count = null_heap_slots_count.saturating_add(add);
            if next_count > limits.max_unsupported_per_sample {
                return Err(ReadError::LimitExceeded { kind: "null_heap_slots_per_sample", limit: limits.max_unsupported_per_sample as u64 });
            }
            let delta = vec_extend_delta_bytes(null_heap_slots_count, add, size_of::<u32>());
            null_heap_slots_count = next_count;
            budget.charge_mem(delta, limits)
        }
        14 => {
            let s = require_bytes(val, "PipelineInputSample.stages")?;
            let next_stages = stages_count.saturating_add(1);
            if next_stages > limits.max_stages_per_sample {
                return Err(ReadError::LimitExceeded {
                    kind: "stages_per_sample",
                    limit: limits.max_stages_per_sample as u64,
                });
            }
            budget.charge_mem(
                vec_push_delta_bytes(stages_count, size_of::<v1::StageInputSnapshot>()),
                limits,
            )?;
            stages_count = next_stages;
            let mut user_data_count = 0usize;
            walk_message_strict(s, |sf, sval| match sf {
                1 | 2 | 4 => require_varint(sval, "StageInputSnapshot scalar"),
                3 => {
                    let add = match sval {
                        WireValue::Bytes(packed) => count_packed_varints_strict(packed)?,
                        WireValue::Varint(_) => 1,
                        _ => {
                            return Err(ReadError::CorruptProtobuf(
                                "wrong wire type for StageInputSnapshot.user_data".into(),
                            ));
                        }
                    };
                    let next_ud = user_data_count.saturating_add(add);
                    if next_ud > limits.max_user_data_dwords_per_stage {
                        return Err(ReadError::LimitExceeded {
                            kind: "user_data_dwords_per_stage",
                            limit: limits.max_user_data_dwords_per_stage as u64,
                        });
                    }
                    let delta = vec_extend_delta_bytes(user_data_count, add, size_of::<u32>());
                    user_data_count = next_ud;
                    budget.charge_mem(delta, limits)
                }
                _ => Ok(()),
            })
        }
        15 => {
            let s = require_bytes(val, "PipelineInputSample.bindings")?;
            let next_bindings = bindings_count.saturating_add(1);
            if next_bindings > limits.max_bindings_per_sample {
                return Err(ReadError::LimitExceeded {
                    kind: "bindings_per_sample",
                    limit: limits.max_bindings_per_sample as u64,
                });
            }
            budget.charge_mem(
                vec_push_delta_bytes(bindings_count, size_of::<v1::BoundResourceInput>()),
                limits,
            )?;
            bindings_count = next_bindings;
            let mut sampler_words_count = 0usize;
            walk_message_strict(s, |bf, bval| match bf {
                1..=9 | 11..=19 | 21..=28 => require_varint(bval, "BoundResourceInput scalar"),
                10 => {
                    let sha = require_bytes(bval, "BoundResourceInput.blob_sha256")?;
                    if !sha.is_empty() && sha.len() != 32 {
                        return Err(ReadError::InvalidBlob {
                            hash_hex: format_hash_hex_bounded(sha),
                            reason: format!(
                                "expected 32-byte binding blob_sha256, got {} bytes",
                                sha.len()
                            ),
                        });
                    }
                    budget.charge_mem(sha.len() as u64, limits)
                }
                20 => {
                    let add = match bval {
                        WireValue::Bytes(packed) => count_packed_varints_strict(packed)?,
                        WireValue::Varint(_) => 1,
                        _ => {
                            return Err(ReadError::CorruptProtobuf(
                                "wrong wire type for BoundResourceInput.sampler_words".into(),
                            ));
                        }
                    };
                    let next_sw = sampler_words_count.saturating_add(add);
                    if next_sw > limits.max_sampler_words_per_binding {
                        return Err(ReadError::LimitExceeded {
                            kind: "sampler_words_per_binding",
                            limit: limits.max_sampler_words_per_binding as u64,
                        });
                    }
                    let delta = vec_extend_delta_bytes(sampler_words_count, add, size_of::<u32>());
                    sampler_words_count = next_sw;
                    budget.charge_mem(delta, limits)
                }
                _ => Ok(()),
            })
        }
        16 => {
            let s = require_bytes(val, "PipelineInputSample.unsupported_bindings")?;
            let next_unsup = unsupported_count.saturating_add(1);
            if next_unsup > limits.max_unsupported_per_sample {
                return Err(ReadError::LimitExceeded {
                    kind: "unsupported_per_sample",
                    limit: limits.max_unsupported_per_sample as u64,
                });
            }
            budget.charge_mem(
                vec_push_delta_bytes(unsupported_count, size_of::<v1::UnsupportedBinding>()),
                limits,
            )?;
            unsupported_count = next_unsup;
            precheck_varint_only_message(s, 10, "UnsupportedBinding")
        }
        20 => {
            let s = require_bytes(val, "PipelineInputSample.graphics_state")?;
            precheck_graphics_pipeline_state_wire(s, &mut graphics_state_counts, limits, budget)
        }
        21 => {
            let add = match val {
                WireValue::Bytes(s) if s.len() % size_of::<f32>() == 0 => {
                    s.len() / size_of::<f32>()
                }
                WireValue::Fixed32 => 1,
                _ => {
                    return Err(ReadError::CorruptProtobuf(
                        "malformed PipelineInputSample.depth_bounds".into(),
                    ));
                }
            };
            let next_count = depth_bounds_count.saturating_add(add);
            if next_count > MAX_DEPTH_BOUNDS_PER_SAMPLE {
                return Err(ReadError::LimitExceeded {
                    kind: "depth_bounds_per_sample",
                    limit: MAX_DEPTH_BOUNDS_PER_SAMPLE as u64,
                });
            }
            let delta = vec_extend_delta_bytes(depth_bounds_count, add, size_of::<f32>());
            depth_bounds_count = next_count;
            budget.charge_mem(delta, limits)
        }
        22 => pair_wire::precheck_raster_area(val, limits, budget),
        23 => pair_wire::precheck_pair_link(val),
        25 => records_wire::precheck_records(val, limits, budget),
        _ => Ok(()),
    })
}

#[derive(Default)]
struct GraphicsStatePrecheckCounts {
    blend_targets: usize,
    input_layout: usize,
    rt_formats: usize,
}

fn precheck_graphics_pipeline_state_wire(
    payload: &[u8],
    counts: &mut GraphicsStatePrecheckCounts,
    limits: &StrictReadLimits,
    budget: &mut DecodeBudget,
) -> Result<(), ReadError> {
    walk_message_strict(payload, |gf, gval| match gf {
        1 => {
            let blend = require_bytes(gval, "GraphicsPipelineStateSnapshot.blend")?;
            walk_message_strict(blend, |bf, bval| match bf {
                1 | 2 => require_varint(bval, "BlendStateSnapshot scalar"),
                3 => {
                    let target = require_bytes(bval, "BlendStateSnapshot.targets")?;
                    let next_targets = counts.blend_targets.saturating_add(1);
                    if next_targets > MAX_GRAPHICS_RENDER_TARGETS {
                        return Err(ReadError::LimitExceeded {
                            kind: "graphics_state_blend_targets",
                            limit: MAX_GRAPHICS_RENDER_TARGETS as u64,
                        });
                    }
                    budget.charge_mem(
                        vec_push_delta_bytes(
                            counts.blend_targets,
                            size_of::<v1::RenderTargetBlendSnapshot>(),
                        ),
                        limits,
                    )?;
                    counts.blend_targets = next_targets;
                    precheck_varint_only_message(target, 10, "RenderTargetBlendSnapshot")
                }
                _ => Ok(()),
            })
        }
        2 | 6 | 7 | 10..=12 => require_varint(gval, "GraphicsPipelineStateSnapshot scalar"),
        3 => {
            let rast = require_bytes(gval, "GraphicsPipelineStateSnapshot.rasterizer")?;
            walk_message_strict(rast, |rf, rval| match rf {
                1..=4 | 7..=9 => require_varint(rval, "RasterizerStateSnapshot scalar"),
                5 | 6 => require_fixed32(rval, "RasterizerStateSnapshot float"),
                _ => Ok(()),
            })
        }
        4 => {
            let ds = require_bytes(gval, "GraphicsPipelineStateSnapshot.depth_stencil")?;
            walk_message_strict(ds, |df, dval| match df {
                1..=6 | 9 => require_varint(dval, "DepthStencilStateSnapshot scalar"),
                7 | 8 => {
                    let op = require_bytes(dval, "DepthStencilStateSnapshot stencil op")?;
                    precheck_varint_only_message(op, 4, "StencilOpSnapshot")
                }
                _ => Ok(()),
            })
        }
        5 => {
            let elem = require_bytes(gval, "GraphicsPipelineStateSnapshot.input_layout")?;
            let next_layout = counts.input_layout.saturating_add(1);
            if next_layout > MAX_GRAPHICS_INPUT_LAYOUT_ELEMENTS {
                return Err(ReadError::LimitExceeded {
                    kind: "graphics_state_input_layout",
                    limit: MAX_GRAPHICS_INPUT_LAYOUT_ELEMENTS as u64,
                });
            }
            budget.charge_mem(
                vec_push_delta_bytes(
                    counts.input_layout,
                    size_of::<v1::InputLayoutElementSnapshot>(),
                ),
                limits,
            )?;
            counts.input_layout = next_layout;
            walk_message_strict(elem, |ef, eval| match ef {
                1 => {
                    let name = require_bytes(eval, "InputLayoutElementSnapshot.semantic_name")?;
                    if name.len() > MAX_GRAPHICS_SEMANTIC_NAME_BYTES {
                        return Err(ReadError::LimitExceeded {
                            kind: "graphics_state_semantic_name",
                            limit: MAX_GRAPHICS_SEMANTIC_NAME_BYTES as u64,
                        });
                    }
                    budget.charge_mem(bytes_vec_alloc(name.len()), limits)
                }
                2..=7 => require_varint(eval, "InputLayoutElementSnapshot scalar"),
                _ => Ok(()),
            })
        }
        8 => {
            let nrt = require_varint_value(gval, "GraphicsPipelineStateSnapshot.num_render_targets")?;
            if nrt > MAX_GRAPHICS_RENDER_TARGETS as u64 {
                return Err(ReadError::LimitExceeded {
                    kind: "graphics_state_num_render_targets",
                    limit: MAX_GRAPHICS_RENDER_TARGETS as u64,
                });
            }
            Ok(())
        }
        9 => {
            let add = match gval {
                WireValue::Bytes(packed) => count_packed_varints_strict(packed)?,
                WireValue::Varint(_) => 1,
                _ => {
                    return Err(ReadError::CorruptProtobuf(
                        "wrong wire type for GraphicsPipelineStateSnapshot.rt_formats".into(),
                    ));
                }
            };
            let next_rts = counts.rt_formats.saturating_add(add);
            if next_rts > MAX_GRAPHICS_RENDER_TARGETS {
                return Err(ReadError::LimitExceeded {
                    kind: "graphics_state_rt_formats",
                    limit: MAX_GRAPHICS_RENDER_TARGETS as u64,
                });
            }
            let delta = vec_extend_delta_bytes(counts.rt_formats, add, size_of::<u32>());
            counts.rt_formats = next_rts;
            budget.charge_mem(delta, limits)
        }
        _ => Ok(()),
    })
}

fn decode_submessage_strict(
    field_number: u64,
    payload: &[u8],
    capture: &mut Capture,
    strings: &mut StringTable,
) -> Result<(), ReadError> {
    let map_err = |err: prost::DecodeError| ReadError::CorruptProtobuf(err.to_string());
    match field_number {
        2 => capture.headers.push(v1::RunHeader::decode(payload).map_err(map_err)?),
        3 => {
            let msg = v1::StringEntry::decode(payload).map_err(map_err)?;
            strings.insert(msg.id, msg.value.clone());
            capture.strings.push(msg);
        }
        4 => capture.counter_defs.push(v1::CounterDef::decode(payload).map_err(map_err)?),
        5 => capture.counter_samples.push(v1::CounterSample::decode(payload).map_err(map_err)?),
        6 => capture.frames.push(v1::FrameSample::decode(payload).map_err(map_err)?),
        7 => capture.memory_snapshots.push(v1::MemorySnapshot::decode(payload).map_err(map_err)?),
        8 => capture
            .subsystem_snapshots
            .push(v1::SubsystemSnapshot::decode(payload).map_err(map_err)?),
        9 => capture.shader_timings.push(v1::ShaderTimingBlock::decode(payload).map_err(map_err)?),
        10 => capture.slow_frames.push(v1::SlowFrameRecord::decode(payload).map_err(map_err)?),
        11 => capture.footers.push(v1::RunFooter::decode(payload).map_err(map_err)?),
        12 => unreachable!("field 12 decoded directly by decode_input_blob_strict_streaming"),
        13 => capture
            .pipeline_inputs
            .push(v1::PipelineInputSample::decode(payload).map_err(map_err)?),
        14 => capture.cpu_profile.push(v1::CpuProfileBlock::decode(payload).map_err(map_err)?),
        15 => capture.stretches.push(v1::Stretch::decode(payload).map_err(map_err)?),
        _ => {}
    }
    Ok(())
}

fn parse_gzip_header(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 10 || bytes[..3] != GZIP_MAGIC {
        return None;
    }
    let flg = bytes[3];
    let mut pos = 10usize;
    if flg & 0x04 != 0 {
        if pos + 2 > bytes.len() {
            return None;
        }
        let xlen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        if pos + xlen > bytes.len() {
            return None;
        }
        pos += xlen;
    }
    if flg & 0x08 != 0 {
        let nul = bytes[pos..].iter().position(|&b| b == 0)?;
        pos += nul + 1;
    }
    if flg & 0x10 != 0 {
        let nul = bytes[pos..].iter().position(|&b| b == 0)?;
        pos += nul + 1;
    }
    if flg & 0x02 != 0 {
        if pos + 2 > bytes.len() {
            return None;
        }
        pos += 2;
    }
    Some(pos)
}

fn inflate_gzip_salvaging(bytes: &[u8]) -> Result<(Vec<u8>, bool), ReadError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut truncated = false;
    let mut chunk = [0u8; 16 * 1024];

    while pos < bytes.len() {
        let Some(hdr_len) = parse_gzip_header(&bytes[pos..]) else {
            if out.is_empty() && pos == 0 {
                return Err(ReadError::CorruptGzip("truncated gzip header".into()));
            }
            truncated = true;
            break;
        };
        pos += hdr_len;

        let mut decomp = Decompress::new(false);
        let mut stream_end = false;
        loop {
            let before_in = decomp.total_in();
            let before_out = decomp.total_out();
            match decomp.decompress(&bytes[pos..], &mut chunk, FlushDecompress::None) {
                Ok(Status::Ok) => {
                    let produced = (decomp.total_out() - before_out) as usize;
                    let consumed = (decomp.total_in() - before_in) as usize;
                    out.extend_from_slice(&chunk[..produced]);
                    pos += consumed;
                    if produced == 0 && consumed == 0 {
                        break;
                    }
                }
                Ok(Status::BufError) => {
                    let produced = (decomp.total_out() - before_out) as usize;
                    let consumed = (decomp.total_in() - before_in) as usize;
                    out.extend_from_slice(&chunk[..produced]);
                    pos += consumed;
                    break;
                }
                Ok(Status::StreamEnd) => {
                    let produced = (decomp.total_out() - before_out) as usize;
                    let consumed = (decomp.total_in() - before_in) as usize;
                    out.extend_from_slice(&chunk[..produced]);
                    pos += consumed;
                    stream_end = true;
                    break;
                }
                Err(err) => {
                    let produced = (decomp.total_out() - before_out) as usize;
                    out.extend_from_slice(&chunk[..produced]);
                    if out.is_empty() {
                        return Err(ReadError::CorruptGzip(err.to_string()));
                    }
                    truncated = true;
                    break;
                }
            }
        }

        if !stream_end {
            truncated = true;
            break;
        }
        if bytes.len().saturating_sub(pos) < 8 {
            truncated = true;
            break;
        }
        pos += 8;
        if pos < bytes.len() && !bytes[pos..].starts_with(&GZIP_MAGIC) {
            truncated = true;
            break;
        }
    }

    Ok((out, truncated))
}

fn decode_varint(buf: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut val = 0u64;
    let mut shift = 0u32;
    let mut pos = start;
    while shift < 64 {
        let b = *buf.get(pos)?;
        pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some((val, pos));
        }
        shift += 7;
    }
    None
}

enum SalvageDecode {
    Ok,
    PartialHeader,
    SkipCorruptInput,
    Stop,
}

fn strip_len_delimited_field(payload: &[u8], target_field: u64) -> Option<(Vec<u8>, bool)> {
    let mut out = Vec::with_capacity(payload.len());
    let mut pos = 0usize;
    let mut stripped = false;
    while pos < payload.len() {
        let field_start = pos;
        let (tag, next) = decode_varint_strict(payload, pos).ok()?;
        let field_number = tag >> 3;
        let wire_type = tag & 0x7;
        if field_number == 0 || field_number > PROTO3_MAX_FIELD_NUMBER {
            return None;
        }
        let field_end = match wire_type {
            0 => decode_varint_strict(payload, next).ok()?.1,
            1 => {
                let end = next.checked_add(8)?;
                if end > payload.len() {
                    return None;
                }
                end
            }
            2 => {
                let (len_u64, body_start) = decode_varint_strict(payload, next).ok()?;
                let len = usize::try_from(len_u64).ok()?;
                let end = body_start.checked_add(len)?;
                if end > payload.len() {
                    return None;
                }
                end
            }
            5 => {
                let end = next.checked_add(4)?;
                if end > payload.len() {
                    return None;
                }
                end
            }
            _ => return None,
        };
        if field_number == target_field && wire_type == 2 {
            stripped = true;
        } else {
            out.extend_from_slice(&payload[field_start..field_end]);
        }
        pos = field_end;
    }
    Some((out, stripped))
}

fn parse_capture_fields(buf: &[u8], mut truncated: bool) -> Result<ReadCapture, ReadError> {
    let mut capture = Capture::default();
    let mut strings = StringTable::new();
    let mut salvaged_fields = 0usize;
    let mut pos = 0usize;

    while pos < buf.len() {
        let Some((tag, next_pos)) = decode_varint(buf, pos) else {
            truncated = true;
            break;
        };
        pos = next_pos;
        let field_number = tag >> 3;
        let wire_type = tag & 0x7;

        match wire_type {
            0 => {
                let Some((val, next_pos)) = decode_varint(buf, pos) else {
                    truncated = true;
                    break;
                };
                pos = next_pos;
                if field_number == 1 {
                    let fmt_ver = val as u32;
                    if !reads(fmt_ver) {
                        return Err(ReadError::UnsupportedFormat(fmt_ver));
                    }
                    capture.format = fmt_ver;
                    salvaged_fields += 1;
                }
            }
            2 => {
                let Some((len_u64, next_pos)) = decode_varint(buf, pos) else {
                    truncated = true;
                    break;
                };
                let Ok(len) = usize::try_from(len_u64) else {
                    truncated = true;
                    break;
                };
                if next_pos.saturating_add(len) > buf.len() {
                    truncated = true;
                    break;
                }
                let payload = &buf[next_pos..next_pos + len];
                pos = next_pos + len;
                match decode_submessage(field_number, payload, &mut capture, &mut strings) {
                    SalvageDecode::Ok => salvaged_fields += 1,
                    SalvageDecode::PartialHeader => {
                        salvaged_fields += 1;
                        truncated = true;
                    }
                    SalvageDecode::SkipCorruptInput => truncated = true,
                    SalvageDecode::Stop => {
                        truncated = true;
                        break;
                    }
                }
            }
            1 => {
                if pos + 8 > buf.len() {
                    truncated = true;
                    break;
                }
                pos += 8;
            }
            5 => {
                if pos + 4 > buf.len() {
                    truncated = true;
                    break;
                }
                pos += 4;
            }
            _ => {
                truncated = true;
                break;
            }
        }
    }

    let finished = !capture.footers.is_empty();
    Ok(ReadCapture {
        capture,
        strings,
        truncated,
        finished,
        salvaged_fields,
    })
}

fn decode_submessage(
    field_number: u64,
    payload: &[u8],
    capture: &mut Capture,
    strings: &mut StringTable,
) -> SalvageDecode {
    match field_number {
        2 => match v1::RunHeader::decode(payload) {
            Ok(msg) => capture.headers.push(msg),
            Err(_) => {
                if let Some((stripped, true)) = strip_len_delimited_field(payload, 14)
                    && let Ok(msg) = v1::RunHeader::decode(stripped.as_slice())
                {
                    capture.headers.push(msg);
                    return SalvageDecode::PartialHeader;
                }
                return SalvageDecode::Stop;
            }
        },
        3 => match v1::StringEntry::decode(payload) {
            Ok(msg) => {
                strings.insert(msg.id, msg.value.clone());
                capture.strings.push(msg);
            }
            Err(_) => return SalvageDecode::Stop,
        },
        4 => match v1::CounterDef::decode(payload) {
            Ok(msg) => capture.counter_defs.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        5 => match v1::CounterSample::decode(payload) {
            Ok(msg) => capture.counter_samples.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        6 => match v1::FrameSample::decode(payload) {
            Ok(msg) => capture.frames.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        7 => match v1::MemorySnapshot::decode(payload) {
            Ok(msg) => capture.memory_snapshots.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        8 => match v1::SubsystemSnapshot::decode(payload) {
            Ok(msg) => capture.subsystem_snapshots.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        9 => match v1::ShaderTimingBlock::decode(payload) {
            Ok(msg) => capture.shader_timings.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        10 => match v1::SlowFrameRecord::decode(payload) {
            Ok(msg) => capture.slow_frames.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        11 => match v1::RunFooter::decode(payload) {
            Ok(msg) => capture.footers.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        12 => match v1::PipelineInputBlob::decode(payload) {
            Ok(msg) => capture.input_blobs.push(msg),
            Err(_) => return SalvageDecode::SkipCorruptInput,
        },
        13 => match v1::PipelineInputSample::decode(payload) {
            Ok(msg) => capture.pipeline_inputs.push(msg),
            Err(_) => return SalvageDecode::SkipCorruptInput,
        },
        14 => match v1::CpuProfileBlock::decode(payload) {
            Ok(msg) => capture.cpu_profile.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        15 => match v1::Stretch::decode(payload) {
            Ok(msg) => capture.stretches.push(msg),
            Err(_) => return SalvageDecode::Stop,
        },
        _ => {}
    }
    SalvageDecode::Ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).expect("gzip write");
        enc.finish().expect("gzip finish")
    }

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8 & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        chunk: usize,
    }

    impl<'a> Read for ChunkedReader<'a> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let rem = self.data.len().saturating_sub(self.pos);
            let n = rem.min(self.chunk).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    fn wrap_blob_submessage(blob_wire: &[u8]) -> Vec<u8> {
        let mut raw = Capture {
            format: FORMAT,
            headers: vec![v1::RunHeader::default()],
            ..Default::default()
        }
        .encode_to_vec();
        push_varint(&mut raw, (12u64 << 3) | 2);
        push_varint(&mut raw, blob_wire.len() as u64);
        raw.extend_from_slice(blob_wire);
        raw.extend_from_slice(
            &Capture {
                footers: vec![v1::RunFooter::default()],
                ..Default::default()
            }
            .encode_to_vec(),
        );
        gzip_bytes(&raw)
    }

    #[test]
    fn strict_reader_decodes_input_blob_in_single_prebudgeted_allocation() {
        let blob_size: usize = 1024 * 1024 + 17;
        let payload: Vec<u8> = (0..blob_size)
            .map(|i: usize| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        let blob = v1::PipelineInputBlob::from_bytes(payload.clone());
        let cap = Capture {
            format: FORMAT,
            headers: vec![v1::RunHeader {
                pipeline_inputs: Some(v1::PipelineInputConfig {
                    enabled: true,
                    max_samples_per_pipeline: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            input_blobs: vec![blob],
            footers: vec![v1::RunFooter::default()],
            ..Default::default()
        };
        let gz = gzip_bytes(&cap.encode_to_vec());

        let tight_overhead = 8 * 1024u64;
        let tight_limits = StrictReadLimits {
            max_retained_blob_bytes: blob_size as u64,
            max_decoded_mem_bytes: blob_size as u64 + tight_overhead,
            ..Default::default()
        };
        let (parsed, peak_scratch) = read_capture_strict_reader_with_stats(
            ChunkedReader {
                data: &gz,
                pos: 0,
                chunk: 13,
            },
            tight_limits,
        )
        .expect("single-allocation blob decode fits tight single-blob budget");

        assert!(
            peak_scratch <= PAYLOAD_SCRATCH_RETAIN_CAP,
            "payload_buf scratch must not buffer input blobs; peak={peak_scratch}"
        );
        assert_eq!(parsed.capture.input_blobs.len(), 1);
        let decoded_blob = &parsed.capture.input_blobs[0];
        assert_eq!(decoded_blob.data, payload);
        assert_eq!(
            decoded_blob.data.capacity(),
            blob_size,
            "blob data Vec must be allocated once at exact length"
        );
        assert_eq!(decoded_blob.sha256.capacity(), 32);

        let too_tight = StrictReadLimits {
            max_retained_blob_bytes: blob_size as u64,
            max_decoded_mem_bytes: blob_size as u64,
            ..Default::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&gz, too_tight),
            Err(ReadError::LimitExceeded {
                kind: "decoded_mem_bytes",
                ..
            })
        ));

        let blob_cap_too_small = StrictReadLimits {
            max_retained_blob_bytes: blob_size as u64 - 1,
            max_decoded_mem_bytes: blob_size as u64 + tight_overhead,
            ..Default::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&gz, blob_cap_too_small),
            Err(ReadError::LimitExceeded {
                kind: "retained_blob_bytes",
                ..
            })
        ));
    }

    #[test]
    fn strict_input_blob_decoder_rejects_unknown_duplicate_wrong_wire_and_oversized() {
        let valid_blob = v1::PipelineInputBlob::from_bytes(b"abc".to_vec());
        let valid_wire = valid_blob.encode_to_vec();

        let mut with_unknown = valid_wire.clone();
        push_varint(&mut with_unknown, 4u64 << 3);
        push_varint(&mut with_unknown, 1);
        let parsed_unknown = read_capture_strict_bytes(&wrap_blob_submessage(&with_unknown))
            .expect("well-framed unknown field 4 must skip cleanly for FORMAT 1");
        assert_eq!(parsed_unknown.capture.input_blobs.len(), 1);
        assert_eq!(parsed_unknown.capture.input_blobs[0].data, b"abc");

        let mut bad_unknown_wire = valid_wire.clone();
        push_varint(&mut bad_unknown_wire, (4u64 << 3) | 3);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&bad_unknown_wire)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut absurd_data = Vec::new();
        push_varint(&mut absurd_data, (1u64 << 3) | 2);
        push_varint(&mut absurd_data, 32);
        absurd_data.extend_from_slice(&valid_blob.sha256);
        let absurd_len = (isize::MAX as u64) + 1;
        push_varint(&mut absurd_data, 2u64 << 3);
        push_varint(&mut absurd_data, absurd_len);
        push_varint(&mut absurd_data, (3u64 << 3) | 2);
        push_varint(&mut absurd_data, absurd_len);
        let mut absurd_outer = Vec::new();
        push_varint(&mut absurd_outer, 1u64 << 3);
        push_varint(&mut absurd_outer, u64::from(FORMAT));
        push_varint(&mut absurd_outer, (12u64 << 3) | 2);
        push_varint(&mut absurd_outer, absurd_data.len() as u64 + absurd_len);
        absurd_outer.extend_from_slice(&absurd_data);
        let mut gz_absurd = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut gz_absurd, &absurd_outer).expect("write absurd");
        let gz_absurd = gz_absurd.finish().expect("finish absurd");
        let raised = StrictReadLimits {
            max_compressed_bytes: u64::MAX,
            max_inflated_bytes: u64::MAX,
            max_retained_blob_bytes: u64::MAX,
            max_decoded_mem_bytes: u64::MAX,
            ..StrictReadLimits::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&gz_absurd, raised),
            Err(ReadError::LimitExceeded {
                kind: "decoded_mem_bytes",
                limit: u64::MAX,
            })
        ));

        let mut dup_sha = valid_wire.clone();
        push_varint(&mut dup_sha, (1u64 << 3) | 2);
        push_varint(&mut dup_sha, 32);
        dup_sha.extend_from_slice(&valid_blob.sha256);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&dup_sha)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut dup_len = valid_wire.clone();
        push_varint(&mut dup_len, 2u64 << 3);
        push_varint(&mut dup_len, 3);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&dup_len)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut dup_data = valid_wire;
        push_varint(&mut dup_data, (3u64 << 3) | 2);
        push_varint(&mut dup_data, 3);
        dup_data.extend_from_slice(b"abc");
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&dup_data)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut wrong_wire_sha = Vec::new();
        push_varint(&mut wrong_wire_sha, 1u64 << 3);
        push_varint(&mut wrong_wire_sha, 7);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&wrong_wire_sha)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut wrong_wire_len = Vec::new();
        push_varint(&mut wrong_wire_len, (2u64 << 3) | 2);
        push_varint(&mut wrong_wire_len, 1);
        wrong_wire_len.push(0);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&wrong_wire_len)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut wrong_wire_data = Vec::new();
        push_varint(&mut wrong_wire_data, 3u64 << 3);
        push_varint(&mut wrong_wire_data, 7);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&wrong_wire_data)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut truncated_data = Vec::new();
        push_varint(&mut truncated_data, (1u64 << 3) | 2);
        push_varint(&mut truncated_data, 32);
        truncated_data.extend_from_slice(&valid_blob.sha256);
        push_varint(&mut truncated_data, 2u64 << 3);
        push_varint(&mut truncated_data, 100);
        push_varint(&mut truncated_data, (3u64 << 3) | 2);
        push_varint(&mut truncated_data, 100);
        truncated_data.extend_from_slice(b"short");
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&truncated_data)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let empty_blob = v1::PipelineInputBlob::from_bytes(Vec::new());
        let parsed_empty =
            read_capture_strict_bytes(&wrap_blob_submessage(&empty_blob.encode_to_vec()))
                .expect("empty blob decodes cleanly");
        assert_eq!(parsed_empty.capture.input_blobs.len(), 1);
        assert!(parsed_empty.capture.input_blobs[0].data.is_empty());
    }

    fn wrap_truncated_blob_submessage_raw(declared_len: u64, blob_prefix: &[u8]) -> Vec<u8> {
        let mut raw = Capture {
            format: FORMAT,
            headers: vec![v1::RunHeader::default()],
            ..Default::default()
        }
        .encode_to_vec();
        push_varint(&mut raw, (12u64 << 3) | 2);
        push_varint(&mut raw, declared_len);
        raw.extend_from_slice(blob_prefix);
        raw
    }

    #[test]
    fn strict_input_blob_enforces_inflated_byte_budget_independently_of_allocation() {
        let data_len = 4096u64;
        let valid_blob = v1::PipelineInputBlob::from_bytes(vec![0x5a; data_len as usize]);

        let mut blob_prefix = Vec::new();
        push_varint(&mut blob_prefix, (1u64 << 3) | 2);
        push_varint(&mut blob_prefix, 32);
        blob_prefix.extend_from_slice(&valid_blob.sha256);
        push_varint(&mut blob_prefix, 2u64 << 3);
        push_varint(&mut blob_prefix, data_len);
        push_varint(&mut blob_prefix, (3u64 << 3) | 2);
        push_varint(&mut blob_prefix, data_len);
        let raw_prefix =
            wrap_truncated_blob_submessage_raw(blob_prefix.len() as u64 + data_len, &blob_prefix);
        let gz_prefix = gzip_bytes(&raw_prefix);

        let over_budget_limit = raw_prefix.len() as u64 + data_len - 1;
        let data_budget_limits = StrictReadLimits {
            max_inflated_bytes: over_budget_limit,
            max_retained_blob_bytes: 64 * 1024,
            max_decoded_mem_bytes: 64 * 1024,
            ..StrictReadLimits::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&gz_prefix, data_budget_limits),
            Err(ReadError::LimitExceeded {
                kind: "inflated_bytes",
                limit,
            }) if limit == over_budget_limit
        ));

        let exact_prefix_limits = StrictReadLimits {
            max_inflated_bytes: raw_prefix.len() as u64 + data_len,
            max_retained_blob_bytes: 64 * 1024,
            max_decoded_mem_bytes: 64 * 1024,
            ..StrictReadLimits::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&gz_prefix, exact_prefix_limits),
            Err(ReadError::TruncatedStream(_))
        ));

        let full_payload: Vec<u8> = (0..2048usize).map(|i| (i.wrapping_mul(17) & 0xff) as u8).collect();
        let full_blob = v1::PipelineInputBlob::from_bytes(full_payload.clone());
        let full_cap = Capture {
            format: FORMAT,
            headers: vec![v1::RunHeader {
                pipeline_inputs: Some(v1::PipelineInputConfig {
                    enabled: true,
                    max_samples_per_pipeline: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            input_blobs: vec![full_blob],
            footers: vec![v1::RunFooter::default()],
            ..Default::default()
        };
        let full_raw = full_cap.encode_to_vec();
        let exact_raw_bytes = full_raw.len() as u64;
        let full_gz = gzip_bytes(&full_raw);

        let exact_full_limits = StrictReadLimits {
            max_inflated_bytes: exact_raw_bytes,
            max_retained_blob_bytes: 64 * 1024,
            max_decoded_mem_bytes: 64 * 1024,
            ..StrictReadLimits::default()
        };
        let parsed_direct = read_capture_strict_bytes_with_limits(&full_gz, exact_full_limits)
            .expect("exact max_inflated_bytes must accept full capture");
        assert_eq!(parsed_direct.capture.input_blobs[0].data, full_payload);

        let parsed_chunked = read_capture_strict_reader(
            ChunkedReader {
                data: &full_gz,
                pos: 0,
                chunk: 17,
            },
            exact_full_limits,
        )
        .expect("exact max_inflated_bytes must accept full capture through small-chunk reader");
        assert_eq!(parsed_chunked.capture.input_blobs[0].data, full_payload);

        let one_short_limit = exact_raw_bytes - 1;
        let one_short_limits = StrictReadLimits {
            max_inflated_bytes: one_short_limit,
            max_retained_blob_bytes: 64 * 1024,
            max_decoded_mem_bytes: 64 * 1024,
            ..StrictReadLimits::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&full_gz, one_short_limits),
            Err(ReadError::LimitExceeded {
                kind: "inflated_bytes",
                limit,
            }) if limit == one_short_limit
        ));
        assert!(matches!(
            read_capture_strict_reader(
                ChunkedReader {
                    data: &full_gz,
                    pos: 0,
                    chunk: 17,
                },
                one_short_limits,
            ),
            Err(ReadError::LimitExceeded {
                kind: "inflated_bytes",
                limit,
            }) if limit == one_short_limit
        ));

        let skip_len = 4096u64;
        let mut unknown_prefix = Vec::new();
        push_varint(&mut unknown_prefix, (4u64 << 3) | 2);
        push_varint(&mut unknown_prefix, skip_len);
        let raw_unknown = wrap_truncated_blob_submessage_raw(
            unknown_prefix.len() as u64 + skip_len,
            &unknown_prefix,
        );
        let gz_unknown = gzip_bytes(&raw_unknown);

        let unknown_over_limit = raw_unknown.len() as u64 + skip_len - 1;
        let unknown_budget_limits = StrictReadLimits {
            max_inflated_bytes: unknown_over_limit,
            max_retained_blob_bytes: 64 * 1024,
            max_decoded_mem_bytes: 64 * 1024,
            ..StrictReadLimits::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&gz_unknown, unknown_budget_limits),
            Err(ReadError::LimitExceeded {
                kind: "inflated_bytes",
                limit,
            }) if limit == unknown_over_limit
        ));

        let unknown_exact_limits = StrictReadLimits {
            max_inflated_bytes: raw_unknown.len() as u64 + skip_len,
            max_retained_blob_bytes: 64 * 1024,
            max_decoded_mem_bytes: 64 * 1024,
            ..StrictReadLimits::default()
        };
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&gz_unknown, unknown_exact_limits),
            Err(ReadError::TruncatedStream(_))
        ));
    }

    #[test]
    fn strict_input_blob_unknown_fixed_wire_types_and_truncation() {
        let valid_blob = v1::PipelineInputBlob::from_bytes(b"abc".to_vec());
        let valid_wire = valid_blob.encode_to_vec();

        let mut with_fixed64 = valid_wire.clone();
        push_varint(&mut with_fixed64, (4u64 << 3) | 1);
        with_fixed64.extend_from_slice(&[0x11; 8]);
        let parsed_fixed64 = read_capture_strict_bytes(&wrap_blob_submessage(&with_fixed64))
            .expect("valid unknown fixed64 field must skip cleanly");
        assert_eq!(parsed_fixed64.capture.input_blobs.len(), 1);
        assert_eq!(parsed_fixed64.capture.input_blobs[0].data, b"abc");
        assert_eq!(parsed_fixed64.capture.input_blobs[0].sha256, valid_blob.sha256);

        let mut truncated_fixed64 = valid_wire.clone();
        push_varint(&mut truncated_fixed64, (4u64 << 3) | 1);
        truncated_fixed64.extend_from_slice(&[0x11; 7]);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&truncated_fixed64)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut eof_fixed64 = valid_wire.clone();
        push_varint(&mut eof_fixed64, (4u64 << 3) | 1);
        eof_fixed64.extend_from_slice(&[0x11; 4]);
        let gz_eof_fixed64 = gzip_bytes(&wrap_truncated_blob_submessage_raw(
            eof_fixed64.len() as u64 + 4,
            &eof_fixed64,
        ));
        assert!(matches!(
            read_capture_strict_bytes(&gz_eof_fixed64),
            Err(ReadError::TruncatedStream(_))
        ));

        let mut with_fixed32 = valid_wire.clone();
        push_varint(&mut with_fixed32, (5u64 << 3) | 5);
        with_fixed32.extend_from_slice(&[0x22; 4]);
        let parsed_fixed32 = read_capture_strict_bytes(&wrap_blob_submessage(&with_fixed32))
            .expect("valid unknown fixed32 field must skip cleanly");
        assert_eq!(parsed_fixed32.capture.input_blobs.len(), 1);
        assert_eq!(parsed_fixed32.capture.input_blobs[0].data, b"abc");
        assert_eq!(parsed_fixed32.capture.input_blobs[0].sha256, valid_blob.sha256);

        let mut truncated_fixed32 = valid_wire.clone();
        push_varint(&mut truncated_fixed32, (5u64 << 3) | 5);
        truncated_fixed32.extend_from_slice(&[0x22; 3]);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&truncated_fixed32)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut eof_fixed32 = valid_wire;
        push_varint(&mut eof_fixed32, (5u64 << 3) | 5);
        eof_fixed32.extend_from_slice(&[0x22; 2]);
        let gz_eof_fixed32 = gzip_bytes(&wrap_truncated_blob_submessage_raw(
            eof_fixed32.len() as u64 + 2,
            &eof_fixed32,
        ));
        assert!(matches!(
            read_capture_strict_bytes(&gz_eof_fixed32),
            Err(ReadError::TruncatedStream(_))
        ));
    }

    #[test]
    fn strict_input_blob_unknown_length_delimited_framing() {
        let valid_blob = v1::PipelineInputBlob::from_bytes(b"abc".to_vec());

        let mut interleaved = Vec::new();
        push_varint(&mut interleaved, (4u64 << 3) | 2);
        push_varint(&mut interleaved, 0);
        push_varint(&mut interleaved, (1u64 << 3) | 2);
        push_varint(&mut interleaved, 32);
        interleaved.extend_from_slice(&valid_blob.sha256);
        push_varint(&mut interleaved, (5u64 << 3) | 2);
        push_varint(&mut interleaved, 5);
        interleaved.extend_from_slice(b"hello");
        push_varint(&mut interleaved, 2u64 << 3);
        push_varint(&mut interleaved, 3);
        push_varint(&mut interleaved, (6u64 << 3) | 2);
        push_varint(&mut interleaved, 0);
        push_varint(&mut interleaved, (3u64 << 3) | 2);
        push_varint(&mut interleaved, 3);
        interleaved.extend_from_slice(b"abc");
        push_varint(&mut interleaved, (7u64 << 3) | 2);
        push_varint(&mut interleaved, 7);
        interleaved.extend_from_slice(b"trailer");
        let parsed = read_capture_strict_bytes(&wrap_blob_submessage(&interleaved))
            .expect("empty and non-empty unknown length-delimited fields must skip cleanly");
        assert_eq!(parsed.capture.input_blobs.len(), 1);
        assert_eq!(parsed.capture.input_blobs[0].sha256, valid_blob.sha256);
        assert_eq!(parsed.capture.input_blobs[0].byte_len, 3);
        assert_eq!(parsed.capture.input_blobs[0].data, b"abc");

        let valid_wire = valid_blob.encode_to_vec();
        let mut overrun = valid_wire.clone();
        push_varint(&mut overrun, (4u64 << 3) | 2);
        push_varint(&mut overrun, 16);
        overrun.extend_from_slice(b"short");
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&overrun)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut eof_mid_skip = valid_wire;
        push_varint(&mut eof_mid_skip, (4u64 << 3) | 2);
        push_varint(&mut eof_mid_skip, 16);
        eof_mid_skip.extend_from_slice(b"short");
        let gz_eof = gzip_bytes(&wrap_truncated_blob_submessage_raw(
            eof_mid_skip.len() as u64 + 11,
            &eof_mid_skip,
        ));
        assert!(matches!(
            read_capture_strict_bytes(&gz_eof),
            Err(ReadError::TruncatedStream(_))
        ));
    }

    #[test]
    fn strict_input_blob_unknown_varint_wire_types_and_field_number_errors() {
        let valid_blob = v1::PipelineInputBlob::from_bytes(b"abc".to_vec());
        let valid_wire = valid_blob.encode_to_vec();

        let mut truncated_varint = valid_wire.clone();
        push_varint(&mut truncated_varint, 4u64 << 3);
        truncated_varint.push(0x80);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&truncated_varint)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut overflow_tenth_gt_one = valid_wire.clone();
        push_varint(&mut overflow_tenth_gt_one, 4u64 << 3);
        overflow_tenth_gt_one.extend_from_slice(&[0x80; 9]);
        overflow_tenth_gt_one.push(0x02);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&overflow_tenth_gt_one)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut overflow_eleven_bytes = valid_wire.clone();
        push_varint(&mut overflow_eleven_bytes, 4u64 << 3);
        overflow_eleven_bytes.extend_from_slice(&[0x80; 10]);
        overflow_eleven_bytes.push(0x00);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&overflow_eleven_bytes)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        for wire_type in [3u64, 4, 6, 7] {
            let mut unsupported_wire = valid_wire.clone();
            push_varint(&mut unsupported_wire, (4u64 << 3) | wire_type);
            if wire_type == 3 {
                push_varint(&mut unsupported_wire, 1u64 << 3);
                push_varint(&mut unsupported_wire, 1);
                push_varint(&mut unsupported_wire, (4u64 << 3) | 4);
            }
            let result = read_capture_strict_bytes(&wrap_blob_submessage(&unsupported_wire));
            assert!(
                matches!(
                    &result,
                    Err(ReadError::CorruptProtobuf(msg)) if msg.contains(&format!("unsupported wire type {wire_type}"))
                ),
                "wire type {wire_type} must be rejected by its framing rule: {result:?}"
            );
        }

        let mut zero_field_num = valid_wire.clone();
        push_varint(&mut zero_field_num, 0);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&zero_field_num)),
            Err(ReadError::CorruptProtobuf(_))
        ));

        let mut max_plus_one_field_num = valid_wire;
        push_varint(&mut max_plus_one_field_num, (PROTO3_MAX_FIELD_NUMBER + 1) << 3);
        push_varint(&mut max_plus_one_field_num, 0);
        assert!(matches!(
            read_capture_strict_bytes(&wrap_blob_submessage(&max_plus_one_field_num)),
            Err(ReadError::CorruptProtobuf(_))
        ));
    }
}
