use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use prost::Message;

use crate::blob_store::{BlobStore, resolve_blob_dir};
use crate::counters::{CounterReporter, registry};
use crate::cpu_profile::CpuProfileWindow;
use crate::stretch::StretchRow;
use crate::hash::content_hash;
use crate::interner::Interner;
use crate::reader::{
    DEFAULT_MAX_BINDINGS_PER_SAMPLE, DEFAULT_MAX_DISPATCH_ARGS_PER_SAMPLE, DEFAULT_MAX_INPUT_BLOBS,
    DEFAULT_MAX_PIPELINE_INPUTS, DEFAULT_MAX_SAMPLER_WORDS_PER_BINDING,
    DEFAULT_MAX_STAGES_PER_SAMPLE, DEFAULT_MAX_UNSUPPORTED_PER_SAMPLE,
    DEFAULT_MAX_USER_DATA_DWORDS_PER_STAGE, MAX_BLEND_CONSTANTS_PER_SAMPLE,
    validate_binding_source_slot, validate_depth_bounds, validate_graphics_pipeline_state,
    validate_sampler_heap_binding,
};
use crate::slow::SlowRing;
use crate::v1;
use crate::writer::{
    CHANNEL_CAPACITY, CaptureField, CaptureWriter, StreamedPipelineInput, StreamedStage,
    StreamedUnsupported, WRITER_SCRATCH_HARD_CAP, WRITER_THREAD_NAME,
};

pub const MAX_HOST_INPUT_BACKLOG_BYTES: u64 = 256 * 1024 * 1024;
const WRITER_TABLE_ENTRY_BYTES: u64 = 96;
const WRITER_STRING_ENTRY_OVERHEAD: u64 = 128;
const WRITER_STRING_PENDING_OVERHEAD: u64 = (std::mem::size_of::<(u32, String)>() * 2
    + std::mem::size_of::<v1::StringEntry>()) as u64
    + BOX_ALLOC_OVERHEAD;
const WRITER_DEDUP_RESERVE_MAX_BYTES: u64 = 6 * 1024 * 1024;
const WRITER_QUOTA_RESERVE_MAX_BYTES: u64 = 2 * 1024 * 1024;
const WRITER_STRING_RESERVE_MAX_BYTES: u64 = 4 * 1024 * 1024;
const BOX_ALLOC_OVERHEAD: u64 = 16;

static ACTIVE_ID: AtomicU64 = AtomicU64::new(0);
static GLOBAL_HOST_INPUT_BACKLOG_BYTES: AtomicUsize = AtomicUsize::new(0);
static STATE: Mutex<RecorderState> = Mutex::new(RecorderState::new());
static DRAIN_DONE: Condvar = Condvar::new();
static LAST_ERROR: Mutex<Option<CaptureError>> = Mutex::new(None);
#[cfg(test)]
pub(crate) static RECORDER_UNIT_LOCK: Mutex<()> = Mutex::new(());
static PRESSURE_WARNING: Mutex<Option<fn(u64)>> = Mutex::new(None);
static HOOK_DELIVERY_LOCK: Mutex<HookDeliveryState> = Mutex::new(HookDeliveryState::new());

struct HookDeliveryState {
    hook: Option<InputCaptureHook>,
    hook_seq: u64,
    hook_min_gen: u64,
    last_delivered_gen: Option<u64>,
    last_delivered_hook_seq: u64,
    pending: VecDeque<InputCaptureState>,
    dispatching: bool,
}

impl HookDeliveryState {
    const fn new() -> Self {
        Self {
            hook: None,
            hook_seq: 0,
            hook_min_gen: 0,
            last_delivered_gen: None,
            last_delivered_hook_seq: 0,
            pending: VecDeque::new(),
            dispatching: false,
        }
    }
}

struct HookDispatchGuard {
    armed: bool,
}

impl HookDispatchGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for HookDispatchGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut delivery = HOOK_DELIVERY_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            delivery.dispatching = false;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputCaptureState {
    pub generation: u64,
    pub session_id: u64,
    pub config: Option<v1::PipelineInputConfig>,
    pub blob_dir: Option<PathBuf>,
}

pub type InputCaptureHook = fn(&InputCaptureState);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputDropReason {
    StagingPoolFull,
    PublishQueueFull,
    PassCapExceeded,
    FlightFailed,
    ReadbackFailed,
}

#[derive(Clone, Debug)]
pub struct PipelineInputSubmission {
    pub pipeline_name: String,
    pub stage_shader_hashes: Vec<String>,
    pub unsupported_details: Vec<String>,
    pub sample: v1::PipelineInputSample,
    pub blobs: Vec<v1::PipelineInputBlob>,
}

#[must_use]
pub struct InputBacklogGuard {
    session_id: u64,
    counter: Arc<AtomicU64>,
    bytes: u64,
}

impl InputBacklogGuard {
    pub fn reserved_bytes(&self) -> u64 {
        self.bytes
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }
}

impl Drop for InputBacklogGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, Ordering::AcqRel);
            GLOBAL_HOST_INPUT_BACKLOG_BYTES.fetch_sub(self.bytes as usize, Ordering::AcqRel);
            self.bytes = 0;
        }
    }
}

struct WriterTableReserveGuard {
    bytes: usize,
}

impl Drop for WriterTableReserveGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            GLOBAL_HOST_INPUT_BACKLOG_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
            self.bytes = 0;
        }
    }
}

struct QueuedBlob {
    sha256: [u8; 32],
    data: Box<[u8]>,
}

struct QueuedStage {
    stage: i32,
    shader_hash: Box<str>,
    tail_wire: Box<[u8]>,
}

struct QueuedUnsupported {
    detail: Box<str>,
    head_wire: Box<[u8]>,
}

struct QueuedPipelineInput {
    pipeline_id: u64,
    pipeline_name: Box<str>,
    prefix_wire: Box<[u8]>,
    middle_wire: Box<[u8]>,
    stages: Box<[QueuedStage]>,
    bindings_wire: Box<[u8]>,
    unsupported: Box<[QueuedUnsupported]>,
    tail_wire: Box<[u8]>,
    blobs: Box<[QueuedBlob]>,
    required_blobs: Box<[([u8; 32], u64)]>,
    /// Of a draw on records: whether nothing it read is missing.
    whole_records: Option<bool>,
}

fn hashmap_prealloc_bytes(entries: usize, kv_size: usize) -> u64 {
    if entries == 0 {
        return 0;
    }
    let buckets: u64 = if entries < 4 {
        4
    } else if entries < 8 {
        8
    } else {
        let raw = (entries as u64).saturating_mul(8) / 7;
        raw.checked_next_power_of_two().unwrap_or(u64::MAX)
    };
    buckets
        .saturating_mul((kv_size as u64).saturating_add(1))
        .saturating_add(24)
}

fn bounded_hashmap_max_entries(budget: u64, kv_size: usize, hard_cap: usize) -> usize {
    let mut entries = ((budget / WRITER_TABLE_ENTRY_BYTES) as usize).min(hard_cap);
    while entries > 0 && hashmap_prealloc_bytes(entries, kv_size) > budget {
        entries -= 1;
    }
    entries
}

fn preallocate_writer_input_tables(
    shared: &SessionShared,
) -> (HashMap<[u8; 32], u64>, HashMap<u64, u32>) {
    (
        HashMap::with_capacity(shared.dedup_table_max_entries),
        HashMap::with_capacity(shared.quota_table_max_entries),
    )
}

fn input_string_dual_copy_bytes(len: usize) -> u64 {
    (len as u64)
        .saturating_mul(2)
        .saturating_add(WRITER_STRING_ENTRY_OVERHEAD)
        .saturating_add(WRITER_STRING_PENDING_OVERHEAD)
}

fn writer_table_budgets(max_host_backlog_bytes: u64) -> (u64, u64, u64) {
    let cap = max_host_backlog_bytes.min(MAX_HOST_INPUT_BACKLOG_BYTES);
    let dedup = (cap / 16).min(WRITER_DEDUP_RESERVE_MAX_BYTES);
    let mut quota = (cap / 16).min(WRITER_QUOTA_RESERVE_MAX_BYTES);
    if cap >= WRITER_TABLE_ENTRY_BYTES * 4 && quota < WRITER_TABLE_ENTRY_BYTES {
        quota = WRITER_TABLE_ENTRY_BYTES;
    }
    let strings = (cap / 16).min(WRITER_STRING_RESERVE_MAX_BYTES);
    (dedup, quota, strings)
}

pub fn writer_input_table_reserve_bytes(max_host_backlog_bytes: u64) -> u64 {
    let (dedup, quota, strings) = writer_table_budgets(max_host_backlog_bytes);
    dedup.saturating_add(quota).saturating_add(strings)
}

pub fn effective_host_backlog_budget(max_host_backlog_bytes: u64) -> u64 {
    let cap = max_host_backlog_bytes.min(MAX_HOST_INPUT_BACKLOG_BYTES);
    cap.saturating_sub(writer_input_table_reserve_bytes(cap))
}

fn allocate_writer_table_reserve(resolved_cap: u64) -> (WriterTableReserveGuard, u64, u64, u64) {
    let (dedup, quota, strings) = writer_table_budgets(resolved_cap);
    let desired = dedup.saturating_add(quota).saturating_add(strings);
    if desired == 0 {
        return (WriterTableReserveGuard { bytes: 0 }, 0, 0, 0);
    }
    let reserved = reserve_up_to_global(desired as usize) as u64;
    if reserved >= desired {
        return (
            WriterTableReserveGuard {
                bytes: reserved as usize,
            },
            dedup,
            quota,
            strings,
        );
    }
    let actual_dedup = ((u128::from(reserved) * u128::from(dedup)) / u128::from(desired)) as u64;
    let actual_quota = ((u128::from(reserved) * u128::from(quota)) / u128::from(desired)) as u64;
    let actual_strings = strings.min(reserved.saturating_sub(actual_dedup.saturating_add(actual_quota)));
    (
        WriterTableReserveGuard {
            bytes: reserved as usize,
        },
        actual_dedup,
        actual_quota,
        actual_strings,
    )
}

fn queued_input_base_bytes() -> u64 {
    // The outer Box plus the 9 boxed fields of QueuedPipelineInput.
    (std::mem::size_of::<QueuedPipelineInput>() as u64).saturating_add(BOX_ALLOC_OVERHEAD * 10)
}

fn queued_input_exact_bytes(q: &QueuedPipelineInput) -> u64 {
    let mut total = queued_input_base_bytes();
    total = total
        .saturating_add(q.pipeline_name.len() as u64)
        .saturating_add(q.prefix_wire.len() as u64)
        .saturating_add(q.middle_wire.len() as u64)
        .saturating_add(q.bindings_wire.len() as u64)
        .saturating_add(q.tail_wire.len() as u64);
    total = total.saturating_add(
        (q.stages.len() as u64)
            .saturating_mul((std::mem::size_of::<QueuedStage>() as u64) + BOX_ALLOC_OVERHEAD * 2),
    );
    for st in &q.stages {
        total = total
            .saturating_add(st.shader_hash.len() as u64)
            .saturating_add(st.tail_wire.len() as u64);
    }
    total = total.saturating_add(
        (q.unsupported.len() as u64).saturating_mul(
            (std::mem::size_of::<QueuedUnsupported>() as u64) + BOX_ALLOC_OVERHEAD * 2,
        ),
    );
    for u in &q.unsupported {
        total = total
            .saturating_add(u.detail.len() as u64)
            .saturating_add(u.head_wire.len() as u64);
    }
    total = total.saturating_add(
        (q.blobs.len() as u64)
            .saturating_mul((std::mem::size_of::<QueuedBlob>() as u64) + BOX_ALLOC_OVERHEAD),
    );
    for b in &q.blobs {
        total = total.saturating_add(b.data.len() as u64);
    }
    total.saturating_add(
        (q.required_blobs.len() as u64)
            .saturating_mul(std::mem::size_of::<([u8; 32], u64)>() as u64),
    )
}

pub fn exact_submission_charge_bytes(s: &PipelineInputSubmission) -> u64 {
    let mut total = queued_input_base_bytes();
    total = total.saturating_add(s.pipeline_name.len() as u64);
    for h in &s.stage_shader_hashes {
        total = total.saturating_add(h.len() as u64);
    }
    for d in &s.unsupported_details {
        total = total.saturating_add(d.len() as u64);
    }
    total = total.saturating_add(s.sample.encoded_len() as u64);
    total = total.saturating_add(
        (s.sample.stages.len() as u64)
            .saturating_mul((std::mem::size_of::<QueuedStage>() as u64) + BOX_ALLOC_OVERHEAD * 2),
    );
    total = total.saturating_add(
        (s.sample.unsupported_bindings.len() as u64).saturating_mul(
            (std::mem::size_of::<QueuedUnsupported>() as u64) + BOX_ALLOC_OVERHEAD * 2,
        ),
    );
    let per_blob = (std::mem::size_of::<QueuedBlob>() as u64).saturating_add(BOX_ALLOC_OVERHEAD);
    let nonzero_bindings = s.sample.bindings.iter().filter(|b| b.byte_len > 0).count() as u64;
    total = total
        .saturating_add((s.blobs.len() as u64).saturating_mul(per_blob))
        .saturating_add(
            nonzero_bindings.saturating_mul(std::mem::size_of::<([u8; 32], u64)>() as u64),
        );
    for blob in &s.blobs {
        total = total.saturating_add(blob.data.len() as u64);
    }
    total
}

pub fn conservative_input_charge_bytes(
    blob_payload_bytes: u64,
    blob_count: usize,
    pre_readback_sample: &v1::PipelineInputSample,
    string_bytes: u64,
) -> u64 {
    let base = queued_input_base_bytes();
    let sample_upper = (pre_readback_sample.encoded_len() as u64)
        .saturating_add((pre_readback_sample.bindings.len() as u64).saturating_mul(36))
        .saturating_add((pre_readback_sample.stages.len() as u64).saturating_mul(10))
        .saturating_add(
            (pre_readback_sample.unsupported_bindings.len() as u64).saturating_mul(10),
        )
        .saturating_add(76);
    let stage_meta = (pre_readback_sample.stages.len() as u64)
        .saturating_mul((std::mem::size_of::<QueuedStage>() as u64) + BOX_ALLOC_OVERHEAD * 2);
    let unsup_meta = (pre_readback_sample.unsupported_bindings.len() as u64).saturating_mul(
        (std::mem::size_of::<QueuedUnsupported>() as u64) + BOX_ALLOC_OVERHEAD * 2,
    );
    let per_blob = (std::mem::size_of::<QueuedBlob>() as u64).saturating_add(BOX_ALLOC_OVERHEAD);
    let req_upper = (pre_readback_sample.bindings.len() as u64)
        .saturating_mul(std::mem::size_of::<([u8; 32], u64)>() as u64);
    let blob_upper = blob_payload_bytes
        .saturating_add((blob_count as u64).saturating_mul(per_blob))
        .saturating_add(req_upper);
    base.saturating_add(string_bytes)
        .saturating_add(sample_upper)
        .saturating_add(stage_meta)
        .saturating_add(unsup_meta)
        .saturating_add(blob_upper)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureError {
    pub session_id: u64,
    pub path: PathBuf,
    pub stage: &'static str,
    pub kind: io::ErrorKind,
    pub message: String,
}

impl CaptureError {
    fn from_io(session_id: u64, path: &Path, stage: &'static str, err: &io::Error) -> Self {
        Self {
            session_id,
            path: path.to_path_buf(),
            stage,
            kind: err.kind(),
            message: err.to_string(),
        }
    }

    fn into_io_error(self) -> io::Error {
        io::Error::new(self.kind, self)
    }
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "veprof capture error (session {}, stage {}, path {}): {}",
            self.session_id,
            self.stage,
            self.path.display(),
            self.message
        )
    }
}

impl std::error::Error for CaptureError {}

/// One row of the card's time in a window ([`v1::ShaderTimingEntry`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderRow {
    pub name: String,
    pub queue: v1::QueueKind,
    pub gpu_us_total: u64,
    pub invocations: u64,
    pub longest_us: u64,
    pub overlapped: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderWindow {
    pub session_id: u64,
    pub window_id: u64,
    pub frame_start: u64,
    pub frame_end: u64,
    pub timestamp_ns: u64,
    pub entries: Vec<ShaderRow>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Publish {
    Accepted,
    Stale,
    Full,
    Failed,
}

struct RecorderState {
    next_id: u64,
    session_gen: u64,
    slot: Slot,
}

impl RecorderState {
    const fn new() -> Self {
        Self {
            next_id: 0,
            session_gen: 0,
            slot: Slot::Idle,
        }
    }
}

enum Slot {
    Idle,
    Preparing { id: u64 },
    Running(Box<ActiveSession>),
    Draining { id: u64 },
}

struct ActiveSession {
    id: u64,
    start: Instant,
    tx: SyncSender<Record>,
    handle: JoinHandle<Result<(), CaptureError>>,
    pending_header: Option<v1::RunHeader>,
    shared: Arc<SessionShared>,
}

struct SessionShared {
    id: u64,
    path: PathBuf,
    blob_dir: Option<PathBuf>,
    dropped: Arc<AtomicU64>,
    telemetry_dropped: AtomicU64,
    fault: Mutex<Option<CaptureError>>,
    fault_latched: AtomicBool,
    fault_reported: AtomicBool,
    on_fault: fn(CaptureError),
    input_config: Option<v1::PipelineInputConfig>,
    effective_host_backlog_bytes: u64,
    dedup_table_max_entries: usize,
    quota_table_max_entries: usize,
    string_table_max_bytes: u64,
    pending_input_bytes: Arc<AtomicU64>,
    input_dropped_backlog: AtomicU64,
    input_dropped_staging_pool: AtomicU64,
    input_dropped_publish_queue: AtomicU64,
    pair_report: PairReportSlot,
    records: crate::records::Counts,
    input_dropped_pass_cap: AtomicU64,
    input_dropped_flight_failed: AtomicU64,
    input_dropped_readback_failed: AtomicU64,
}

impl SessionShared {
    fn new(
        id: u64,
        path: PathBuf,
        on_fault: fn(CaptureError),
        input_config: Option<v1::PipelineInputConfig>,
    ) -> (Self, WriterTableReserveGuard) {
        let resolved_cap = input_config
            .as_ref()
            .filter(|c| c.enabled)
            .map_or(0, |c| {
                if c.max_host_backlog_bytes == 0 {
                    MAX_HOST_INPUT_BACKLOG_BYTES
                } else {
                    c.max_host_backlog_bytes.min(MAX_HOST_INPUT_BACKLOG_BYTES)
                }
            });
        let (table_reserve, dedup_budget, quota_budget, string_budget) =
            allocate_writer_table_reserve(resolved_cap);
        let blob_dir = resolve_blob_dir(Some(&path));
        let shared = Self {
            id,
            path,
            blob_dir,
            dropped: Arc::new(AtomicU64::new(0)),
            telemetry_dropped: AtomicU64::new(0),
            fault: Mutex::new(None),
            fault_latched: AtomicBool::new(false),
            fault_reported: AtomicBool::new(false),
            on_fault,
            input_config,
            effective_host_backlog_bytes: effective_host_backlog_budget(resolved_cap),
            dedup_table_max_entries: bounded_hashmap_max_entries(
                dedup_budget,
                std::mem::size_of::<([u8; 32], u64)>(),
                DEFAULT_MAX_INPUT_BLOBS,
            ),
            quota_table_max_entries: bounded_hashmap_max_entries(
                quota_budget,
                std::mem::size_of::<(u64, u32)>(),
                DEFAULT_MAX_PIPELINE_INPUTS,
            ),
            string_table_max_bytes: string_budget,
            pending_input_bytes: Arc::new(AtomicU64::new(0)),
            input_dropped_backlog: AtomicU64::new(0),
            input_dropped_staging_pool: AtomicU64::new(0),
            input_dropped_publish_queue: AtomicU64::new(0),
            pair_report: PairReportSlot::default(),
            records: crate::records::Counts::default(),
            input_dropped_pass_cap: AtomicU64::new(0),
            input_dropped_flight_failed: AtomicU64::new(0),
            input_dropped_readback_failed: AtomicU64::new(0),
        };
        (shared, table_reserve)
    }

    fn input_capture_enabled(&self) -> bool {
        self.input_config.as_ref().is_some_and(|c| c.enabled)
    }

    /// Per-pipeline sample cap; a configured 0 means unbounded.
    fn input_sample_cap(&self) -> u32 {
        match self.input_config.as_ref().map_or(0, |c| c.max_samples_per_pipeline) {
            0 => u32::MAX,
            n => n,
        }
    }

    fn input_dropped_total(&self) -> u64 {
        self.input_dropped_backlog
            .load(Ordering::Acquire)
            .saturating_add(self.input_dropped_staging_pool.load(Ordering::Acquire))
            .saturating_add(self.input_dropped_publish_queue.load(Ordering::Acquire))
            .saturating_add(self.input_dropped_pass_cap.load(Ordering::Acquire))
            .saturating_add(self.input_dropped_flight_failed.load(Ordering::Acquire))
            .saturating_add(self.input_dropped_readback_failed.load(Ordering::Acquire))
    }

    fn fault(&self) -> Option<CaptureError> {
        self.fault.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn record_fault(&self, err: CaptureError) {
        self.fault_latched.store(true, Ordering::Release);
        let inserted = {
            let mut guard = self.fault.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err.clone());
                true
            } else {
                false
            }
        };
        if inserted {
            record_last_error(&err);
        }
    }

    fn notify_fault_once(&self, err: CaptureError) {
        if !self.fault_reported.swap(true, Ordering::AcqRel) {
            (self.on_fault)(err);
        }
    }
}

struct ChargedInput {
    input: Box<QueuedPipelineInput>,
    _charge: InputBacklogGuard,
}

enum Record {
    Header(v1::RunHeader),
    Frame(v1::FrameSample),
    Memory(v1::MemorySnapshot),
    Subsystem {
        set0: v1::Set0UploadStats,
        lto: v1::LtoStats,
        barriers: Vec<(String, u64, u64, u64, u64, u64, u64, u64)>,
        transfers: v1::TransferStats,
        timestamp_ns: u64,
    },
    ShaderWindow(ShaderWindow),
    CpuProfile(CpuProfileWindow),
    Stretch(StretchRow),
    Counters {
        timestamp_ns: u64,
        dropped: u64,
    },
    /// Written together or not at all.
    PipelineInputs(Vec<ChargedInput>),
    Finish {
        reason: String,
        end_unix_ms: u64,
        dropped_messages: u64,
    },
}

struct TrackedWrite<W> {
    inner: W,
    last_op: &'static str,
}

impl<W> TrackedWrite<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            last_op: "write",
        }
    }
}

impl<W: Write> Write for TrackedWrite<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.last_op = "write";
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.last_op = "flush";
        self.inner.flush()
    }
}

struct SlotReservation {
    id: u64,
    armed: bool,
}

impl SlotReservation {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SlotReservation {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut state = lock_state();
        if matches!(state.slot, Slot::Preparing { id } if id == self.id) {
            state.slot = Slot::Idle;
        }
    }
}

struct PreparedInner {
    id: u64,
    tx: SyncSender<Record>,
    handle: JoinHandle<Result<(), CaptureError>>,
    shared: Arc<SessionShared>,
}

pub struct Prepared {
    inner: Option<PreparedInner>,
}

impl Prepared {
    pub fn session_id(&self) -> u64 {
        self.inner.as_ref().map_or(0, |inner| inner.id)
    }

    pub fn dropped_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(
            &self
                .inner
                .as_ref()
                .expect("prepared capture still owned")
                .shared
                .dropped,
        )
    }

    #[cfg(test)]
    fn pending_input_bytes_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(
            &self
                .inner
                .as_ref()
                .expect("prepared capture still owned")
                .shared
                .pending_input_bytes,
        )
    }

    pub fn try_activate(mut self) -> Result<RecorderGuard, (Self, CaptureError)> {
        let Some(inner) = self.inner.take() else {
            return Err((
                self,
                CaptureError {
                    session_id: 0,
                    path: PathBuf::new(),
                    stage: "create",
                    kind: io::ErrorKind::InvalidInput,
                    message: "prepared capture already consumed".to_owned(),
                },
            ));
        };
        if let Some(err) = inner.shared.fault() {
            record_last_error(&err);
            self.inner = Some(inner);
            return Err((self, err));
        }
        clear_last_error();
        if let Some(err) = inner.shared.fault() {
            record_last_error(&err);
            self.inner = Some(inner);
            return Err((self, err));
        }
        let id = inner.id;
        let (snap, guard) = {
            let mut state = lock_state();
            if !matches!(state.slot, Slot::Preparing { id: slot_id } if slot_id == id) {
                drop(state);
                let err = CaptureError {
                    session_id: id,
                    path: inner.shared.path.clone(),
                    stage: "create",
                    kind: io::ErrorKind::InvalidInput,
                    message: "prepared capture reservation lost".to_owned(),
                };
                record_last_error(&err);
                self.inner = Some(inner);
                return Err((self, err));
            }
            state.slot = Slot::Running(Box::new(ActiveSession {
                id,
                start: Instant::now(),
                tx: inner.tx,
                handle: inner.handle,
                pending_header: None,
                shared: inner.shared,
            }));
            state.session_gen = state.session_gen.saturating_add(1);
            ACTIVE_ID.store(id, Ordering::Release);
            let snap = snapshot_input_state(&state);
            let pending = enqueue_hook_delivery_under_state(&snap);
            (pending, RecorderGuard { session_id: id })
        };
        #[cfg(test)]
        run_post_state_transition_test_hook();
        drain_hook_deliveries(snap);
        Ok(guard)
    }

    pub fn activate(self) -> Result<RecorderGuard, CaptureError> {
        match self.try_activate() {
            Ok(guard) => Ok(guard),
            Err((mut prepared, err)) => {
                if let Some(inner) = prepared.inner.take() {
                    let _ = abort_prepared_inner(inner, false);
                }
                record_last_error(&err);
                Err(err)
            }
        }
    }

    pub fn abort(mut self) -> Result<(), CaptureError> {
        let Some(inner) = self.inner.take() else {
            return Ok(());
        };
        abort_prepared_inner(inner, false)
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            let _ = abort_prepared_inner(inner, true);
        }
    }
}

/// RAII guard that finalizes only its own capture session when dropped.
pub struct RecorderGuard {
    session_id: u64,
}

impl RecorderGuard {
    pub fn session_id(&self) -> u64 {
        self.session_id
    }
}

impl Drop for RecorderGuard {
    fn drop(&mut self) {
        let _ = finish_for_inner(self.session_id, "drop", true);
    }
}

struct DrainInner {
    id: u64,
    tx: Option<SyncSender<Record>>,
    handle: JoinHandle<Result<(), CaptureError>>,
    pending_header: Option<v1::RunHeader>,
    shared: Arc<SessionShared>,
}

impl DrainInner {
    fn originating_or_pipe(&self, stage: &'static str) -> CaptureError {
        if let Some(err) = self.shared.fault() {
            return err;
        }
        CaptureError {
            session_id: self.id,
            path: self.shared.path.clone(),
            stage,
            kind: io::ErrorKind::BrokenPipe,
            message: "veprof writer channel disconnected".to_owned(),
        }
    }

    fn send_reliable(&mut self, record: Record, stage: &'static str) -> Result<(), CaptureError> {
        let Some(tx) = self.tx.as_ref() else {
            return Err(self.originating_or_pipe(stage));
        };
        tx.send(record)
            .map_err(|_| self.originating_or_pipe(stage))
    }

    fn flush_pending_header(&mut self) -> Result<(), CaptureError> {
        if let Some(header) = self.pending_header.take() {
            self.send_reliable(Record::Header(header), "header")?;
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct InputDropHandle {
    shared: Option<Arc<SessionShared>>,
}

impl InputDropHandle {
    pub fn telemetry_dropped(&self) -> u64 {
        self.shared
            .as_ref()
            .map_or(0, |shared| shared.telemetry_dropped.load(Ordering::Acquire))
    }

    pub fn input_dropped_total(&self) -> u64 {
        self.shared
            .as_ref()
            .map_or(0, |shared| shared.input_dropped_total())
    }

    pub fn total_dropped(&self) -> u64 {
        self.telemetry_dropped()
            .saturating_add(self.input_dropped_total())
    }
}

pub struct Drain {
    inner: Option<DrainInner>,
}

impl Drain {
    pub fn session_id(&self) -> u64 {
        self.inner.as_ref().map_or(0, |inner| inner.id)
    }

    pub fn dropped(&self) -> u64 {
        self.inner
            .as_ref()
            .map_or(0, |inner| inner.shared.dropped.load(Ordering::Acquire))
    }

    pub fn input_dropped_total(&self) -> u64 {
        self.inner
            .as_ref()
            .map_or(0, |inner| inner.shared.input_dropped_total())
    }

    pub fn drop_handle(&self) -> InputDropHandle {
        InputDropHandle {
            shared: self.inner.as_ref().map(|inner| Arc::clone(&inner.shared)),
        }
    }

    pub fn write_tail(&mut self, tail: ShaderWindow) -> Result<(), CaptureError> {
        let Some(inner) = self.inner.as_mut() else {
            return Err(CaptureError {
                session_id: 0,
                path: PathBuf::new(),
                stage: "write",
                kind: io::ErrorKind::InvalidInput,
                message: "drain already finished".to_owned(),
            });
        };
        if tail.session_id != inner.id {
            return Err(CaptureError {
                session_id: inner.id,
                path: inner.shared.path.clone(),
                stage: "write",
                kind: io::ErrorKind::InvalidInput,
                message: format!(
                    "shader window session {} does not match drain session {}",
                    tail.session_id, inner.id
                ),
            });
        }
        if let Err(err) = inner.flush_pending_header() {
            record_last_error(&err);
            return Err(err);
        }
        if let Err(err) = inner.send_reliable(Record::ShaderWindow(tail), "write") {
            record_last_error(&err);
            return Err(err);
        }
        Ok(())
    }

    pub fn finish(mut self, reason: &str) -> Result<(), CaptureError> {
        let Some(inner) = self.inner.take() else {
            return Ok(());
        };
        finish_drain_inner(inner, reason, false)
    }
}

impl Drop for Drain {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            let _ = finish_drain_inner(inner, "drop", true);
        }
    }
}

#[inline]
pub fn session_id() -> u64 {
    ACTIVE_ID.load(Ordering::Relaxed)
}

#[inline]
pub fn is_recording() -> bool {
    session_id() != 0
}

pub fn last_error() -> Option<CaptureError> {
    LAST_ERROR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

pub fn register_pressure_warning(hook: fn(u64)) {
    *PRESSURE_WARNING.lock().unwrap_or_else(|e| e.into_inner()) = Some(hook);
}

pub fn register_input_capture_hook(hook: InputCaptureHook) {
    let next = {
        let state = lock_state();
        let snap = snapshot_input_state(&state);
        let mut delivery = HOOK_DELIVERY_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let changed = match delivery.hook {
            Some(prev) => !std::ptr::fn_addr_eq(prev, hook),
            None => true,
        };
        delivery.hook = Some(hook);
        if changed {
            delivery.hook_seq = delivery.hook_seq.saturating_add(1);
            delivery.hook_min_gen = snap.generation;
            delivery.last_delivered_gen = None;
            delivery.pending.clear();
        }
        enqueue_pending_input_state(&mut delivery, &snap);
        if delivery.dispatching {
            None
        } else {
            let popped = pop_next_hook_delivery(&mut delivery);
            if popped.is_some() {
                delivery.dispatching = true;
            }
            popped
        }
    };
    #[cfg(test)]
    run_post_state_register_test_hook();
    drain_hook_deliveries(next);
}

pub fn elapsed_ns_for(id: u64) -> Option<u64> {
    if id == 0 || session_id() != id {
        return None;
    }
    let guard = lock_state();
    match &guard.slot {
        Slot::Running(rec) if rec.id == id => {
            Some(u64::try_from(rec.start.elapsed().as_nanos()).unwrap_or(u64::MAX))
        }
        _ => None,
    }
}

pub fn session_blob_dir_for(id: u64) -> Option<PathBuf> {
    if id == 0 || session_id() != id {
        return None;
    }
    let guard = lock_state();
    match &guard.slot {
        Slot::Running(rec) if rec.id == id => rec.shared.blob_dir.clone(),
        _ => None,
    }
}

pub fn elapsed_ns() -> u64 {
    let id = session_id();
    if id == 0 {
        return 0;
    }
    elapsed_ns_for(id).unwrap_or(0)
}

pub fn prepare_file(
    file: File,
    path: PathBuf,
    header: v1::RunHeader,
    on_fault: fn(CaptureError),
) -> Result<Prepared, CaptureError> {
    let reservation = reserve_slot(&path).inspect_err(record_last_error)?;
    prepare_reserved(
        reservation,
        BufWriter::new(TrackedWrite::new(file)),
        path,
        header,
        CHANNEL_CAPACITY,
        on_fault,
    )
}

pub fn init_path(path: impl AsRef<Path>, header: v1::RunHeader) -> io::Result<RecorderGuard> {
    let path = path.as_ref().to_path_buf();
    let reservation = reserve_slot(&path).map_err(|err| {
        record_last_error(&err);
        err.into_io_error()
    })?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = fs::create_dir_all(parent)
    {
        let cap = CaptureError::from_io(reservation.id, &path, "mkdir", &err);
        record_last_error(&cap);
        return Err(cap.into_io_error());
    }
    let file = match File::create(&path) {
        Ok(file) => file,
        Err(err) => {
            let cap = CaptureError::from_io(reservation.id, &path, "create", &err);
            record_last_error(&cap);
            return Err(cap.into_io_error());
        }
    };
    let prepared = prepare_reserved(
        reservation,
        BufWriter::new(TrackedWrite::new(file)),
        path,
        header,
        CHANNEL_CAPACITY,
        default_fault_stderr,
    )
    .map_err(CaptureError::into_io_error)?;
    prepared.activate().map_err(CaptureError::into_io_error)
}

pub fn init_from_env(header: v1::RunHeader) -> io::Result<Option<RecorderGuard>> {
    let Some(path) = std::env::var_os("VSV_VEPROF") else {
        return Ok(None);
    };
    if path.is_empty() {
        return Ok(None);
    }
    init_path(path, header).map(Some)
}

pub fn update_header_for(id: u64, mut header: v1::RunHeader) -> Publish {
    if id == 0 || session_id() != id {
        return Publish::Stale;
    }
    let mut guard = lock_state();
    let Slot::Running(rec) = &mut guard.slot else {
        return Publish::Stale;
    };
    if rec.id != id {
        return Publish::Stale;
    }
    header.pipeline_inputs = rec.shared.input_config.clone();
    match rec.tx.try_send(Record::Header(header)) {
        Ok(()) => {
            rec.pending_header = None;
            Publish::Accepted
        }
        Err(TrySendError::Full(Record::Header(returned))) => {
            rec.pending_header = Some(returned);
            Publish::Full
        }
        Err(TrySendError::Full(_)) => unreachable!("header send only yields header"),
        Err(TrySendError::Disconnected(_)) => Publish::Failed,
    }
}

pub fn update_header(header: v1::RunHeader) {
    let id = session_id();
    if id != 0 {
        let _ = update_header_for(id, header);
    }
}

pub fn record_frame_for(id: u64, sample: v1::FrameSample) -> Publish {
    publish_ordinary(id, |_| Record::Frame(sample))
}

pub fn record_frame(sample: v1::FrameSample) {
    let id = session_id();
    if id != 0 {
        let _ = record_frame_for(id, sample);
    }
}

pub fn record_memory_for(id: u64, snap: v1::MemorySnapshot) -> Publish {
    publish_ordinary(id, |_| Record::Memory(snap))
}

pub fn record_memory(snap: v1::MemorySnapshot) {
    let id = session_id();
    if id != 0 {
        let _ = record_memory_for(id, snap);
    }
}

pub fn record_subsystem_for(
    id: u64,
    set0: v1::Set0UploadStats,
    lto: v1::LtoStats,
    barriers: &[(&str, u64, u64, u64, u64, u64, u64, u64)],
    transfers: v1::TransferStats,
    timestamp_ns: u64,
) -> Publish {
    publish_ordinary(id, |_| {
        let owned_barriers = barriers
            .iter()
            .map(
                |&(site, calls, ended_pass, back_to_back, img, buf, mem, lay)| {
                    (
                        site.to_owned(),
                        calls,
                        ended_pass,
                        back_to_back,
                        img,
                        buf,
                        mem,
                        lay,
                    )
                },
            )
            .collect();
        Record::Subsystem {
            set0,
            lto,
            barriers: owned_barriers,
            transfers,
            timestamp_ns,
        }
    })
}

pub fn record_subsystem(
    set0: v1::Set0UploadStats,
    lto: v1::LtoStats,
    barriers: &[(&str, u64, u64, u64, u64, u64, u64, u64)],
    transfers: v1::TransferStats,
    timestamp_ns: u64,
) {
    let id = session_id();
    if id != 0 {
        let _ = record_subsystem_for(id, set0, lto, barriers, transfers, timestamp_ns);
    }
}

pub fn record_shader_timings_for(
    id: u64,
    window_id: u64,
    frame_start: u64,
    frame_end: u64,
    timestamp_ns: u64,
    entries: &[ShaderRow],
) -> Publish {
    if id == 0 || session_id() != id {
        return Publish::Stale;
    }
    let guard = lock_state();
    let Slot::Running(rec) = &guard.slot else {
        return Publish::Stale;
    };
    if rec.id != id {
        return Publish::Stale;
    }
    let window = ShaderWindow {
        session_id: id,
        window_id,
        frame_start,
        frame_end,
        timestamp_ns,
        entries: entries.to_vec(),
    };
    try_send_deferred(rec, Record::ShaderWindow(window))
}

pub fn record_shader_timings(
    window_id: u64,
    frame_start: u64,
    frame_end: u64,
    timestamp_ns: u64,
    entries: &[ShaderRow],
) {
    let id = session_id();
    if id != 0 {
        let _ = record_shader_timings_for(
            id,
            window_id,
            frame_start,
            frame_end,
            timestamp_ns,
            entries,
        );
    }
}

/// Admits a sampler window until `begin_drain_for` or `finish_for` takes the session; a full queue counts as a dropped message.
pub fn record_cpu_profile_for(id: u64, window: CpuProfileWindow) -> Publish {
    publish_ordinary(id, |_| Record::CpuProfile(window))
}

/// Admits one ended part of a camera flight; a caller whose row is not accepted has a recording without it.
pub fn record_stretch_for(id: u64, row: StretchRow) -> Publish {
    publish_ordinary(id, |_| Record::Stretch(row))
}

/// Admits a counter snapshot; registry gauges are sampled on writer dequeue with this admission timestamp and dropped count.
pub fn record_counters_for(id: u64, timestamp_ns: u64) -> Publish {
    publish_ordinary(id, |rec| Record::Counters {
        timestamp_ns,
        dropped: rec.shared.dropped.load(Ordering::Relaxed),
    })
}

pub fn record_counters(timestamp_ns: u64) {
    let id = session_id();
    if id != 0 {
        let _ = record_counters_for(id, timestamp_ns);
    }
}

pub fn try_reserve_pipeline_input_for(id: u64, bytes: u64) -> Result<InputBacklogGuard, Publish> {
    if id == 0 || session_id() != id {
        return Err(Publish::Stale);
    }
    let (res, first_drop) = {
        let state = lock_state();
        let Slot::Running(rec) = &state.slot else {
            return Err(Publish::Stale);
        };
        if rec.id != id || !rec.shared.input_capture_enabled() {
            return Err(Publish::Stale);
        }
        if rec.shared.fault_latched.load(Ordering::Acquire) {
            return Err(Publish::Failed);
        }
        if try_charge_both(
            &rec.shared.pending_input_bytes,
            rec.shared.effective_host_backlog_bytes,
            bytes,
        ) {
            (
                Ok(InputBacklogGuard {
                    session_id: id,
                    counter: Arc::clone(&rec.shared.pending_input_bytes),
                    bytes,
                }),
                false,
            )
        } else {
            let first = record_backlog_drop(&rec.shared);
            (Err(Publish::Full), first)
        }
    };
    if first_drop {
        notify_pressure_warning(id);
    }
    res
}

pub fn submit_reserved_pipeline_input(guard: InputBacklogGuard, submission: PipelineInputSubmission) -> Publish {
    submit_reserved_pipeline_inputs(vec![(guard, submission)])
}

/// Hands samples of one session over; the file gets all of them or none.
pub fn submit_reserved_pipeline_inputs(submissions: Vec<(InputBacklogGuard, PipelineInputSubmission)>) -> Publish {
    let Some(id) = submissions.first().map(|(guard, _)| guard.session_id) else { return Publish::Failed };
    if submissions.iter().any(|(guard, _)| guard.session_id != id) {
        return Publish::Failed;
    }
    let mut inputs = Vec::with_capacity(submissions.len());
    for (guard, submission) in submissions {
        match queue_input(guard, submission) {
            Ok(input) => inputs.push(input),
            Err(why) => return why,
        }
    }
    let (res, first_drop) = {
        let state = lock_state();
        let rec = match input_session(&state, id) {
            Ok(rec) => rec,
            Err(why) => {
                drop(state);
                drop(inputs);
                return why;
            }
        };
        let samples = inputs.len() as u64;
        match rec.tx.try_send(Record::PipelineInputs(inputs)) {
            Ok(()) => (Publish::Accepted, false),
            Err(TrySendError::Full(rejected)) => {
                let first = (0..samples).fold(false, |first, _| record_backlog_drop(&rec.shared) || first);
                drop(state);
                drop(rejected);
                (Publish::Full, first)
            }
            Err(TrySendError::Disconnected(rejected)) => {
                drop(state);
                drop(rejected);
                (Publish::Failed, false)
            }
        }
    };
    if first_drop {
        notify_pressure_warning(id);
    }
    res
}

/// The running session `id`, if it still takes inputs.
fn input_session(state: &RecorderState, id: u64) -> Result<&ActiveSession, Publish> {
    let Slot::Running(rec) = &state.slot else { return Err(Publish::Stale) };
    if id == 0 || rec.id != id || !rec.shared.input_capture_enabled() {
        return Err(Publish::Stale);
    }
    if rec.shared.fault_latched.load(Ordering::Acquire) {
        return Err(Publish::Failed);
    }
    Ok(rec)
}

/// Makes `guard` hold exactly `bytes`.
fn recharge(guard: &mut InputBacklogGuard, bytes: u64) -> Result<(), Publish> {
    if bytes <= guard.bytes {
        let diff = guard.bytes - bytes;
        guard.counter.fetch_sub(diff, Ordering::AcqRel);
        GLOBAL_HOST_INPUT_BACKLOG_BYTES.fetch_sub(diff as usize, Ordering::AcqRel);
        guard.bytes = bytes;
        return Ok(());
    }
    let first_drop = {
        let state = lock_state();
        let rec = input_session(&state, guard.session_id)?;
        if try_charge_both(&guard.counter, rec.shared.effective_host_backlog_bytes, bytes - guard.bytes) {
            guard.bytes = bytes;
            return Ok(());
        }
        record_backlog_drop(&rec.shared)
    };
    if first_drop {
        notify_pressure_warning(guard.session_id);
    }
    Err(Publish::Full)
}

fn queue_input(mut guard: InputBacklogGuard, submission: PipelineInputSubmission) -> Result<ChargedInput, Publish> {
    if guard.session_id == 0 || session_id() != guard.session_id {
        return Err(Publish::Stale);
    }
    validate_submission_shape(&submission).map_err(|()| Publish::Failed)?;
    let needed = exact_submission_charge_bytes(&submission).max(guard.bytes);
    recharge(&mut guard, needed)?;
    validate_submission_local_blobs(&submission).map_err(|()| Publish::Failed)?;
    let input = pre_encode_submission(submission).map_err(|()| Publish::Failed)?;
    recharge(&mut guard, queued_input_exact_bytes(&input))?;
    Ok(ChargedInput { input, _charge: guard })
}

pub fn record_pipeline_input_for(id: u64, submission: PipelineInputSubmission) -> Publish {
    let charge = exact_submission_charge_bytes(&submission);
    match try_reserve_pipeline_input_for(id, charge) {
        Ok(guard) => submit_reserved_pipeline_input(guard, submission),
        Err(err) => err,
    }
}

pub fn record_input_drop_for(id: u64, reason: InputDropReason) -> Publish {
    if id == 0 || session_id() != id {
        return Publish::Stale;
    }
    let state = lock_state();
    let Slot::Running(rec) = &state.slot else {
        return Publish::Stale;
    };
    if rec.id != id || !rec.shared.input_capture_enabled() {
        return Publish::Stale;
    }
    if rec.shared.fault_latched.load(Ordering::Acquire) {
        return Publish::Failed;
    }
    match reason {
        InputDropReason::StagingPoolFull => {
            rec.shared
                .input_dropped_staging_pool
                .fetch_add(1, Ordering::Relaxed);
        }
        InputDropReason::PublishQueueFull => {
            rec.shared
                .input_dropped_publish_queue
                .fetch_add(1, Ordering::Relaxed);
        }
        InputDropReason::PassCapExceeded => {
            rec.shared
                .input_dropped_pass_cap
                .fetch_add(1, Ordering::Relaxed);
        }
        InputDropReason::FlightFailed => {
            rec.shared
                .input_dropped_flight_failed
                .fetch_add(1, Ordering::Relaxed);
        }
        InputDropReason::ReadbackFailed => {
            rec.shared
                .input_dropped_readback_failed
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    Publish::Accepted
}

/// Counts a draw on records that the running session `id` asked for, for its footer.
pub fn note_records_draw_for(id: u64, what: crate::records::RecordsDraw) {
    let state = lock_state();
    if let Slot::Running(rec) = &state.slot
        && rec.id == id
        && rec.shared.input_capture_enabled()
    {
        rec.shared.records.draw(what);
    }
}

/// Notes a program on records, by its pipeline, of which the running session `id` wanted draws and can keep none.
pub fn note_records_program_lost_for(id: u64, program: u64, why: crate::records::ProgramLost) {
    let state = lock_state();
    if let Slot::Running(rec) = &state.slot
        && rec.id == id
        && rec.shared.input_capture_enabled()
    {
        rec.shared.records.lose(program, why);
    }
}

/// Holds what the footer will say about pair recording; the content at the end of the session is written.
pub type PairReportSlot = Arc<Mutex<Option<v1::PairCaptureReport>>>;

/// The slot of the running session `id`, if it records inputs.
pub fn pair_report_slot_for(id: u64) -> Option<PairReportSlot> {
    let state = lock_state();
    match &state.slot {
        Slot::Running(rec) if rec.id == id && rec.shared.input_capture_enabled() => Some(Arc::clone(&rec.shared.pair_report)),
        _ => None,
    }
}

pub fn begin_drain_for(id: u64) -> Option<Drain> {
    if id == 0 || session_id() != id {
        return None;
    }
    let (snap, drain) = {
        let mut state = lock_state();
        let matches_running = matches!(&state.slot, Slot::Running(rec) if rec.id == id);
        if !matches_running {
            return None;
        }
        ACTIVE_ID.store(0, Ordering::Release);
        let prev = std::mem::replace(&mut state.slot, Slot::Draining { id });
        state.session_gen = state.session_gen.saturating_add(1);
        let snap = snapshot_input_state(&state);
        let Slot::Running(rec) = prev else {
            unreachable!("verified Running slot with matching id");
        };
        let drain = Drain {
            inner: Some(DrainInner {
                id: rec.id,
                tx: Some(rec.tx),
                handle: rec.handle,
                pending_header: rec.pending_header,
                shared: rec.shared,
            }),
        };
        let pending = enqueue_hook_delivery_under_state(&snap);
        (pending, drain)
    };
    #[cfg(test)]
    run_post_state_transition_test_hook();
    drain_hook_deliveries(snap);
    Some(drain)
}

pub fn finish_for(id: u64, reason: &str) -> Result<bool, CaptureError> {
    finish_for_inner(id, reason, false)
}

pub fn finish(stop_reason: &str) {
    let id = session_id();
    if id == 0 {
        return;
    }
    let _ = finish_for_inner(id, stop_reason, true);
}

pub fn wait_draining_timeout(timeout: Duration) -> bool {
    let mut state = lock_state();
    if !matches!(state.slot, Slot::Draining { .. }) {
        return true;
    }
    let Some(deadline) = Instant::now().checked_add(timeout) else {
        while matches!(state.slot, Slot::Draining { .. }) {
            state = DRAIN_DONE.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        return true;
    };
    while matches!(state.slot, Slot::Draining { .. }) {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let (next_state, wait_res) = DRAIN_DONE
            .wait_timeout(state, remaining)
            .unwrap_or_else(|e| e.into_inner());
        state = next_state;
        if !matches!(state.slot, Slot::Draining { .. }) {
            return true;
        }
        if wait_res.timed_out() {
            return false;
        }
    }
    true
}

fn finish_for_inner(id: u64, reason: &str, report_unreported: bool) -> Result<bool, CaptureError> {
    let Some(mut drain) = begin_drain_for(id) else {
        return Ok(false);
    };
    let Some(inner) = drain.inner.take() else {
        return Ok(false);
    };
    finish_drain_inner(inner, reason, report_unreported).map(|()| true)
}

fn lock_state() -> MutexGuard<'static, RecorderState> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn record_last_error(err: &CaptureError) {
    let mut guard = LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(err.clone());
}

fn clear_last_error() {
    let mut guard = LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

fn default_fault_stderr(err: CaptureError) {
    eprintln!("{err}");
}

fn notify_pressure_warning(id: u64) {
    let hook = *PRESSURE_WARNING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hook) = hook {
        hook(id);
    }
}

fn snapshot_input_state(state: &RecorderState) -> InputCaptureState {
    match &state.slot {
        Slot::Running(rec) if rec.shared.input_capture_enabled() => InputCaptureState {
            generation: state.session_gen,
            session_id: rec.id,
            config: rec.shared.input_config.clone(),
            blob_dir: rec.shared.blob_dir.clone(),
        },
        _ => InputCaptureState {
            generation: state.session_gen,
            session_id: 0,
            config: None,
            blob_dir: None,
        },
    }
}

fn enqueue_pending_input_state(delivery: &mut HookDeliveryState, snap: &InputCaptureState) {
    if delivery.hook.is_none() || snap.generation < delivery.hook_min_gen {
        return;
    }
    if let Some(last) = delivery.last_delivered_gen {
        if snap.generation < last {
            return;
        }
        if snap.generation == last && delivery.hook_seq == delivery.last_delivered_hook_seq {
            return;
        }
    }
    if delivery
        .pending
        .back()
        .is_none_or(|back| snap.generation > back.generation)
    {
        delivery.pending.push_back(snap.clone());
        return;
    }
    let mut insert_idx = delivery.pending.len();
    for (idx, existing) in delivery.pending.iter().enumerate() {
        if existing.generation == snap.generation {
            return;
        }
        if existing.generation > snap.generation {
            insert_idx = idx;
            break;
        }
    }
    delivery.pending.insert(insert_idx, snap.clone());
}

fn pop_next_hook_delivery(
    delivery: &mut HookDeliveryState,
) -> Option<(InputCaptureHook, InputCaptureState)> {
    let Some(hook) = delivery.hook else {
        delivery.pending.clear();
        return None;
    };
    while let Some(front) = delivery.pending.pop_front() {
        if front.generation < delivery.hook_min_gen {
            continue;
        }
        let should_deliver = match delivery.last_delivered_gen {
            Some(last) => {
                front.generation > last
                    || (front.generation == last
                        && delivery.hook_seq != delivery.last_delivered_hook_seq)
            }
            None => true,
        };
        if should_deliver {
            delivery.last_delivered_gen = Some(front.generation);
            delivery.last_delivered_hook_seq = delivery.hook_seq;
            return Some((hook, front));
        }
    }
    None
}

fn enqueue_hook_delivery_under_state(
    snap: &InputCaptureState,
) -> Option<(InputCaptureHook, InputCaptureState)> {
    let mut delivery = HOOK_DELIVERY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    enqueue_pending_input_state(&mut delivery, snap);
    if delivery.dispatching {
        return None;
    }
    let popped = pop_next_hook_delivery(&mut delivery);
    if popped.is_some() {
        delivery.dispatching = true;
    }
    popped
}

fn drain_hook_deliveries(mut next: Option<(InputCaptureHook, InputCaptureState)>) {
    if next.is_none() {
        return;
    }
    let mut dispatch_guard = HookDispatchGuard { armed: true };
    while let Some((hook, state_snap)) = next {
        let _ = catch_unwind(AssertUnwindSafe(|| hook(&state_snap)));
        next = {
            let mut delivery = HOOK_DELIVERY_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let popped = pop_next_hook_delivery(&mut delivery);
            if popped.is_none() {
                delivery.dispatching = false;
                dispatch_guard.disarm();
            }
            popped
        };
    }
}

#[cfg(test)]
fn notify_input_capture_hook(snap: &InputCaptureState) {
    let next = enqueue_hook_delivery_under_state(snap);
    drain_hook_deliveries(next);
}

#[cfg(test)]
static POST_STATE_TRANSITION_TEST_HOOK: Mutex<Option<Box<dyn Fn() + Send + Sync>>> =
    Mutex::new(None);

#[cfg(test)]
static POST_STATE_REGISTER_TEST_HOOK: Mutex<Option<Box<dyn Fn() + Send + Sync>>> =
    Mutex::new(None);

#[cfg(test)]
fn run_post_state_transition_test_hook() {
    let hook = POST_STATE_TRANSITION_TEST_HOOK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(f) = hook {
        f();
    }
}

#[cfg(test)]
fn run_post_state_register_test_hook() {
    let hook = POST_STATE_REGISTER_TEST_HOOK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(f) = hook {
        f();
    }
}

fn cas_add_within_cap(counter: &AtomicU64, add: u64, cap: u64) -> bool {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        let Some(next) = cur.checked_add(add) else {
            return false;
        };
        if next > cap {
            return false;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
}

fn cas_add_within_cap_usize(counter: &AtomicUsize, add: usize, cap: usize) -> bool {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        let Some(next) = cur.checked_add(add) else {
            return false;
        };
        if next > cap {
            return false;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
}

fn reserve_up_to_global(desired: usize) -> usize {
    let cap = MAX_HOST_INPUT_BACKLOG_BYTES as usize;
    let mut cur = GLOBAL_HOST_INPUT_BACKLOG_BYTES.load(Ordering::Acquire);
    loop {
        let avail = cap.saturating_sub(cur);
        let take = desired.min(avail);
        if take == 0 {
            return 0;
        }
        let next = cur + take;
        match GLOBAL_HOST_INPUT_BACKLOG_BYTES.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return take,
            Err(observed) => cur = observed,
        }
    }
}

fn try_charge_both(session_counter: &AtomicU64, session_cap: u64, bytes: u64) -> bool {
    let Ok(bytes_usize) = usize::try_from(bytes) else {
        return false;
    };
    let global_cap = MAX_HOST_INPUT_BACKLOG_BYTES as usize;
    if !cas_add_within_cap_usize(&GLOBAL_HOST_INPUT_BACKLOG_BYTES, bytes_usize, global_cap) {
        return false;
    }
    if !cas_add_within_cap(session_counter, bytes, session_cap) {
        GLOBAL_HOST_INPUT_BACKLOG_BYTES.fetch_sub(bytes_usize, Ordering::AcqRel);
        return false;
    }
    true
}

fn record_backlog_drop(shared: &SessionShared) -> bool {
    shared.input_dropped_backlog.fetch_add(1, Ordering::Relaxed);
    shared.dropped.fetch_add(1, Ordering::Relaxed) == 0
}

fn validate_submission_shape(submission: &PipelineInputSubmission) -> Result<(), ()> {
    let sample = &submission.sample;
    if sample.encoded_len() > WRITER_SCRATCH_HARD_CAP {
        return Err(());
    }
    let max_interned_str = WRITER_STRING_RESERVE_MAX_BYTES as usize;
    if submission.pipeline_name.len() > max_interned_str
        || submission
            .stage_shader_hashes
            .iter()
            .any(|s| s.len() > max_interned_str)
        || submission
            .unsupported_details
            .iter()
            .any(|s| s.len() > max_interned_str)
    {
        return Err(());
    }
    if sample.pipeline_id == 0 {
        return Err(());
    }
    match v1::DispatchKind::try_from(sample.dispatch_kind) {
        Ok(k) if k != v1::DispatchKind::Unspecified => {}
        _ => return Err(()),
    }
    if sample.stages.is_empty()
        || sample.stages.len() > DEFAULT_MAX_STAGES_PER_SAMPLE
        || submission.stage_shader_hashes.len() != sample.stages.len()
    {
        return Err(());
    }
    if sample.bindings.len() > DEFAULT_MAX_BINDINGS_PER_SAMPLE
        || sample.unsupported_bindings.len() > DEFAULT_MAX_UNSUPPORTED_PER_SAMPLE
        || sample.dispatch_args.len() > DEFAULT_MAX_DISPATCH_ARGS_PER_SAMPLE
        || sample.blend_constants.len() > MAX_BLEND_CONSTANTS_PER_SAMPLE
        || validate_depth_bounds(&sample.depth_bounds).is_err()
        || submission.blobs.len() > DEFAULT_MAX_INPUT_BLOBS
    {
        return Err(());
    }
    if submission.unsupported_details.len() != sample.unsupported_bindings.len() {
        return Err(());
    }
    for (st, shader_hash) in sample.stages.iter().zip(&submission.stage_shader_hashes) {
        match v1::ShaderStageKind::try_from(st.stage) {
            Ok(k) if k != v1::ShaderStageKind::Unspecified => {}
            _ => return Err(()),
        }
        if shader_hash.is_empty() {
            return Err(());
        }
        if st.user_data.len() > DEFAULT_MAX_USER_DATA_DWORDS_PER_STAGE
            || (st.inline_dwords as usize) > st.user_data.len()
        {
            return Err(());
        }
    }
    let has_content = !sample.bindings.is_empty()
        || !sample.unsupported_bindings.is_empty()
        || sample.stages.iter().any(|s| !s.user_data.is_empty())
        || sample.records.is_some();
    if !has_content || sample.records.as_ref().is_some_and(|records| crate::records::fault(records, &sample.stages).is_some()) {
        return Err(());
    }
    for blob in &submission.blobs {
        if blob.sha256.len() != 32 || blob.byte_len != blob.data.len() as u64 {
            return Err(());
        }
    }
    let mut any_nonzero_binding = false;
    for b in &sample.bindings {
        match v1::ShaderStageKind::try_from(b.stage) {
            Ok(k) if k != v1::ShaderStageKind::Unspecified => {}
            _ => return Err(()),
        }
        if validate_binding_source_slot(b.source, b.root_slot).is_err() {
            return Err(());
        }
        let rk = match v1::ResourceKind::try_from(b.resource_kind) {
            Ok(k) if k != v1::ResourceKind::Unspecified => k,
            _ => return Err(()),
        };
        if validate_sampler_heap_binding(b, rk).is_err() {
            return Err(());
        }
        if b.sampler_words.len() > DEFAULT_MAX_SAMPLER_WORDS_PER_BINDING {
            return Err(());
        }
        if b.byte_len == 0 {
            if !b.blob_sha256.is_empty() {
                return Err(());
            }
        } else {
            any_nonzero_binding = true;
            if b.blob_sha256.len() != 32 {
                return Err(());
            }
            if matches!(
                rk,
                v1::ResourceKind::Texture1d
                    | v1::ResourceKind::Texture2d
                    | v1::ResourceKind::Texture3d
            ) && (b.width == 0 || b.height == 0 || b.depth_or_layers == 0 || b.row_pitch == 0)
            {
                return Err(());
            }
        }
    }
    if any_nonzero_binding && sample.pass_captured_bytes == 0 {
        return Err(());
    }
    for u in &sample.unsupported_bindings {
        match v1::ShaderStageKind::try_from(u.stage) {
            Ok(k) if k != v1::ShaderStageKind::Unspecified => {}
            _ => return Err(()),
        }
        if validate_binding_source_slot(u.source, u.root_slot).is_err() {
            return Err(());
        }
        match v1::UnsupportedBindingReason::try_from(u.reason) {
            Ok(k) if k != v1::UnsupportedBindingReason::Unspecified => {}
            _ => return Err(()),
        }
    }
    if let Some(gs) = sample.graphics_state.as_ref()
        && validate_graphics_pipeline_state(gs).is_err()
    {
        return Err(());
    }
    Ok(())
}

fn validate_submission_local_blobs(submission: &PipelineInputSubmission) -> Result<(), ()> {
    let mut blob_index: Vec<([u8; 32], usize)> = Vec::with_capacity(submission.blobs.len());
    for (idx, blob) in submission.blobs.iter().enumerate() {
        let key: [u8; 32] = blob.sha256.as_slice().try_into().map_err(|_| ())?;
        if content_hash(&blob.data) != key {
            return Err(());
        }
        blob_index.push((key, idx));
    }
    if blob_index.len() > 1 {
        blob_index.sort_unstable_by_key(|&(h, _)| h);
        for pair in blob_index.windows(2) {
            if pair[0].0 == pair[1].0
                && submission.blobs[pair[0].1].data != submission.blobs[pair[1].1].data
            {
                return Err(());
            }
        }
    }
    if !blob_index.is_empty() {
        for b in &submission.sample.bindings {
            if b.byte_len == 0 {
                continue;
            }
            let key: [u8; 32] = b.blob_sha256.as_slice().try_into().map_err(|_| ())?;
            if let Ok(pos) = blob_index.binary_search_by_key(&key, |&(h, _)| h) {
                let blob_idx = blob_index[pos].1;
                if submission.blobs[blob_idx].byte_len != b.byte_len {
                    return Err(());
                }
            }
        }
    }
    Ok(())
}

fn pre_encode_submission(submission: PipelineInputSubmission) -> Result<Box<QueuedPipelineInput>, ()> {
    let PipelineInputSubmission {
        pipeline_name,
        stage_shader_hashes,
        unsupported_details,
        sample,
        blobs,
    } = submission;

    let pipeline_id = sample.pipeline_id;
    let whole_records = sample.records.as_ref().map(|_| sample.unsupported_bindings.is_empty());
    let prefix_msg = v1::PipelineInputSample {
        timestamp_ns: sample.timestamp_ns,
        frame_index: sample.frame_index,
        submission_id: sample.submission_id,
        list_id: sample.list_id,
        pipeline_id,
        ..Default::default()
    };
    let prefix_wire = prefix_msg.encode_to_vec().into_boxed_slice();

    let middle_msg = v1::PipelineInputSample {
        dispatch_kind: sample.dispatch_kind,
        dispatch_args: sample.dispatch_args,
        topology: sample.topology,
        quad_bits: sample.quad_bits,
        pass_captured_bytes: sample.pass_captured_bytes,
        truncated_by_pass_cap: sample.truncated_by_pass_cap,
        ..Default::default()
    };
    let middle_wire = middle_msg.encode_to_vec().into_boxed_slice();

    // Fields 17+ follow stages/bindings/unsupported so the streamed record stays prost-canonical.
    let tail_msg = v1::PipelineInputSample {
        stencil_ref: sample.stencil_ref,
        blend_constants: sample.blend_constants,
        pso_state_hash: sample.pso_state_hash,
        graphics_state: sample.graphics_state,
        depth_bounds: sample.depth_bounds,
        raster_area: sample.raster_area,
        pair: sample.pair,
        touched_heap_slots: sample.touched_heap_slots,
        records: sample.records,
        null_heap_slots: sample.null_heap_slots,
        ..Default::default()
    };
    let tail_wire = tail_msg.encode_to_vec().into_boxed_slice();

    let nonzero_bindings = sample.bindings.iter().filter(|b| b.byte_len > 0).count();
    let mut required_vec: Vec<([u8; 32], u64)> = Vec::with_capacity(nonzero_bindings);
    for b in &sample.bindings {
        if b.byte_len > 0 && b.blob_sha256.len() == 32 {
            let key: [u8; 32] = b.blob_sha256.as_slice().try_into().map_err(|_| ())?;
            required_vec.push((key, b.byte_len));
        }
    }
    if required_vec.len() > 1 {
        required_vec.sort_unstable_by_key(|&(h, _)| h);
        for pair in required_vec.windows(2) {
            if pair[0].0 == pair[1].0 && pair[0].1 != pair[1].1 {
                return Err(());
            }
        }
        required_vec.dedup();
    }
    let required_blobs: Box<[([u8; 32], u64)]> = required_vec.into_boxed_slice();

    let bindings_msg = v1::PipelineInputSample {
        bindings: sample.bindings,
        ..Default::default()
    };
    let bindings_wire = bindings_msg.encode_to_vec().into_boxed_slice();

    let stages: Box<[QueuedStage]> = sample
        .stages
        .into_iter()
        .zip(stage_shader_hashes)
        .map(|(st, shader_hash)| {
            let tail_msg = v1::StageInputSnapshot {
                stage: 0,
                shader_hash_id: 0,
                user_data: st.user_data,
                inline_dwords: st.inline_dwords,
            };
            QueuedStage {
                stage: st.stage,
                shader_hash: shader_hash.into_boxed_str(),
                tail_wire: tail_msg.encode_to_vec().into_boxed_slice(),
            }
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let unsupported: Box<[QueuedUnsupported]> = sample
        .unsupported_bindings
        .into_iter()
        .zip(unsupported_details)
        .map(|(mut u, detail)| {
            u.detail_id = 0;
            QueuedUnsupported {
                detail: detail.into_boxed_str(),
                head_wire: u.encode_to_vec().into_boxed_slice(),
            }
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let queued_blobs: Box<[QueuedBlob]> = blobs
        .into_iter()
        .map(|blob| {
            let sha256: [u8; 32] = blob.sha256.as_slice().try_into().expect("validated 32B sha256");
            QueuedBlob {
                sha256,
                data: blob.data.into_boxed_slice(),
            }
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();

    Ok(Box::new(QueuedPipelineInput {
        pipeline_id,
        pipeline_name: pipeline_name.into_boxed_str(),
        prefix_wire,
        middle_wire,
        stages,
        bindings_wire,
        unsupported,
        tail_wire,
        blobs: queued_blobs,
        required_blobs,
        whole_records,
    }))
}

fn count_unique_new_blobs(written_blobs: &HashMap<[u8; 32], u64>, blobs: &[QueuedBlob]) -> usize {
    if blobs.is_empty() {
        return 0;
    }
    if blobs.len() <= 32 {
        let mut count = 0usize;
        for (idx, b) in blobs.iter().enumerate() {
            if written_blobs.contains_key(&b.sha256) {
                continue;
            }
            if blobs[..idx].iter().any(|prev| prev.sha256 == b.sha256) {
                continue;
            }
            count += 1;
        }
        return count;
    }
    let mut hashes: Vec<[u8; 32]> = blobs
        .iter()
        .filter(|b| !written_blobs.contains_key(&b.sha256))
        .map(|b| b.sha256)
        .collect();
    hashes.sort_unstable();
    hashes.dedup();
    hashes.len()
}

fn count_new_input_string_bytes(interner: &Interner, input: &QueuedPipelineInput) -> u64 {
    let mut candidates: Vec<&str> =
        Vec::with_capacity(1 + input.stages.len() + input.unsupported.len());
    if !input.pipeline_name.is_empty() && !interner.contains(&input.pipeline_name) {
        candidates.push(&input.pipeline_name);
    }
    for st in &input.stages {
        if !st.shader_hash.is_empty() && !interner.contains(&st.shader_hash) {
            candidates.push(&st.shader_hash);
        }
    }
    for u in &input.unsupported {
        if !u.detail.is_empty() && !interner.contains(&u.detail) {
            candidates.push(&u.detail);
        }
    }
    if candidates.len() > 1 {
        candidates.sort_unstable();
        candidates.dedup();
    }
    candidates
        .into_iter()
        .fold(0u64, |acc, s| acc.saturating_add(input_string_dual_copy_bytes(s.len())))
}

#[cfg(test)]
fn clear_input_capture_hook() {
    let mut delivery = HOOK_DELIVERY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    delivery.hook = None;
    delivery.hook_min_gen = 0;
    delivery.last_delivered_gen = None;
    delivery.pending.clear();
}

#[cfg(test)]
fn global_host_input_backlog_bytes() -> usize {
    GLOBAL_HOST_INPUT_BACKLOG_BYTES.load(Ordering::Acquire)
}

#[cfg(test)]
fn clear_pressure_warning() {
    *PRESSURE_WARNING.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn reserve_slot(path: &Path) -> Result<SlotReservation, CaptureError> {
    let mut state = lock_state();
    if !matches!(state.slot, Slot::Idle) {
        return Err(CaptureError {
            session_id: 0,
            path: path.to_path_buf(),
            stage: "create",
            kind: io::ErrorKind::AlreadyExists,
            message: "veprof recorder session already active".to_owned(),
        });
    }
    let Some(id) = state.next_id.checked_add(1) else {
        return Err(CaptureError {
            session_id: 0,
            path: path.to_path_buf(),
            stage: "create",
            kind: io::ErrorKind::Other,
            message: "veprof session id exhausted".to_owned(),
        });
    };
    state.next_id = id;
    state.slot = Slot::Preparing { id };
    Ok(SlotReservation { id, armed: true })
}

fn prepare_reserved<W: Write + Send + 'static>(
    mut reservation: SlotReservation,
    out: BufWriter<TrackedWrite<W>>,
    path: PathBuf,
    mut header: v1::RunHeader,
    channel_capacity: usize,
    on_fault: fn(CaptureError),
) -> Result<Prepared, CaptureError> {
    let id = reservation.id;
    let input_config = header.pipeline_inputs.clone().filter(|c| c.enabled);
    header.pipeline_inputs = input_config.clone();
    let stores = input_config.is_some() && resolve_blob_dir(Some(&path)).is_some();
    let mut writer = if stores { CaptureWriter::with_store(out) } else { CaptureWriter::new(out) }.map_err(|err| {
        let cap = CaptureError::from_io(id, &path, "header", &err);
        record_last_error(&cap);
        cap
    })?;
    writer.write(CaptureField::Header(header)).map_err(|err| {
        let cap = CaptureError::from_io(id, &path, "header", &err);
        record_last_error(&cap);
        cap
    })?;

    let (tx, rx) = mpsc::sync_channel::<Record>(channel_capacity);
    let (shared_inner, table_reserve) = SessionShared::new(id, path, on_fault, input_config);
    let shared = Arc::new(shared_inner);
    let worker_shared = Arc::clone(&shared);
    let handle = thread::Builder::new()
        .name(WRITER_THREAD_NAME.into())
        .spawn(move || run_writer(writer, rx, worker_shared, table_reserve))
        .map_err(|err| {
            let cap = CaptureError::from_io(id, &shared.path, "spawn", &err);
            record_last_error(&cap);
            cap
        })?;

    reservation.disarm();
    Ok(Prepared {
        inner: Some(PreparedInner {
            id,
            tx,
            handle,
            shared,
        }),
    })
}

fn publish_ordinary(id: u64, make_record: impl FnOnce(&ActiveSession) -> Record) -> Publish {
    if id == 0 || session_id() != id {
        return Publish::Stale;
    }
    let (res, first_drop) = {
        let guard = lock_state();
        let Slot::Running(rec) = &guard.slot else {
            return Publish::Stale;
        };
        if rec.id != id {
            return Publish::Stale;
        }
        let record = make_record(rec);
        try_send_ordinary(rec, record)
    };
    if first_drop {
        notify_pressure_warning(id);
    }
    res
}

fn try_send_ordinary(rec: &ActiveSession, record: Record) -> (Publish, bool) {
    match rec.tx.try_send(record) {
        Ok(()) => (Publish::Accepted, false),
        Err(TrySendError::Full(_)) => {
            rec.shared.telemetry_dropped.fetch_add(1, Ordering::Release);
            let first_drop = rec.shared.dropped.fetch_add(1, Ordering::Relaxed) == 0;
            (Publish::Full, first_drop)
        }
        Err(TrySendError::Disconnected(_)) => (Publish::Failed, false),
    }
}

fn try_send_deferred(rec: &ActiveSession, record: Record) -> Publish {
    match rec.tx.try_send(record) {
        Ok(()) => Publish::Accepted,
        Err(TrySendError::Full(_)) => Publish::Full,
        Err(TrySendError::Disconnected(_)) => Publish::Failed,
    }
}

fn abort_prepared_inner(inner: PreparedInner, report_unreported: bool) -> Result<(), CaptureError> {
    let PreparedInner {
        id,
        tx,
        handle,
        shared,
    } = inner;
    drop(tx);
    let join_res = join_writer(handle, &shared);
    {
        let mut state = lock_state();
        if matches!(state.slot, Slot::Preparing { id: slot_id } if slot_id == id) {
            state.slot = Slot::Idle;
        }
    }
    let final_err = shared.fault().or_else(|| join_res.err());
    if let Some(err) = final_err {
        record_last_error(&err);
        if report_unreported {
            shared.notify_fault_once(err.clone());
        }
        return Err(err);
    }
    Ok(())
}

fn finish_drain_inner(
    mut inner: DrainInner,
    reason: &str,
    report_unreported: bool,
) -> Result<(), CaptureError> {
    let mut send_err = inner.flush_pending_header().err();
    if send_err.is_none() {
        let dropped_messages = inner.shared.telemetry_dropped.load(Ordering::Acquire);
        let finish_record = Record::Finish {
            reason: reason.to_owned(),
            end_unix_ms: now_unix_ms(),
            dropped_messages,
        };
        send_err = inner.send_reliable(finish_record, "finish").err();
    }
    inner.tx.take();
    let join_res = join_writer(inner.handle, &inner.shared);
    {
        let mut state = lock_state();
        if matches!(state.slot, Slot::Draining { id: slot_id } if slot_id == inner.id) {
            state.slot = Slot::Idle;
            DRAIN_DONE.notify_all();
        }
    }
    let final_err = inner
        .shared
        .fault()
        .or_else(|| join_res.err())
        .or(send_err);
    if let Some(err) = final_err {
        record_last_error(&err);
        if report_unreported {
            inner.shared.notify_fault_once(err.clone());
        }
        return Err(err);
    }
    Ok(())
}

fn join_writer(
    handle: JoinHandle<Result<(), CaptureError>>,
    shared: &SessionShared,
) -> Result<(), CaptureError> {
    match handle.join() {
        Ok(res) => res,
        Err(payload) => {
            let err = panic_capture_error(shared, payload);
            shared.record_fault(err.clone());
            Err(err)
        }
    }
}

fn panic_capture_error(shared: &SessionShared, payload: Box<dyn Any + Send>) -> CaptureError {
    let detail = if let Some(msg) = payload.downcast_ref::<&str>() {
        format!("veprof writer thread panicked: {msg}")
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        format!("veprof writer thread panicked: {msg}")
    } else {
        "veprof writer thread panicked".to_owned()
    };
    CaptureError {
        session_id: shared.id,
        path: shared.path.clone(),
        stage: "join",
        kind: io::ErrorKind::Other,
        message: detail,
    }
}

fn write_field<W: Write>(
    writer: &mut CaptureWriter<BufWriter<TrackedWrite<W>>>,
    field: CaptureField,
    shared: &SessionShared,
    default_stage: &'static str,
) -> Result<(), CaptureError> {
    writer.write(field).map_err(|err| {
        let stage = match writer.get_ref().get_ref().last_op {
            "flush" => "flush",
            _ => default_stage,
        };
        CaptureError::from_io(shared.id, &shared.path, stage, &err)
    })
}

fn write_blob_parts<W: Write>(
    writer: &mut CaptureWriter<BufWriter<TrackedWrite<W>>>,
    sha256: &[u8; 32],
    data: &[u8],
    shared: &SessionShared,
    default_stage: &'static str,
) -> Result<(), CaptureError> {
    writer.write_input_blob_parts(sha256, data).map_err(|err| {
        let stage = match writer.get_ref().get_ref().last_op {
            "flush" => "flush",
            _ => default_stage,
        };
        CaptureError::from_io(shared.id, &shared.path, stage, &err)
    })
}

fn write_streamed_input<W: Write>(
    writer: &mut CaptureWriter<BufWriter<TrackedWrite<W>>>,
    input: &StreamedPipelineInput<'_>,
    shared: &SessionShared,
    default_stage: &'static str,
) -> Result<(), CaptureError> {
    writer.write_streamed_pipeline_input(input).map_err(|err| {
        let stage = match writer.get_ref().get_ref().last_op {
            "flush" => "flush",
            _ => default_stage,
        };
        CaptureError::from_io(shared.id, &shared.path, stage, &err)
    })
}

fn flush_new_strings<W: Write>(
    interner: &mut Interner,
    writer: &mut CaptureWriter<BufWriter<TrackedWrite<W>>>,
    shared: &SessionShared,
) -> Result<(), CaptureError> {
    for entry in interner.take_new() {
        write_field(writer, CaptureField::String(entry), shared, "write")?;
    }
    Ok(())
}

fn run_writer<W: Write>(
    mut writer: CaptureWriter<BufWriter<TrackedWrite<W>>>,
    rx: Receiver<Record>,
    shared: Arc<SessionShared>,
    table_reserve: WriterTableReserveGuard,
) -> Result<(), CaptureError> {
    let res = match catch_unwind(AssertUnwindSafe(|| {
        run_writer_inner(&mut writer, &rx, &shared)
    })) {
        Ok(res) => res,
        Err(payload) => Err(panic_capture_error(&shared, payload)),
    };
    drop(table_reserve);
    match res {
        Ok(()) => {
            drop(rx);
            drop(writer);
            Ok(())
        }
        Err(err) => {
            shared.record_fault(err.clone());
            drop(rx);
            shared.notify_fault_once(err.clone());
            drop(writer);
            Err(err)
        }
    }
}

fn run_writer_inner<W: Write>(
    writer: &mut CaptureWriter<BufWriter<TrackedWrite<W>>>,
    rx: &Receiver<Record>,
    shared: &SessionShared,
) -> Result<(), CaptureError> {
    let mut interner = Interner::new();
    let mut counters = CounterReporter::new();
    let mut slow = SlowRing::default();
    let mut written_frames = 0u64;
    let (mut written_blobs, mut committed_sample_counts) = preallocate_writer_input_tables(shared);
    let session_blob_store = shared.blob_dir.as_deref().map(BlobStore::new);
    let mut interned_input_string_bytes = 0u64;
    let max_samples_per_pipeline = shared.input_sample_cap();
    let mut written_input_samples = 0u64;
    let mut written_input_blobs = 0u64;
    let mut deduped_input_blobs = 0u64;
    let mut written_input_bytes = 0u64;

    while let Ok(record) = rx.recv() {
        match record {
            Record::Header(header) => {
                write_field(writer, CaptureField::Header(header), shared, "write")?;
            }
            Record::Frame(sample) => {
                let admitted_slow = if slow.offer(&sample) {
                    let sf = slow.record_for(&sample, &mut interner);
                    flush_new_strings(&mut interner, writer, shared)?;
                    Some(sf)
                } else {
                    None
                };
                write_field(writer, CaptureField::Frame(sample), shared, "write")?;
                written_frames = written_frames.saturating_add(1);
                if let Some(sf) = admitted_slow {
                    write_field(writer, CaptureField::SlowFrame(sf), shared, "write")?;
                }
            }
            Record::Memory(snap) => {
                write_field(writer, CaptureField::Memory(snap), shared, "write")?;
            }
            Record::Subsystem {
                set0,
                lto,
                barriers,
                transfers,
                timestamp_ns,
            } => {
                let barrier_sites = barriers
                    .into_iter()
                    .map(
                        |(site, calls, ended_pass, back_to_back, img, buf, mem, lay)| {
                            v1::BarrierSiteCount {
                                site_name_id: interner.intern(&site),
                                calls,
                                ended_pass,
                                back_to_back,
                                img,
                                buf,
                                mem,
                                lay,
                            }
                        },
                    )
                    .collect();
                flush_new_strings(&mut interner, writer, shared)?;
                write_field(
                    writer,
                    CaptureField::Subsystem(v1::SubsystemSnapshot {
                        timestamp_ns,
                        vk_set0_upload: Some(set0),
                        lto: Some(lto),
                        barrier_sites,
                        transfers: Some(transfers),
                    }),
                    shared,
                    "write",
                )?;
            }
            Record::ShaderWindow(window) => {
                let proto_entries = window
                    .entries
                    .into_iter()
                    .map(|row| v1::ShaderTimingEntry {
                        shader_name_id: interner.intern(&row.name),
                        queue_kind: row.queue as i32,
                        gpu_us_total: row.gpu_us_total,
                        invocations: row.invocations,
                        longest_us: row.longest_us,
                        overlapped: row.overlapped,
                    })
                    .collect();
                flush_new_strings(&mut interner, writer, shared)?;
                write_field(
                    writer,
                    CaptureField::ShaderTiming(v1::ShaderTimingBlock {
                        timestamp_ns: window.timestamp_ns,
                        window_id: window.window_id,
                        frame_start: window.frame_start,
                        frame_end: window.frame_end,
                        entries: proto_entries,
                    }),
                    shared,
                    "write",
                )?;
            }
            Record::CpuProfile(window) => {
                let block = window.into_block(&mut interner);
                flush_new_strings(&mut interner, writer, shared)?;
                write_field(writer, CaptureField::CpuProfile(block), shared, "write")?;
            }
            Record::Stretch(row) => {
                let stretch = row.into_message(&mut interner);
                flush_new_strings(&mut interner, writer, shared)?;
                write_field(writer, CaptureField::Stretch(stretch), shared, "write")?;
            }
            Record::Counters {
                timestamp_ns,
                dropped,
            } => {
                registry()
                    .gauge_with_unit("veprof.dropped_messages", &[], "count")
                    .set(dropped);
                let report = counters.report(registry(), &mut interner, timestamp_ns);
                flush_new_strings(&mut interner, writer, shared)?;
                for def in report.defs {
                    write_field(writer, CaptureField::CounterDef(def), shared, "write")?;
                }
                if !report.sample.raw_values.is_empty() {
                    write_field(
                        writer,
                        CaptureField::CounterSample(report.sample),
                        shared,
                        "write",
                    )?;
                }
            }
            Record::PipelineInputs(inputs) => {
                if !shared.input_capture_enabled() {
                    continue;
                }
                let tables = InputTables {
                    samples: written_input_samples,
                    blobs: &written_blobs,
                    store: session_blob_store.as_ref(),
                    sample_counts: &committed_sample_counts,
                    max_samples_per_pipeline,
                    string_bytes: interned_input_string_bytes,
                    interner: &interner,
                };
                interned_input_string_bytes = match tables.admit(shared, &inputs) {
                    Ok(string_bytes) => string_bytes,
                    Err(counter) => {
                        if let Some(counter) = counter {
                            counter.fetch_add(inputs.len() as u64, Ordering::Release);
                            shared.dropped.fetch_add(inputs.len() as u64, Ordering::Release);
                        }
                        continue;
                    }
                };
                for ChargedInput { input, _charge } in inputs {
                    let next_idx = committed_sample_counts.get(&input.pipeline_id).copied().unwrap_or(0);
                    let pipeline_name_id = interner.intern_opt(&input.pipeline_name);
                    let mut streamed_stages = Vec::with_capacity(input.stages.len());
                    for st in &input.stages {
                        let shader_hash_id = interner.intern(&st.shader_hash);
                        streamed_stages.push(StreamedStage {
                            stage: st.stage,
                            shader_hash_id,
                            tail_wire: &st.tail_wire,
                        });
                    }
                    let mut streamed_unsupported = Vec::with_capacity(input.unsupported.len());
                    for u in &input.unsupported {
                        let detail_id = interner.intern_opt(&u.detail);
                        streamed_unsupported.push(StreamedUnsupported {
                            detail_id,
                            head_wire: &u.head_wire,
                        });
                    }
                    flush_new_strings(&mut interner, writer, shared)?;

                    for blob in &input.blobs {
                        if let std::collections::hash_map::Entry::Vacant(entry) =
                            written_blobs.entry(blob.sha256)
                        {
                            let len = blob.data.len() as u64;
                            write_blob_parts(writer, &blob.sha256, &blob.data, shared, "write")?;
                            entry.insert(len);
                            written_input_blobs = written_input_blobs.saturating_add(1);
                            written_input_bytes = written_input_bytes.saturating_add(len);
                        } else {
                            deduped_input_blobs = deduped_input_blobs.saturating_add(1);
                        }
                    }

                    let streamed = StreamedPipelineInput {
                        prefix_wire: &input.prefix_wire,
                        pipeline_name_id,
                        sample_index: next_idx,
                        middle_wire: &input.middle_wire,
                        stages: &streamed_stages,
                        bindings_wire: &input.bindings_wire,
                        unsupported: &streamed_unsupported,
                        tail_wire: &input.tail_wire,
                    };
                    write_streamed_input(writer, &streamed, shared, "write")?;
                    committed_sample_counts.insert(input.pipeline_id, next_idx + 1);
                    written_input_samples = written_input_samples.saturating_add(1);
                    if let Some(whole) = input.whole_records {
                        shared.records.written(whole);
                    }
                }
            }
            Record::Finish {
                reason,
                end_unix_ms,
                dropped_messages,
            } => {
                let dropped_messages =
                    dropped_messages.max(shared.telemetry_dropped.load(Ordering::Acquire));
                let footer = if shared.input_capture_enabled() {
                    v1::RunFooter {
                        end_unix_ms,
                        total_frames: written_frames,
                        dropped_messages,
                        stop_reason: reason,
                        input_samples_written: written_input_samples,
                        input_blobs_written: written_input_blobs,
                        input_blobs_deduped: deduped_input_blobs,
                        input_bytes_written: written_input_bytes,
                        input_dropped_backlog: shared.input_dropped_backlog.load(Ordering::Acquire),
                        input_dropped_staging_pool: shared
                            .input_dropped_staging_pool
                            .load(Ordering::Acquire),
                        input_dropped_publish_queue: shared
                            .input_dropped_publish_queue
                            .load(Ordering::Acquire),
                        pairs: shared.pair_report.lock().unwrap_or_else(|e| e.into_inner()).clone(),
                        records: shared.records.report(),
                        input_dropped_pass_cap: shared
                            .input_dropped_pass_cap
                            .load(Ordering::Acquire),
                        input_dropped_flight_failed: shared
                            .input_dropped_flight_failed
                            .load(Ordering::Acquire),
                        input_dropped_readback_failed: shared
                            .input_dropped_readback_failed
                            .load(Ordering::Acquire),
                    }
                } else {
                    v1::RunFooter {
                        end_unix_ms,
                        total_frames: written_frames,
                        dropped_messages,
                        stop_reason: reason,
                        ..Default::default()
                    }
                };
                write_field(writer, CaptureField::Footer(footer), shared, "finish")?;
                writer.get_mut().get_mut().last_op = "write";
                writer.try_finish().map_err(|err| {
                    let stage = match writer.get_ref().get_ref().last_op {
                        "flush" => "flush",
                        _ => "finish",
                    };
                    CaptureError::from_io(shared.id, &shared.path, stage, &err)
                })?;
                return Ok(());
            }
        }
    }

    Ok(())
}

/// What the file holds so far, to decide whether more samples fit.
struct InputTables<'a> {
    samples: u64,
    blobs: &'a HashMap<[u8; 32], u64>,
    store: Option<&'a BlobStore>,
    sample_counts: &'a HashMap<u64, u32>,
    max_samples_per_pipeline: u32,
    string_bytes: u64,
    interner: &'a Interner,
}

impl InputTables<'_> {
    /// The size of the string table with all of `inputs` written, or the counter their loss is counted in (`None`: the pipeline has its samples).
    fn admit<'s>(&self, shared: &'s SessionShared, inputs: &[ChargedInput]) -> Result<u64, Option<&'s AtomicU64>> {
        let backlog = Err(Some(&shared.input_dropped_backlog));
        if self.samples + inputs.len() as u64 > DEFAULT_MAX_PIPELINE_INPUTS as u64 {
            return backlog;
        }
        let (mut new_blobs, mut string_bytes) = (0usize, self.string_bytes);
        let mut pipelines: HashMap<u64, u32> = HashMap::new();
        for ChargedInput { input, .. } in inputs {
            let intact = |b: &QueuedBlob| content_hash(&b.data) == b.sha256 && self.blobs.get(&b.sha256).is_none_or(|&len| len == b.data.len() as u64);
            let stored = |&(hash, len): &([u8; 32], u64)| match self.blobs.get(&hash) {
                Some(&written) => written == len,
                None => {
                    input.blobs.iter().any(|b| b.sha256 == hash && b.data.len() as u64 == len)
                        || self.store.is_some_and(|store| matches!(store.stat(&hash), Ok(Some(found)) if found == len))
                }
            };
            if !input.blobs.iter().all(intact) || !input.required_blobs.iter().all(stored) {
                return Err(Some(&shared.input_dropped_readback_failed));
            }
            let taken = pipelines.entry(input.pipeline_id).or_insert_with(|| self.sample_counts.get(&input.pipeline_id).copied().unwrap_or(0));
            if *taken >= self.max_samples_per_pipeline {
                return Err(None);
            }
            *taken += 1;
            new_blobs = new_blobs.saturating_add(count_unique_new_blobs(self.blobs, &input.blobs));
            string_bytes = string_bytes.saturating_add(count_new_input_string_bytes(self.interner, input));
        }
        let new_pipelines = pipelines.keys().filter(|p| !self.sample_counts.contains_key(p)).count();
        if new_pipelines > 0 && self.sample_counts.len() + new_pipelines > shared.quota_table_max_entries
            || self.blobs.len().saturating_add(new_blobs) > shared.dedup_table_max_entries
            || string_bytes > shared.string_table_max_bytes
        {
            return backlog;
        }
        Ok(string_bytes)
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::io::Read;

    use flate2::read::GzDecoder;
    use prost::Message;

    use crate::reader::{read_capture_bytes, read_capture_file};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);
    static FAULT_LOG: Mutex<Vec<CaptureError>> = Mutex::new(Vec::new());
    static FAULT_CV: Condvar = Condvar::new();
    static PRESSURE_LOG: Mutex<Vec<(u64, bool)>> = Mutex::new(Vec::new());

    struct UnitTestGuard {
        _lock: MutexGuard<'static, ()>,
    }

    impl UnitTestGuard {
        fn acquire() -> Self {
            let lock = RECORDER_UNIT_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let active = session_id();
            if active != 0 {
                let _ = finish_for(active, "test_pre_cleanup");
            }
            reset_faults();
            clear_pressure_warning();
            clear_input_capture_hook();
            PRESSURE_LOG
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            Self { _lock: lock }
        }
    }

    impl Drop for UnitTestGuard {
        fn drop(&mut self) {
            let active = session_id();
            if active != 0 {
                let _ = finish_for(active, "test_post_cleanup");
            }
            clear_pressure_warning();
            clear_input_capture_hook();
        }
    }

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "veprof_recorder_unit_{tag}_{}_{}",
                std::process::id(),
                seq
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn record_test_fault(err: CaptureError) {
        let mut log = FAULT_LOG.lock().unwrap_or_else(|e| e.into_inner());
        log.push(err);
        FAULT_CV.notify_all();
    }

    fn reset_faults() {
        let mut log = FAULT_LOG.lock().unwrap_or_else(|e| e.into_inner());
        log.clear();
    }

    fn wait_for_fault(target_session: u64) -> CaptureError {
        let mut log = FAULT_LOG.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(err) = log.iter().find(|e| e.session_id == target_session) {
                return err.clone();
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for fault on session {target_session}"
            );
            let (next_log, _) = FAULT_CV
                .wait_timeout(log, remaining)
                .unwrap_or_else(|e| e.into_inner());
            log = next_log;
        }
    }

    fn fault_count_for(target_session: u64) -> usize {
        let log = FAULT_LOG.lock().unwrap_or_else(|e| e.into_inner());
        log.iter()
            .filter(|e| e.session_id == target_session)
            .count()
    }

    #[derive(Default)]
    struct FakeSinkState {
        bytes: Vec<u8>,
        write_calls: usize,
        flush_calls: usize,
        block_on_write: Option<usize>,
        blocked_in_write: bool,
        release_write: bool,
        write_gates: HashMap<usize, (bool, bool)>,
        fail_on_write: Option<(usize, io::ErrorKind, &'static str)>,
        fail_write_when_flush_eq: Option<(usize, io::ErrorKind, &'static str)>,
        fail_on_flush: Option<(usize, io::ErrorKind, &'static str)>,
        panic_on_write: Option<(usize, &'static str)>,
    }

    #[derive(Clone)]
    struct FakeSinkControl {
        inner: Arc<(Mutex<FakeSinkState>, Condvar)>,
    }

    impl FakeSinkControl {
        fn new() -> (Self, FakeSink) {
            let control = Self {
                inner: Arc::new((Mutex::new(FakeSinkState::default()), Condvar::new())),
            };
            let sink = FakeSink {
                control: control.clone(),
            };
            (control, sink)
        }

        fn block_on_write(&self, write_call: usize) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.block_on_write = Some(write_call);
            st.blocked_in_write = false;
            st.release_write = false;
        }

        fn wait_until_blocked(&self) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(5);
            while !st.blocked_in_write {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(!remaining.is_zero(), "timed out waiting for blocked sink");
                let (next_st, _) = self
                    .inner
                    .1
                    .wait_timeout(st, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                st = next_st;
            }
        }

        fn release(&self) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.release_write = true;
            self.inner.1.notify_all();
        }

        fn gate_write(&self, write_call: usize) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.write_gates.insert(write_call, (false, false));
        }

        fn wait_until_gate_blocked(&self, write_call: usize) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(5);
            while !st
                .write_gates
                .get(&write_call)
                .is_some_and(|&(blocked, _)| blocked)
            {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(
                    !remaining.is_zero(),
                    "timed out waiting for gate on write call {write_call}"
                );
                let (next_st, _) = self
                    .inner
                    .1
                    .wait_timeout(st, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                st = next_st;
            }
        }

        fn release_gate(&self, write_call: usize) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = st.write_gates.get_mut(&write_call) {
                entry.1 = true;
            }
            self.inner.1.notify_all();
        }

        fn wait_for_flushes(&self, target: usize) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(5);
            while st.flush_calls < target {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(
                    !remaining.is_zero(),
                    "timed out waiting for {target} flushes (got {})",
                    st.flush_calls
                );
                let (next_st, _) = self
                    .inner
                    .1
                    .wait_timeout(st, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                st = next_st;
            }
        }

        fn fail_on_write(&self, write_call: usize, kind: io::ErrorKind, msg: &'static str) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.fail_on_write = Some((write_call, kind, msg));
        }

        fn fail_write_when_flush_eq(
            &self,
            flush_count: usize,
            kind: io::ErrorKind,
            msg: &'static str,
        ) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.fail_write_when_flush_eq = Some((flush_count, kind, msg));
        }

        fn fail_on_flush(&self, flush_call: usize, kind: io::ErrorKind, msg: &'static str) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.fail_on_flush = Some((flush_call, kind, msg));
        }

        fn panic_on_write(&self, write_call: usize, msg: &'static str) {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.panic_on_write = Some((write_call, msg));
        }

        fn flush_calls(&self) -> usize {
            self.inner
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .flush_calls
        }

        fn write_calls(&self) -> usize {
            self.inner
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .write_calls
        }

        fn bytes(&self) -> Vec<u8> {
            self.inner
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .bytes
                .clone()
        }
    }

    struct FakeSink {
        control: FakeSinkControl,
    }

    impl Write for FakeSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut st = self
                .control
                .inner
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.write_calls += 1;
            let call = st.write_calls;
            let flushes = st.flush_calls;
            if st.block_on_write == Some(call) {
                st.blocked_in_write = true;
                self.control.inner.1.notify_all();
                while !st.release_write {
                    st = self
                        .control
                        .inner
                        .1
                        .wait(st)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
            if let Some(entry) = st.write_gates.get_mut(&call) {
                entry.0 = true;
                self.control.inner.1.notify_all();
                while !st
                    .write_gates
                    .get(&call)
                    .is_some_and(|&(_, released)| released)
                {
                    st = self
                        .control
                        .inner
                        .1
                        .wait(st)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
            if let Some((panic_call, msg)) = st.panic_on_write
                && panic_call == call
            {
                drop(st);
                panic!("{msg}");
            }
            if let Some((fail_call, kind, msg)) = st.fail_on_write
                && fail_call == call
            {
                return Err(io::Error::new(kind, msg));
            }
            if let Some((fail_flushes, kind, msg)) = st.fail_write_when_flush_eq
                && fail_flushes == flushes
            {
                return Err(io::Error::new(kind, msg));
            }
            st.bytes.extend_from_slice(buf);
            self.control.inner.1.notify_all();
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            let mut st = self
                .control
                .inner
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.flush_calls += 1;
            let call = st.flush_calls;
            if let Some((fail_call, kind, msg)) = st.fail_on_flush
                && fail_call == call
            {
                return Err(io::Error::new(kind, msg));
            }
            self.control.inner.1.notify_all();
            Ok(())
        }
    }

    fn prepare_sink<W: Write + Send + 'static>(
        sink: W,
        buf_capacity: usize,
        path: PathBuf,
        header: v1::RunHeader,
        channel_capacity: usize,
        on_fault: fn(CaptureError),
    ) -> Result<Prepared, CaptureError> {
        let reservation = reserve_slot(&path).inspect_err(record_last_error)?;
        prepare_reserved(
            reservation,
            BufWriter::with_capacity(buf_capacity, TrackedWrite::new(sink)),
            path,
            header,
            channel_capacity,
            on_fault,
        )
    }

    fn sample_frame(frame_index: u64, frame_us: u64) -> v1::FrameSample {
        v1::FrameSample {
            frame_index,
            timestamp_ns: frame_index * 16_666_666,
            phase: v1::FramePhase::FramePhase3d as i32,
            frame_us,
            prep_us: 1_000,
            submit_us: 200,
            sync_us: 300,
            reap_us: 100,
            present_wait_us: 400,
            in_flight: 1,
            exec_calls: 4,
            desc_writes: 64,
            draws: 32,
            dispatches: 4,
            prep_phases: None,
            cpu_us: frame_us / 2,
            card_us: frame_us / 2,
        }
    }

    fn sample_header(gpu_name: &str) -> v1::RunHeader {
        v1::RunHeader {
            git_commit: "unit-sha".to_owned(),
            gpu_name: gpu_name.to_owned(),
            ..Default::default()
        }
    }

    fn sample_memory(timestamp_ns: u64, rss_mb: u64) -> v1::MemorySnapshot {
        v1::MemorySnapshot {
            timestamp_ns,
            rss_mb,
            ..Default::default()
        }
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

    #[derive(Debug, PartialEq, Eq)]
    struct WireAudit {
        header_gpus: Vec<(usize, String)>,
        tail_windows: Vec<(usize, u64)>,
        footer_positions: Vec<usize>,
        total_records: usize,
    }

    fn audit_wire_order(gz_bytes: &[u8]) -> WireAudit {
        let mut inflated = Vec::new();
        GzDecoder::new(gz_bytes)
            .read_to_end(&mut inflated)
            .expect("inflate gzip stream");
        let mut pos = 0usize;
        let mut record_idx = 0usize;
        let mut seen_strings = HashSet::new();
        let mut seen_counter_defs = 0usize;
        let mut header_gpus = Vec::new();
        let mut tail_windows = Vec::new();
        let mut footer_positions = Vec::new();

        while pos < inflated.len() {
            let (tag, next) = decode_varint(&inflated, pos).expect("valid field tag");
            pos = next;
            let field_num = tag >> 3;
            let wire_type = tag & 0x7;
            match wire_type {
                0 => {
                    let (_, next) = decode_varint(&inflated, pos).expect("valid varint");
                    pos = next;
                }
                2 => {
                    let (len, next) = decode_varint(&inflated, pos).expect("valid length");
                    let len = usize::try_from(len).expect("length fits usize");
                    let payload = &inflated[next..next + len];
                    pos = next + len;
                    match field_num {
                        2 => {
                            let hdr = v1::RunHeader::decode(payload).expect("decode header");
                            header_gpus.push((record_idx, hdr.gpu_name));
                        }
                        3 => {
                            let entry = v1::StringEntry::decode(payload).expect("decode string");
                            assert!(entry.id != 0, "string id must be nonzero");
                            seen_strings.insert(entry.id);
                        }
                        4 => {
                            let def = v1::CounterDef::decode(payload).expect("decode counter def");
                            assert!(
                                seen_strings.contains(&def.name_id),
                                "counter def name_id {} referenced before definition",
                                def.name_id
                            );
                            if def.unit_id != 0 {
                                assert!(
                                    seen_strings.contains(&def.unit_id),
                                    "counter def unit_id {} referenced before definition",
                                    def.unit_id
                                );
                            }
                            assert_eq!(def.id as usize, seen_counter_defs);
                            seen_counter_defs += 1;
                        }
                        5 => {
                            let sample =
                                v1::CounterSample::decode(payload).expect("decode counter sample");
                            assert!(
                                sample.raw_values.len() <= seen_counter_defs,
                                "counter sample referenced undefined counter ({} > {})",
                                sample.raw_values.len(),
                                seen_counter_defs
                            );
                        }
                        8 => {
                            let sub =
                                v1::SubsystemSnapshot::decode(payload).expect("decode subsystem");
                            for site in &sub.barrier_sites {
                                assert!(
                                    seen_strings.contains(&site.site_name_id),
                                    "barrier site_name_id {} referenced before definition",
                                    site.site_name_id
                                );
                            }
                        }
                        9 => {
                            let block = v1::ShaderTimingBlock::decode(payload)
                                .expect("decode shader timing");
                            for entry in &block.entries {
                                assert!(
                                    seen_strings.contains(&entry.shader_name_id),
                                    "shader_name_id {} referenced before definition",
                                    entry.shader_name_id
                                );
                            }
                            tail_windows.push((record_idx, block.window_id));
                        }
                        14 => {
                            let block =
                                v1::CpuProfileBlock::decode(payload).expect("decode cpu profile");
                            for entry in &block.entries {
                                for id in [
                                    entry.thread_name_id,
                                    entry.module_name_id,
                                    entry.symbol_name_id,
                                ] {
                                    assert!(
                                        seen_strings.contains(&id),
                                        "cpu profile string id {id} referenced before definition"
                                    );
                                }
                            }
                        }
                        10 => {
                            let slow =
                                v1::SlowFrameRecord::decode(payload).expect("decode slow frame");
                            assert!(
                                seen_strings.contains(&slow.trigger_reason_id),
                                "trigger_reason_id {} referenced before definition",
                                slow.trigger_reason_id
                            );
                        }
                        11 => {
                            let _ = v1::RunFooter::decode(payload).expect("decode footer");
                            footer_positions.push(record_idx);
                        }
                        _ => {}
                    }
                }
                other => panic!("unexpected wire type {other}"),
            }
            record_idx += 1;
        }

        WireAudit {
            header_gpus,
            tail_windows,
            footer_positions,
            total_records: record_idx,
        }
    }

    fn verify_clean_next_start(label: &str, prev_id: u64) -> u64 {
        assert_eq!(session_id(), 0, "{label}: no active id before next start");
        assert!(!is_recording(), "{label}: not recording before next start");
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from(format!("{label}.veprof")),
            sample_header("GPU-Next"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("next prepare succeeds after failure");
        let id = prep.session_id();
        assert!(id > prev_id, "{label}: session ids must increase");
        let guard = prep.activate().expect("next activate succeeds");
        assert_eq!(session_id(), id);
        assert_eq!(last_error(), None);
        assert_eq!(
            record_frame_for(id, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        assert!(finish_for(id, "recovered").expect("next finish succeeds"));
        drop(guard);
        assert_eq!(session_id(), 0);
        let decoded = read_capture_bytes(&ctrl.bytes()).expect("decode recovery capture");
        assert!(!decoded.truncated);
        assert!(decoded.finished);
        assert_eq!(decoded.capture.headers.len(), 1);
        assert_eq!(decoded.capture.frames.len(), 1);
        assert_eq!(decoded.capture.footers.len(), 1);
        assert_eq!(decoded.capture.footers[0].total_frames, 1);
        assert_eq!(decoded.capture.footers[0].stop_reason, "recovered");
        id
    }

    #[test]
    fn veprof_guard_and_all_publications_are_session_bound() {
        let _unit = UnitTestGuard::acquire();
        let tmp = TempDirGuard::new("session_bound");

        assert_eq!(session_id(), 0);
        assert!(!is_recording());
        assert_eq!(elapsed_ns(), 0);
        assert_eq!(elapsed_ns_for(0), None);
        assert_eq!(update_header_for(0, sample_header("Zero")), Publish::Stale);
        assert_eq!(record_frame_for(0, sample_frame(0, 1000)), Publish::Stale);
        assert_eq!(record_memory_for(0, sample_memory(0, 1)), Publish::Stale);
        assert_eq!(
            record_subsystem_for(
                0,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("zero_site", 1, 0, 0, 0, 0, 0, 0)],
                v1::TransferStats::default(),
                0,
            ),
            Publish::Stale
        );
        assert_eq!(
            record_shader_timings_for(
                0,
                0,
                0,
                0,
                0,
                &[ShaderRow { name: "zero_shader".to_owned(), queue: v1::QueueKind::Direct, gpu_us_total: 1, invocations: 1, longest_us: 1, overlapped: 0 }],
            ),
            Publish::Stale
        );
        assert_eq!(record_counters_for(0, 0), Publish::Stale);
        assert!(begin_drain_for(0).is_none());
        assert!(!finish_for(0, "zero").expect("zero finish is false"));

        let (fail_ctrl, fail_sink) = FakeSinkControl::new();
        fail_ctrl.fail_on_write(1, io::ErrorKind::PermissionDenied, "fail prepare");
        let err = prepare_sink(
            fail_sink,
            8192,
            tmp.join("failed.veprof"),
            sample_header("GPU-Fail"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .err()
        .expect("failed prepare returns error");
        assert_eq!(err.stage, "header");
        assert_eq!(session_id(), 0);
        assert!(!is_recording());

        let path_a = tmp.join("session_a.veprof");
        let file_a = File::create(&path_a).expect("create file A");
        let prep_a = prepare_file(
            file_a,
            path_a.clone(),
            sample_header("GPU-A"),
            record_test_fault,
        )
        .expect("prepare A");
        let id_a = prep_a.session_id();
        assert!(id_a > err.session_id);
        assert_eq!(session_id(), 0);
        assert_eq!(elapsed_ns_for(id_a), None);
        assert_eq!(
            update_header_for(id_a, sample_header("GPU-A-Pre")),
            Publish::Stale
        );

        let busy_path = tmp.join("busy.veprof");
        let busy_err = init_path(&busy_path, sample_header("GPU-Busy"))
            .err()
            .expect("busy init_path rejected during prepare");
        assert_eq!(busy_err.kind(), io::ErrorKind::AlreadyExists);
        assert!(!busy_path.exists());

        let guard_a = prep_a.activate().expect("activate A");
        assert_eq!(guard_a.session_id(), id_a);
        assert_eq!(session_id(), id_a);
        assert!(is_recording());
        assert!(elapsed_ns_for(id_a).is_some());

        assert_eq!(
            update_header_for(id_a, sample_header("GPU-A-Updated")),
            Publish::Accepted
        );
        assert_eq!(
            record_frame_for(id_a, sample_frame(10, 16_000)),
            Publish::Accepted
        );
        let mut slow_a = sample_frame(11, 80_000);
        slow_a.sync_us = 65_000;
        assert_eq!(record_frame_for(id_a, slow_a), Publish::Accepted);
        assert_eq!(
            record_memory_for(id_a, sample_memory(100, 1024)),
            Publish::Accepted
        );
        assert_eq!(
            record_subsystem_for(
                id_a,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("barrier_a", 5, 1, 0, 2, 1, 1, 1)],
                v1::TransferStats::default(),
                100,
            ),
            Publish::Accepted
        );
        assert_eq!(
            record_shader_timings_for(
                id_a,
                1,
                10,
                11,
                100,
                &[ShaderRow { name: "shader_a".to_owned(), queue: v1::QueueKind::Direct, gpu_us_total: 500, invocations: 3, longest_us: 250, overlapped: 0 }],
            ),
            Publish::Accepted
        );
        assert_eq!(record_counters_for(id_a, 100), Publish::Accepted);

        assert!(finish_for(id_a, "done_a").expect("finish A"));
        assert!(!finish_for(id_a, "double_a").expect("double finish A is false"));
        assert_eq!(session_id(), 0);
        assert!(!is_recording());

        assert_eq!(elapsed_ns_for(id_a), None);
        assert_eq!(
            update_header_for(id_a, sample_header("GPU-A-Idle")),
            Publish::Stale
        );
        assert_eq!(
            record_frame_for(id_a, sample_frame(12, 16_000)),
            Publish::Stale
        );
        assert_eq!(
            record_memory_for(id_a, sample_memory(200, 2048)),
            Publish::Stale
        );
        assert_eq!(
            record_subsystem_for(
                id_a,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("barrier_a_idle", 1, 0, 0, 1, 0, 0, 0)],
                v1::TransferStats::default(),
                200,
            ),
            Publish::Stale
        );
        assert_eq!(
            record_shader_timings_for(
                id_a,
                2,
                12,
                12,
                200,
                &[ShaderRow { name: "shader_a_idle".to_owned(), queue: v1::QueueKind::Direct, gpu_us_total: 10, invocations: 1, longest_us: 10, overlapped: 0 }],
            ),
            Publish::Stale
        );
        assert_eq!(record_counters_for(id_a, 200), Publish::Stale);
        assert!(!finish_for(id_a, "stale_idle").expect("stale finish during idle"));

        let path_abort = tmp.join("aborted.veprof");
        let file_abort = File::create(&path_abort).expect("create abort file");
        let prep_abort = prepare_file(
            file_abort,
            path_abort.clone(),
            sample_header("GPU-Abort"),
            record_test_fault,
        )
        .expect("prepare abort");
        let id_abort = prep_abort.session_id();
        assert!(id_abort > id_a);
        prep_abort.abort().expect("abort provisional capture");
        assert_eq!(session_id(), 0);

        let path_drop_prep = tmp.join("dropped_prep.veprof");
        let file_drop_prep = File::create(&path_drop_prep).expect("create dropped prep file");
        let prep_drop = prepare_file(
            file_drop_prep,
            path_drop_prep,
            sample_header("GPU-DropPrep"),
            record_test_fault,
        )
        .expect("prepare dropped prep");
        let id_drop_prep = prep_drop.session_id();
        assert!(id_drop_prep > id_abort);
        drop(prep_drop);
        assert_eq!(session_id(), 0);

        let path_b = tmp.join("session_b.veprof");
        let file_b = File::create(&path_b).expect("create file B");
        let prep_b = prepare_file(
            file_b,
            path_b.clone(),
            sample_header("GPU-B"),
            record_test_fault,
        )
        .expect("prepare B");
        let id_b = prep_b.session_id();
        assert!(id_b > id_drop_prep);
        let guard_b = prep_b.activate().expect("activate B");
        assert_eq!(session_id(), id_b);

        drop(guard_a);
        assert_eq!(session_id(), id_b);
        assert!(is_recording());

        assert_eq!(elapsed_ns_for(id_a), None);
        assert_eq!(
            update_header_for(id_a, sample_header("GPU-A-During-B")),
            Publish::Stale
        );
        assert_eq!(
            record_frame_for(id_a, sample_frame(99, 99_000)),
            Publish::Stale
        );
        assert_eq!(
            record_memory_for(id_a, sample_memory(300, 9999)),
            Publish::Stale
        );
        assert_eq!(
            record_subsystem_for(
                id_a,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("barrier_a_during_b", 9, 0, 0, 1, 0, 0, 0)],
                v1::TransferStats::default(),
                300,
            ),
            Publish::Stale
        );
        assert_eq!(
            record_shader_timings_for(
                id_a,
                99,
                99,
                99,
                300,
                &[ShaderRow { name: "shader_a_during_b".to_owned(), queue: v1::QueueKind::Compute, gpu_us_total: 999, invocations: 9, longest_us: 999, overlapped: 0 }],
            ),
            Publish::Stale
        );
        assert_eq!(record_counters_for(id_a, 300), Publish::Stale);
        assert!(!finish_for(id_a, "stale_during_b").expect("stale finish during B"));
        assert!(begin_drain_for(id_a).is_none());
        assert_eq!(session_id(), id_b);

        assert_eq!(
            init_path(tmp.join("reinit_blocked.veprof"), sample_header("No"))
                .err()
                .expect("init_path during active session must fail")
                .kind(),
            io::ErrorKind::AlreadyExists
        );

        assert_eq!(
            update_header_for(id_b, sample_header("GPU-B-Updated")),
            Publish::Accepted
        );
        assert_eq!(
            record_frame_for(id_b, sample_frame(20, 15_000)),
            Publish::Accepted
        );
        assert_eq!(
            record_memory_for(id_b, sample_memory(400, 4096)),
            Publish::Accepted
        );
        assert_eq!(
            record_subsystem_for(
                id_b,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("barrier_b", 2, 0, 0, 1, 1, 0, 0)],
                v1::TransferStats::default(),
                400,
            ),
            Publish::Accepted
        );
        assert_eq!(
            record_shader_timings_for(
                id_b,
                1,
                20,
                20,
                400,
                &[ShaderRow { name: "shader_b".to_owned(), queue: v1::QueueKind::Compute, gpu_us_total: 300, invocations: 2, longest_us: 180, overlapped: 0 }],
            ),
            Publish::Accepted
        );
        assert_eq!(record_counters_for(id_b, 400), Publish::Accepted);

        let mut drain_b = begin_drain_for(id_b).expect("begin drain B");
        assert_eq!(drain_b.session_id(), id_b);
        assert_eq!(session_id(), 0);
        assert_eq!(
            init_path(tmp.join("draining_blocked.veprof"), sample_header("No"))
                .err()
                .expect("init_path during drain must fail")
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        let stale_tail_err = drain_b
            .write_tail(ShaderWindow {
                session_id: id_a,
                window_id: 77,
                frame_start: 1,
                frame_end: 2,
                timestamp_ns: 500,
                entries: vec![ShaderRow { name: "stale_tail".to_owned(), queue: v1::QueueKind::Direct, gpu_us_total: 1, invocations: 1, longest_us: 1, overlapped: 0 }],
            })
            .expect_err("stale tail window rejected by drain B");
        assert_eq!(stale_tail_err.kind, io::ErrorKind::InvalidInput);
        drain_b.finish("done_b").expect("finish B");
        drop(guard_b);
        assert_eq!(session_id(), 0);

        let (ctrl_drop_drain, sink_drop_drain) = FakeSinkControl::new();
        let prep_drop_drain = prepare_sink(
            sink_drop_drain,
            8192,
            tmp.join("dropped_drain.veprof"),
            sample_header("GPU-DropDrain"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare dropped drain");
        let id_drop_drain = prep_drop_drain.session_id();
        assert!(id_drop_drain > id_b);
        let guard_drop_drain = prep_drop_drain.activate().expect("activate dropped drain");
        let drain_to_drop = begin_drain_for(id_drop_drain).expect("begin drain to drop");
        drop(drain_to_drop);
        drop(guard_drop_drain);
        assert_eq!(session_id(), 0);
        let read_drop_drain =
            read_capture_bytes(&ctrl_drop_drain.bytes()).expect("decode dropped drain capture");
        assert!(!read_drop_drain.truncated);
        assert!(read_drop_drain.finished);
        assert_eq!(read_drop_drain.capture.footers.len(), 1);
        assert_eq!(read_drop_drain.capture.footers[0].stop_reason, "drop");

        let read_a = read_capture_file(&path_a).expect("read capture A");
        assert!(!read_a.truncated);
        assert!(read_a.finished);
        assert_eq!(read_a.capture.headers.len(), 2);
        assert_eq!(read_a.capture.headers[0].gpu_name, "GPU-A");
        assert_eq!(read_a.capture.headers[1].gpu_name, "GPU-A-Updated");
        assert_eq!(read_a.capture.frames.len(), 2);
        assert_eq!(read_a.capture.slow_frames.len(), 1);
        assert_eq!(
            read_a
                .strings
                .resolve(read_a.capture.slow_frames[0].trigger_reason_id),
            Some("sync")
        );
        assert_eq!(
            read_a
                .strings
                .resolve(read_a.capture.subsystem_snapshots[0].barrier_sites[0].site_name_id),
            Some("barrier_a")
        );
        assert_eq!(
            read_a
                .strings
                .resolve(read_a.capture.shader_timings[0].entries[0].shader_name_id),
            Some("shader_a")
        );
        assert_eq!(read_a.capture.footers.len(), 1);
        assert_eq!(read_a.capture.footers[0].total_frames, 2);
        assert_eq!(read_a.capture.footers[0].stop_reason, "done_a");

        let read_b = read_capture_file(&path_b).expect("read capture B");
        assert!(!read_b.truncated);
        assert!(read_b.finished);
        assert_eq!(read_b.capture.headers.len(), 2);
        assert_eq!(read_b.capture.headers[0].gpu_name, "GPU-B");
        assert_eq!(read_b.capture.headers[1].gpu_name, "GPU-B-Updated");
        assert_eq!(read_b.capture.frames.len(), 1);
        assert_eq!(read_b.capture.frames[0].frame_index, 20);
        assert_eq!(read_b.capture.memory_snapshots.len(), 1);
        assert_eq!(read_b.capture.memory_snapshots[0].rss_mb, 4096);
        assert_eq!(read_b.capture.subsystem_snapshots.len(), 1);
        assert_eq!(
            read_b
                .strings
                .resolve(read_b.capture.subsystem_snapshots[0].barrier_sites[0].site_name_id),
            Some("barrier_b")
        );
        assert_eq!(read_b.capture.shader_timings.len(), 1);
        assert_eq!(
            read_b
                .strings
                .resolve(read_b.capture.shader_timings[0].entries[0].shader_name_id),
            Some("shader_b")
        );
        assert!(
            !read_b
                .capture
                .strings
                .iter()
                .any(|s| s.value.contains("_a") || s.value == "stale_tail")
        );
        assert_eq!(read_b.capture.footers.len(), 1);
        assert_eq!(read_b.capture.footers[0].total_frames, 1);
        assert_eq!(read_b.capture.footers[0].stop_reason, "done_b");
    }

    #[test]
    fn veprof_full_queue_is_nonblocking_and_tail_is_ordered() {
        let _unit = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("full_queue.veprof"),
            sample_header("GPU-Initial"),
            1,
            record_test_fault,
        )
        .expect("prepare capacity-1 capture");
        assert_eq!(ctrl.write_calls(), 2);
        assert_eq!(ctrl.flush_calls(), 2);

        let id = prep.session_id();
        let dropped_counter = prep.dropped_counter();
        ctrl.block_on_write(3);
        let guard = prep.activate().expect("activate capacity-1 capture");

        assert_eq!(
            record_subsystem_for(
                id,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("admitted_barrier", 4, 1, 0, 2, 1, 1, 0)],
                v1::TransferStats::default(),
                100,
            ),
            Publish::Accepted
        );
        ctrl.wait_until_blocked();

        let mut admitted_slow = sample_frame(1, 95_000);
        admitted_slow.prep_us = 80_000;
        assert_eq!(record_frame_for(id, admitted_slow), Publish::Accepted);

        assert_eq!(
            update_header_for(id, sample_header("GPU-Deferred-Old")),
            Publish::Full
        );
        assert_eq!(
            update_header_for(id, sample_header("GPU-Deferred-Newest")),
            Publish::Full
        );
        let mut dropped_slow = sample_frame(2, 110_000);
        dropped_slow.sync_us = 90_000;
        assert_eq!(record_frame_for(id, dropped_slow), Publish::Full);
        assert_eq!(
            record_memory_for(id, sample_memory(200, 1234)),
            Publish::Full
        );
        assert_eq!(
            record_subsystem_for(
                id,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("dropped_barrier_label", 9, 0, 0, 1, 0, 0, 0)],
                v1::TransferStats::default(),
                200,
            ),
            Publish::Full
        );
        assert_eq!(record_counters_for(id, 200), Publish::Full);
        assert_eq!(
            record_shader_timings_for(
                id,
                1,
                1,
                2,
                200,
                &[ShaderRow { name: "deferred_periodic_shader".to_owned(), queue: v1::QueueKind::Direct, gpu_us_total: 500, invocations: 2, longest_us: 300, overlapped: 0 }],
            ),
            Publish::Full
        );
        assert_eq!(dropped_counter.load(Ordering::Relaxed), 4);

        ctrl.release();
        ctrl.wait_for_flushes(7);

        assert_eq!(record_counters_for(id, 300), Publish::Accepted);

        let mut drain = begin_drain_for(id).expect("begin drain");
        assert_eq!(drain.dropped(), 4);
        drain
            .write_tail(ShaderWindow {
                session_id: id,
                window_id: 1,
                frame_start: 1,
                frame_end: 2,
                timestamp_ns: 400,
                entries: vec![ShaderRow { name: "tail_shader_label".to_owned(), queue: v1::QueueKind::Compute, gpu_us_total: 750, invocations: 4, longest_us: 300, overlapped: 0 }],
            })
            .expect("write ordered tail");
        drain.finish("ordered_done").expect("finish ordered drain");
        drop(guard);

        let bytes = ctrl.bytes();
        let audit = audit_wire_order(&bytes);
        let read = read_capture_bytes(&bytes).expect("decode ordered capture");
        assert!(!read.truncated);
        assert!(read.finished);

        assert_eq!(
            audit
                .header_gpus
                .iter()
                .map(|(_, g)| g.as_str())
                .collect::<Vec<_>>(),
            vec!["GPU-Initial", "GPU-Deferred-Newest"]
        );
        assert_eq!(audit.tail_windows.len(), 1);
        assert_eq!(audit.tail_windows[0].1, 1);
        assert_eq!(audit.footer_positions.len(), 1);
        assert!(
            audit.header_gpus[1].0 < audit.tail_windows[0].0,
            "deferred header must precede tail shader window"
        );
        assert!(
            audit.tail_windows[0].0 < audit.footer_positions[0],
            "tail shader window must precede footer"
        );
        assert_eq!(audit.footer_positions[0] + 1, audit.total_records);

        assert_eq!(read.capture.frames.len(), 1);
        assert_eq!(read.capture.frames[0].frame_index, 1);
        assert_eq!(read.capture.slow_frames.len(), 1);
        assert_eq!(
            read.strings
                .resolve(read.capture.slow_frames[0].trigger_reason_id),
            Some("prep")
        );
        assert_eq!(read.capture.footers.len(), 1);
        assert_eq!(read.capture.footers[0].total_frames, 1);
        assert_eq!(read.capture.footers[0].dropped_messages, 4);
        assert_eq!(read.capture.footers[0].stop_reason, "ordered_done");

        let dropped_def = read
            .capture
            .counter_defs
            .iter()
            .find(|d| read.strings.resolve(d.name_id) == Some("veprof.dropped_messages"))
            .expect("veprof.dropped_messages counter def present");
        let last_sample = read
            .capture
            .counter_samples
            .last()
            .expect("counter sample present");
        assert_eq!(last_sample.raw_values[dropped_def.id as usize], 4);

        let all_strings: HashSet<&str> = read
            .capture
            .strings
            .iter()
            .map(|s| s.value.as_str())
            .collect();
        assert!(all_strings.contains("admitted_barrier"));
        assert!(all_strings.contains("prep"));
        assert!(all_strings.contains("tail_shader_label"));
        assert!(!all_strings.contains("dropped_barrier_label"));
        assert!(!all_strings.contains("deferred_periodic_shader"));
        assert!(!all_strings.contains("sync"));

        let (ctrl2, sink2) = FakeSinkControl::new();
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("pending_clear.veprof"),
            sample_header("GPU-Start"),
            1,
            record_test_fault,
        )
        .expect("prepare pending-clear capture");
        let id2 = prep2.session_id();
        ctrl2.block_on_write(3);
        let guard2 = prep2.activate().expect("activate pending-clear capture");
        assert_eq!(
            record_frame_for(id2, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        ctrl2.wait_until_blocked();
        assert_eq!(
            record_frame_for(id2, sample_frame(2, 16_000)),
            Publish::Accepted
        );
        assert_eq!(
            update_header_for(id2, sample_header("GPU-Stale-Pending")),
            Publish::Full
        );
        ctrl2.release();
        ctrl2.wait_for_flushes(4);
        assert_eq!(
            update_header_for(id2, sample_header("GPU-Accepted-Newer")),
            Publish::Accepted
        );
        assert!(finish_for(id2, "cleared").expect("finish pending-clear capture"));
        drop(guard2);
        let read2 = read_capture_bytes(&ctrl2.bytes()).expect("decode pending-clear capture");
        let gpus2: Vec<&str> = read2
            .capture
            .headers
            .iter()
            .map(|h| h.gpu_name.as_str())
            .collect();
        assert_eq!(gpus2, vec!["GPU-Start", "GPU-Accepted-Newer"]);
    }

    #[test]
    fn veprof_writer_failures_reach_status() {
        let _unit = UnitTestGuard::acquire();

        let (ctrl_fmt, sink_fmt) = FakeSinkControl::new();
        ctrl_fmt.fail_on_write(1, io::ErrorKind::WriteZero, "format write boom");
        let fmt_err = prepare_sink(
            sink_fmt,
            8192,
            PathBuf::from("fail_format.veprof"),
            sample_header("GPU-Fmt"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .err()
        .expect("format write failure surfaces");
        assert_eq!(fmt_err.stage, "header");
        assert_eq!(fmt_err.kind, io::ErrorKind::WriteZero);
        assert_eq!(last_error(), Some(fmt_err.clone()));
        assert_eq!(fault_count_for(fmt_err.session_id), 0);
        let mut last_id = verify_clean_next_start("after_format_fail", fmt_err.session_id);

        let (ctrl_hdr, sink_hdr) = FakeSinkControl::new();
        ctrl_hdr.fail_on_write(2, io::ErrorKind::PermissionDenied, "header write boom");
        let hdr_err = prepare_sink(
            sink_hdr,
            8192,
            PathBuf::from("fail_header.veprof"),
            sample_header("GPU-Hdr"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .err()
        .expect("header write failure surfaces");
        assert_eq!(hdr_err.stage, "header");
        assert_eq!(hdr_err.kind, io::ErrorKind::PermissionDenied);
        assert!(hdr_err.session_id > last_id);
        assert_eq!(last_error(), Some(hdr_err.clone()));
        assert_eq!(fault_count_for(hdr_err.session_id), 0);
        last_id = verify_clean_next_start("after_header_fail", hdr_err.session_id);

        let (ctrl_data, sink_data) = FakeSinkControl::new();
        let prep_data = prepare_sink(
            sink_data,
            8192,
            PathBuf::from("fail_data.veprof"),
            sample_header("GPU-Data"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare data fail");
        let id_data = prep_data.session_id();
        assert!(id_data > last_id);
        ctrl_data.fail_on_write(3, io::ErrorKind::PermissionDenied, "data write boom");
        let guard_data = prep_data.activate().expect("activate data fail");
        assert_eq!(
            record_frame_for(id_data, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        let fault_data = wait_for_fault(id_data);
        assert_eq!(fault_data.stage, "write");
        assert_eq!(fault_data.kind, io::ErrorKind::PermissionDenied);
        assert_eq!(
            record_frame_for(id_data, sample_frame(2, 16_000)),
            Publish::Failed
        );
        assert_eq!(
            update_header_for(id_data, sample_header("GPU-After-Dead")),
            Publish::Failed
        );
        let mut drain_data = begin_drain_for(id_data).expect("begin drain after write fail");
        let tail_err = drain_data
            .write_tail(ShaderWindow {
                session_id: id_data,
                window_id: 1,
                frame_start: 1,
                frame_end: 1,
                timestamp_ns: 100,
                entries: vec![ShaderRow { name: "s".to_owned(), queue: v1::QueueKind::Direct, gpu_us_total: 1, invocations: 1, longest_us: 1, overlapped: 0 }],
            })
            .expect_err("write_tail sees originating error");
        assert_eq!(tail_err.stage, "write");
        assert_eq!(tail_err.kind, io::ErrorKind::PermissionDenied);
        let finish_err = drain_data
            .finish("writer_error")
            .expect_err("finish prefers originating error over BrokenPipe");
        assert_eq!(finish_err.stage, "write");
        assert_eq!(finish_err.kind, io::ErrorKind::PermissionDenied);
        assert_eq!(last_error(), Some(finish_err));
        assert_eq!(fault_count_for(id_data), 1);
        drop(guard_data);
        last_id = verify_clean_next_start("after_data_fail", id_data);

        let (ctrl_flush, sink_flush) = FakeSinkControl::new();
        let prep_flush = prepare_sink(
            sink_flush,
            8192,
            PathBuf::from("fail_flush.veprof"),
            sample_header("GPU-Flush"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare flush fail");
        let id_flush = prep_flush.session_id();
        assert!(id_flush > last_id);
        let flush_base = ctrl_flush.flush_calls();
        ctrl_flush.fail_on_flush(flush_base + 1, io::ErrorKind::WriteZero, "sync flush boom");
        let guard_flush = prep_flush.activate().expect("activate flush fail");
        assert_eq!(
            record_frame_for(id_flush, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        let fault_flush = wait_for_fault(id_flush);
        assert_eq!(fault_flush.stage, "flush");
        assert_eq!(fault_flush.kind, io::ErrorKind::WriteZero);
        let finish_flush_err = finish_for(id_flush, "writer_error")
            .expect_err("finish surfaces flush error");
        assert_eq!(finish_flush_err.stage, "flush");
        assert_eq!(finish_flush_err.kind, io::ErrorKind::WriteZero);
        assert_eq!(fault_count_for(id_flush), 1);
        drop(guard_flush);
        last_id = verify_clean_next_start("after_flush_fail", id_flush);

        let (ctrl_gz, sink_gz) = FakeSinkControl::new();
        let prep_gz = prepare_sink(
            sink_gz,
            0,
            PathBuf::from("fail_gzip_finish.veprof"),
            sample_header("GPU-GzFinish"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare gzip finish fail");
        let id_gz = prep_gz.session_id();
        assert!(id_gz > last_id);
        let gz_flushes = ctrl_gz.flush_calls();
        ctrl_gz.fail_write_when_flush_eq(
            gz_flushes + 1,
            io::ErrorKind::WriteZero,
            "gzip finish boom",
        );
        let guard_gz = prep_gz.activate().expect("activate gzip finish fail");
        let gz_err = finish_for(id_gz, "done")
            .expect_err("gzip finish failure surfaces");
        assert_eq!(gz_err.stage, "finish");
        assert_eq!(gz_err.kind, io::ErrorKind::WriteZero);
        let fault_gz = wait_for_fault(id_gz);
        assert_eq!(fault_gz.stage, "finish");
        assert_eq!(fault_count_for(id_gz), 1);
        drop(guard_gz);
        last_id = verify_clean_next_start("after_gzip_finish_fail", id_gz);

        let (ctrl_final, sink_final) = FakeSinkControl::new();
        let prep_final = prepare_sink(
            sink_final,
            8192,
            PathBuf::from("fail_final_flush.veprof"),
            sample_header("GPU-FinalFlush"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare final flush fail");
        let id_final = prep_final.session_id();
        assert!(id_final > last_id);
        let final_flushes = ctrl_final.flush_calls();
        ctrl_final.fail_on_flush(
            final_flushes + 2,
            io::ErrorKind::PermissionDenied,
            "final bufwriter flush boom",
        );
        let guard_final = prep_final.activate().expect("activate final flush fail");
        let final_err = finish_for(id_final, "done")
            .expect_err("final BufWriter flush failure surfaces");
        assert_eq!(final_err.stage, "flush");
        assert_eq!(final_err.kind, io::ErrorKind::PermissionDenied);
        let fault_final = wait_for_fault(id_final);
        assert_eq!(fault_final.stage, "flush");
        assert_eq!(fault_count_for(id_final), 1);
        drop(guard_final);
        last_id = verify_clean_next_start("after_final_flush_fail", id_final);

        let (ctrl_panic, sink_panic) = FakeSinkControl::new();
        let prep_panic = prepare_sink(
            sink_panic,
            8192,
            PathBuf::from("fail_panic.veprof"),
            sample_header("GPU-Panic"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare panic fail");
        let id_panic = prep_panic.session_id();
        assert!(id_panic > last_id);
        ctrl_panic.panic_on_write(3, "simulated writer panic");
        let guard_panic = prep_panic.activate().expect("activate panic fail");
        assert_eq!(
            record_frame_for(id_panic, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        let fault_panic = wait_for_fault(id_panic);
        assert_eq!(fault_panic.stage, "join");
        assert_eq!(fault_panic.kind, io::ErrorKind::Other);
        assert!(fault_panic.message.contains("simulated writer panic"));
        assert_eq!(
            record_frame_for(id_panic, sample_frame(2, 16_000)),
            Publish::Failed
        );
        let panic_err = finish_for(id_panic, "writer_error")
            .expect_err("finish surfaces writer panic");
        assert_eq!(panic_err.stage, "join");
        assert!(panic_err.message.contains("simulated writer panic"));
        assert_eq!(fault_count_for(id_panic), 1);
        drop(guard_panic);
        let id_after_panic = verify_clean_next_start("after_panic_fail", id_panic);

        let (_ctrl_pre, sink_pre) = FakeSinkControl::new();
        let prep_pre = prepare_sink(
            sink_pre,
            8192,
            PathBuf::from("pre_fault_try_activate.veprof"),
            sample_header("GPU-PreFault"),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare pre-fault");
        let id_pre = prep_pre.session_id();
        assert!(id_pre > id_after_panic);
        prep_pre
            .inner
            .as_ref()
            .expect("prepared inner present")
            .shared
            .record_fault(CaptureError {
                session_id: id_pre,
                path: PathBuf::from("pre_fault_try_activate.veprof"),
                stage: "write",
                kind: io::ErrorKind::WriteZero,
                message: "fault before try_activate".to_owned(),
            });
        let (returned_prep, pre_err) = prep_pre
            .try_activate()
            .err()
            .expect("try_activate returns prepared handle on pre-fault");
        assert_eq!(pre_err.stage, "write");
        assert_eq!(session_id(), 0);
        assert!(returned_prep.abort().is_err());
        let _ = verify_clean_next_start("after_try_activate_pre_fault", id_pre);
    }

    fn record_test_pressure(id: u64) {
        let state_unlocked = STATE.try_lock().is_ok();
        PRESSURE_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((id, state_unlocked));
    }

    #[test]
    fn veprof_pressure_warning_fires_once_on_first_ordinary_drop() {
        let _unit = UnitTestGuard::acquire();
        register_pressure_warning(record_test_pressure);

        let (ctrl1, sink1) = FakeSinkControl::new();
        let prep1 = prepare_sink(
            sink1,
            8192,
            PathBuf::from("pressure_1.veprof"),
            sample_header("GPU-P1"),
            1,
            record_test_fault,
        )
        .expect("prepare pressure session 1");
        let id1 = prep1.session_id();
        let dropped1 = prep1.dropped_counter();
        ctrl1.block_on_write(3);
        let guard1 = prep1.activate().expect("activate pressure session 1");

        assert_eq!(
            record_frame_for(id1, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        ctrl1.wait_until_blocked();
        assert_eq!(
            record_frame_for(id1, sample_frame(2, 16_000)),
            Publish::Accepted
        );

        assert_eq!(
            update_header_for(id1, sample_header("GPU-P1-Deferred")),
            Publish::Full
        );
        assert_eq!(
            record_shader_timings_for(
                id1,
                1,
                1,
                2,
                200,
                &[ShaderRow { name: "deferred_shader".to_owned(), queue: v1::QueueKind::Direct, gpu_us_total: 10, invocations: 1, longest_us: 10, overlapped: 0 }],
            ),
            Publish::Full
        );
        assert_eq!(dropped1.load(Ordering::Relaxed), 0);
        assert!(PRESSURE_LOG.lock().unwrap().is_empty());

        assert_eq!(
            record_frame_for(id1, sample_frame(3, 16_000)),
            Publish::Full
        );
        assert_eq!(dropped1.load(Ordering::Relaxed), 1);
        assert_eq!(*PRESSURE_LOG.lock().unwrap(), vec![(id1, true)]);

        assert_eq!(
            record_memory_for(id1, sample_memory(300, 1024)),
            Publish::Full
        );
        assert_eq!(
            record_subsystem_for(
                id1,
                v1::Set0UploadStats::default(),
                v1::LtoStats::default(),
                &[("pressure_barrier", 1, 0, 0, 1, 0, 0, 0)],
                v1::TransferStats::default(),
                300,
            ),
            Publish::Full
        );
        assert_eq!(record_counters_for(id1, 300), Publish::Full);
        assert_eq!(dropped1.load(Ordering::Relaxed), 4);
        assert_eq!(*PRESSURE_LOG.lock().unwrap(), vec![(id1, true)]);

        ctrl1.release();
        assert!(finish_for(id1, "pressure_done_1").expect("finish session 1"));
        drop(guard1);

        let (ctrl2, sink2) = FakeSinkControl::new();
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("pressure_2.veprof"),
            sample_header("GPU-P2"),
            1,
            record_test_fault,
        )
        .expect("prepare pressure session 2");
        let id2 = prep2.session_id();
        ctrl2.block_on_write(3);
        let guard2 = prep2.activate().expect("activate pressure session 2");
        assert_eq!(
            record_frame_for(id2, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        ctrl2.wait_until_blocked();
        assert_eq!(
            record_frame_for(id2, sample_frame(2, 16_000)),
            Publish::Accepted
        );
        assert_eq!(
            record_memory_for(id2, sample_memory(100, 512)),
            Publish::Full
        );
        assert_eq!(
            record_counters_for(id2, 200),
            Publish::Full
        );
        assert_eq!(*PRESSURE_LOG.lock().unwrap(), vec![(id1, true), (id2, true)]);

        ctrl2.release();
        assert!(finish_for(id2, "pressure_done_2").expect("finish session 2"));
        drop(guard2);
    }

    static INPUT_HOOK_LOG: Mutex<Vec<InputCaptureState>> = Mutex::new(Vec::new());

    fn record_input_hook_event(state: &InputCaptureState) {
        let _ = session_id();
        INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(state.clone());
    }

    fn enabled_input_header(
        gpu_name: &str,
        max_samples: u32,
        max_backlog: u64,
    ) -> v1::RunHeader {
        v1::RunHeader {
            git_commit: "unit-sha".to_owned(),
            gpu_name: gpu_name.to_owned(),
            pipeline_inputs: Some(v1::PipelineInputConfig {
                enabled: true,
                max_samples_per_pipeline: max_samples,
                max_pass_bytes: 10 << 20,
                max_staging_pool_bytes: 64 << 20,
                max_host_backlog_bytes: max_backlog,
                hash_filter: Vec::new(),
                pair_selection: String::new(),
            }),
            ..Default::default()
        }
    }

    fn make_valid_submission(
        pipeline_name: &str,
        shader_hash: &str,
        payload: Vec<u8>,
        user_data: Vec<u32>,
        inline_dwords: u32,
    ) -> PipelineInputSubmission {
        let blob = v1::PipelineInputBlob::from_bytes(payload);
        let byte_len = blob.byte_len;
        let binding = v1::BoundResourceInput {
            stage: v1::ShaderStageKind::Compute as i32,
            source: v1::BindingSourceKind::RootSrv as i32,
            resource_kind: v1::ResourceKind::Buffer as i32,
            root_slot: 0,
            table_slot_offset: 0,
            writable_uav: false,
            title_gpu_va: 0x4000_0000,
            byte_offset: 0,
            byte_len,
            blob_sha256: if byte_len == 0 {
                Vec::new()
            } else {
                blob.sha256.clone()
            },
            dxgi_format: 0,
            width: 0,
            height: 0,
            depth_or_layers: 0,
            mip_level: 0,
            array_slice: 0,
            row_pitch: 0,
            sample_count: 0,
            original_layout: 0,
            sampler_words: Vec::new(),
            view_mip_count: 0,
            view_layer_count: 0,
            view_dxgi_format: 0,
            vb_stride: 0,
            buffer_shift: 0,
            buffer_stride: 0,
            plane_slice: 0,
            resource_mip_levels: 0,
            view_component_mapping: 0,
        };
        let sample = v1::PipelineInputSample {
            timestamp_ns: 1234,
            frame_index: 7,
            submission_id: 9,
            list_id: 3,
            pipeline_id: 0xABCD,
            pipeline_name_id: 0,
            sample_index: 99,
            dispatch_kind: v1::DispatchKind::Dispatch as i32,
            dispatch_args: vec![1, 1, 1],
            topology: 0,
            quad_bits: 0,
            pass_captured_bytes: byte_len,
            truncated_by_pass_cap: false,
            stages: vec![v1::StageInputSnapshot {
                stage: v1::ShaderStageKind::Compute as i32,
                shader_hash_id: 0,
                user_data,
                inline_dwords,
            }],
            bindings: vec![binding],
            unsupported_bindings: Vec::new(),
            stencil_ref: 0,
            blend_constants: Vec::new(),
            pso_state_hash: 0,
            graphics_state: None,
            depth_bounds: Vec::new(),
            raster_area: None,
            pair: None,
            touched_heap_slots: None,
            records: None,
            null_heap_slots: Vec::new(),
        };
        PipelineInputSubmission {
            pipeline_name: pipeline_name.to_owned(),
            stage_shader_hashes: vec![shader_hash.to_owned()],
            unsupported_details: Vec::new(),
            sample,
            blobs: if byte_len == 0 { Vec::new() } else { vec![blob] },
        }
    }

    fn collect_raw_wire_tags(buf: &[u8]) -> Vec<(u64, u64, Vec<u8>)> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < buf.len() {
            let (tag, next) = decode_varint(buf, pos).expect("tag varint");
            pos = next;
            let field = tag >> 3;
            let wire = tag & 7;
            match wire {
                0 => {
                    let (_, next) = decode_varint(buf, pos).expect("val varint");
                    out.push((field, wire, buf[pos..next].to_vec()));
                    pos = next;
                }
                2 => {
                    let (len, next) = decode_varint(buf, pos).expect("len varint");
                    let len = len as usize;
                    out.push((field, wire, buf[next..next + len].to_vec()));
                    pos = next + len;
                }
                1 => {
                    out.push((field, wire, buf[pos..pos + 8].to_vec()));
                    pos += 8;
                }
                5 => {
                    out.push((field, wire, buf[pos..pos + 4].to_vec()));
                    pos += 4;
                }
                _ => panic!("unexpected wire type {wire}"),
            }
        }
        out
    }

    #[test]
    fn perf_only_session_emits_zero_input_bytes_and_rejects_input_publications() {
        let _guard = UnitTestGuard::acquire();
        INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        register_input_capture_hook(record_input_hook_event);

        let (ctrl, sink) = FakeSinkControl::new();
        let mut header = sample_header("GPU-PerfOnly");
        header.pipeline_inputs = Some(v1::PipelineInputConfig {
            enabled: false,
            max_samples_per_pipeline: 3,
            ..Default::default()
        });
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("perf_only.veprof"),
            header,
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare perf-only");
        let id = prep.session_id();
        let rec_guard = prep.activate().expect("activate perf-only");

        let sub = make_valid_submission("cs_perf", "abcd1234", vec![1, 2, 3, 4], vec![1, 2], 2);
        assert_eq!(
            try_reserve_pipeline_input_for(id, 64).err(),
            Some(Publish::Stale)
        );
        assert_eq!(record_pipeline_input_for(id, sub), Publish::Stale);
        assert_eq!(
            record_input_drop_for(id, InputDropReason::PassCapExceeded),
            Publish::Stale
        );
        assert_eq!(
            update_header_for(id, enabled_input_header("GPU-PerfOnly-2", 3, 1 << 20)),
            Publish::Accepted
        );
        assert_eq!(record_frame_for(id, sample_frame(1, 16_000)), Publish::Accepted);

        let drain = begin_drain_for(id).expect("drain perf-only");
        assert_eq!(drain.input_dropped_total(), 0);
        drain.finish("perf_only_done").expect("finish perf-only");
        drop(rec_guard);

        let hook_events = INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert!(hook_events.iter().all(|e| e.session_id == 0 && e.config.is_none()));

        let mut inflated = Vec::new();
        GzDecoder::new(ctrl.bytes().as_slice())
            .read_to_end(&mut inflated)
            .expect("inflate perf-only");
        let top_tags = collect_raw_wire_tags(&inflated);
        for (field, _, payload) in &top_tags {
            assert_ne!(*field, 12, "perf-only must not emit Capture.input_blobs");
            assert_ne!(*field, 13, "perf-only must not emit Capture.pipeline_inputs");
            if *field == 2 {
                let hdr_tags = collect_raw_wire_tags(payload);
                assert!(
                    hdr_tags.iter().all(|(hf, _, _)| *hf != 14),
                    "perf-only RunHeader must not emit field 14"
                );
            }
            if *field == 11 {
                let ftr_tags = collect_raw_wire_tags(payload);
                assert!(
                    ftr_tags.iter().all(|(ff, _, _)| !(5..=13).contains(ff)),
                    "perf-only RunFooter must not emit fields 5..=13"
                );
            }
        }
        let strict = crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict read");
        assert!(strict.capture.input_blobs.is_empty());
        assert!(strict.capture.pipeline_inputs.is_empty());
        assert!(strict.capture.headers.iter().all(|h| h.pipeline_inputs.is_none()));
    }

    #[test]
    fn input_backlog_ceiling_refunds_on_dequeue_full_storage_full_fault_and_restart() {
        let _guard = UnitTestGuard::acquire();
        register_pressure_warning(|id| {
            PRESSURE_LOG
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((id, true));
        });

        assert_eq!(
            effective_host_backlog_budget(MAX_HOST_INPUT_BACKLOG_BYTES)
                + writer_input_table_reserve_bytes(MAX_HOST_INPUT_BACKLOG_BYTES),
            MAX_HOST_INPUT_BACKLOG_BYTES
        );

        let mut bloated_payload = Vec::with_capacity(1 << 20);
        bloated_payload.extend_from_slice(&[0x33u8; 256]);
        let sub_probe = make_valid_submission("cs_probe", "deadbeef", bloated_payload, vec![7, 8], 2);
        let mut pre_sample = sub_probe.sample.clone();
        pre_sample.submission_id = 0;
        pre_sample.bindings[0].blob_sha256.clear();
        let str_bytes = (sub_probe.pipeline_name.len() + sub_probe.stage_shader_hashes[0].len()) as u64;
        let conservative = conservative_input_charge_bytes(256, 1, &pre_sample, str_bytes);
        let exact = exact_submission_charge_bytes(&sub_probe);
        let queued = pre_encode_submission(sub_probe.clone()).expect("pre_encode");
        let queued_exact = queued_input_exact_bytes(&queued);
        assert!(queued_exact <= exact, "queued {queued_exact} > exact {exact}");
        assert!(exact <= conservative, "exact {exact} > conservative {conservative}");

        let (ctrl_full, sink_full) = FakeSinkControl::new();
        let prep_full = prepare_sink(
            sink_full,
            8192,
            PathBuf::from("backlog_128m.veprof"),
            enabled_input_header("GPU-128M", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare 128m");
        let id_full = prep_full.session_id();
        let pending_full = prep_full.pending_input_bytes_counter();
        let g_full = prep_full.activate().expect("activate 128m");
        let eff_128m = effective_host_backlog_budget(MAX_HOST_INPUT_BACKLOG_BYTES);
        assert_eq!(
            try_reserve_pipeline_input_for(id_full, eff_128m + 1).err(),
            Some(Publish::Full)
        );
        assert_eq!(pending_full.load(Ordering::Acquire), 0);
        assert_eq!(
            try_reserve_pipeline_input_for(id_full, eff_128m + 1).err(),
            Some(Publish::Full)
        );
        assert_eq!(
            *PRESSURE_LOG.lock().unwrap_or_else(|e| e.into_inner()),
            vec![(id_full, true)]
        );
        let drain_full = begin_drain_for(id_full).expect("drain 128m");
        assert_eq!(drain_full.input_dropped_total(), 2);
        drain_full.finish("done_128m").expect("finish 128m");
        drop(g_full);
        assert!(!ctrl_full.bytes().is_empty());

        let (ctrl1, sink1) = FakeSinkControl::new();
        let small_cap = 16 * 1024u64;
        let eff_small = effective_host_backlog_budget(small_cap);
        let prep1 = prepare_sink(
            sink1,
            64,
            PathBuf::from("backlog_fault_s1.veprof"),
            enabled_input_header("GPU-S1", 3, small_cap),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare S1");
        let id1 = prep1.session_id();
        let pending1 = prep1.pending_input_bytes_counter();
        let init_writes = ctrl1.write_calls();
        ctrl1.block_on_write(init_writes + 1);
        ctrl1.fail_on_write(init_writes + 1, io::ErrorKind::StorageFull, "disk full");
        let guard1 = prep1.activate().expect("activate S1");

        assert_eq!(
            record_frame_for(id1, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        ctrl1.wait_until_blocked();

        let s1_a = make_valid_submission("cs_a", "aaaa1111", vec![1u8; 1024], vec![1], 1);
        let s1_b = make_valid_submission("cs_b", "bbbb2222", vec![2u8; 1024], vec![2], 1);
        assert_eq!(record_pipeline_input_for(id1, s1_a), Publish::Accepted);
        assert_eq!(record_pipeline_input_for(id1, s1_b), Publish::Accepted);
        let after_two = pending1.load(Ordering::Acquire);
        assert!(after_two > 2048 && after_two <= eff_small);

        let producer_guard =
            try_reserve_pipeline_input_for(id1, 512).expect("producer guard fits");
        assert_eq!(pending1.load(Ordering::Acquire), after_two + 512);
        assert_eq!(
            try_reserve_pipeline_input_for(id1, eff_small).err(),
            Some(Publish::Full)
        );
        assert_eq!(pending1.load(Ordering::Acquire), after_two + 512);

        ctrl1.release();
        let fault = wait_for_fault(id1);
        assert_eq!(fault.kind, io::ErrorKind::StorageFull);

        let deadline = Instant::now() + Duration::from_secs(5);
        while pending1.load(Ordering::Acquire) != 512 {
            assert!(
                Instant::now() < deadline,
                "queued records should refund immediately on drop(rx); got {}",
                pending1.load(Ordering::Acquire)
            );
            thread::yield_now();
        }
        assert_eq!(
            try_reserve_pipeline_input_for(id1, 64).err(),
            Some(Publish::Failed)
        );

        let drain1 = begin_drain_for(id1).expect("drain S1");
        let finish_err = drain1.finish("stop_s1").expect_err("S1 finish surfaces fault");
        assert_eq!(finish_err.kind, io::ErrorKind::StorageFull);
        drop(guard1);
        assert_eq!(pending1.load(Ordering::Acquire), 512);

        let (ctrl2, sink2) = FakeSinkControl::new();
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("backlog_restart_s2.veprof"),
            enabled_input_header("GPU-S2", 3, small_cap),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare S2");
        let id2 = prep2.session_id();
        let pending2 = prep2.pending_input_bytes_counter();
        let guard2 = prep2.activate().expect("activate S2");
        assert_eq!(pending2.load(Ordering::Acquire), 0);

        let s2_sub = make_valid_submission("cs_s2", "cccc3333", vec![9u8; 256], vec![3], 1);
        assert_eq!(record_pipeline_input_for(id2, s2_sub), Publish::Accepted);

        let stale_sub = make_valid_submission("cs_stale", "dddd4444", vec![4u8; 64], vec![4], 1);
        assert_eq!(
            submit_reserved_pipeline_input(producer_guard, stale_sub),
            Publish::Stale
        );
        assert_eq!(pending1.load(Ordering::Acquire), 0);

        let drain2 = begin_drain_for(id2).expect("drain S2");
        drain2.finish("done_s2").expect("finish S2");
        drop(guard2);
        assert_eq!(pending2.load(Ordering::Acquire), 0);
        let parsed2 =
            crate::reader::read_capture_strict_bytes(&ctrl2.bytes()).expect("strict read S2");
        assert_eq!(parsed2.capture.pipeline_inputs.len(), 1);
        assert_eq!(parsed2.capture.pipeline_inputs[0].sample_index, 0);
    }

    #[test]
    fn drop_full_followed_by_success_commits_contiguous_sample_index_zero() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let cap = 8 * 1024u64;
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("contiguous_idx.veprof"),
            enabled_input_header("GPU-Contig", 3, cap),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare");
        let id = prep.session_id();
        let pending = prep.pending_input_bytes_counter();
        let rec_guard = prep.activate().expect("activate");

        let too_big = make_valid_submission("cs_p", "11112222", vec![0xAAu8; 16 * 1024], vec![1], 1);
        assert_eq!(record_pipeline_input_for(id, too_big), Publish::Full);
        assert_eq!(pending.load(Ordering::Acquire), 0);

        let shared_payload = vec![0x55u8; 128];
        for _ in 0..4 {
            let sub = make_valid_submission(
                "cs_p",
                "11112222",
                shared_payload.clone(),
                vec![1, 2],
                2,
            );
            assert_eq!(record_pipeline_input_for(id, sub), Publish::Accepted);
        }
        assert_eq!(
            record_input_drop_for(id, InputDropReason::StagingPoolFull),
            Publish::Accepted
        );
        assert_eq!(
            record_input_drop_for(id, InputDropReason::ReadbackFailed),
            Publish::Accepted
        );

        let drain = begin_drain_for(id).expect("drain");
        assert_eq!(drain.input_dropped_total(), 3);
        drain.finish("contig_done").expect("finish");
        drop(rec_guard);
        assert_eq!(pending.load(Ordering::Acquire), 0);

        let parsed = crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict read");
        assert_eq!(parsed.capture.pipeline_inputs.len(), 3);
        let indices: Vec<u32> = parsed
            .capture
            .pipeline_inputs
            .iter()
            .map(|s| s.sample_index)
            .collect();
        assert_eq!(indices, vec![0, 1, 2]);
        assert_eq!(parsed.capture.input_blobs.len(), 1);
        let footer = &parsed.capture.footers[0];
        assert_eq!(footer.input_samples_written, 3);
        assert_eq!(footer.input_blobs_written, 1);
        assert_eq!(footer.input_blobs_deduped, 2);
        assert_eq!(footer.input_bytes_written, 128);
        assert_eq!(footer.input_dropped_backlog, 1);
        assert_eq!(footer.input_dropped_staging_pool, 1);
        assert_eq!(footer.input_dropped_readback_failed, 1);
    }

    fn sample_indices_written_for_one_pipeline(config_cap: u32, submissions: usize) -> Vec<u32> {
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("sample_cap.veprof"),
            enabled_input_header("GPU-SampleCap", config_cap, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare");
        let id = prep.session_id();
        let rec_guard = prep.activate().expect("activate");
        for _ in 0..submissions {
            let sub = make_valid_submission("cs_p", "11112222", vec![0x55u8; 128], vec![1, 2], 2);
            assert_eq!(record_pipeline_input_for(id, sub), Publish::Accepted);
        }
        let drain = begin_drain_for(id).expect("drain");
        drain.finish("sample_cap_done").expect("finish");
        drop(rec_guard);
        let parsed = crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict read");
        parsed
            .capture
            .pipeline_inputs
            .iter()
            .map(|s| s.sample_index)
            .collect()
    }

    #[test]
    fn zero_max_samples_is_unbounded_and_round_trips_strict_reader() {
        let _guard = UnitTestGuard::acquire();
        let indices = sample_indices_written_for_one_pipeline(0, 7);
        assert_eq!(indices, vec![0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn nonzero_max_samples_is_a_hard_cap_without_clamp() {
        let _guard = UnitTestGuard::acquire();
        assert_eq!(sample_indices_written_for_one_pipeline(2, 5), vec![0, 1]);
        assert_eq!(sample_indices_written_for_one_pipeline(3, 5), vec![0, 1, 2]);
        assert_eq!(
            sample_indices_written_for_one_pipeline(5, 6),
            vec![0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn linearized_input_capture_hook_and_stale_submission() {
        let _guard = UnitTestGuard::acquire();
        INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        register_input_capture_hook(record_input_hook_event);

        let (_, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("hook_linear.veprof"),
            enabled_input_header("GPU-Hook", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare");
        let id = prep.session_id();
        let rec_guard = prep.activate().expect("activate");

        register_input_capture_hook(record_input_hook_event);

        let in_flight = try_reserve_pipeline_input_for(id, 1024).expect("reserve");
        let drain = begin_drain_for(id).expect("drain");

        let late = make_valid_submission("cs_late", "9999aaaa", vec![7u8; 32], vec![1], 1);
        assert_eq!(
            submit_reserved_pipeline_input(in_flight, late),
            Publish::Stale
        );
        drain.finish("hook_done").expect("finish");
        drop(rec_guard);

        let events = INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].session_id, 0);
        assert_eq!(events[1].session_id, id);
        assert!(events[1].generation > events[0].generation);
        assert_eq!(events[2].session_id, 0);
        assert!(events[2].generation > events[1].generation);
    }

    #[test]
    fn short_user_data_stage_round_trip_and_invalid_submission_rejection() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("short_ud.veprof"),
            enabled_input_header("GPU-ShortUD", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare");
        let id = prep.session_id();
        let pending = prep.pending_input_bytes_counter();
        let rec_guard = prep.activate().expect("activate");

        let valid_short = make_valid_submission("cs_short", "feedface", Vec::new(), vec![0x11, 0x22], 2);
        assert_eq!(record_pipeline_input_for(id, valid_short), Publish::Accepted);

        let bad_inline = make_valid_submission("cs_bad_ud", "feedface", Vec::new(), vec![0x11, 0x22], 8);
        assert_eq!(record_pipeline_input_for(id, bad_inline), Publish::Failed);

        let mut bad_hash = make_valid_submission("cs_bad_hash", "feedface", vec![1, 2, 3, 4], vec![1], 1);
        bad_hash.blobs[0].sha256[0] ^= 0xff;
        bad_hash.sample.bindings[0].blob_sha256[0] ^= 0xff;
        assert_eq!(record_pipeline_input_for(id, bad_hash), Publish::Failed);

        let mut bad_len = make_valid_submission("cs_bad_len", "feedface", vec![1, 2, 3, 4], vec![1], 1);
        bad_len.blobs[0].byte_len = 99;
        assert_eq!(record_pipeline_input_for(id, bad_len), Publish::Failed);

        let mut dangling_ref = make_valid_submission("cs_dangling", "feedface", vec![1, 2, 3, 4], vec![1], 1);
        dangling_ref.blobs.clear();
        assert_eq!(record_pipeline_input_for(id, dangling_ref), Publish::Accepted);

        let mut hollow = make_valid_submission("cs_hollow", "feedface", Vec::new(), Vec::new(), 0);
        hollow.sample.bindings.clear();
        assert_eq!(record_pipeline_input_for(id, hollow), Publish::Failed);

        let drain = begin_drain_for(id).expect("drain");
        drain.finish("short_ud_done").expect("finish");
        drop(rec_guard);
        assert_eq!(pending.load(Ordering::Acquire), 0);
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let parsed = crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict read");
        assert_eq!(parsed.capture.pipeline_inputs.len(), 1);
        assert!(parsed.capture.input_blobs.is_empty());
        assert_eq!(parsed.capture.pipeline_inputs[0].stages[0].user_data, vec![0x11, 0x22]);
        assert_eq!(parsed.capture.pipeline_inputs[0].stages[0].inline_dwords, 2);
        assert_eq!(parsed.capture.footers[0].input_dropped_readback_failed, 1);
    }

    #[test]
    fn global_backlog_ceiling_persists_across_rapid_restart_and_bounds_writer_tables() {
        let _guard = UnitTestGuard::acquire();
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let table_reserve = writer_input_table_reserve_bytes(MAX_HOST_INPUT_BACKLOG_BYTES);
        let eff_128m = effective_host_backlog_budget(MAX_HOST_INPUT_BACKLOG_BYTES);
        assert_eq!(eff_128m + table_reserve, MAX_HOST_INPUT_BACKLOG_BYTES);

        let (_ctrl1, sink1) = FakeSinkControl::new();
        let prep1 = prepare_sink(
            sink1,
            8192,
            PathBuf::from("global_s1.veprof"),
            enabled_input_header("GPU-G1", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare G1");
        let id1 = prep1.session_id();
        let g1_rec = prep1.activate().expect("activate G1");
        assert_eq!(global_host_input_backlog_bytes(), table_reserve as usize);

        let hold_bytes = 100 * 1024 * 1024u64;
        let surviving_guard =
            try_reserve_pipeline_input_for(id1, hold_bytes).expect("reserve 100 MiB on S1");
        assert_eq!(
            global_host_input_backlog_bytes(),
            (table_reserve + hold_bytes) as usize
        );

        let drain1 = begin_drain_for(id1).expect("drain G1");
        drain1.finish("g1_done").expect("finish G1");
        drop(g1_rec);
        assert_eq!(global_host_input_backlog_bytes(), hold_bytes as usize);

        let (_ctrl2, sink2) = FakeSinkControl::new();
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("global_s2.veprof"),
            enabled_input_header("GPU-G2", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare G2");
        let id2 = prep2.session_id();
        let g2_rec = prep2.activate().expect("activate G2");
        let remaining_global = eff_128m - hold_bytes;
        assert_eq!(
            global_host_input_backlog_bytes(),
            (table_reserve + hold_bytes) as usize
        );
        assert_eq!(
            try_reserve_pipeline_input_for(id2, remaining_global + 1).err(),
            Some(Publish::Full)
        );
        let guard2 =
            try_reserve_pipeline_input_for(id2, remaining_global).expect("remaining global fits");
        assert_eq!(
            global_host_input_backlog_bytes(),
            MAX_HOST_INPUT_BACKLOG_BYTES as usize
        );

        drop(surviving_guard);
        assert_eq!(
            global_host_input_backlog_bytes(),
            (table_reserve + remaining_global) as usize
        );
        let guard3 = try_reserve_pipeline_input_for(id2, hold_bytes)
            .expect("freed global budget now available");
        assert_eq!(
            global_host_input_backlog_bytes(),
            MAX_HOST_INPUT_BACKLOG_BYTES as usize
        );
        drop(guard2);
        drop(guard3);
        let drain2 = begin_drain_for(id2).expect("drain G2");
        drain2.finish("g2_done").expect("finish G2");
        drop(g2_rec);
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let (ctrl3, sink3) = FakeSinkControl::new();
        let small_cap = 8 * 1024u64;
        let prep3 = prepare_sink(
            sink3,
            8192,
            PathBuf::from("bounded_strings_and_guard.veprof"),
            enabled_input_header("GPU-Bound", 3, small_cap),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare bound");
        let id3 = prep3.session_id();
        let pending3 = prep3.pending_input_bytes_counter();
        let g3_rec = prep3.activate().expect("activate bound");

        let tiny_guard = try_reserve_pipeline_input_for(id3, 64).expect("tiny guard");
        let oversized_sub =
            make_valid_submission("cs_big", "11112222", vec![0x99u8; 20 * 1024], vec![1], 1);
        assert_eq!(
            submit_reserved_pipeline_input(tiny_guard, oversized_sub),
            Publish::Full
        );
        assert_eq!(pending3.load(Ordering::Acquire), 0);

        let ok1 = make_valid_submission("cs_ok", "aaaa1111", vec![1u8; 32], vec![1], 1);
        assert_eq!(record_pipeline_input_for(id3, ok1), Publish::Accepted);

        let mut too_many_str_bytes = make_valid_submission(
            &"x".repeat(600),
            "bbbb2222",
            vec![2u8; 32],
            vec![1],
            1,
        );
        too_many_str_bytes.sample.pipeline_id = 0x5555;
        assert_eq!(
            record_pipeline_input_for(id3, too_many_str_bytes),
            Publish::Accepted
        );

        let ok2 = make_valid_submission("cs_ok", "aaaa1111", vec![1u8; 32], vec![2], 1);
        assert_eq!(record_pipeline_input_for(id3, ok2), Publish::Accepted);

        let drain3 = begin_drain_for(id3).expect("drain bound");
        drain3.finish("bound_done").expect("finish bound");
        drop(g3_rec);
        assert_eq!(pending3.load(Ordering::Acquire), 0);
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let parsed = crate::reader::read_capture_strict_bytes(&ctrl3.bytes()).expect("strict read");
        assert_eq!(parsed.capture.pipeline_inputs.len(), 2);
        assert_eq!(parsed.capture.input_blobs.len(), 1);
        assert!(parsed.capture.footers[0].input_dropped_backlog >= 2);
        assert!(
            !parsed
                .capture
                .strings
                .iter()
                .any(|s| s.value.len() >= 600 || s.value == "bbbb2222")
        );
    }

    static PANIC_HOOK_CALLS: AtomicU64 = AtomicU64::new(0);

    fn always_panicking_input_hook(_state: &InputCaptureState) {
        PANIC_HOOK_CALLS.fetch_add(1, Ordering::AcqRel);
        panic!("simulated input hook panic");
    }

    #[test]
    fn input_capture_hook_suppresses_stale_gen_is_idempotent_and_panic_safe() {
        let _guard = UnitTestGuard::acquire();
        INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        register_input_capture_hook(record_input_hook_event);

        let (_, sink1) = FakeSinkControl::new();
        let prep1 = prepare_sink(
            sink1,
            8192,
            PathBuf::from("hook_order.veprof"),
            enabled_input_header("GPU-HookOrder", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare");
        let id1 = prep1.session_id();
        let g1 = prep1.activate().expect("activate");
        let drain1 = begin_drain_for(id1).expect("drain");
        drain1.finish("done").expect("finish");
        drop(g1);

        let before = INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(before.len(), 3);
        let active_snap = before[1].clone();
        let latest_snap = before[2].clone();
        assert!(latest_snap.generation > active_snap.generation);

        notify_input_capture_hook(&active_snap);
        notify_input_capture_hook(&latest_snap);
        register_input_capture_hook(record_input_hook_event);

        let after = INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(after.len(), 3);

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b_clone = Arc::clone(&barrier);
        let stale_for_thread = active_snap.clone();
        let racer = thread::spawn(move || {
            b_clone.wait();
            for _ in 0..32 {
                notify_input_capture_hook(&stale_for_thread);
                register_input_capture_hook(record_input_hook_event);
            }
        });
        barrier.wait();
        for i in 0..4u64 {
            let (_, sink_r) = FakeSinkControl::new();
            let prep_r = prepare_sink(
                sink_r,
                8192,
                PathBuf::from(format!("hook_race_{i}.veprof")),
                enabled_input_header("GPU-Race", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
                CHANNEL_CAPACITY,
                record_test_fault,
            )
            .expect("prepare race");
            let id_r = prep_r.session_id();
            let g_r = prep_r.activate().expect("activate race");
            let d_r = begin_drain_for(id_r).expect("drain race");
            d_r.finish("race_done").expect("finish race");
            drop(g_r);
        }
        racer.join().expect("join racer");
        let raced = INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert!(raced.len() >= 11);
        for pair in raced.windows(2) {
            assert!(
                pair[1].generation > pair[0].generation,
                "hook generations must be strictly increasing: {} -> {}",
                pair[0].generation,
                pair[1].generation
            );
        }

        PANIC_HOOK_CALLS.store(0, Ordering::Release);
        register_input_capture_hook(always_panicking_input_hook);
        assert!(PANIC_HOOK_CALLS.load(Ordering::Acquire) >= 1);

        let (ctrl_p, sink_p) = FakeSinkControl::new();
        let prep_p = prepare_sink(
            sink_p,
            8192,
            PathBuf::from("hook_panic.veprof"),
            enabled_input_header("GPU-HookPanic", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare under panicking hook");
        let id_p = prep_p.session_id();
        let guard_p = prep_p.activate().expect("activate survives panicking hook");
        assert_eq!(session_id(), id_p);
        assert_eq!(
            record_frame_for(id_p, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        let drain_p = begin_drain_for(id_p).expect("drain survives panicking hook");
        drain_p.finish("panic_hook_ok").expect("finish survives");
        drop(guard_p);
        assert_eq!(session_id(), 0);
        assert!(!STATE.is_poisoned());
        assert!(!HOOK_DELIVERY_LOCK.is_poisoned());
        let decoded = crate::reader::read_capture_strict_bytes(&ctrl_p.bytes()).expect("strict");
        assert_eq!(decoded.capture.frames.len(), 1);

        INPUT_HOOK_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        register_input_capture_hook(record_input_hook_event);
        let _ = verify_clean_next_start("after_panicking_hook", id_p);
    }

    #[test]
    fn writer_resolves_prior_committed_blobs_and_drops_atomically_when_dedup_full() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl1, sink1) = FakeSinkControl::new();
        let prep1 = prepare_sink(
            sink1,
            8192,
            PathBuf::from("reuse_blob.veprof"),
            enabled_input_header("GPU-Reuse", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare reuse");
        let id1 = prep1.session_id();
        let g1 = prep1.activate().expect("activate reuse");

        let payload = vec![0x42u8; 128];
        let sub1 = make_valid_submission("cs_reuse", "feed1234", payload.clone(), vec![1], 1);
        assert_eq!(record_pipeline_input_for(id1, sub1), Publish::Accepted);

        let mut sub2 = make_valid_submission("cs_reuse", "feed1234", payload, vec![2], 1);
        sub2.blobs.clear();
        assert_eq!(record_pipeline_input_for(id1, sub2), Publish::Accepted);

        let drain1 = begin_drain_for(id1).expect("drain reuse");
        drain1.finish("reuse_done").expect("finish reuse");
        drop(g1);

        let parsed1 = crate::reader::read_capture_strict_bytes(&ctrl1.bytes()).expect("strict reuse");
        assert_eq!(parsed1.capture.input_blobs.len(), 1);
        assert_eq!(parsed1.capture.pipeline_inputs.len(), 2);
        assert_eq!(parsed1.capture.pipeline_inputs[0].sample_index, 0);
        assert_eq!(parsed1.capture.pipeline_inputs[1].sample_index, 1);

        let (ctrl2, sink2) = FakeSinkControl::new();
        let cap_3_blobs = 4608u64;
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("dedup_full.veprof"),
            enabled_input_header("GPU-DedupFull", 3, cap_3_blobs),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare dedup full");
        let id2 = prep2.session_id();
        let g2 = prep2.activate().expect("activate dedup full");

        let mut s_a = make_valid_submission("", "h1", vec![1u8; 16], vec![1], 1);
        s_a.sample.pipeline_id = 10;
        let mut s_b = make_valid_submission("", "h1", vec![2u8; 16], vec![2], 1);
        s_b.sample.pipeline_id = 10;
        let mut s_c = make_valid_submission("", "h1", vec![3u8; 16], vec![3], 1);
        s_c.sample.pipeline_id = 10;
        assert_eq!(record_pipeline_input_for(id2, s_a), Publish::Accepted);
        assert_eq!(record_pipeline_input_for(id2, s_b), Publish::Accepted);
        assert_eq!(record_pipeline_input_for(id2, s_c), Publish::Accepted);

        let mut s_overflow = make_valid_submission("", "h1", vec![4u8; 16], vec![4], 1);
        s_overflow.sample.pipeline_id = 20;
        assert_eq!(record_pipeline_input_for(id2, s_overflow), Publish::Accepted);

        let mut s_overflow_2 = make_valid_submission("", "h1", vec![4u8; 16], vec![5], 1);
        s_overflow_2.sample.pipeline_id = 20;
        assert_eq!(
            record_pipeline_input_for(id2, s_overflow_2),
            Publish::Accepted
        );

        let mut s_reuse_when_full = make_valid_submission("", "h1", vec![1u8; 16], vec![6], 1);
        s_reuse_when_full.sample.pipeline_id = 20;
        s_reuse_when_full.blobs.clear();
        assert_eq!(
            record_pipeline_input_for(id2, s_reuse_when_full),
            Publish::Accepted
        );

        let drain2 = begin_drain_for(id2).expect("drain dedup full");
        drain2.finish("dedup_full_done").expect("finish dedup full");
        drop(g2);

        let parsed2 =
            crate::reader::read_capture_strict_bytes(&ctrl2.bytes()).expect("strict dedup full");
        assert_eq!(parsed2.capture.input_blobs.len(), 3);
        assert_eq!(parsed2.capture.pipeline_inputs.len(), 4);
        assert_eq!(parsed2.capture.pipeline_inputs[3].pipeline_id, 20);
        assert_eq!(parsed2.capture.pipeline_inputs[3].sample_index, 0);
        assert_eq!(parsed2.capture.footers[0].input_blobs_written, 3);
        assert_eq!(parsed2.capture.footers[0].input_dropped_backlog, 2);
        let uniq_hashes: HashSet<&[u8]> = parsed2
            .capture
            .input_blobs
            .iter()
            .map(|b| b.sha256.as_slice())
            .collect();
        assert_eq!(uniq_hashes.len(), 3);
    }

    #[test]
    fn writer_keys_quotas_and_sample_indices_strictly_by_pipeline_id() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("quota_by_pid.veprof"),
            enabled_input_header("GPU-PID", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare pid");
        let id = prep.session_id();
        let rec_guard = prep.activate().expect("activate pid");

        for i in 0..4u32 {
            let mut sub_a =
                make_valid_submission("shared_name", "same_hash", vec![1u8; 16], vec![i], 1);
            sub_a.sample.pipeline_id = 0x1001;
            assert_eq!(record_pipeline_input_for(id, sub_a), Publish::Accepted);

            let mut sub_b =
                make_valid_submission("shared_name", "same_hash", vec![1u8; 16], vec![i + 10], 1);
            sub_b.sample.pipeline_id = 0x2002;
            assert_eq!(record_pipeline_input_for(id, sub_b), Publish::Accepted);
        }

        let changing_labels = [
            ("name_0", "hash_0"),
            ("name_1", "hash_1"),
            ("name_2", "hash_2"),
            ("name_3", "hash_3"),
        ];
        for (i, (pname, shash)) in changing_labels.iter().enumerate() {
            let mut sub_c =
                make_valid_submission(pname, shash, vec![2u8; 16], vec![i as u32], 1);
            sub_c.sample.pipeline_id = 0x3003;
            assert_eq!(record_pipeline_input_for(id, sub_c), Publish::Accepted);
        }

        let drain = begin_drain_for(id).expect("drain pid");
        drain.finish("pid_done").expect("finish pid");
        drop(rec_guard);

        let parsed = crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict pid");
        let by_pid = |pid: u64| -> Vec<u32> {
            parsed
                .capture
                .pipeline_inputs
                .iter()
                .filter(|s| s.pipeline_id == pid)
                .map(|s| s.sample_index)
                .collect()
        };
        assert_eq!(by_pid(0x1001), vec![0, 1, 2]);
        assert_eq!(by_pid(0x2002), vec![0, 1, 2]);
        assert_eq!(by_pid(0x3003), vec![0, 1, 2]);
        assert_eq!(parsed.capture.pipeline_inputs.len(), 9);
    }

    #[test]
    fn writer_fault_latches_and_refunds_before_blocking_writer_drop() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            64,
            PathBuf::from("fault_before_drop.veprof"),
            enabled_input_header("GPU-F167", 3, 64 * 1024),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare F167");
        let id = prep.session_id();
        let pending = prep.pending_input_bytes_counter();
        let base_writes = ctrl.write_calls();
        let fail_call = base_writes + 1;
        let drop_call = base_writes + 2;
        ctrl.gate_write(fail_call);
        ctrl.fail_on_write(fail_call, io::ErrorKind::StorageFull, "write 1 boom");
        ctrl.gate_write(drop_call);
        let rec_guard = prep.activate().expect("activate F167");

        assert_eq!(
            record_frame_for(id, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        ctrl.wait_until_gate_blocked(fail_call);

        let s1 = make_valid_submission("cs_f1", "1111aaaa", vec![0xAAu8; 512], vec![1], 1);
        let s2 = make_valid_submission("cs_f2", "2222bbbb", vec![0xBBu8; 512], vec![2], 1);
        assert_eq!(record_pipeline_input_for(id, s1), Publish::Accepted);
        assert_eq!(record_pipeline_input_for(id, s2), Publish::Accepted);
        assert!(pending.load(Ordering::Acquire) > 1024);

        ctrl.release_gate(fail_call);
        ctrl.wait_until_gate_blocked(drop_call);

        let fault = wait_for_fault(id);
        assert_eq!(fault.kind, io::ErrorKind::StorageFull);
        assert_eq!(pending.load(Ordering::Acquire), 0);
        assert_eq!(global_host_input_backlog_bytes(), 0);
        let after_fault = make_valid_submission("cs_f3", "3333cccc", vec![0xCCu8; 64], vec![3], 1);
        assert_eq!(record_pipeline_input_for(id, after_fault), Publish::Failed);
        assert_eq!(
            try_reserve_pipeline_input_for(id, 64).err(),
            Some(Publish::Failed)
        );

        ctrl.release_gate(drop_call);
        let drain = begin_drain_for(id).expect("drain F167");
        let err = drain.finish("f167_stop").expect_err("surfaces StorageFull");
        assert_eq!(err.kind, io::ErrorKind::StorageFull);
        drop(rec_guard);
        assert_eq!(pending.load(Ordering::Acquire), 0);
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let (ctrl_fin, sink_fin) = FakeSinkControl::new();
        let prep_fin = prepare_sink(
            sink_fin,
            8192,
            PathBuf::from("fault_final_before_drop.veprof"),
            enabled_input_header("GPU-F167-Fin", 3, 64 * 1024),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare F167 finalization");
        let id_fin = prep_fin.session_id();
        let fin_base_writes = ctrl_fin.write_calls();
        let fin_fail_call = fin_base_writes + 2;
        let fin_drop_call = fin_base_writes + 3;
        ctrl_fin.gate_write(fin_fail_call);
        ctrl_fin.fail_on_write(fin_fail_call, io::ErrorKind::StorageFull, "final flush boom");
        ctrl_fin.gate_write(fin_drop_call);
        let rec_guard_fin = prep_fin.activate().expect("activate F167 finalization");
        assert!(global_host_input_backlog_bytes() > 0);
        let drain_fin = begin_drain_for(id_fin).expect("drain F167 finalization");
        let fin_handle = thread::spawn(move || drain_fin.finish("f167_final_stop"));
        ctrl_fin.wait_until_gate_blocked(fin_fail_call);
        ctrl_fin.release_gate(fin_fail_call);
        ctrl_fin.wait_until_gate_blocked(fin_drop_call);

        let fault_fin = wait_for_fault(id_fin);
        assert_eq!(fault_fin.kind, io::ErrorKind::StorageFull);
        assert_eq!(
            last_error().as_ref().map(|e| e.kind),
            Some(io::ErrorKind::StorageFull)
        );
        assert_eq!(global_host_input_backlog_bytes(), 0);
        ctrl_fin.release_gate(fin_drop_call);
        let fin_err = fin_handle
            .join()
            .expect("join finalization thread")
            .expect_err("finalization surfaces StorageFull");
        assert_eq!(fin_err.kind, io::ErrorKind::StorageFull);
        drop(rec_guard_fin);
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let (ctrl_rx, sink_rx) = FakeSinkControl::new();
        let mut raw_writer =
            CaptureWriter::new(BufWriter::with_capacity(8192, TrackedWrite::new(sink_rx)))
                .expect("raw writer");
        raw_writer
            .write(CaptureField::Header(enabled_input_header(
                "GPU-F167-Rx",
                3,
                64 * 1024,
            )))
            .expect("raw header");
        let rx_base_writes = ctrl_rx.write_calls();
        let rx_fail_call = rx_base_writes + 2;
        let rx_drop_call = rx_base_writes + 3;
        ctrl_rx.gate_write(rx_fail_call);
        ctrl_rx.fail_on_write(rx_fail_call, io::ErrorKind::StorageFull, "rx final boom");
        ctrl_rx.gate_write(rx_drop_call);

        let rx_session_id = 1_000_000_001u64;
        let cfg_rx = enabled_input_header("GPU-F167-Rx", 3, 64 * 1024).pipeline_inputs;
        let (shared_rx_inner, table_reserve_rx) = SessionShared::new(
            rx_session_id,
            PathBuf::from("fault_final_rx.veprof"),
            record_test_fault,
            cfg_rx,
        );
        let shared_rx = Arc::new(shared_rx_inner);
        let queued_sub = make_valid_submission("cs_rx", "9999eeee", vec![0x5Au8; 512], vec![9], 1);
        let queued_input = pre_encode_submission(queued_sub).expect("pre_encode queued");
        let charge_rx = queued_input_exact_bytes(&queued_input);
        assert!(try_charge_both(
            &shared_rx.pending_input_bytes,
            shared_rx.effective_host_backlog_bytes,
            charge_rx,
        ));
        let charge_guard = InputBacklogGuard {
            session_id: rx_session_id,
            counter: Arc::clone(&shared_rx.pending_input_bytes),
            bytes: charge_rx,
        };
        let (tx_rx, rx_rx) = mpsc::sync_channel(4);
        tx_rx
            .send(Record::Finish {
                reason: "f167_rx_stop".to_owned(),
                end_unix_ms: 1,
                dropped_messages: 0,
            })
            .expect("send finish");
        tx_rx
            .send(Record::PipelineInputs(vec![ChargedInput { input: queued_input, _charge: charge_guard }]))
            .expect("send queued input behind finish");
        drop(tx_rx);
        assert_eq!(shared_rx.pending_input_bytes.load(Ordering::Acquire), charge_rx);

        let shared_rx_worker = Arc::clone(&shared_rx);
        let rx_handle =
            thread::spawn(move || run_writer(raw_writer, rx_rx, shared_rx_worker, table_reserve_rx));
        ctrl_rx.wait_until_gate_blocked(rx_fail_call);
        ctrl_rx.release_gate(rx_fail_call);
        ctrl_rx.wait_until_gate_blocked(rx_drop_call);

        let fault_rx = wait_for_fault(rx_session_id);
        assert_eq!(fault_rx.kind, io::ErrorKind::StorageFull);
        assert!(shared_rx.fault_latched.load(Ordering::Acquire));
        assert_eq!(shared_rx.pending_input_bytes.load(Ordering::Acquire), 0);
        assert_eq!(global_host_input_backlog_bytes(), 0);
        ctrl_rx.release_gate(rx_drop_call);
        let rx_err = rx_handle
            .join()
            .expect("join rx writer")
            .expect_err("rx writer surfaces StorageFull");
        assert_eq!(rx_err.kind, io::ErrorKind::StorageFull);
        assert_eq!(global_host_input_backlog_bytes(), 0);
    }

    #[test]
    fn samples_handed_over_together_are_all_written_or_none() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let header = enabled_input_header("GPU-Pair", 2, MAX_HOST_INPUT_BACKLOG_BYTES);
        let prep = prepare_sink(sink, 8192, PathBuf::from("together.veprof"), header, CHANNEL_CAPACITY, record_test_fault).expect("prepare");
        let id = prep.session_id();
        let pending = prep.pending_input_bytes_counter();
        let rec_guard = prep.activate().expect("activate");
        let sample = |pipeline: u64, tag: u8| {
            let mut s = make_valid_submission("ms", "h", vec![tag; 8], vec![1], 1);
            (s.sample.pipeline_id, s.sample.frame_index) = (pipeline, u64::from(tag));
            s
        };
        let send = |all: Vec<PipelineInputSubmission>| {
            let reserve = |s: PipelineInputSubmission| (try_reserve_pipeline_input_for(id, exact_submission_charge_bytes(&s)).expect("room"), s);
            submit_reserved_pipeline_inputs(all.into_iter().map(reserve).collect())
        };
        assert_eq!(send(vec![sample(1, 1), sample(2, 2)]), Publish::Accepted);
        // Refused at once: the second has too many stages.
        let mut misshapen = sample(2, 4);
        misshapen.sample.stages = vec![misshapen.sample.stages[0].clone(); DEFAULT_MAX_STAGES_PER_SAMPLE + 1];
        misshapen.stage_shader_hashes = vec!["h".to_owned(); DEFAULT_MAX_STAGES_PER_SAMPLE + 1];
        assert_eq!(send(vec![sample(1, 3), misshapen]), Publish::Failed);
        // Refused by the writer: pipeline 2 has its two samples after the next one.
        assert_eq!(send(vec![sample(2, 5)]), Publish::Accepted);
        assert_eq!(send(vec![sample(1, 6), sample(2, 7)]), Publish::Accepted);
        assert_eq!(send(vec![sample(1, 8)]), Publish::Accepted);

        begin_drain_for(id).expect("drain").finish("done").expect("finish");
        drop(rec_guard);
        assert_eq!(pending.load(Ordering::Acquire), 0);
        let read = crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict read");
        let written: Vec<_> = read.capture.pipeline_inputs.iter().map(|s| (s.frame_index, s.pipeline_id, s.sample_index)).collect();
        assert_eq!(written, [(1, 1, 0), (2, 2, 0), (5, 2, 1), (8, 1, 1)]);
    }

    #[test]
    fn recorder_enforces_shared_strict_reader_shape_limits() {
        let _guard = UnitTestGuard::acquire();
        let (_ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("shape_limits.veprof"),
            enabled_input_header("GPU-Shape", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare shape");
        let id = prep.session_id();
        let pending = prep.pending_input_bytes_counter();
        let rec_guard = prep.activate().expect("activate shape");

        let mut too_many_stages = make_valid_submission("cs_s", "h", Vec::new(), vec![1], 1);
        let stage_tpl = too_many_stages.sample.stages[0].clone();
        too_many_stages.sample.stages = vec![stage_tpl; DEFAULT_MAX_STAGES_PER_SAMPLE + 1];
        too_many_stages.stage_shader_hashes = vec!["h".to_owned(); DEFAULT_MAX_STAGES_PER_SAMPLE + 1];
        assert_eq!(record_pipeline_input_for(id, too_many_stages), Publish::Failed);

        let mut too_many_bindings = make_valid_submission("cs_b", "h", Vec::new(), vec![1], 1);
        let binding_tpl = too_many_bindings.sample.bindings[0].clone();
        too_many_bindings.sample.bindings = vec![binding_tpl; DEFAULT_MAX_BINDINGS_PER_SAMPLE + 1];
        assert_eq!(
            record_pipeline_input_for(id, too_many_bindings),
            Publish::Failed
        );

        let mut too_many_unsup = make_valid_submission("cs_u", "h", Vec::new(), vec![1], 1);
        let unsup_tpl = v1::UnsupportedBinding {
            stage: v1::ShaderStageKind::Compute as i32,
            source: v1::BindingSourceKind::TableSrv as i32,
            root_slot: 0,
            table_slot_offset: 0,
            reason: v1::UnsupportedBindingReason::UnresolvedBacking as i32,
            title_gpu_va: 0,
            requested_bytes: 0,
            dxgi_format: 0,
            sample_count: 0,
            detail_id: 0,
        };
        too_many_unsup.sample.unsupported_bindings =
            vec![unsup_tpl; DEFAULT_MAX_UNSUPPORTED_PER_SAMPLE + 1];
        too_many_unsup.unsupported_details =
            vec![String::new(); DEFAULT_MAX_UNSUPPORTED_PER_SAMPLE + 1];
        assert_eq!(record_pipeline_input_for(id, too_many_unsup), Publish::Failed);

        let mut too_many_ud = make_valid_submission("cs_ud", "h", Vec::new(), vec![1], 1);
        too_many_ud.sample.stages[0].user_data = vec![0u32; DEFAULT_MAX_USER_DATA_DWORDS_PER_STAGE + 1];
        assert_eq!(record_pipeline_input_for(id, too_many_ud), Publish::Failed);

        let mut too_many_args = make_valid_submission("cs_da", "h", Vec::new(), vec![1], 1);
        too_many_args.sample.dispatch_args = vec![1u32; DEFAULT_MAX_DISPATCH_ARGS_PER_SAMPLE + 1];
        assert_eq!(record_pipeline_input_for(id, too_many_args), Publish::Failed);

        let mut too_many_samplers = make_valid_submission("cs_sw", "h", Vec::new(), vec![1], 1);
        too_many_samplers.sample.bindings[0].sampler_words =
            vec![1u32; DEFAULT_MAX_SAMPLER_WORDS_PER_BINDING + 1];
        assert_eq!(
            record_pipeline_input_for(id, too_many_samplers),
            Publish::Failed
        );

        let mut valid_ext = make_valid_submission("cs_ext", "h", vec![1, 2, 3, 4], vec![1], 1);
        valid_ext.sample.depth_bounds = vec![0.1, 0.9];
        valid_ext.sample.bindings[0].buffer_stride = 64;
        valid_ext.sample.bindings[0].plane_slice = 1;
        valid_ext.sample.bindings[0].resource_mip_levels = 5;
        valid_ext.sample.bindings.push(v1::BoundResourceInput {
            stage: v1::ShaderStageKind::Compute as i32,
            source: v1::BindingSourceKind::SamplerHeap as i32,
            resource_kind: v1::ResourceKind::Sampler as i32,
            root_slot: 0,
            table_slot_offset: 7,
            sampler_words: vec![0x11, 0x22, 0x33, 0x44],
            ..Default::default()
        });
        assert!(validate_submission_shape(&valid_ext).is_ok());
        let queued_ext = pre_encode_submission(valid_ext.clone()).expect("pre_encode valid_ext");
        let decoded_tail = v1::PipelineInputSample::decode(&*queued_ext.tail_wire).expect("decode tail");
        assert_eq!(decoded_tail.depth_bounds, vec![0.1, 0.9]);

        for bad_bounds in [vec![0.5], vec![0.1, 0.5, 0.9], vec![f32::NAN, 1.0], vec![0.0, f32::INFINITY]] {
            let mut bad = valid_ext.clone();
            bad.sample.depth_bounds = bad_bounds;
            assert!(validate_submission_shape(&bad).is_err());
        }
        let mut bad_slot = valid_ext.clone();
        bad_slot.sample.bindings[1].root_slot = 1;
        assert!(validate_submission_shape(&bad_slot).is_err());
        let mut bad_rk = valid_ext.clone();
        bad_rk.sample.bindings[1].resource_kind = v1::ResourceKind::Buffer as i32;
        assert!(validate_submission_shape(&bad_rk).is_err());
        let mut empty_sw = valid_ext.clone();
        empty_sw.sample.bindings[1].sampler_words.clear();
        assert!(validate_submission_shape(&empty_sw).is_err());
        let mut nonzero_len = valid_ext.clone();
        nonzero_len.sample.bindings[1].byte_len = 4;
        nonzero_len.sample.bindings[1].blob_sha256 = nonzero_len.blobs[0].sha256.clone();
        assert!(validate_submission_shape(&nonzero_len).is_err());

        assert_eq!(pending.load(Ordering::Acquire), 0);
        let drain = begin_drain_for(id).expect("drain shape");
        drain.finish("shape_done").expect("finish shape");
        drop(rec_guard);
        assert_eq!(global_host_input_backlog_bytes(), 0);
    }

    #[test]
    fn bounded_channel_full_returns_publish_full_and_refunds_guard_below_byte_cap() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("chan_full.veprof"),
            enabled_input_header("GPU-ChanFull", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            2,
            record_test_fault,
        )
        .expect("prepare chan full");
        let id = prep.session_id();
        let pending = prep.pending_input_bytes_counter();
        let init_writes = ctrl.write_calls();
        ctrl.block_on_write(init_writes + 1);
        let rec_guard = prep.activate().expect("activate chan full");

        assert_eq!(
            record_frame_for(id, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        ctrl.wait_until_blocked();

        let s1 = make_valid_submission("cs_ch", "11112222", vec![0x11u8; 64], vec![1], 1);
        let s2 = make_valid_submission("cs_ch", "11112222", vec![0x22u8; 64], vec![2], 1);
        assert_eq!(record_pipeline_input_for(id, s1), Publish::Accepted);
        assert_eq!(record_pipeline_input_for(id, s2), Publish::Accepted);
        let pending_before = pending.load(Ordering::Acquire);
        let global_before = global_host_input_backlog_bytes();
        assert!(pending_before > 128 && pending_before < 8192);

        let s3 = make_valid_submission("cs_ch", "11112222", vec![0x33u8; 64], vec![3], 1);
        let charge3 = exact_submission_charge_bytes(&s3);
        let g3 = try_reserve_pipeline_input_for(id, charge3)
            .expect("reservation succeeds well below 128 MiB cap");
        assert_eq!(submit_reserved_pipeline_input(g3, s3), Publish::Full);
        assert_eq!(pending.load(Ordering::Acquire), pending_before);
        assert_eq!(global_host_input_backlog_bytes(), global_before);

        let s4 = make_valid_submission("cs_ch", "11112222", vec![0x44u8; 64], vec![4], 1);
        assert_eq!(record_pipeline_input_for(id, s4), Publish::Full);
        assert_eq!(pending.load(Ordering::Acquire), pending_before);
        assert_eq!(global_host_input_backlog_bytes(), global_before);

        ctrl.release();
        let deadline = Instant::now() + Duration::from_secs(5);
        while pending.load(Ordering::Acquire) != 0 {
            assert!(
                Instant::now() < deadline,
                "writer should drain queued samples after unblock; pending={}",
                pending.load(Ordering::Acquire)
            );
            thread::yield_now();
        }
        let s5 = make_valid_submission("cs_ch", "11112222", vec![0x55u8; 64], vec![5], 1);
        assert_eq!(record_pipeline_input_for(id, s5), Publish::Accepted);

        let drain = begin_drain_for(id).expect("drain chan full");
        drain.finish("chan_full_done").expect("finish chan full");
        drop(rec_guard);
        assert_eq!(pending.load(Ordering::Acquire), 0);
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let parsed =
            crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict chan full");
        assert_eq!(parsed.capture.pipeline_inputs.len(), 3);
        assert_eq!(parsed.capture.pipeline_inputs[0].sample_index, 0);
        assert_eq!(parsed.capture.pipeline_inputs[1].sample_index, 1);
        assert_eq!(parsed.capture.pipeline_inputs[2].sample_index, 2);
        assert_eq!(parsed.capture.pipeline_inputs[2].stages[0].user_data, vec![5]);
        assert_eq!(parsed.capture.footers[0].input_dropped_backlog, 2);
        assert_eq!(parsed.capture.footers[0].input_samples_written, 3);
    }

    #[test]
    fn writer_tables_preallocate_within_budget_and_interner_charges_dual_copy_strings() {
        let _guard = UnitTestGuard::acquire();
        assert_eq!(global_host_input_backlog_bytes(), 0);

        for cap in [0u64, 1536, 4608, 8 * 1024, 64 * 1024, MAX_HOST_INPUT_BACKLOG_BYTES] {
            let (dedup_budget, quota_budget, _) = writer_table_budgets(cap);
            let cfg = if cap == 0 {
                None
            } else {
                enabled_input_header("GPU-Prealloc", 3, cap).pipeline_inputs
            };
            let (shared, reserve) = SessionShared::new(
                42,
                PathBuf::from("prealloc.veprof"),
                record_test_fault,
                cfg,
            );
            let (mut blobs_tbl, mut quota_tbl) = preallocate_writer_input_tables(&shared);
            let init_blobs_cap = blobs_tbl.capacity();
            let init_quota_cap = quota_tbl.capacity();
            assert!(init_blobs_cap >= shared.dedup_table_max_entries);
            assert!(init_quota_cap >= shared.quota_table_max_entries);
            assert!(
                hashmap_prealloc_bytes(
                    shared.dedup_table_max_entries,
                    std::mem::size_of::<([u8; 32], u64)>(),
                ) <= dedup_budget
            );
            assert!(
                hashmap_prealloc_bytes(
                    shared.quota_table_max_entries,
                    std::mem::size_of::<(u64, u32)>(),
                ) <= quota_budget
            );
            if cap == 0 {
                assert_eq!(init_blobs_cap, 0);
                assert_eq!(init_quota_cap, 0);
            } else if cap == 1536 {
                assert_eq!(shared.dedup_table_max_entries, 0);
                assert_eq!(init_blobs_cap, 0);
            } else if cap <= 64 * 1024 {
                for i in 0..shared.dedup_table_max_entries {
                    let mut h = [0u8; 32];
                    h[..8].copy_from_slice(&(i as u64).to_le_bytes());
                    blobs_tbl.insert(h, i as u64);
                }
                for i in 0..shared.quota_table_max_entries {
                    quota_tbl.insert(i as u64 + 1, 1);
                }
                assert_eq!(blobs_tbl.capacity(), init_blobs_cap);
                assert_eq!(quota_tbl.capacity(), init_quota_cap);
            }
            drop(reserve);
        }
        assert_eq!(global_host_input_backlog_bytes(), 0);

        let dual_str = "s".repeat(200);
        let sub_dual = make_valid_submission("", &dual_str, Vec::new(), vec![1], 1);
        let queued_dual = pre_encode_submission(sub_dual.clone()).expect("pre_encode dual");
        let interner = Interner::new();
        let charged = count_new_input_string_bytes(&interner, &queued_dual);
        assert_eq!(charged, input_string_dual_copy_bytes(200));
        assert!(charged > 512, "dual-copy charge {charged} must exceed 512B budget");

        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("dual_copy_str.veprof"),
            enabled_input_header("GPU-DualStr", 3, 8 * 1024),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare dual str");
        let id = prep.session_id();
        let rec_guard = prep.activate().expect("activate dual str");
        assert_eq!(record_pipeline_input_for(id, sub_dual), Publish::Accepted);
        let fits_dual = make_valid_submission("", &"k".repeat(100), Vec::new(), vec![2], 1);
        assert_eq!(record_pipeline_input_for(id, fits_dual), Publish::Accepted);
        let drain = begin_drain_for(id).expect("drain dual str");
        drain.finish("dual_str_done").expect("finish dual str");
        drop(rec_guard);

        let parsed =
            crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict dual str");
        assert_eq!(parsed.capture.pipeline_inputs.len(), 1);
        assert_eq!(parsed.capture.pipeline_inputs[0].sample_index, 0);
        assert_eq!(parsed.capture.footers[0].input_dropped_backlog, 1);
        assert!(!parsed.capture.strings.iter().any(|s| s.value.len() >= 200));
        assert!(parsed.capture.strings.iter().any(|s| s.value.len() == 100));
    }

    static REENTRANT_LOG: Mutex<Vec<(&'static str, u64, u64)>> = Mutex::new(Vec::new());
    static REENTRANT_DRAIN: Mutex<Option<Drain>> = Mutex::new(None);
    static REENTRANT_TRIGGERED: AtomicBool = AtomicBool::new(false);
    static REENTRANT_PANIC_TRIGGERED: AtomicBool = AtomicBool::new(false);

    fn reentrant_replacement_hook(state: &InputCaptureState) {
        REENTRANT_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(("replacement", state.generation, state.session_id));
    }

    fn reentrant_initial_hook(state: &InputCaptureState) {
        REENTRANT_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(("initial", state.generation, state.session_id));
        if state.session_id != 0 && !REENTRANT_TRIGGERED.swap(true, Ordering::AcqRel) {
            register_input_capture_hook(reentrant_replacement_hook);
            let drain = begin_drain_for(state.session_id);
            *REENTRANT_DRAIN.lock().unwrap_or_else(|e| e.into_inner()) = drain;
        }
    }

    fn reentrant_panicking_hook(state: &InputCaptureState) {
        REENTRANT_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(("panicking", state.generation, state.session_id));
        if state.session_id != 0 && !REENTRANT_PANIC_TRIGGERED.swap(true, Ordering::AcqRel) {
            register_input_capture_hook(reentrant_replacement_hook);
            let drain = begin_drain_for(state.session_id);
            *REENTRANT_DRAIN.lock().unwrap_or_else(|e| e.into_inner()) = drain;
            panic!("reentrant hook panic after queuing transitions");
        }
    }

    #[test]
    fn reentrant_input_capture_hook_registers_replacement_and_drains_without_deadlock() {
        let _guard = UnitTestGuard::acquire();
        REENTRANT_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        *REENTRANT_DRAIN.lock().unwrap_or_else(|e| e.into_inner()) = None;
        REENTRANT_TRIGGERED.store(false, Ordering::Release);
        REENTRANT_PANIC_TRIGGERED.store(false, Ordering::Release);

        register_input_capture_hook(reentrant_initial_hook);
        let (_, sink1) = FakeSinkControl::new();
        let prep1 = prepare_sink(
            sink1,
            8192,
            PathBuf::from("reentrant_hook_1.veprof"),
            enabled_input_header("GPU-Reent1", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare reentrant 1");
        let id1 = prep1.session_id();
        let guard1 = prep1.activate().expect("activate reentrant 1");
        assert_eq!(session_id(), 0);
        let drain1 = REENTRANT_DRAIN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .expect("reentrant begin_drain_for returned drain");
        drain1.finish("reentrant_stop_1").expect("finish reentrant 1");
        drop(guard1);

        let log1 = REENTRANT_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(log1.len(), 4, "expected ordered reentrant sequence: {log1:?}");
        let g0 = log1[0].1;
        assert_eq!(log1[0], ("initial", g0, 0));
        assert_eq!(log1[1], ("initial", g0 + 1, id1));
        assert_eq!(log1[2], ("replacement", g0 + 1, id1));
        assert_eq!(log1[3], ("replacement", g0 + 2, 0));
        assert!(!STATE.is_poisoned());
        assert!(!HOOK_DELIVERY_LOCK.is_poisoned());

        REENTRANT_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        register_input_capture_hook(reentrant_panicking_hook);
        let (_, sink2) = FakeSinkControl::new();
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("reentrant_hook_2.veprof"),
            enabled_input_header("GPU-Reent2", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare reentrant 2");
        let id2 = prep2.session_id();
        let guard2 = prep2.activate().expect("activate reentrant 2");
        assert_eq!(session_id(), 0);
        let drain2 = REENTRANT_DRAIN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .expect("reentrant panic hook drained session");
        drain2.finish("reentrant_stop_2").expect("finish reentrant 2");
        drop(guard2);

        let log2 = REENTRANT_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(log2.len(), 4, "drainer must continue after hook panic: {log2:?}");
        let gp0 = log2[0].1;
        assert_eq!(log2[0], ("panicking", gp0, 0));
        assert_eq!(log2[1], ("panicking", gp0 + 1, id2));
        assert_eq!(log2[2], ("replacement", gp0 + 1, id2));
        assert_eq!(log2[3], ("replacement", gp0 + 2, 0));
        assert!(!STATE.is_poisoned());
        assert!(!HOOK_DELIVERY_LOCK.is_poisoned());
        let _ = verify_clean_next_start("after_reentrant_hook", id2);
    }

    #[test]
    fn writer_missing_blob_ref_accounts_drop_writes_zero_bytes_and_preserves_sample_index() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("missing_blob_ref.veprof"),
            enabled_input_header("GPU-MissingBlob", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prepare missing blob");
        let id = prep.session_id();
        let base_flushes = ctrl.flush_calls();
        let rec_guard = prep.activate().expect("activate missing blob");

        let mut missing_ref = make_valid_submission(
            "cs_missing_only",
            "deadbeef7777",
            vec![0x11u8; 64],
            vec![1],
            1,
        );
        missing_ref.sample.pipeline_id = 0x7777;
        let sibling_blob = v1::PipelineInputBlob::from_bytes(vec![0x22u8; 32]);
        missing_ref.blobs = vec![sibling_blob];
        assert_eq!(record_pipeline_input_for(id, missing_ref), Publish::Accepted);

        assert_eq!(
            record_frame_for(id, sample_frame(1, 16_000)),
            Publish::Accepted
        );
        ctrl.wait_for_flushes(base_flushes + 1);
        assert_eq!(
            ctrl.flush_calls(),
            base_flushes + 1,
            "rejected missing-blob sample must emit zero partial flushes"
        );

        let mut valid_next = make_valid_submission(
            "cs_valid_after_missing",
            "cafebabe8888",
            vec![0x33u8; 48],
            vec![42],
            1,
        );
        valid_next.sample.pipeline_id = 0x7777;
        assert_eq!(record_pipeline_input_for(id, valid_next), Publish::Accepted);

        let drain = begin_drain_for(id).expect("drain missing blob");
        let deadline = Instant::now() + Duration::from_secs(5);
        while drain.input_dropped_total() < 1 {
            assert!(Instant::now() < deadline, "timed out waiting for drop count");
            thread::yield_now();
        }
        assert_eq!(drain.input_dropped_total(), 1);
        drain.finish("missing_blob_done").expect("finish missing blob");
        drop(rec_guard);

        let parsed =
            crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("strict missing blob");
        assert_eq!(parsed.capture.pipeline_inputs.len(), 1);
        assert_eq!(parsed.capture.pipeline_inputs[0].pipeline_id, 0x7777);
        assert_eq!(parsed.capture.pipeline_inputs[0].sample_index, 0);
        assert_eq!(parsed.capture.input_blobs.len(), 1);
        assert_eq!(parsed.capture.input_blobs[0].data, vec![0x33u8; 48]);
        assert!(
            !parsed
                .capture
                .strings
                .iter()
                .any(|s| s.value == "cs_missing_only" || s.value == "deadbeef7777")
        );
        let footer = &parsed.capture.footers[0];
        assert_eq!(footer.input_dropped_readback_failed, 1);
        assert_eq!(footer.dropped_messages, 0);
        assert_eq!(footer.input_samples_written, 1);
        assert_eq!(footer.input_blobs_written, 1);
        assert_eq!(footer.input_bytes_written, 48);
    }

    #[test]
    fn replacement_hook_never_receives_pre_registration_transitions() {
        static ENTERED_OLD: AtomicBool = AtomicBool::new(false);
        static RELEASE_OLD: AtomicBool = AtomicBool::new(false);
        static NEW_GENS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

        fn old_hook(_state: &InputCaptureState) {
            ENTERED_OLD.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !RELEASE_OLD.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline, "timed out waiting for release");
                thread::yield_now();
            }
        }

        fn new_hook(state: &InputCaptureState) {
            NEW_GENS.lock().unwrap().push(state.generation);
        }

        let _guard = UnitTestGuard::acquire();
        ENTERED_OLD.store(false, Ordering::Release);
        RELEASE_OLD.store(false, Ordering::Release);
        NEW_GENS.lock().unwrap().clear();
        clear_input_capture_hook();

        let reg_old = thread::spawn(|| register_input_capture_hook(old_hook));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ENTERED_OLD.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "old hook did not start");
            thread::yield_now();
        }

        let (_ctrl1, sink1) = FakeSinkControl::new();
        let prep1 = prepare_sink(
            sink1,
            8192,
            PathBuf::from("rep_hook_1.veprof"),
            enabled_input_header("GPU-Rep1", 2, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prep1");
        let id1 = prep1.session_id();
        let g1 = prep1.activate().expect("activate 1");
        let d1 = begin_drain_for(id1).expect("drain 1");
        d1.finish("stop1").expect("finish 1");
        drop(g1);

        let (_ctrl2, sink2) = FakeSinkControl::new();
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("rep_hook_2.veprof"),
            enabled_input_header("GPU-Rep2", 2, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prep2");
        let id2 = prep2.session_id();
        let g2 = prep2.activate().expect("activate 2");
        let min_gen = {
            let state = lock_state();
            snapshot_input_state(&state).generation
        };
        register_input_capture_hook(new_hook);
        RELEASE_OLD.store(true, Ordering::Release);
        reg_old.join().expect("old hook thread joined");

        let d2 = begin_drain_for(id2).expect("drain 2");
        d2.finish("stop2").expect("finish 2");
        drop(g2);
        clear_input_capture_hook();

        let seen = NEW_GENS.lock().unwrap().clone();
        assert!(!seen.is_empty(), "replacement hook must receive its registration snapshot");
        assert_eq!(seen[0], min_gen, "first notification must be registration snapshot, got {seen:?}");
        assert!(seen.iter().all(|&g| g >= min_gen), "stale pre-registration gen leaked: {seen:?}");
    }

    #[test]
    fn replacement_hook_linearizes_against_concurrent_activate_and_drain_publication() {
        static OLD_EVENTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
        static NEW_EVENTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

        fn old_hook(state: &InputCaptureState) {
            OLD_EVENTS
                .lock()
                .unwrap()
                .push((state.generation, state.session_id));
        }

        fn new_hook(state: &InputCaptureState) {
            NEW_EVENTS
                .lock()
                .unwrap()
                .push((state.generation, state.session_id));
        }

        let _guard = UnitTestGuard::acquire();
        OLD_EVENTS.lock().unwrap().clear();
        NEW_EVENTS.lock().unwrap().clear();
        clear_input_capture_hook();

        register_input_capture_hook(old_hook);

        let reg_paused = Arc::new(std::sync::Barrier::new(2));
        let reg_resume = Arc::new(std::sync::Barrier::new(2));
        let rp = Arc::clone(&reg_paused);
        let rr = Arc::clone(&reg_resume);
        *POST_STATE_REGISTER_TEST_HOOK.lock().unwrap() = Some(Box::new(move || {
            rp.wait();
            rr.wait();
        }));
        let reg_thread = thread::spawn(|| register_input_capture_hook(new_hook));
        reg_paused.wait();

        let (_ctrl1, sink1) = FakeSinkControl::new();
        let prep1 = prepare_sink(
            sink1,
            8192,
            PathBuf::from("lin_hook_1.veprof"),
            enabled_input_header("GPU-Lin1", 2, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prep lin1");
        let id1 = prep1.session_id();
        let g1 = prep1.activate().expect("activate lin1");
        let d1 = begin_drain_for(id1).expect("drain lin1");
        d1.finish("lin_stop_1").expect("finish lin1");
        drop(g1);

        reg_resume.wait();
        reg_thread.join().expect("reg thread joined");

        let seen_a = NEW_EVENTS.lock().unwrap().clone();
        assert!(
            seen_a.iter().any(|&(_, sid)| sid == id1) && seen_a.last().is_some_and(|&(_, sid)| sid == 0),
            "new hook must observe activation id1={id1} and final stopped state, got {seen_a:?}"
        );
        assert!(
            seen_a.windows(2).all(|w| w[1].0 > w[0].0),
            "generations must be strictly monotonic: {seen_a:?}"
        );

        NEW_EVENTS.lock().unwrap().clear();
        register_input_capture_hook(old_hook);

        let tx_paused = Arc::new(std::sync::Barrier::new(2));
        let tx_resume = Arc::new(std::sync::Barrier::new(2));
        let tp = Arc::clone(&tx_paused);
        let tr = Arc::clone(&tx_resume);
        *POST_STATE_TRANSITION_TEST_HOOK.lock().unwrap() = Some(Box::new(move || {
            tp.wait();
            tr.wait();
        }));
        let (_ctrl2, sink2) = FakeSinkControl::new();
        let prep2 = prepare_sink(
            sink2,
            8192,
            PathBuf::from("lin_hook_2.veprof"),
            enabled_input_header("GPU-Lin2", 2, MAX_HOST_INPUT_BACKLOG_BYTES),
            CHANNEL_CAPACITY,
            record_test_fault,
        )
        .expect("prep lin2");
        let id2 = prep2.session_id();
        let act_thread = thread::spawn(move || prep2.activate().expect("activate lin2"));
        tx_paused.wait();

        register_input_capture_hook(new_hook);
        tx_resume.wait();
        let g2 = act_thread.join().expect("act thread joined");
        let d2 = begin_drain_for(id2).expect("drain lin2");
        d2.finish("lin_stop_2").expect("finish lin2");
        drop(g2);
        clear_input_capture_hook();

        let seen_b = NEW_EVENTS.lock().unwrap().clone();
        assert_eq!(
            seen_b.first().map(|&(_, sid)| sid),
            Some(id2),
            "replacement hook must immediately observe active id2={id2} when racing activate, got {seen_b:?}"
        );
        assert_eq!(
            seen_b.last().map(|&(_, sid)| sid),
            Some(0),
            "replacement hook must observe final stopped state, got {seen_b:?}"
        );
        assert!(
            seen_b.windows(2).all(|w| w[1].0 > w[0].0),
            "generations must stay strictly monotonic without duplicates: {seen_b:?}"
        );
    }

    #[test]
    fn drop_handle_reports_exact_post_join_disjoint_telemetry_and_input_drops() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("disjoint_drops.veprof"),
            enabled_input_header("GPU-Disjoint", 3, MAX_HOST_INPUT_BACKLOG_BYTES),
            1,
            record_test_fault,
        )
        .expect("prepare disjoint drops capture");
        let id = prep.session_id();
        ctrl.block_on_write(3);
        let rec_guard = prep.activate().expect("activate disjoint drops");

        assert_eq!(record_frame_for(id, sample_frame(1, 16_000)), Publish::Accepted);
        ctrl.wait_until_blocked();

        let mut missing_ref = make_valid_submission(
            "cs_late_writer_drop",
            "deadbeef9999",
            vec![0x11u8; 64],
            vec![1],
            1,
        );
        missing_ref.sample.pipeline_id = 0x9999;
        missing_ref.blobs = vec![v1::PipelineInputBlob::from_bytes(vec![0x22u8; 32])];
        assert_eq!(record_pipeline_input_for(id, missing_ref), Publish::Accepted);

        assert_eq!(record_frame_for(id, sample_frame(2, 16_000)), Publish::Full);
        assert_eq!(record_frame_for(id, sample_frame(3, 16_000)), Publish::Full);
        assert_eq!(
            record_input_drop_for(id, InputDropReason::PassCapExceeded),
            Publish::Accepted
        );
        assert_eq!(
            record_input_drop_for(id, InputDropReason::PassCapExceeded),
            Publish::Accepted
        );
        assert_eq!(
            record_input_drop_for(id, InputDropReason::StagingPoolFull),
            Publish::Accepted
        );

        let drain = begin_drain_for(id).expect("drain disjoint drops");
        let handle = drain.drop_handle();
        assert_eq!(handle.telemetry_dropped(), 2);
        assert_eq!(handle.input_dropped_total(), 3);
        assert_eq!(handle.total_dropped(), 5);

        ctrl.release();
        drain.finish("disjoint_done").expect("finish disjoint drops");
        drop(rec_guard);

        assert_eq!(handle.telemetry_dropped(), 2);
        assert_eq!(handle.input_dropped_total(), 4);
        assert_eq!(handle.total_dropped(), 6);

        let parsed =
            crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("decode disjoint drops");
        let footer = &parsed.capture.footers[0];
        assert_eq!(footer.dropped_messages, 2);
        assert_eq!(footer.input_dropped_pass_cap, 2);
        assert_eq!(footer.input_dropped_staging_pool, 1);
        assert_eq!(footer.input_dropped_readback_failed, 1);
        let footer_input_drops = footer.input_dropped_backlog
            + footer.input_dropped_staging_pool
            + footer.input_dropped_pass_cap
            + footer.input_dropped_flight_failed
            + footer.input_dropped_readback_failed;
        assert_eq!(footer_input_drops, handle.input_dropped_total());
        assert_eq!(footer.dropped_messages + footer_input_drops, handle.total_dropped());
    }

    #[test]
    fn cpu_profile_drop_under_pressure_reaches_the_footer_and_queued_window_survives() {
        let _guard = UnitTestGuard::acquire();
        let (ctrl, sink) = FakeSinkControl::new();
        let prep = prepare_sink(
            sink,
            8192,
            PathBuf::from("cpu_profile_pressure.veprof"),
            sample_header("GPU-CpuProfile"),
            1,
            record_test_fault,
        )
        .expect("prepare cpu profile capture");
        let id = prep.session_id();
        ctrl.block_on_write(3);
        let rec_guard = prep.activate().expect("activate cpu profile capture");
        assert_eq!(record_frame_for(id, sample_frame(1, 16_000)), Publish::Accepted);
        ctrl.wait_until_blocked();

        let window = |start_ns| CpuProfileWindow {
            start_ns,
            rows: vec![crate::cpu_profile::CpuProfileRow {
                thread: "main".to_owned(),
                module: "vesuvite".to_owned(),
                symbol: "present".to_owned(),
                samples: 3,
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(record_cpu_profile_for(id, window(1)), Publish::Accepted);
        assert_eq!(record_cpu_profile_for(id, window(2)), Publish::Full);

        let drain = begin_drain_for(id).expect("drain cpu profile capture");
        assert_eq!(record_cpu_profile_for(id, window(3)), Publish::Stale);
        assert_eq!(drain.drop_handle().telemetry_dropped(), 1);
        ctrl.release();
        drain.finish("cpu_profile_done").expect("finish cpu profile capture");
        drop(rec_guard);

        audit_wire_order(&ctrl.bytes());
        let read =
            crate::reader::read_capture_strict_bytes(&ctrl.bytes()).expect("decode cpu profile");
        assert_eq!(read.capture.footers[0].dropped_messages, 1);
        assert_eq!(read.capture.cpu_profile.len(), 1);
        assert_eq!(read.capture.cpu_profile[0].start_ns, 1);
    }
}
