use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::OsStr;
use std::fmt::{self, Write as _};
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, Once};

pub const PARITY_ENV_VAR: &str = "VSV_PARITY_CHECK";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(usize)]
pub enum Validator {
    Replacement = 0,
    View = 1,
    Heap = 2,
    Indirect = 3,
    Linkage = 4,
    Pso = 5,
    Sampler = 6,
    War = 7,
    Tlas = 8,
}

pub const ALL_VALIDATORS: [Validator; 9] = [
    Validator::Replacement,
    Validator::View,
    Validator::Heap,
    Validator::Indirect,
    Validator::Linkage,
    Validator::Pso,
    Validator::Sampler,
    Validator::War,
    Validator::Tlas,
];

impl Validator {
    pub const COUNT: usize = ALL_VALIDATORS.len();

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn key(self) -> &'static str {
        match self {
            Self::Replacement => "replacement",
            Self::View => "view",
            Self::Heap => "heap",
            Self::Indirect => "indirect",
            Self::Linkage => "linkage",
            Self::Pso => "pso",
            Self::Sampler => "sampler",
            Self::War => "war",
            Self::Tlas => "tlas",
        }
    }

    pub const fn subsystem(self) -> &'static str {
        match self {
            Self::Replacement => "parity.replacement",
            Self::View => "parity.view",
            Self::Heap => "parity.heap",
            Self::Indirect => "parity.indirect",
            Self::Linkage => "parity.linkage",
            Self::Pso => "parity.pso",
            Self::Sampler => "parity.sampler",
            Self::War => "parity.war",
            Self::Tlas => "parity.tlas",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "replacement" => Some(Self::Replacement),
            "view" => Some(Self::View),
            "heap" => Some(Self::Heap),
            "indirect" => Some(Self::Indirect),
            "linkage" => Some(Self::Linkage),
            "pso" => Some(Self::Pso),
            "sampler" => Some(Self::Sampler),
            "war" => Some(Self::War),
            "tlas" => Some(Self::Tlas),
            _ => None,
        }
    }

    pub fn from_subsystem(subsystem: &str) -> Option<Self> {
        subsystem.strip_prefix("parity.").and_then(Self::from_key)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Coverage<T> {
    Observed(T),
    Incomplete(IncompleteReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IncompleteReason {
    DynamicIndexing,
    AmbiguousProvenance,
    UnreadableInput,
    GpuProducedInput,
    HistoryEvicted,
    UnresolvedDependency,
    StandaloneReplacement,
    UnprovableWrite,
    RevisedBeforeRetire,
    UnsupportedPath,
    MalformedSpirv,
}

impl IncompleteReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DynamicIndexing => "dynamic_indexing",
            Self::AmbiguousProvenance => "ambiguous_provenance",
            Self::UnreadableInput => "unreadable_input",
            Self::GpuProducedInput => "gpu_produced_input",
            Self::HistoryEvicted => "history_evicted",
            Self::UnresolvedDependency => "unresolved_dependency",
            Self::StandaloneReplacement => "standalone_replacement",
            Self::UnprovableWrite => "unprovable_write",
            Self::RevisedBeforeRetire => "revised_before_retire",
            Self::UnsupportedPath => "unsupported_path",
            Self::MalformedSpirv => "malformed_spirv",
        }
    }
}

impl fmt::Display for IncompleteReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowStatus {
    Unseen,
    Clean,
    Incomplete,
    Fault,
}

impl RowStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unseen => "unseen",
            Self::Clean => "clean",
            Self::Incomplete => "incomplete",
            Self::Fault => "fault",
        }
    }
}

impl fmt::Display for RowStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

pub const fn classify_row_status(witness: u64, fault: u64, incomplete: u64) -> RowStatus {
    if fault > 0 {
        RowStatus::Fault
    } else if incomplete > 0 {
        RowStatus::Incomplete
    } else if witness > 0 {
        RowStatus::Clean
    } else {
        RowStatus::Unseen
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParityRow {
    pub validator: &'static str,
    pub witness: u64,
    pub fault: u64,
    pub incomplete: u64,
    pub status: RowStatus,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityReport {
    pub rows: Vec<ParityRow>,
    pub shutdown_incomplete: bool,
    pub shutdown_note: Option<String>,
}

fn is_witness_counter(name: &str) -> bool {
    name == "witness" || name.starts_with("witness_") || name.starts_with("witness.")
}

fn is_incomplete_counter(name: &str) -> bool {
    name == "incomplete" || name.starts_with("incomplete_") || name.starts_with("incomplete.")
}

pub fn build_report(
    entries: &[(String, String, u64)],
    shutdown_incomplete: bool,
    shutdown_note: Option<String>,
) -> ParityReport {
    let mut witnesses = [0u64; Validator::COUNT];
    let mut faults = [0u64; Validator::COUNT];
    let mut incompletes = [0u64; Validator::COUNT];

    for (subsystem, name, count) in entries {
        let Some(v) = Validator::from_subsystem(subsystem) else {
            continue;
        };
        let idx = v.index();
        if is_witness_counter(name) {
            witnesses[idx] = witnesses[idx].saturating_add(*count);
        } else if is_incomplete_counter(name) {
            incompletes[idx] = incompletes[idx].saturating_add(*count);
        } else {
            faults[idx] = faults[idx].saturating_add(*count);
        }
    }

    let rows = ALL_VALIDATORS
        .iter()
        .map(|&v| {
            let idx = v.index();
            let witness = witnesses[idx];
            let fault = faults[idx];
            let incomplete = incompletes[idx];
            ParityRow {
                validator: v.key(),
                witness,
                fault,
                incomplete,
                status: classify_row_status(witness, fault, incomplete),
            }
        })
        .collect();

    ParityReport {
        rows,
        shutdown_incomplete,
        shutdown_note,
    }
}

impl ParityReport {
    pub fn row(&self, v: Validator) -> Option<&ParityRow> {
        self.rows.get(v.index())
    }

    pub fn has_faults(&self) -> bool {
        self.rows.iter().any(|r| r.status == RowStatus::Fault)
    }

    pub fn format_summary(&self) -> String {
        let w_val = self
            .rows
            .iter()
            .map(|r| r.validator.len())
            .fold("validator".len(), usize::max);
        let w_status = self
            .rows
            .iter()
            .map(|r| r.status.label().len())
            .fold("status".len(), usize::max);
        let w_wit = self
            .rows
            .iter()
            .map(|r| r.witness.to_string().len())
            .fold("witness".len(), usize::max);
        let w_flt = self
            .rows
            .iter()
            .map(|r| r.fault.to_string().len())
            .fold("fault".len(), usize::max);
        let w_inc = self
            .rows
            .iter()
            .map(|r| r.incomplete.to_string().len())
            .fold("incomplete".len(), usize::max);

        let mut out = String::new();
        let _ = writeln!(
            out,
            "{:w_val$}  {:w_status$}  {:>w_wit$}  {:>w_flt$}  {:>w_inc$}",
            "validator", "status", "witness", "fault", "incomplete"
        );
        for r in &self.rows {
            let _ = writeln!(
                out,
                "{:w_val$}  {:w_status$}  {:>w_wit$}  {:>w_flt$}  {:>w_inc$}",
                r.validator,
                r.status.label(),
                r.witness,
                r.fault,
                r.incomplete
            );
        }
        if self.shutdown_incomplete {
            match self.shutdown_note.as_deref() {
                Some(note) if !note.is_empty() => {
                    let _ = writeln!(out, "shutdown: incomplete ({note})");
                }
                _ => {
                    let _ = writeln!(out, "shutdown: incomplete");
                }
            }
        } else if let Some(note) = self.shutdown_note.as_deref().filter(|s| !s.is_empty()) {
            let _ = writeln!(out, "shutdown: complete ({note})");
        }
        out
    }
}

pub trait ParitySink {
    fn record_witness(&self, v: Validator);
    fn record_fault(&self, v: Validator, code: &'static str, detail: &str);
    fn record_fault_quiet(&self, v: Validator, code: &'static str, detail: &str) {
        self.record_fault(v, code, detail);
    }
    fn record_incomplete(&self, v: Validator, reason: IncompleteReason, detail: &str);
}

#[derive(Debug, Default)]
struct TestSinkInner {
    witnesses: [u64; Validator::COUNT],
    faults: Vec<(Validator, &'static str, String)>,
    incompletes: Vec<(Validator, IncompleteReason, String)>,
}

#[derive(Debug, Default)]
pub struct TestSink {
    inner: Mutex<TestSinkInner>,
}

impl TestSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn witness(&self, v: Validator) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .witnesses[v.index()]
    }

    pub fn fault_count(&self, v: Validator) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .faults
            .iter()
            .filter(|(kind, _, _)| *kind == v)
            .count() as u64
    }

    pub fn incomplete_count(&self, v: Validator) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .incompletes
            .iter()
            .filter(|(kind, _, _)| *kind == v)
            .count() as u64
    }

    pub fn faults(&self, v: Validator) -> Vec<(&'static str, String)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .faults
            .iter()
            .filter(|(kind, _, _)| *kind == v)
            .map(|(_, code, detail)| (*code, detail.clone()))
            .collect()
    }

    pub fn incompletes(&self, v: Validator) -> Vec<(IncompleteReason, String)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .incompletes
            .iter()
            .filter(|(kind, _, _)| *kind == v)
            .map(|(_, reason, detail)| (*reason, detail.clone()))
            .collect()
    }

    pub fn report(&self) -> ParityReport {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let rows = ALL_VALIDATORS
            .iter()
            .map(|&v| {
                let witness = g.witnesses[v.index()];
                let fault = g.faults.iter().filter(|(k, _, _)| *k == v).count() as u64;
                let incomplete = g.incompletes.iter().filter(|(k, _, _)| *k == v).count() as u64;
                ParityRow {
                    validator: v.key(),
                    witness,
                    fault,
                    incomplete,
                    status: classify_row_status(witness, fault, incomplete),
                }
            })
            .collect();
        ParityReport {
            rows,
            shutdown_incomplete: false,
            shutdown_note: None,
        }
    }

    pub fn clear(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.witnesses = [0; Validator::COUNT];
        g.faults.clear();
        g.incompletes.clear();
    }
}

impl ParitySink for TestSink {
    fn record_witness(&self, v: Validator) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.witnesses[v.index()] = g.witnesses[v.index()].saturating_add(1);
    }

    fn record_fault(&self, v: Validator, code: &'static str, detail: &str) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.faults.push((v, code, detail.to_owned()));
    }

    fn record_incomplete(&self, v: Validator, reason: IncompleteReason, detail: &str) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.incompletes.push((v, reason, detail.to_owned()));
    }
}

const GATE_UNINIT: u8 = 0;
const GATE_OFF: u8 = 1;
const GATE_ON: u8 = 2;

pub fn parse_env_switch(value: Option<&OsStr>) -> bool {
    let Some(v) = value else {
        return false;
    };
    matches!(
        v.to_string_lossy().trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes"
    )
}

#[cfg(test)]
thread_local! {
    static THREAD_GATE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub struct ThreadOverrideGuard {
    prev: Option<bool>,
    _not_send: PhantomData<*const ()>,
}

#[cfg(test)]
impl ThreadOverrideGuard {
    pub fn set(enabled: bool) -> Self {
        let prev = THREAD_GATE_OVERRIDE.with(|cell| cell.replace(Some(enabled)));
        Self {
            prev,
            _not_send: PhantomData,
        }
    }
}

#[cfg(test)]
impl Drop for ThreadOverrideGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        let _ = THREAD_GATE_OVERRIDE.try_with(|cell| cell.set(prev));
    }
}

pub struct ParityGate {
    state: AtomicU8,
    init: Once,
    env_var: &'static str,
}

impl ParityGate {
    pub const fn new() -> Self {
        Self::with_env(PARITY_ENV_VAR)
    }

    pub const fn with_env(env_var: &'static str) -> Self {
        Self {
            state: AtomicU8::new(GATE_UNINIT),
            init: Once::new(),
            env_var,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.is_enabled_with_init(|| {})
    }

    #[inline]
    pub fn is_enabled_with_init(&self, register_local: impl FnOnce()) -> bool {
        #[cfg(test)]
        if let Some(forced) = THREAD_GATE_OVERRIDE.with(|cell| cell.get()) {
            if forced {
                register_local();
            }
            return forced;
        }
        match self.state.load(Ordering::Relaxed) {
            GATE_OFF => false,
            GATE_ON => {
                fence(Ordering::Acquire);
                true
            }
            _ => self.init_cold(register_local),
        }
    }

    #[cold]
    fn init_cold(&self, register_local: impl FnOnce()) -> bool {
        let mut reg = Some(register_local);
        self.init.call_once(|| {
            let enabled = parse_env_switch(std::env::var_os(self.env_var).as_deref());
            if enabled {
                if let Some(f) = reg.take() {
                    f();
                }
                // Release pairs with fast-path Acquire fence so registrations are visible before enabled.
                self.state.store(GATE_ON, Ordering::Release);
            } else {
                self.state.store(GATE_OFF, Ordering::Release);
            }
        });
        self.state.load(Ordering::Acquire) == GATE_ON
    }

    #[inline]
    pub fn run_if_enabled<F: FnOnce()>(&self, register_local: impl FnOnce(), f: F) {
        if self.is_enabled_with_init(register_local) {
            f();
        }
    }
}

impl Default for ParityGate {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_GATE: ParityGate = ParityGate::new();

#[inline]
pub fn global_parity_enabled() -> bool {
    GLOBAL_GATE.is_enabled()
}

const DRAINING_BIT: usize = 1usize << (usize::BITS - 1);

thread_local! {
    static TLS_LEASE_DEPTHS: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

fn tls_lease_inc(tracker_addr: usize) {
    let _ = TLS_LEASE_DEPTHS.try_with(|cell| {
        let mut depths = cell.borrow_mut();
        if let Some((_, depth)) = depths.iter_mut().find(|(addr, _)| *addr == tracker_addr) {
            *depth += 1;
        } else {
            depths.push((tracker_addr, 1));
        }
    });
}

fn tls_lease_dec(tracker_addr: usize) {
    let _ = TLS_LEASE_DEPTHS.try_with(|cell| {
        let mut depths = cell.borrow_mut();
        if let Some(pos) = depths.iter().position(|(addr, _)| *addr == tracker_addr) {
            if depths[pos].1 <= 1 {
                depths.swap_remove(pos);
            } else {
                depths[pos].1 -= 1;
            }
        }
    });
}

fn tls_lease_held(tracker_addr: usize) -> bool {
    TLS_LEASE_DEPTHS
        .try_with(|cell| {
            cell.borrow()
                .iter()
                .any(|(addr, depth)| *addr == tracker_addr && *depth > 0)
        })
        .unwrap_or(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrainOutcome {
    Drained,
    ReentrantSameThread,
}

pub struct LeaseTracker {
    state: AtomicUsize,
    drain_lock: Mutex<()>,
    drain_cv: Condvar,
}

pub type ParityLifecycle = LeaseTracker;

pub struct ParityLease<'a> {
    tracker: &'a LeaseTracker,
    _not_send: PhantomData<*const ()>,
}

impl LeaseTracker {
    pub const fn new() -> Self {
        Self {
            state: AtomicUsize::new(0),
            drain_lock: Mutex::new(()),
            drain_cv: Condvar::new(),
        }
    }

    fn tracker_key(&self) -> usize {
        ptr::from_ref(self) as usize
    }

    pub fn current_thread_holds_lease(&self) -> bool {
        tls_lease_held(self.tracker_key())
    }

    pub fn is_draining(&self) -> bool {
        (self.state.load(Ordering::Acquire) & DRAINING_BIT) != 0
    }

    pub fn active_count(&self) -> usize {
        self.state.load(Ordering::Acquire) & !DRAINING_BIT
    }

    pub fn try_acquire(&self) -> Option<ParityLease<'_>> {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & DRAINING_BIT) != 0 {
                return None;
            }
            let next = cur.checked_add(1)?;
            if (next & DRAINING_BIT) != 0 {
                return None;
            }
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        tls_lease_inc(self.tracker_key());
        Some(ParityLease {
            tracker: self,
            _not_send: PhantomData,
        })
    }

    pub fn begin_drain(&self) -> DrainOutcome {
        if self.current_thread_holds_lease() {
            return DrainOutcome::ReentrantSameThread;
        }
        let mut guard = self.drain_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Setting DRAINING_BIT under drain_lock prevents missed wakeups from concurrent lease drops.
        let mut cur = self.state.fetch_or(DRAINING_BIT, Ordering::AcqRel) | DRAINING_BIT;
        while (cur & !DRAINING_BIT) != 0 {
            guard = self
                .drain_cv
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
            cur = self.state.load(Ordering::Acquire);
        }
        DrainOutcome::Drained
    }
}

impl Default for LeaseTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ParityLease<'_> {
    fn drop(&mut self) {
        tls_lease_dec(self.tracker.tracker_key());
        let prev = self.tracker.state.fetch_sub(1, Ordering::AcqRel);
        if prev == (DRAINING_BIT | 1) {
            let _guard = self
                .tracker
                .drain_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.tracker.drain_cv.notify_all();
        }
    }
}

static GLOBAL_LEASES: LeaseTracker = LeaseTracker::new();

pub fn global_leases() -> &'static LeaseTracker {
    &GLOBAL_LEASES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CreationPath {
    Monolithic,
    MonolithicRestore,
    GraphicsLibraries,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LinkCaps {
    pub maintenance4: bool,
    pub independent_interpolation: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostTableSlotOrigin {
    pub logical_heap_id: u64,
    pub logical_slot: u32,
    pub physical_binding: u32,
    pub physical_element: u32,
    pub is_sampler: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParityBackendFinalize {
    pub incomplete: bool,
    pub note: Option<String>,
}

pub mod spv {
    pub const MAGIC: u32 = 0x0723_0203;

    pub mod exec_model {
        pub const VERTEX: u32 = 0;
        pub const TESSELLATION_CONTROL: u32 = 1;
        pub const TESSELLATION_EVALUATION: u32 = 2;
        pub const GEOMETRY: u32 = 3;
        pub const FRAGMENT: u32 = 4;
        pub const GL_COMPUTE: u32 = 5;
        pub const TASK_NV: u32 = 5267;
        pub const MESH_NV: u32 = 5268;
        pub const TASK_EXT: u32 = 5364;
        pub const MESH_EXT: u32 = 5365;
    }

    pub mod storage {
        pub const UNIFORM_CONSTANT: u32 = 0;
        pub const INPUT: u32 = 1;
        pub const UNIFORM: u32 = 2;
        pub const OUTPUT: u32 = 3;
        pub const WORKGROUP: u32 = 4;
        pub const PRIVATE: u32 = 6;
        pub const FUNCTION: u32 = 7;
        pub const PUSH_CONSTANT: u32 = 9;
        pub const STORAGE_BUFFER: u32 = 12;
        pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    }

    pub mod dec {
        pub const BLOCK: u32 = 2;
        pub const BUFFER_BLOCK: u32 = 3;
        pub const ROW_MAJOR: u32 = 4;
        pub const COL_MAJOR: u32 = 5;
        pub const ARRAY_STRIDE: u32 = 6;
        pub const MATRIX_STRIDE: u32 = 7;
        pub const BUILTIN: u32 = 11;
        pub const NO_PERSPECTIVE: u32 = 13;
        pub const FLAT: u32 = 14;
        pub const CENTROID: u32 = 16;
        pub const SAMPLE: u32 = 17;
        pub const NON_WRITABLE: u32 = 24;
        pub const NON_READABLE: u32 = 25;
        pub const LOCATION: u32 = 30;
        pub const COMPONENT: u32 = 31;
        pub const INDEX: u32 = 32;
        pub const BINDING: u32 = 33;
        pub const DESCRIPTOR_SET: u32 = 34;
        pub const OFFSET: u32 = 35;
        pub const PER_PRIMITIVE_EXT: u32 = 5271;
        pub const PER_VERTEX_KHR: u32 = 5285;
        pub const NON_UNIFORM: u32 = 5300;
    }

    pub mod builtin {
        pub const POSITION: u32 = 0;
        pub const PRIMITIVE_ID: u32 = 7;
        pub const WORKGROUP_SIZE: u32 = 25;
    }

    pub mod cap {
        pub const IMAGE_CUBE_ARRAY: u32 = 34;
        pub const IMAGE_BUFFER: u32 = 47;
        pub const STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
        pub const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
        pub const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    }

    pub mod dim {
        pub const DIM_1D: u32 = 0;
        pub const DIM_2D: u32 = 1;
        pub const DIM_3D: u32 = 2;
        pub const CUBE: u32 = 3;
        pub const RECT: u32 = 4;
        pub const BUFFER: u32 = 5;
        pub const SUBPASS_DATA: u32 = 6;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumericClass {
    Float,
    Sint,
    Uint,
}

pub const fn spirv_image_format_to_vk_format(spirv_fmt: u32) -> Option<u32> {
    match spirv_fmt {
        1 => Some(109),
        2 => Some(97),
        3 => Some(100),
        4 => Some(37),
        5 => Some(38),
        6 => Some(103),
        7 => Some(83),
        8 => Some(122),
        9 => Some(76),
        10 => Some(91),
        11 => Some(64),
        12 => Some(77),
        13 => Some(16),
        14 => Some(70),
        15 => Some(9),
        16 => Some(92),
        17 => Some(78),
        18 => Some(17),
        19 => Some(71),
        20 => Some(10),
        21 => Some(108),
        22 => Some(96),
        23 => Some(42),
        24 => Some(99),
        25 => Some(102),
        26 => Some(82),
        27 => Some(21),
        28 => Some(75),
        29 => Some(14),
        30 => Some(107),
        31 => Some(95),
        32 => Some(41),
        33 => Some(98),
        34 => Some(68),
        35 => Some(101),
        36 => Some(81),
        37 => Some(20),
        38 => Some(74),
        39 => Some(13),
        40 => Some(110),
        41 => Some(111),
        _ => None,
    }
}

pub const fn vk_format_numeric_class(vk_format: u32, aspect_stencil: bool) -> Option<NumericClass> {
    match vk_format {
        1..=12
        | 15..=19
        | 22..=26
        | 29..=33
        | 36..=40
        | 43..=47
        | 50..=54
        | 57..=61
        | 64..=67
        | 70..=73
        | 76..=80
        | 83..=87
        | 90..=94
        | 97
        | 100
        | 103
        | 106
        | 109
        | 112
        | 115
        | 118
        | 121..=123
        | 131..=184
        | 1_000_156_000..=1_000_156_033
        | 1_000_330_000..=1_000_330_003
        | 1_000_340_000..=1_000_340_001
        | 1_000_470_001 => Some(NumericClass::Float),
        13 | 20 | 27 | 34 | 41 | 48 | 55 | 62 | 68 | 74 | 81 | 88 | 95 | 98 | 101 | 104 | 107
        | 110 | 113 | 116 | 119 | 127 => Some(NumericClass::Uint),
        14 | 21 | 28 | 35 | 42 | 49 | 56 | 63 | 69 | 75 | 82 | 89 | 96 | 99 | 102 | 105 | 108
        | 111 | 114 | 117 | 120 => Some(NumericClass::Sint),
        124..=126 => {
            if aspect_stencil {
                None
            } else {
                Some(NumericClass::Float)
            }
        }
        128..=130 => {
            if aspect_stencil {
                Some(NumericClass::Uint)
            } else {
                Some(NumericClass::Float)
            }
        }
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpirvReflectError {
    TooShort {
        words: usize,
    },
    UnalignedBytes {
        bytes: usize,
    },
    BadMagic(u32),
    ZeroWordCount {
        word_index: usize,
    },
    TruncatedInstruction {
        word_index: usize,
        word_count: usize,
        total_words: usize,
    },
    EntryPointNotFound {
        execution_model: u32,
        entry_name: Option<String>,
    },
    MalformedOperand {
        word_index: usize,
        opcode: u16,
        detail: &'static str,
    },
    TypeCycle {
        type_id: u32,
    },
    RecursionLimit {
        depth: usize,
    },
}

impl fmt::Display for SpirvReflectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { words } => write!(f, "SPIR-V stream too short ({words} words)"),
            Self::UnalignedBytes { bytes } => {
                write!(f, "SPIR-V byte length {bytes} is not a multiple of 4")
            }
            Self::BadMagic(magic) => write!(f, "invalid SPIR-V magic {magic:#010x}"),
            Self::ZeroWordCount { word_index } => {
                write!(f, "SPIR-V instruction at word {word_index} has word_count 0")
            }
            Self::TruncatedInstruction {
                word_index,
                word_count,
                total_words,
            } => write!(
                f,
                "SPIR-V instruction at word {word_index} claims {word_count} words beyond {total_words}"
            ),
            Self::EntryPointNotFound {
                execution_model,
                entry_name,
            } => write!(
                f,
                "SPIR-V entry point not found for model {execution_model} (name={entry_name:?})"
            ),
            Self::MalformedOperand {
                word_index,
                opcode,
                detail,
            } => write!(
                f,
                "malformed SPIR-V opcode {opcode} at word {word_index}: {detail}"
            ),
            Self::TypeCycle { type_id } => write!(f, "cyclic SPIR-V type definition %{type_id}"),
            Self::RecursionLimit { depth } => {
                write!(f, "SPIR-V reflection recursion limit exceeded at depth {depth}")
            }
        }
    }
}

impl std::error::Error for SpirvReflectError {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decorations {
    pub location: Option<u32>,
    pub component: Option<u32>,
    pub builtin: Option<u32>,
    pub descriptor_set: Option<u32>,
    pub binding: Option<u32>,
    pub offset: Option<u32>,
    pub array_stride: Option<u32>,
    pub matrix_stride: Option<u32>,
    pub index: Option<u32>,
    pub row_major: bool,
    pub col_major: bool,
    pub flat: bool,
    pub no_perspective: bool,
    pub centroid: bool,
    pub sample: bool,
    pub per_primitive: bool,
    pub per_vertex: bool,
    pub block: bool,
    pub non_writable: bool,
    pub non_readable: bool,
    pub non_uniform: bool,
}

impl Decorations {
    fn apply(&mut self, dec: u32, extra: &[u32]) {
        match dec {
            spv::dec::BLOCK => self.block = true,
            spv::dec::ROW_MAJOR => self.row_major = true,
            spv::dec::COL_MAJOR => self.col_major = true,
            spv::dec::ARRAY_STRIDE => {
                if let Some(&v) = extra.first() {
                    self.array_stride = Some(v);
                }
            }
            spv::dec::MATRIX_STRIDE => {
                if let Some(&v) = extra.first() {
                    self.matrix_stride = Some(v);
                }
            }
            spv::dec::BUILTIN => {
                if let Some(&v) = extra.first() {
                    self.builtin = Some(v);
                }
            }
            spv::dec::NO_PERSPECTIVE => self.no_perspective = true,
            spv::dec::FLAT => self.flat = true,
            spv::dec::CENTROID => self.centroid = true,
            spv::dec::SAMPLE => self.sample = true,
            spv::dec::NON_WRITABLE => self.non_writable = true,
            spv::dec::NON_READABLE => self.non_readable = true,
            spv::dec::LOCATION => {
                if let Some(&v) = extra.first() {
                    self.location = Some(v);
                }
            }
            spv::dec::COMPONENT => {
                if let Some(&v) = extra.first() {
                    self.component = Some(v);
                }
            }
            spv::dec::INDEX => {
                if let Some(&v) = extra.first() {
                    self.index = Some(v);
                }
            }
            spv::dec::BINDING => {
                if let Some(&v) = extra.first() {
                    self.binding = Some(v);
                }
            }
            spv::dec::DESCRIPTOR_SET => {
                if let Some(&v) = extra.first() {
                    self.descriptor_set = Some(v);
                }
            }
            spv::dec::OFFSET => {
                if let Some(&v) = extra.first() {
                    self.offset = Some(v);
                }
            }
            spv::dec::PER_PRIMITIVE_EXT => self.per_primitive = true,
            spv::dec::PER_VERTEX_KHR => self.per_vertex = true,
            spv::dec::NON_UNIFORM => self.non_uniform = true,
            _ => {}
        }
    }

    fn merge_from(&mut self, other: &Decorations) {
        if other.location.is_some() {
            self.location = other.location;
        }
        if other.component.is_some() {
            self.component = other.component;
        }
        if other.builtin.is_some() {
            self.builtin = other.builtin;
        }
        if other.descriptor_set.is_some() {
            self.descriptor_set = other.descriptor_set;
        }
        if other.binding.is_some() {
            self.binding = other.binding;
        }
        if other.offset.is_some() {
            self.offset = other.offset;
        }
        if other.array_stride.is_some() {
            self.array_stride = other.array_stride;
        }
        if other.matrix_stride.is_some() {
            self.matrix_stride = other.matrix_stride;
        }
        if other.index.is_some() {
            self.index = other.index;
        }
        self.row_major |= other.row_major;
        self.col_major |= other.col_major;
        self.flat |= other.flat;
        self.no_perspective |= other.no_perspective;
        self.centroid |= other.centroid;
        self.sample |= other.sample;
        self.per_primitive |= other.per_primitive;
        self.per_vertex |= other.per_vertex;
        self.block |= other.block;
        self.non_writable |= other.non_writable;
        self.non_readable |= other.non_readable;
        self.non_uniform |= other.non_uniform;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageTypeInfo {
    pub sampled_type: Box<InterfaceType>,
    pub dim: u32,
    pub depth: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled: u32,
    pub format: u32,
    pub access_qualifier: Option<u32>,
    pub numeric: Option<NumericClass>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub index: u32,
    pub ty: InterfaceType,
    pub decorations: Decorations,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterfaceType {
    Void,
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        elem: Box<InterfaceType>,
        count: u32,
    },
    Matrix {
        col: Box<InterfaceType>,
        cols: u32,
    },
    Array {
        elem: Box<InterfaceType>,
        len: Option<u32>,
        stride: Option<u32>,
    },
    Struct {
        members: Vec<Member>,
    },
    Image(ImageTypeInfo),
    Sampler,
    SampledImage(ImageTypeInfo),
    Pointer {
        storage_class: u32,
        pointee: Box<InterfaceType>,
    },
    AccelerationStructure,
    Opaque,
}

impl InterfaceType {
    pub fn numeric_class(&self) -> Option<NumericClass> {
        match self {
            Self::Float { .. } => Some(NumericClass::Float),
            Self::Int { signed: true, .. } => Some(NumericClass::Sint),
            Self::Int { signed: false, .. } => Some(NumericClass::Uint),
            Self::Vector { elem, .. } => elem.numeric_class(),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceVariable {
    pub id: u32,
    pub storage_class: u32,
    pub ty: InterfaceType,
    pub decorations: Decorations,
    pub in_entry_interface: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PushMemberLayout {
    pub member_path: Vec<u32>,
    pub offset: u32,
    pub size: Option<u32>,
    pub array_stride: Option<u32>,
    pub matrix_stride: Option<u32>,
    pub row_major: bool,
    pub col_major: bool,
    pub ty: InterfaceType,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PushBlockLayout {
    pub var_id: u32,
    pub ty: InterfaceType,
    pub total_size: Option<u32>,
    pub members: Vec<PushMemberLayout>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDecl {
    pub set: u32,
    pub binding: u32,
    pub dim: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled: u32,
    pub numeric: NumericClass,
    pub format: u32,
    pub runtime_array: bool,
    pub array_len: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemIndex {
    Fixed(u32),
    Dynamic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescriptorOrigin {
    Direct {
        set: u32,
        binding: u32,
        elem: ElemIndex,
    },
    Ambiguous,
    Unresolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageOpKind {
    SampleImplicit,
    SampleExplicit,
    SampleDrefImplicit,
    SampleDrefExplicit,
    Fetch,
    Gather,
    DrefGather,
    Read,
    Write,
    SparseSample,
    SparseSampleDref,
    SparseFetch,
    SparseGather,
    SparseDrefGather,
    SparseRead,
    Atomic,
    Query,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageUse {
    pub image: DescriptorOrigin,
    pub sampler: Option<DescriptorOrigin>,
    pub op: ImageOpKind,
    pub is_read: bool,
    pub is_write: bool,
    pub is_dref: bool,
    pub is_sparse: bool,
    pub decl: Option<ImageDecl>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveIdWriteStatus {
    NotRequired,
    ProvenWritten,
    NotWritten,
    Unprovable,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionModeEntry {
    pub mode: u32,
    pub operands: Vec<u32>,
    pub is_id: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramInterface {
    pub version: u32,
    pub execution_model: u32,
    pub entry_function_id: u32,
    pub entry_name: String,
    pub entry_interface_ids: Vec<u32>,
    pub capabilities: Vec<u32>,
    pub execution_modes: Vec<ExecutionModeEntry>,
    pub reachable_functions: Vec<u32>,
    pub variables: Vec<InterfaceVariable>,
    pub push_constants: Vec<PushBlockLayout>,
    pub image_decls: Vec<ImageDecl>,
    pub image_uses: Vec<ImageUse>,
    pub primitive_id_write: PrimitiveIdWriteStatus,
}

impl ProgramInterface {
    pub fn has_capability(&self, cap: u32) -> bool {
        self.capabilities.contains(&cap)
    }

    pub fn has_execution_mode(&self, mode: u32) -> bool {
        self.execution_modes.iter().any(|m| m.mode == mode)
    }

    pub fn execution_mode_operands(&self, mode: u32) -> Option<&[u32]> {
        self.execution_modes
            .iter()
            .find(|m| m.mode == mode)
            .map(|m| m.operands.as_slice())
    }

    pub fn inputs(&self) -> impl Iterator<Item = &InterfaceVariable> {
        self.variables
            .iter()
            .filter(|v| v.storage_class == spv::storage::INPUT)
    }

    pub fn outputs(&self) -> impl Iterator<Item = &InterfaceVariable> {
        self.variables
            .iter()
            .filter(|v| v.storage_class == spv::storage::OUTPUT)
    }

    pub fn descriptors(&self) -> impl Iterator<Item = &InterfaceVariable> {
        self.variables.iter().filter(|v| {
            matches!(
                v.storage_class,
                spv::storage::UNIFORM_CONSTANT
                    | spv::storage::UNIFORM
                    | spv::storage::STORAGE_BUFFER
            )
        })
    }

    pub fn push_constant(&self) -> Option<&PushBlockLayout> {
        self.push_constants.first()
    }

    pub fn image_decl(&self, set: u32, binding: u32) -> Option<&ImageDecl> {
        self.image_decls
            .iter()
            .find(|d| d.set == set && d.binding == binding)
    }
}

const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_OPAQUE: u16 = 31;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FORWARD_POINTER: u16 = 39;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COPY_MEMORY: u16 = 63;
const OP_COPY_MEMORY_SIZED: u16 = 64;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_PTR_ACCESS_CHAIN: u16 = 67;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_GROUP_DECORATE: u16 = 74;
const OP_GROUP_MEMBER_DECORATE: u16 = 75;
const OP_COPY_OBJECT: u16 = 83;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 91;
const OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 92;
const OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 93;
const OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 94;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE: u16 = 100;
const OP_IMAGE_QUERY_FORMAT: u16 = 101;
const OP_IMAGE_QUERY_ORDER: u16 = 102;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_SELECT: u16 = 169;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_STORE: u16 = 228;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
const OP_RETURN_VALUE: u16 = 254;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 309;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 310;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 311;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 312;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_ATOMIC_FLAG_TEST_AND_SET: u16 = 318;
const OP_ATOMIC_FLAG_CLEAR: u16 = 319;
const OP_IMAGE_SPARSE_READ: u16 = 320;
const OP_EXECUTION_MODE_ID: u16 = 331;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_ATOMIC_F_MIN_EXT: u16 = 5614;
const OP_ATOMIC_F_MAX_EXT: u16 = 5615;
const OP_ATOMIC_F_ADD_EXT: u16 = 6035;

const MAX_TYPE_DEPTH: usize = 64;
const MAX_CALL_DEPTH: usize = 8;
const MAX_ALTERNATIVES: usize = 16;
const MAX_PHI_ITERS: usize = 16;

#[derive(Clone, Debug)]
enum RawType {
    Void,
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        elem_id: u32,
        count: u32,
    },
    Matrix {
        col_id: u32,
        cols: u32,
    },
    Image {
        sampled_type_id: u32,
        dim: u32,
        depth: u32,
        arrayed: bool,
        multisampled: bool,
        sampled: u32,
        format: u32,
        access_qualifier: Option<u32>,
    },
    Sampler,
    SampledImage {
        image_type_id: u32,
    },
    Array {
        elem_id: u32,
        len_id: u32,
    },
    RuntimeArray {
        elem_id: u32,
    },
    Struct {
        member_type_ids: Vec<u32>,
    },
    Pointer {
        storage_class: u32,
        pointee_id: u32,
    },
    AccelerationStructure,
    Opaque,
}

#[derive(Clone, Debug)]
struct RawEntryPoint {
    execution_model: u32,
    entry_function_id: u32,
    name: String,
    interface_ids: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct RawInst {
    opcode: u16,
    operand_start: usize,
    operand_end: usize,
}

#[derive(Clone, Debug)]
struct RawFunction {
    param_ids: Vec<u32>,
    insts: Vec<RawInst>,
    callees: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct RawGlobalVar {
    id: u32,
    result_type_id: u32,
    storage_class: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TrackedOrigin {
    Resource {
        origin: DescriptorOrigin,
        var_id: Option<u32>,
        array_depth: u32,
        texel_ptr: bool,
    },
    Combined {
        image: DescriptorOrigin,
        image_var: Option<u32>,
        sampler: DescriptorOrigin,
        array_depth: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TrackedSet {
    items: Vec<TrackedOrigin>,
    overflowed: bool,
}

impl TrackedSet {
    fn empty() -> Self {
        Self {
            items: Vec::new(),
            overflowed: false,
        }
    }

    fn single(item: TrackedOrigin) -> Self {
        Self {
            items: vec![item],
            overflowed: false,
        }
    }

    fn ambiguous_resource() -> Self {
        Self {
            items: vec![TrackedOrigin::Resource {
                origin: DescriptorOrigin::Ambiguous,
                var_id: None,
                array_depth: 0,
                texel_ptr: false,
            }],
            overflowed: true,
        }
    }

    fn push_unique(&mut self, item: TrackedOrigin) {
        if self.overflowed {
            return;
        }
        if !self.items.contains(&item) {
            if self.items.len() >= MAX_ALTERNATIVES {
                self.items.clear();
                self.items.push(TrackedOrigin::Resource {
                    origin: DescriptorOrigin::Ambiguous,
                    var_id: None,
                    array_depth: 0,
                    texel_ptr: false,
                });
                self.overflowed = true;
            } else {
                self.items.push(item);
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        if other.overflowed {
            *self = Self::ambiguous_resource();
            return;
        }
        for &item in &other.items {
            self.push_unique(item);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputPtrTarget {
    PrimitiveId,
    PrimitiveIdArray {
        len: Option<u32>,
    },
    PrimitiveIdElem {
        idx: u32,
        len: u32,
    },
    StructWithPrimId {
        prim_member_idx: u32,
        array_levels: u32,
        outer_len: Option<u32>,
        elem_idx: Option<u32>,
    },
    OtherOutput,
    AmbiguousOutput,
}

fn decode_spirv_string(
    operands: &[u32],
    start: usize,
    word_index: usize,
    opcode: u16,
) -> Result<(String, usize), SpirvReflectError> {
    let mut bytes = Vec::new();
    for (rel, &word) in operands.get(start..).unwrap_or(&[]).iter().enumerate() {
        for b in word.to_le_bytes() {
            if b == 0 {
                let name = String::from_utf8(bytes).map_err(|_| {
                    SpirvReflectError::MalformedOperand {
                        word_index,
                        opcode,
                        detail: "invalid UTF-8 literal string",
                    }
                })?;
                return Ok((name, start + rel + 1));
            }
            bytes.push(b);
        }
    }
    Err(SpirvReflectError::MalformedOperand {
        word_index,
        opcode,
        detail: "unterminated literal string",
    })
}

fn resolve_type(
    type_id: u32,
    raw_types: &HashMap<u32, RawType>,
    const_u32: &HashMap<u32, u32>,
    decs: &HashMap<u32, Decorations>,
    member_decs: &HashMap<(u32, u32), Decorations>,
    visiting: &mut Vec<u32>,
    depth: usize,
) -> Result<InterfaceType, SpirvReflectError> {
    if depth > MAX_TYPE_DEPTH {
        return Err(SpirvReflectError::RecursionLimit { depth });
    }
    if visiting.contains(&type_id) {
        return Err(SpirvReflectError::TypeCycle { type_id });
    }
    let Some(raw) = raw_types.get(&type_id) else {
        return Ok(InterfaceType::Opaque);
    };
    visiting.push(type_id);
    let result = match raw {
        RawType::Void => Ok(InterfaceType::Void),
        RawType::Bool => Ok(InterfaceType::Bool),
        RawType::Int { width, signed } => Ok(InterfaceType::Int {
            width: *width,
            signed: *signed,
        }),
        RawType::Float { width } => Ok(InterfaceType::Float { width: *width }),
        RawType::Vector { elem_id, count } => {
            let elem = resolve_type(
                *elem_id,
                raw_types,
                const_u32,
                decs,
                member_decs,
                visiting,
                depth + 1,
            )?;
            Ok(InterfaceType::Vector {
                elem: Box::new(elem),
                count: *count,
            })
        }
        RawType::Matrix { col_id, cols } => {
            let col = resolve_type(
                *col_id,
                raw_types,
                const_u32,
                decs,
                member_decs,
                visiting,
                depth + 1,
            )?;
            Ok(InterfaceType::Matrix {
                col: Box::new(col),
                cols: *cols,
            })
        }
        RawType::Image {
            sampled_type_id,
            dim,
            depth: img_depth,
            arrayed,
            multisampled,
            sampled,
            format,
            access_qualifier,
        } => {
            let sampled_type = resolve_type(
                *sampled_type_id,
                raw_types,
                const_u32,
                decs,
                member_decs,
                visiting,
                depth + 1,
            )?;
            let numeric = sampled_type.numeric_class();
            Ok(InterfaceType::Image(ImageTypeInfo {
                sampled_type: Box::new(sampled_type),
                dim: *dim,
                depth: *img_depth,
                arrayed: *arrayed,
                multisampled: *multisampled,
                sampled: *sampled,
                format: *format,
                access_qualifier: *access_qualifier,
                numeric,
            }))
        }
        RawType::Sampler => Ok(InterfaceType::Sampler),
        RawType::SampledImage { image_type_id } => {
            let img = resolve_type(
                *image_type_id,
                raw_types,
                const_u32,
                decs,
                member_decs,
                visiting,
                depth + 1,
            )?;
            match img {
                InterfaceType::Image(info) => Ok(InterfaceType::SampledImage(info)),
                _ => Ok(InterfaceType::Opaque),
            }
        }
        RawType::Array { elem_id, len_id } => {
            let elem = resolve_type(
                *elem_id,
                raw_types,
                const_u32,
                decs,
                member_decs,
                visiting,
                depth + 1,
            )?;
            let stride = decs.get(&type_id).and_then(|d| d.array_stride);
            Ok(InterfaceType::Array {
                elem: Box::new(elem),
                len: const_u32.get(len_id).copied(),
                stride,
            })
        }
        RawType::RuntimeArray { elem_id } => {
            let elem = resolve_type(
                *elem_id,
                raw_types,
                const_u32,
                decs,
                member_decs,
                visiting,
                depth + 1,
            )?;
            let stride = decs.get(&type_id).and_then(|d| d.array_stride);
            Ok(InterfaceType::Array {
                elem: Box::new(elem),
                len: None,
                stride,
            })
        }
        RawType::Struct { member_type_ids } => {
            let mut members = Vec::with_capacity(member_type_ids.len());
            for (idx, &m_ty_id) in member_type_ids.iter().enumerate() {
                let ty = resolve_type(
                    m_ty_id,
                    raw_types,
                    const_u32,
                    decs,
                    member_decs,
                    visiting,
                    depth + 1,
                )?;
                let decorations = member_decs
                    .get(&(type_id, idx as u32))
                    .cloned()
                    .unwrap_or_default();
                members.push(Member {
                    index: idx as u32,
                    ty,
                    decorations,
                });
            }
            Ok(InterfaceType::Struct { members })
        }
        RawType::Pointer {
            storage_class,
            pointee_id,
        } => {
            let pointee = if visiting.contains(pointee_id) {
                InterfaceType::Opaque
            } else {
                resolve_type(
                    *pointee_id,
                    raw_types,
                    const_u32,
                    decs,
                    member_decs,
                    visiting,
                    depth + 1,
                )?
            };
            Ok(InterfaceType::Pointer {
                storage_class: *storage_class,
                pointee: Box::new(pointee),
            })
        }
        RawType::AccelerationStructure => Ok(InterfaceType::AccelerationStructure),
        RawType::Opaque => Ok(InterfaceType::Opaque),
    };
    visiting.pop();
    result
}

fn type_byte_size(ty: &InterfaceType, dec: &Decorations) -> Option<u32> {
    match ty {
        InterfaceType::Int { width, .. } | InterfaceType::Float { width } => {
            (*width >= 8 && *width % 8 == 0).then_some(*width / 8)
        }
        InterfaceType::Vector { elem, count } => {
            type_byte_size(elem, &Decorations::default())?.checked_mul(*count)
        }
        InterfaceType::Matrix { col, cols } => {
            if let Some(stride) = dec.matrix_stride {
                if dec.row_major {
                    let rows = match col.as_ref() {
                        InterfaceType::Vector { count, .. } => *count,
                        _ => 1,
                    };
                    rows.checked_mul(stride)
                } else {
                    cols.checked_mul(stride)
                }
            } else {
                type_byte_size(col, &Decorations::default())?.checked_mul(*cols)
            }
        }
        InterfaceType::Array { elem, len, stride } => {
            let n = (*len)?;
            let step = match stride.or(dec.array_stride) {
                Some(s) => s,
                None => type_byte_size(elem, &Decorations::default())?,
            };
            step.checked_mul(n)
        }
        InterfaceType::Pointer {
            storage_class: spv::storage::PHYSICAL_STORAGE_BUFFER,
            ..
        } => Some(8),
        InterfaceType::Struct { members } => {
            let mut max_end = 0u32;
            for m in members {
                let off = m.decorations.offset?;
                let sz = type_byte_size(&m.ty, &m.decorations)?;
                let end = off.checked_add(sz)?;
                if end > max_end {
                    max_end = end;
                }
            }
            Some(max_end)
        }
        _ => None,
    }
}

fn flatten_push_members(
    ty: &InterfaceType,
    base_offset: u32,
    path: &mut Vec<u32>,
    out: &mut Vec<PushMemberLayout>,
) {
    if let InterfaceType::Struct { members } = ty {
        for m in members {
            let Some(off) = m.decorations.offset else {
                continue;
            };
            let Some(abs_offset) = base_offset.checked_add(off) else {
                continue;
            };
            path.push(m.index);
            let array_stride = match &m.ty {
                InterfaceType::Array { stride, .. } => stride.or(m.decorations.array_stride),
                _ => m.decorations.array_stride,
            };
            let size = type_byte_size(&m.ty, &m.decorations);
            out.push(PushMemberLayout {
                member_path: path.clone(),
                offset: abs_offset,
                size,
                array_stride,
                matrix_stride: m.decorations.matrix_stride,
                row_major: m.decorations.row_major,
                col_major: m.decorations.col_major,
                ty: m.ty.clone(),
            });
            if matches!(m.ty, InterfaceType::Struct { .. }) {
                flatten_push_members(&m.ty, abs_offset, path, out);
            }
            path.pop();
        }
    }
}

fn build_push_block_layout(var_id: u32, ty: &InterfaceType) -> PushBlockLayout {
    let mut members = Vec::new();
    let mut path = Vec::new();
    flatten_push_members(ty, 0, &mut path, &mut members);
    let total_size = type_byte_size(ty, &Decorations::default());
    PushBlockLayout {
        var_id,
        ty: ty.clone(),
        total_size,
        members,
    }
}

fn extract_image_decl(
    ty: &InterfaceType,
    dec: &Decorations,
) -> Option<(ImageDecl, bool, u32)> {
    let set = dec.descriptor_set?;
    let binding = dec.binding?;
    let mut runtime_array = false;
    let mut array_len: Option<u32> = None;
    let mut array_depth = 0u32;
    let mut cur = ty;
    while let InterfaceType::Array { elem, len, .. } = cur {
        array_depth += 1;
        if len.is_none() {
            runtime_array = true;
            array_len = None;
        } else if !runtime_array {
            array_len = Some(match array_len {
                Some(prev) => prev.saturating_mul(len.unwrap_or(1)),
                None => len.unwrap_or(0),
            });
        }
        cur = elem;
    }
    let (info, is_combined) = match cur {
        InterfaceType::Image(info) => (info, false),
        InterfaceType::SampledImage(info) => (info, true),
        _ => return None,
    };
    let numeric = info.numeric?;
    Some((
        ImageDecl {
            set,
            binding,
            dim: info.dim,
            arrayed: info.arrayed,
            multisampled: info.multisampled,
            sampled: info.sampled,
            numeric,
            format: info.format,
            runtime_array,
            array_len,
        },
        is_combined,
        array_depth,
    ))
}

fn descriptor_array_depth(ty: &InterfaceType) -> (u32, bool) {
    let mut depth = 0u32;
    let mut cur = ty;
    while let InterfaceType::Array { elem, .. } = cur {
        depth += 1;
        cur = elem;
    }
    let is_combined = matches!(cur, InterfaceType::SampledImage(_));
    (depth, is_combined)
}

#[derive(Clone, Copy, Debug)]
struct ImageOpMeta {
    op: ImageOpKind,
    is_read: bool,
    is_write: bool,
    is_dref: bool,
    is_sparse: bool,
    expects_sampler: bool,
}

fn classify_image_op(opcode: u16) -> Option<ImageOpMeta> {
    let meta = |op, is_read, is_write, is_dref, is_sparse, expects_sampler| ImageOpMeta {
        op,
        is_read,
        is_write,
        is_dref,
        is_sparse,
        expects_sampler,
    };
    match opcode {
        OP_IMAGE_SAMPLE_IMPLICIT_LOD | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD => {
            Some(meta(ImageOpKind::SampleImplicit, true, false, false, false, true))
        }
        OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD => {
            Some(meta(ImageOpKind::SampleExplicit, true, false, false, false, true))
        }
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD => {
            Some(meta(ImageOpKind::SampleDrefImplicit, true, false, true, false, true))
        }
        OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD | OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD => {
            Some(meta(ImageOpKind::SampleDrefExplicit, true, false, true, false, true))
        }
        OP_IMAGE_FETCH => Some(meta(ImageOpKind::Fetch, true, false, false, false, false)),
        OP_IMAGE_GATHER => Some(meta(ImageOpKind::Gather, true, false, false, false, true)),
        OP_IMAGE_DREF_GATHER => {
            Some(meta(ImageOpKind::DrefGather, true, false, true, false, true))
        }
        OP_IMAGE_READ => Some(meta(ImageOpKind::Read, true, false, false, false, false)),
        OP_IMAGE_WRITE => Some(meta(ImageOpKind::Write, false, true, false, false, false)),
        OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD => {
            Some(meta(ImageOpKind::SparseSample, true, false, false, true, true))
        }
        OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD => {
            Some(meta(ImageOpKind::SparseSampleDref, true, false, true, true, true))
        }
        OP_IMAGE_SPARSE_FETCH => {
            Some(meta(ImageOpKind::SparseFetch, true, false, false, true, false))
        }
        OP_IMAGE_SPARSE_GATHER => {
            Some(meta(ImageOpKind::SparseGather, true, false, false, true, true))
        }
        OP_IMAGE_SPARSE_DREF_GATHER => {
            Some(meta(ImageOpKind::SparseDrefGather, true, false, true, true, true))
        }
        OP_IMAGE_SPARSE_READ => {
            Some(meta(ImageOpKind::SparseRead, true, false, false, true, false))
        }
        OP_IMAGE_QUERY_LOD => Some(meta(ImageOpKind::Query, false, false, false, false, true)),
        OP_IMAGE_QUERY_FORMAT
        | OP_IMAGE_QUERY_ORDER
        | OP_IMAGE_QUERY_SIZE_LOD
        | OP_IMAGE_QUERY_SIZE
        | OP_IMAGE_QUERY_LEVELS
        | OP_IMAGE_QUERY_SAMPLES => {
            Some(meta(ImageOpKind::Query, false, false, false, false, false))
        }
        _ => None,
    }
}

fn classify_atomic_op(opcode: u16) -> Option<(bool, bool, usize)> {
    // Returns (is_read, is_write, pointer_operand_index).
    match opcode {
        OP_ATOMIC_LOAD => Some((true, false, 2)),
        OP_ATOMIC_STORE => Some((false, true, 0)),
        OP_ATOMIC_FLAG_CLEAR => Some((false, true, 0)),
        OP_ATOMIC_EXCHANGE..=OP_ATOMIC_XOR
        | OP_ATOMIC_FLAG_TEST_AND_SET
        | OP_ATOMIC_F_MIN_EXT
        | OP_ATOMIC_F_MAX_EXT
        | OP_ATOMIC_F_ADD_EXT => Some((true, true, 2)),
        _ => None,
    }
}

fn index_origin(origin: DescriptorOrigin, const_idx: Option<u32>) -> DescriptorOrigin {
    match origin {
        DescriptorOrigin::Direct { set, binding, elem } => {
            let next_elem = match (elem, const_idx) {
                (ElemIndex::Dynamic, _) | (_, None) => ElemIndex::Dynamic,
                (ElemIndex::Fixed(_), Some(k)) => ElemIndex::Fixed(k),
            };
            DescriptorOrigin::Direct {
                set,
                binding,
                elem: next_elem,
            }
        }
        other => other,
    }
}

fn apply_access_chain(
    base: &TrackedSet,
    indices: &[u32],
    const_u32: &HashMap<u32, u32>,
) -> TrackedSet {
    if base.overflowed {
        return TrackedSet::ambiguous_resource();
    }
    let mut out = TrackedSet::empty();
    for &item in &base.items {
        match item {
            TrackedOrigin::Resource {
                mut origin,
                var_id,
                mut array_depth,
                texel_ptr,
            } => {
                for &idx_id in indices {
                    if array_depth == 0 {
                        break;
                    }
                    let c = const_u32.get(&idx_id).copied();
                    // Multi-level descriptor arrays stay dynamic unless flattened by a single level.
                    let resolved = if array_depth == 1 { c } else { None };
                    origin = index_origin(origin, resolved);
                    array_depth -= 1;
                }
                out.push_unique(TrackedOrigin::Resource {
                    origin,
                    var_id,
                    array_depth,
                    texel_ptr,
                });
            }
            TrackedOrigin::Combined {
                mut image,
                image_var,
                mut sampler,
                mut array_depth,
            } => {
                for &idx_id in indices {
                    if array_depth == 0 {
                        break;
                    }
                    let c = const_u32.get(&idx_id).copied();
                    let resolved = if array_depth == 1 { c } else { None };
                    image = index_origin(image, resolved);
                    sampler = index_origin(sampler, resolved);
                    array_depth -= 1;
                }
                out.push_unique(TrackedOrigin::Combined {
                    image,
                    image_var,
                    sampler,
                    array_depth,
                });
            }
        }
    }
    out
}

fn merge_output_target(a: Option<OutputPtrTarget>, b: Option<OutputPtrTarget>) -> Option<OutputPtrTarget> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) if x == y => Some(x),
        (Some(OutputPtrTarget::OtherOutput), Some(OutputPtrTarget::OtherOutput)) => {
            Some(OutputPtrTarget::OtherOutput)
        }
        _ => Some(OutputPtrTarget::AmbiguousOutput),
    }
}

fn apply_output_access_chain(
    base: OutputPtrTarget,
    indices: &[u32],
    const_u32: &HashMap<u32, u32>,
) -> OutputPtrTarget {
    let mut cur = base;
    for &idx_id in indices {
        cur = match cur {
            OutputPtrTarget::PrimitiveId => OutputPtrTarget::PrimitiveId,
            OutputPtrTarget::PrimitiveIdArray { len } => match (len, const_u32.get(&idx_id).copied()) {
                (Some(n), Some(idx)) if idx < n => OutputPtrTarget::PrimitiveIdElem { idx, len: n },
                _ => OutputPtrTarget::AmbiguousOutput,
            },
            OutputPtrTarget::PrimitiveIdElem { idx, len } => OutputPtrTarget::PrimitiveIdElem { idx, len },
            OutputPtrTarget::OtherOutput => OutputPtrTarget::OtherOutput,
            OutputPtrTarget::AmbiguousOutput => OutputPtrTarget::AmbiguousOutput,
            OutputPtrTarget::StructWithPrimId {
                prim_member_idx,
                array_levels: 0,
                outer_len,
                elem_idx,
            } => match const_u32.get(&idx_id).copied() {
                Some(k) if k == prim_member_idx => match (outer_len, elem_idx) {
                    (Some(len), Some(idx)) => OutputPtrTarget::PrimitiveIdElem { idx, len },
                    (None, None) => OutputPtrTarget::PrimitiveId,
                    _ => OutputPtrTarget::AmbiguousOutput,
                },
                Some(_) => OutputPtrTarget::OtherOutput,
                None => OutputPtrTarget::AmbiguousOutput,
            },
            OutputPtrTarget::StructWithPrimId {
                prim_member_idx,
                array_levels,
                outer_len,
                elem_idx,
            } => {
                let next_elem = if elem_idx.is_none() && array_levels == 1 {
                    match (outer_len, const_u32.get(&idx_id).copied()) {
                        (Some(n), Some(idx)) if idx < n => Some(idx),
                        _ => return OutputPtrTarget::AmbiguousOutput,
                    }
                } else {
                    return OutputPtrTarget::AmbiguousOutput;
                };
                OutputPtrTarget::StructWithPrimId {
                    prim_member_idx,
                    array_levels: array_levels - 1,
                    outer_len,
                    elem_idx: next_elem,
                }
            }
        };
    }
    cur
}

struct TraceContext<'a> {
    words: &'a [u32],
    functions: &'a HashMap<u32, RawFunction>,
    const_u32: &'a HashMap<u32, u32>,
    global_desc_origins: &'a HashMap<u32, TrackedSet>,
    global_image_decls: &'a HashMap<u32, ImageDecl>,
    global_output_targets: &'a HashMap<u32, OutputPtrTarget>,
    output_ptr_types: &'a HashSet<u32>,
    image_uses: Vec<ImageUse>,
    seen_uses: HashSet<ImageUse>,
    prim_id_written: bool,
    prim_id_unprovable: bool,
    call_stack: Vec<u32>,
}

impl TraceContext<'_> {
    fn push_image_use(&mut self, u: ImageUse) {
        if self.seen_uses.insert(u) {
            self.image_uses.push(u);
        }
    }

    fn emit_image_op(&mut self, tracked: Option<&TrackedSet>, meta: ImageOpMeta) {
        let Some(set) = tracked else {
            self.push_image_use(ImageUse {
                image: DescriptorOrigin::Unresolved,
                sampler: meta.expects_sampler.then_some(DescriptorOrigin::Unresolved),
                op: meta.op,
                is_read: meta.is_read,
                is_write: meta.is_write,
                is_dref: meta.is_dref,
                is_sparse: meta.is_sparse,
                decl: None,
            });
            return;
        };
        if set.items.is_empty() {
            self.push_image_use(ImageUse {
                image: DescriptorOrigin::Unresolved,
                sampler: meta.expects_sampler.then_some(DescriptorOrigin::Unresolved),
                op: meta.op,
                is_read: meta.is_read,
                is_write: meta.is_write,
                is_dref: meta.is_dref,
                is_sparse: meta.is_sparse,
                decl: None,
            });
            return;
        }
        for &item in &set.items {
            let (image, image_var, sampler) = match item {
                TrackedOrigin::Combined {
                    image,
                    image_var,
                    sampler,
                    ..
                } => (image, image_var, meta.expects_sampler.then_some(sampler)),
                TrackedOrigin::Resource { origin, var_id, .. } => (
                    origin,
                    var_id,
                    meta.expects_sampler.then_some(match origin {
                        DescriptorOrigin::Ambiguous => DescriptorOrigin::Ambiguous,
                        _ => DescriptorOrigin::Unresolved,
                    }),
                ),
            };
            let decl = image_var.and_then(|id| self.global_image_decls.get(&id).copied());
            self.push_image_use(ImageUse {
                image,
                sampler,
                op: meta.op,
                is_read: meta.is_read,
                is_write: meta.is_write,
                is_dref: meta.is_dref,
                is_sparse: meta.is_sparse,
                decl,
            });
        }
    }

    fn eval_function(
        &mut self,
        func_id: u32,
        arg_desc: &[TrackedSet],
        arg_out: &[Option<OutputPtrTarget>],
        emit: bool,
    ) -> (TrackedSet, Option<OutputPtrTarget>) {
        if self.call_stack.len() >= MAX_CALL_DEPTH || self.call_stack.contains(&func_id) {
            if emit {
                self.prim_id_unprovable = true;
            }
            return (TrackedSet::empty(), None);
        }
        let Some(func) = self.functions.get(&func_id) else {
            return (TrackedSet::empty(), None);
        };
        self.call_stack.push(func_id);

        let mut desc_vals: HashMap<u32, TrackedSet> = HashMap::new();
        let mut out_vals: HashMap<u32, OutputPtrTarget> = HashMap::new();
        let mut val_types: HashMap<u32, u32> = HashMap::new();
        let mut local_vars: HashSet<u32> = HashSet::new();

        for (i, &param_id) in func.param_ids.iter().enumerate() {
            if let Some(d) = arg_desc.get(i)
                && !d.items.is_empty()
            {
                desc_vals.insert(param_id, d.clone());
            }
            if let Some(Some(o)) = arg_out.get(i) {
                out_vals.insert(param_id, *o);
            }
        }

        let mut call_desc_results: HashMap<u32, TrackedSet> = HashMap::new();
        let mut call_out_results: HashMap<u32, OutputPtrTarget> = HashMap::new();
        let mut finalize_phi_missing = false;

        for iter in 0..MAX_PHI_ITERS {
            let mut changed = false;
            for inst in &func.insts {
                let ops = &self.words[inst.operand_start..inst.operand_end];
                if iter == 0 {
                    if let (Some(&ty), Some(&res)) = (ops.first(), ops.get(1))
                        && !matches!(
                            inst.opcode,
                            OP_STORE
                                | OP_COPY_MEMORY
                                | OP_COPY_MEMORY_SIZED
                                | OP_IMAGE_WRITE
                                | OP_ATOMIC_STORE
                                | OP_ATOMIC_FLAG_CLEAR
                                | OP_RETURN_VALUE
                        )
                    {
                        val_types.insert(res, ty);
                    }
                    if inst.opcode == OP_VARIABLE
                        && let Some(&res) = ops.get(1)
                    {
                        local_vars.insert(res);
                    }
                }

                let lookup_desc = |id: u32, map: &HashMap<u32, TrackedSet>| -> Option<TrackedSet> {
                    map.get(&id)
                        .or_else(|| self.global_desc_origins.get(&id))
                        .cloned()
                };
                let lookup_out =
                    |id: u32, map: &HashMap<u32, OutputPtrTarget>| -> Option<OutputPtrTarget> {
                        map.get(&id)
                            .or_else(|| self.global_output_targets.get(&id))
                            .copied()
                    };

                match inst.opcode {
                    OP_LOAD | OP_COPY_OBJECT | OP_IMAGE_TEXEL_POINTER => {
                        if let (Some(&res), Some(&src)) = (ops.get(1), ops.get(2)) {
                            if let Some(mut d) = lookup_desc(src, &desc_vals) {
                                if inst.opcode == OP_IMAGE_TEXEL_POINTER {
                                    let mut marked = TrackedSet::empty();
                                    for item in d.items {
                                        match item {
                                            TrackedOrigin::Resource {
                                                origin,
                                                var_id,
                                                array_depth,
                                                ..
                                            } => marked.push_unique(TrackedOrigin::Resource {
                                                origin,
                                                var_id,
                                                array_depth,
                                                texel_ptr: true,
                                            }),
                                            TrackedOrigin::Combined {
                                                image,
                                                image_var,
                                                array_depth,
                                                ..
                                            } => marked.push_unique(TrackedOrigin::Resource {
                                                origin: image,
                                                var_id: image_var,
                                                array_depth,
                                                texel_ptr: true,
                                            }),
                                        }
                                    }
                                    d = marked;
                                }
                                let entry = desc_vals.entry(res).or_insert_with(TrackedSet::empty);
                                let before = entry.clone();
                                entry.merge(&d);
                                if *entry != before {
                                    changed = true;
                                }
                            }
                            if let Some(o) = lookup_out(src, &out_vals) {
                                let merged =
                                    merge_output_target(out_vals.get(&res).copied(), Some(o));
                                if merged != out_vals.get(&res).copied()
                                    && let Some(m) = merged
                                {
                                    out_vals.insert(res, m);
                                    changed = true;
                                }
                            }
                        }
                    }
                    OP_STORE => {
                        if let (Some(&ptr_id), Some(&val_id)) = (ops.first(), ops.get(1))
                            && local_vars.contains(&ptr_id)
                        {
                            if let Some(d) = lookup_desc(val_id, &desc_vals) {
                                let entry =
                                    desc_vals.entry(ptr_id).or_insert_with(TrackedSet::empty);
                                let before = entry.clone();
                                entry.merge(&d);
                                if *entry != before {
                                    changed = true;
                                }
                            }
                            if let Some(o) = lookup_out(val_id, &out_vals) {
                                let merged =
                                    merge_output_target(out_vals.get(&ptr_id).copied(), Some(o));
                                if merged != out_vals.get(&ptr_id).copied()
                                    && let Some(m) = merged
                                {
                                    out_vals.insert(ptr_id, m);
                                    changed = true;
                                }
                            }
                        }
                    }
                    OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN => {
                        let idx_start = if matches!(
                            inst.opcode,
                            OP_PTR_ACCESS_CHAIN | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                        ) {
                            4
                        } else {
                            3
                        };
                        if let (Some(&res), Some(&base)) = (ops.get(1), ops.get(2)) {
                            let indices = ops.get(idx_start..).unwrap_or(&[]);
                            if let Some(d) = lookup_desc(base, &desc_vals) {
                                let next = apply_access_chain(&d, indices, self.const_u32);
                                let entry = desc_vals.entry(res).or_insert_with(TrackedSet::empty);
                                let before = entry.clone();
                                entry.merge(&next);
                                if *entry != before {
                                    changed = true;
                                }
                            }
                            if let Some(o) = lookup_out(base, &out_vals) {
                                let next = if matches!(
                                    inst.opcode,
                                    OP_PTR_ACCESS_CHAIN | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                                ) {
                                    OutputPtrTarget::AmbiguousOutput
                                } else {
                                    apply_output_access_chain(o, indices, self.const_u32)
                                };
                                let merged =
                                    merge_output_target(out_vals.get(&res).copied(), Some(next));
                                if merged != out_vals.get(&res).copied()
                                    && let Some(m) = merged
                                {
                                    out_vals.insert(res, m);
                                    changed = true;
                                }
                            }
                        }
                    }
                    OP_SAMPLED_IMAGE => {
                        if let (Some(&res), Some(&img_id), Some(&samp_id)) =
                            (ops.get(1), ops.get(2), ops.get(3))
                        {
                            let img_set = lookup_desc(img_id, &desc_vals).unwrap_or_else(|| {
                                TrackedSet::single(TrackedOrigin::Resource {
                                    origin: DescriptorOrigin::Unresolved,
                                    var_id: None,
                                    array_depth: 0,
                                    texel_ptr: false,
                                })
                            });
                            let samp_set = lookup_desc(samp_id, &desc_vals).unwrap_or_else(|| {
                                TrackedSet::single(TrackedOrigin::Resource {
                                    origin: DescriptorOrigin::Unresolved,
                                    var_id: None,
                                    array_depth: 0,
                                    texel_ptr: false,
                                })
                            });
                            let mut combined = TrackedSet::empty();
                            if img_set.overflowed || samp_set.overflowed {
                                combined = TrackedSet::ambiguous_resource();
                            } else {
                                for &im in &img_set.items {
                                    let (image, image_var) = match im {
                                        TrackedOrigin::Resource { origin, var_id, .. } => {
                                            (origin, var_id)
                                        }
                                        TrackedOrigin::Combined {
                                            image, image_var, ..
                                        } => (image, image_var),
                                    };
                                    for &sm in &samp_set.items {
                                        let sampler = match sm {
                                            TrackedOrigin::Resource { origin, .. } => origin,
                                            TrackedOrigin::Combined { sampler, .. } => sampler,
                                        };
                                        combined.push_unique(TrackedOrigin::Combined {
                                            image,
                                            image_var,
                                            sampler,
                                            array_depth: 0,
                                        });
                                    }
                                }
                            }
                            let entry = desc_vals.entry(res).or_insert_with(TrackedSet::empty);
                            let before = entry.clone();
                            entry.merge(&combined);
                            if *entry != before {
                                changed = true;
                            }
                        }
                    }
                    OP_IMAGE => {
                        if let (Some(&res), Some(&si_id)) = (ops.get(1), ops.get(2))
                            && let Some(si_set) = lookup_desc(si_id, &desc_vals)
                        {
                            let mut extracted = TrackedSet::empty();
                            if si_set.overflowed {
                                extracted = TrackedSet::ambiguous_resource();
                            } else {
                                for &item in &si_set.items {
                                    match item {
                                        TrackedOrigin::Combined {
                                            image, image_var, ..
                                        } => extracted.push_unique(TrackedOrigin::Resource {
                                            origin: image,
                                            var_id: image_var,
                                            array_depth: 0,
                                            texel_ptr: false,
                                        }),
                                        TrackedOrigin::Resource { origin, var_id, .. } => {
                                            extracted.push_unique(TrackedOrigin::Resource {
                                                origin,
                                                var_id,
                                                array_depth: 0,
                                                texel_ptr: false,
                                            })
                                        }
                                    }
                                }
                            }
                            let entry = desc_vals.entry(res).or_insert_with(TrackedSet::empty);
                            let before = entry.clone();
                            entry.merge(&extracted);
                            if *entry != before {
                                changed = true;
                            }
                        }
                    }
                    OP_SELECT => {
                        if let (Some(&res), Some(&t_id), Some(&f_id)) =
                            (ops.get(1), ops.get(3), ops.get(4))
                        {
                            let td = lookup_desc(t_id, &desc_vals);
                            let fd = lookup_desc(f_id, &desc_vals);
                            if td.is_some() || fd.is_some() {
                                let mut merged = TrackedSet::empty();
                                match (td, fd) {
                                    (Some(a), Some(b)) => {
                                        merged.merge(&a);
                                        merged.merge(&b);
                                    }
                                    _ => {
                                        merged = TrackedSet::ambiguous_resource();
                                    }
                                }
                                let entry = desc_vals.entry(res).or_insert_with(TrackedSet::empty);
                                let before = entry.clone();
                                entry.merge(&merged);
                                if *entry != before {
                                    changed = true;
                                }
                            }
                            let to = lookup_out(t_id, &out_vals);
                            let fo = lookup_out(f_id, &out_vals);
                            if to.is_some() || fo.is_some() {
                                let next = match (to, fo) {
                                    (Some(a), Some(b)) => merge_output_target(Some(a), Some(b)),
                                    _ => Some(OutputPtrTarget::AmbiguousOutput),
                                };
                                let merged = merge_output_target(out_vals.get(&res).copied(), next);
                                if merged != out_vals.get(&res).copied()
                                    && let Some(m) = merged
                                {
                                    out_vals.insert(res, m);
                                    changed = true;
                                }
                            }
                        }
                    }
                    OP_PHI => {
                        if let Some(&res) = ops.get(1) {
                            let incoming = ops.get(2..).unwrap_or(&[]);
                            let mut any_desc = false;
                            let mut missing_desc = false;
                            let mut merged_desc = TrackedSet::empty();
                            let mut any_out = false;
                            let mut missing_out = false;
                            let mut merged_out = None;
                            let mut i = 0;
                            while i + 1 < incoming.len() {
                                let val_id = incoming[i];
                                if let Some(d) = lookup_desc(val_id, &desc_vals) {
                                    any_desc = true;
                                    merged_desc.merge(&d);
                                } else {
                                    missing_desc = true;
                                }
                                if let Some(o) = lookup_out(val_id, &out_vals) {
                                    any_out = true;
                                    merged_out = merge_output_target(merged_out, Some(o));
                                } else {
                                    missing_out = true;
                                }
                                i += 2;
                            }
                            if any_desc {
                                if missing_desc && finalize_phi_missing {
                                    merged_desc = TrackedSet::ambiguous_resource();
                                }
                                let entry = desc_vals.entry(res).or_insert_with(TrackedSet::empty);
                                let before = entry.clone();
                                entry.merge(&merged_desc);
                                if *entry != before {
                                    changed = true;
                                }
                            }
                            if any_out {
                                if missing_out && finalize_phi_missing {
                                    merged_out = Some(OutputPtrTarget::AmbiguousOutput);
                                }
                                let next =
                                    merge_output_target(out_vals.get(&res).copied(), merged_out);
                                if next != out_vals.get(&res).copied()
                                    && let Some(m) = next
                                {
                                    out_vals.insert(res, m);
                                    changed = true;
                                }
                            }
                        }
                    }
                    OP_FUNCTION_CALL => {
                        if let Some(&res) = ops.get(1) {
                            if let Some(d) = call_desc_results.get(&res) {
                                let entry = desc_vals.entry(res).or_insert_with(TrackedSet::empty);
                                let before = entry.clone();
                                entry.merge(d);
                                if *entry != before {
                                    changed = true;
                                }
                            }
                            if let Some(&o) = call_out_results.get(&res) {
                                let merged =
                                    merge_output_target(out_vals.get(&res).copied(), Some(o));
                                if merged != out_vals.get(&res).copied()
                                    && let Some(m) = merged
                                {
                                    out_vals.insert(res, m);
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            let mut call_changed = false;
            if iter == 0 || changed {
                for inst in &func.insts {
                    if inst.opcode != OP_FUNCTION_CALL {
                        continue;
                    }
                    let ops = &self.words[inst.operand_start..inst.operand_end];
                    let (Some(&res), Some(&callee)) = (ops.get(1), ops.get(2)) else {
                        continue;
                    };
                    let args = ops.get(3..).unwrap_or(&[]);
                    let callee_desc_args: Vec<TrackedSet> = args
                        .iter()
                        .map(|&a| {
                            desc_vals
                                .get(&a)
                                .or_else(|| self.global_desc_origins.get(&a))
                                .cloned()
                                .unwrap_or_else(TrackedSet::empty)
                        })
                        .collect();
                    let callee_out_args: Vec<Option<OutputPtrTarget>> = args
                        .iter()
                        .map(|&a| {
                            out_vals
                                .get(&a)
                                .or_else(|| self.global_output_targets.get(&a))
                                .copied()
                        })
                        .collect();
                    let (ret_d, ret_o) =
                        self.eval_function(callee, &callee_desc_args, &callee_out_args, false);
                    if !ret_d.items.is_empty() {
                        let entry = call_desc_results
                            .entry(res)
                            .or_insert_with(TrackedSet::empty);
                        let before = entry.clone();
                        entry.merge(&ret_d);
                        if *entry != before {
                            call_changed = true;
                        }
                    }
                    if let Some(o) = ret_o {
                        let merged =
                            merge_output_target(call_out_results.get(&res).copied(), Some(o));
                        if merged != call_out_results.get(&res).copied()
                            && let Some(m) = merged
                        {
                            call_out_results.insert(res, m);
                            call_changed = true;
                        }
                    }
                }
            }

            if !changed && !call_changed {
                if !finalize_phi_missing {
                    finalize_phi_missing = true;
                } else {
                    break;
                }
            }
        }

        let mut ret_desc = TrackedSet::empty();
        let mut ret_out = None;

        for inst in &func.insts {
            let ops = &self.words[inst.operand_start..inst.operand_end];
            if inst.opcode == OP_RETURN_VALUE {
                if let Some(&v) = ops.first() {
                    if let Some(d) = desc_vals
                        .get(&v)
                        .or_else(|| self.global_desc_origins.get(&v))
                    {
                        ret_desc.merge(d);
                    }
                    if let Some(&o) = out_vals
                        .get(&v)
                        .or_else(|| self.global_output_targets.get(&v))
                    {
                        ret_out = merge_output_target(ret_out, Some(o));
                    }
                }
                continue;
            }

            if !emit {
                continue;
            }

            if inst.opcode == OP_FUNCTION_CALL {
                if let Some(&callee) = ops.get(2) {
                    let args = ops.get(3..).unwrap_or(&[]);
                    let callee_desc_args: Vec<TrackedSet> = args
                        .iter()
                        .map(|&a| {
                            desc_vals
                                .get(&a)
                                .or_else(|| self.global_desc_origins.get(&a))
                                .cloned()
                                .unwrap_or_else(TrackedSet::empty)
                        })
                        .collect();
                    let callee_out_args: Vec<Option<OutputPtrTarget>> = args
                        .iter()
                        .map(|&a| {
                            out_vals
                                .get(&a)
                                .or_else(|| self.global_output_targets.get(&a))
                                .copied()
                        })
                        .collect();
                    self.eval_function(callee, &callee_desc_args, &callee_out_args, true);
                }
                continue;
            }

            if let Some(meta) = classify_image_op(inst.opcode) {
                let img_op_idx = if inst.opcode == OP_IMAGE_WRITE { 0 } else { 2 };
                let tracked = ops.get(img_op_idx).and_then(|id| {
                    desc_vals
                        .get(id)
                        .or_else(|| self.global_desc_origins.get(id))
                });
                self.emit_image_op(tracked, meta);
                continue;
            }

            if let Some((is_read, is_write, ptr_idx)) = classify_atomic_op(inst.opcode)
                && let Some(&ptr_id) = ops.get(ptr_idx)
            {
                let tracked = desc_vals
                    .get(&ptr_id)
                    .or_else(|| self.global_desc_origins.get(&ptr_id));
                let is_img_atomic = tracked.is_some_and(|set| {
                    set.items.iter().any(|item| {
                        matches!(
                            item,
                            TrackedOrigin::Resource {
                                texel_ptr: true,
                                ..
                            }
                        )
                    })
                });
                if is_img_atomic {
                    self.emit_image_op(
                        tracked,
                        ImageOpMeta {
                            op: ImageOpKind::Atomic,
                            is_read,
                            is_write,
                            is_dref: false,
                            is_sparse: false,
                            expects_sampler: false,
                        },
                    );
                }
                if is_write {
                    self.record_output_write(ptr_id, &out_vals, &val_types);
                }
                continue;
            }

            if matches!(inst.opcode, OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED)
                && let Some(&ptr_id) = ops.first()
            {
                self.record_output_write(ptr_id, &out_vals, &val_types);
            }
        }

        self.call_stack.pop();
        (ret_desc, ret_out)
    }

    fn record_output_write(
        &mut self,
        ptr_id: u32,
        out_vals: &HashMap<u32, OutputPtrTarget>,
        val_types: &HashMap<u32, u32>,
    ) {
        let target = out_vals
            .get(&ptr_id)
            .or_else(|| self.global_output_targets.get(&ptr_id))
            .copied();
        match target {
            Some(OutputPtrTarget::PrimitiveId | OutputPtrTarget::PrimitiveIdElem { .. }) => {
                self.prim_id_written = true
            }
            Some(OutputPtrTarget::StructWithPrimId {
                array_levels: 0, ..
            }) => self.prim_id_written = true,
            Some(OutputPtrTarget::PrimitiveIdArray { .. })
            | Some(OutputPtrTarget::StructWithPrimId { .. })
            | Some(OutputPtrTarget::AmbiguousOutput) => {
                self.prim_id_unprovable = true;
            }
            Some(OutputPtrTarget::OtherOutput) => {}
            None => {
                if let Some(ty_id) = val_types.get(&ptr_id)
                    && self.output_ptr_types.contains(ty_id)
                {
                    self.prim_id_unprovable = true;
                }
            }
        }
    }
}

pub fn reflect_spirv_bytes(
    bytes: &[u8],
    execution_model: u32,
    entry_name: Option<&str>,
) -> Result<ProgramInterface, SpirvReflectError> {
    if (bytes.len() & 3) != 0 {
        return Err(SpirvReflectError::UnalignedBytes { bytes: bytes.len() });
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    reflect_spirv(&words, execution_model, entry_name)
}

pub fn reflect_spirv(
    words: &[u32],
    execution_model: u32,
    entry_name: Option<&str>,
) -> Result<ProgramInterface, SpirvReflectError> {
    if words.len() < 5 {
        return Err(SpirvReflectError::TooShort { words: words.len() });
    }
    if words[0] != spv::MAGIC {
        return Err(SpirvReflectError::BadMagic(words[0]));
    }
    let version = words[1];

    let mut capabilities: Vec<u32> = Vec::new();
    let mut entry_points: Vec<RawEntryPoint> = Vec::new();
    let mut raw_exec_modes: Vec<(u32, ExecutionModeEntry)> = Vec::new();
    let mut decorations: HashMap<u32, Decorations> = HashMap::new();
    let mut member_decorations: HashMap<(u32, u32), Decorations> = HashMap::new();
    let mut group_decorates: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut group_member_decorates: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
    let mut raw_types: HashMap<u32, RawType> = HashMap::new();
    let mut raw_constants: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    let mut raw_null_constants: Vec<(u32, u32)> = Vec::new();
    let mut global_vars: Vec<RawGlobalVar> = Vec::new();
    let mut functions: HashMap<u32, RawFunction> = HashMap::new();

    let mut cur_func: Option<(u32, RawFunction)> = None;
    let mut pos = 5usize;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let opcode = (head & 0xFFFF) as u16;
        if wc == 0 {
            return Err(SpirvReflectError::ZeroWordCount { word_index: pos });
        }
        let Some(end) = pos.checked_add(wc) else {
            return Err(SpirvReflectError::TruncatedInstruction {
                word_index: pos,
                word_count: wc,
                total_words: words.len(),
            });
        };
        if end > words.len() {
            return Err(SpirvReflectError::TruncatedInstruction {
                word_index: pos,
                word_count: wc,
                total_words: words.len(),
            });
        }
        let op_start = pos + 1;
        let ops = &words[op_start..end];

        if let Some((fn_id, mut func)) = cur_func.take() {
            match opcode {
                OP_FUNCTION_END => {
                    functions.insert(fn_id, func);
                }
                OP_FUNCTION => {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "nested OpFunction before OpFunctionEnd",
                    });
                }
                OP_FUNCTION_PARAMETER => {
                    let Some(&param_id) = ops.get(1) else {
                        return Err(SpirvReflectError::MalformedOperand {
                            word_index: pos,
                            opcode,
                            detail: "OpFunctionParameter missing id",
                        });
                    };
                    func.param_ids.push(param_id);
                    cur_func = Some((fn_id, func));
                }
                _ => {
                    if opcode == OP_FUNCTION_CALL
                        && let Some(&callee) = ops.get(2)
                    {
                        func.callees.push(callee);
                    }
                    func.insts.push(RawInst {
                        opcode,
                        operand_start: op_start,
                        operand_end: end,
                    });
                    cur_func = Some((fn_id, func));
                }
            }
            pos = end;
            continue;
        }

        match opcode {
            OP_CAPABILITY => {
                let Some(&cap) = ops.first() else {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpCapability missing capability operand",
                    });
                };
                if !capabilities.contains(&cap) {
                    capabilities.push(cap);
                }
            }
            OP_ENTRY_POINT => {
                let (Some(&model), Some(&fn_id)) = (ops.first(), ops.get(1)) else {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpEntryPoint missing model or entry id",
                    });
                };
                let (name, iface_start) = decode_spirv_string(ops, 2, pos, opcode)?;
                let interface_ids = ops.get(iface_start..).unwrap_or(&[]).to_vec();
                entry_points.push(RawEntryPoint {
                    execution_model: model,
                    entry_function_id: fn_id,
                    name,
                    interface_ids,
                });
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                let (Some(&fn_id), Some(&mode)) = (ops.first(), ops.get(1)) else {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpExecutionMode missing entry id or mode",
                    });
                };
                raw_exec_modes.push((
                    fn_id,
                    ExecutionModeEntry {
                        mode,
                        operands: ops.get(2..).unwrap_or(&[]).to_vec(),
                        is_id: opcode == OP_EXECUTION_MODE_ID,
                    },
                ));
            }
            OP_DECORATE => {
                let (Some(&target), Some(&dec)) = (ops.first(), ops.get(1)) else {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpDecorate missing target or decoration",
                    });
                };
                decorations
                    .entry(target)
                    .or_default()
                    .apply(dec, ops.get(2..).unwrap_or(&[]));
            }
            OP_MEMBER_DECORATE => {
                let (Some(&ty), Some(&member), Some(&dec)) =
                    (ops.first(), ops.get(1), ops.get(2))
                else {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpMemberDecorate missing operands",
                    });
                };
                member_decorations
                    .entry((ty, member))
                    .or_default()
                    .apply(dec, ops.get(3..).unwrap_or(&[]));
            }
            OP_GROUP_DECORATE => {
                if let Some(&group_id) = ops.first() {
                    group_decorates.push((group_id, ops.get(1..).unwrap_or(&[]).to_vec()));
                }
            }
            OP_GROUP_MEMBER_DECORATE => {
                if let Some(&group_id) = ops.first() {
                    let rest = ops.get(1..).unwrap_or(&[]);
                    let mut pairs = Vec::new();
                    let mut i = 0;
                    while i + 1 < rest.len() {
                        pairs.push((rest[i], rest[i + 1]));
                        i += 2;
                    }
                    group_member_decorates.push((group_id, pairs));
                }
            }
            OP_TYPE_VOID => {
                if let Some(&id) = ops.first() {
                    raw_types.insert(id, RawType::Void);
                }
            }
            OP_TYPE_BOOL => {
                if let Some(&id) = ops.first() {
                    raw_types.insert(id, RawType::Bool);
                }
            }
            OP_TYPE_INT => {
                if let (Some(&id), Some(&width), Some(&signedness)) =
                    (ops.first(), ops.get(1), ops.get(2))
                {
                    raw_types.insert(
                        id,
                        RawType::Int {
                            width,
                            signed: signedness != 0,
                        },
                    );
                }
            }
            OP_TYPE_FLOAT => {
                if let (Some(&id), Some(&width)) = (ops.first(), ops.get(1)) {
                    raw_types.insert(id, RawType::Float { width });
                }
            }
            OP_TYPE_VECTOR => {
                if let (Some(&id), Some(&elem_id), Some(&count)) =
                    (ops.first(), ops.get(1), ops.get(2))
                {
                    raw_types.insert(id, RawType::Vector { elem_id, count });
                }
            }
            OP_TYPE_MATRIX => {
                if let (Some(&id), Some(&col_id), Some(&cols)) =
                    (ops.first(), ops.get(1), ops.get(2))
                {
                    raw_types.insert(id, RawType::Matrix { col_id, cols });
                }
            }
            OP_TYPE_IMAGE => {
                if ops.len() < 8 {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpTypeImage requires at least 8 operands",
                    });
                }
                raw_types.insert(
                    ops[0],
                    RawType::Image {
                        sampled_type_id: ops[1],
                        dim: ops[2],
                        depth: ops[3],
                        arrayed: ops[4] != 0,
                        multisampled: ops[5] != 0,
                        sampled: ops[6],
                        format: ops[7],
                        access_qualifier: ops.get(8).copied(),
                    },
                );
            }
            OP_TYPE_SAMPLER => {
                if let Some(&id) = ops.first() {
                    raw_types.insert(id, RawType::Sampler);
                }
            }
            OP_TYPE_SAMPLED_IMAGE => {
                if let (Some(&id), Some(&image_type_id)) = (ops.first(), ops.get(1)) {
                    raw_types.insert(id, RawType::SampledImage { image_type_id });
                }
            }
            OP_TYPE_ARRAY => {
                if let (Some(&id), Some(&elem_id), Some(&len_id)) =
                    (ops.first(), ops.get(1), ops.get(2))
                {
                    raw_types.insert(id, RawType::Array { elem_id, len_id });
                }
            }
            OP_TYPE_RUNTIME_ARRAY => {
                if let (Some(&id), Some(&elem_id)) = (ops.first(), ops.get(1)) {
                    raw_types.insert(id, RawType::RuntimeArray { elem_id });
                }
            }
            OP_TYPE_STRUCT => {
                if let Some(&id) = ops.first() {
                    raw_types.insert(
                        id,
                        RawType::Struct {
                            member_type_ids: ops.get(1..).unwrap_or(&[]).to_vec(),
                        },
                    );
                }
            }
            OP_TYPE_OPAQUE => {
                if let Some(&id) = ops.first() {
                    raw_types.insert(id, RawType::Opaque);
                }
            }
            OP_TYPE_POINTER => {
                if let (Some(&id), Some(&storage_class), Some(&pointee_id)) =
                    (ops.first(), ops.get(1), ops.get(2))
                {
                    raw_types.insert(
                        id,
                        RawType::Pointer {
                            storage_class,
                            pointee_id,
                        },
                    );
                }
            }
            OP_TYPE_FORWARD_POINTER => {
                if let Some(&id) = ops.first() {
                    raw_types.entry(id).or_insert(RawType::Opaque);
                }
            }
            OP_TYPE_ACCELERATION_STRUCTURE_KHR => {
                if let Some(&id) = ops.first() {
                    raw_types.insert(id, RawType::AccelerationStructure);
                }
            }
            OP_CONSTANT => {
                if let (Some(&ty_id), Some(&id)) = (ops.first(), ops.get(1)) {
                    raw_constants.push((ty_id, id, ops.get(2..).unwrap_or(&[]).to_vec()));
                }
            }
            OP_CONSTANT_NULL => {
                if let (Some(&ty_id), Some(&id)) = (ops.first(), ops.get(1)) {
                    raw_null_constants.push((ty_id, id));
                }
            }
            OP_VARIABLE => {
                let (Some(&result_type_id), Some(&id), Some(&storage_class)) =
                    (ops.first(), ops.get(1), ops.get(2))
                else {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpVariable requires type, id, and storage class",
                    });
                };
                global_vars.push(RawGlobalVar {
                    id,
                    result_type_id,
                    storage_class,
                });
            }
            OP_FUNCTION => {
                let Some(&fn_id) = ops.get(1) else {
                    return Err(SpirvReflectError::MalformedOperand {
                        word_index: pos,
                        opcode,
                        detail: "OpFunction missing result id",
                    });
                };
                cur_func = Some((
                    fn_id,
                    RawFunction {
                        param_ids: Vec::new(),
                        insts: Vec::new(),
                        callees: Vec::new(),
                    },
                ));
            }
            _ => {}
        }
        pos = end;
    }

    if cur_func.is_some() {
        return Err(SpirvReflectError::MalformedOperand {
            word_index: words.len().saturating_sub(1),
            opcode: OP_FUNCTION,
            detail: "OpFunction missing matching OpFunctionEnd",
        });
    }

    for (group_id, targets) in group_decorates {
        if let Some(group_dec) = decorations.get(&group_id).cloned() {
            for t in targets {
                decorations.entry(t).or_default().merge_from(&group_dec);
            }
        }
    }
    for (group_id, pairs) in group_member_decorates {
        if let Some(group_dec) = decorations.get(&group_id).cloned() {
            for (ty, member) in pairs {
                member_decorations
                    .entry((ty, member))
                    .or_default()
                    .merge_from(&group_dec);
            }
        }
    }

    let matched_ep = entry_points
        .iter()
        .find(|ep| {
            ep.execution_model == execution_model
                && entry_name.is_none_or(|want| ep.name == want)
        })
        .ok_or_else(|| SpirvReflectError::EntryPointNotFound {
            execution_model,
            entry_name: entry_name.map(str::to_owned),
        })?
        .clone();

    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    for (ty_id, id, literals) in raw_constants {
        if let Some(RawType::Int { width, signed }) = raw_types.get(&ty_id) {
            if *width <= 32 && literals.len() == 1 {
                let v = literals[0];
                if !*signed || (v as i32) >= 0 {
                    const_u32.insert(id, v);
                }
            } else if *width == 64 && literals.len() == 2 {
                let v = u64::from(literals[0]) | (u64::from(literals[1]) << 32);
                let ok = if *signed {
                    (v as i64) >= 0 && v <= u64::from(u32::MAX)
                } else {
                    v <= u64::from(u32::MAX)
                };
                if ok {
                    const_u32.insert(id, v as u32);
                }
            }
        }
    }
    for (ty_id, id) in raw_null_constants {
        if matches!(raw_types.get(&ty_id), Some(RawType::Int { .. })) {
            const_u32.insert(id, 0);
        }
    }

    let mut reachable_functions = Vec::new();
    let mut visited_fns = HashSet::new();
    let mut queue = VecDeque::new();
    if visited_fns.insert(matched_ep.entry_function_id) {
        queue.push_back(matched_ep.entry_function_id);
    }
    while let Some(fid) = queue.pop_front() {
        reachable_functions.push(fid);
        if let Some(f) = functions.get(&fid) {
            for &callee in &f.callees {
                if visited_fns.insert(callee) {
                    queue.push_back(callee);
                }
            }
        }
    }

    let execution_modes = raw_exec_modes
        .into_iter()
        .filter(|(fid, _)| *fid == matched_ep.entry_function_id)
        .map(|(_, entry)| entry)
        .collect();

    let entry_iface_set: HashSet<u32> = matched_ep.interface_ids.iter().copied().collect();
    let mut variables = Vec::new();
    let mut push_constants = Vec::new();
    let mut image_decls = Vec::new();
    let mut global_image_decls: HashMap<u32, ImageDecl> = HashMap::new();
    let mut global_desc_origins: HashMap<u32, TrackedSet> = HashMap::new();
    let mut global_output_targets: HashMap<u32, OutputPtrTarget> = HashMap::new();
    let mut has_prim_id_output_decl = false;
    let mut visiting = Vec::new();

    for gv in &global_vars {
        let is_interface_storage = matches!(
            gv.storage_class,
            spv::storage::UNIFORM_CONSTANT
                | spv::storage::INPUT
                | spv::storage::UNIFORM
                | spv::storage::OUTPUT
                | spv::storage::PUSH_CONSTANT
                | spv::storage::STORAGE_BUFFER
        );
        if !is_interface_storage {
            continue;
        }
        let pointee_ty_id = match raw_types.get(&gv.result_type_id) {
            Some(RawType::Pointer { pointee_id, .. }) => *pointee_id,
            _ => gv.result_type_id,
        };
        let pointee_ty = resolve_type(
            pointee_ty_id,
            &raw_types,
            &const_u32,
            &decorations,
            &member_decorations,
            &mut visiting,
            0,
        )?;
        let dec = decorations.get(&gv.id).cloned().unwrap_or_default();

        if gv.storage_class == spv::storage::PUSH_CONSTANT {
            push_constants.push(build_push_block_layout(gv.id, &pointee_ty));
        }

        if matches!(
            gv.storage_class,
            spv::storage::UNIFORM_CONSTANT
                | spv::storage::UNIFORM
                | spv::storage::STORAGE_BUFFER
        ) {
            let (array_depth, is_combined) = descriptor_array_depth(&pointee_ty);
            if let Some((decl, combined, img_array_depth)) = extract_image_decl(&pointee_ty, &dec) {
                image_decls.push(decl);
                global_image_decls.insert(gv.id, decl);
                let direct = DescriptorOrigin::Direct {
                    set: decl.set,
                    binding: decl.binding,
                    elem: ElemIndex::Fixed(0),
                };
                let origin = if combined {
                    TrackedOrigin::Combined {
                        image: direct,
                        image_var: Some(gv.id),
                        sampler: direct,
                        array_depth: img_array_depth,
                    }
                } else {
                    TrackedOrigin::Resource {
                        origin: direct,
                        var_id: Some(gv.id),
                        array_depth: img_array_depth,
                        texel_ptr: false,
                    }
                };
                global_desc_origins.insert(gv.id, TrackedSet::single(origin));
            } else if let (Some(set), Some(binding)) = (dec.descriptor_set, dec.binding) {
                let direct = DescriptorOrigin::Direct {
                    set,
                    binding,
                    elem: ElemIndex::Fixed(0),
                };
                let origin = if is_combined {
                    TrackedOrigin::Combined {
                        image: direct,
                        image_var: Some(gv.id),
                        sampler: direct,
                        array_depth,
                    }
                } else {
                    TrackedOrigin::Resource {
                        origin: direct,
                        var_id: Some(gv.id),
                        array_depth,
                        texel_ptr: false,
                    }
                };
                global_desc_origins.insert(gv.id, TrackedSet::single(origin));
            } else {
                global_desc_origins.insert(
                    gv.id,
                    TrackedSet::single(TrackedOrigin::Resource {
                        origin: DescriptorOrigin::Unresolved,
                        var_id: Some(gv.id),
                        array_depth,
                        texel_ptr: false,
                    }),
                );
            }
        }

        let in_entry = entry_iface_set.contains(&gv.id);
        if gv.storage_class == spv::storage::OUTPUT && in_entry {
            let target = if dec.builtin == Some(spv::builtin::PRIMITIVE_ID) {
                has_prim_id_output_decl = true;
                match &pointee_ty {
                    InterfaceType::Array { len, .. } => OutputPtrTarget::PrimitiveIdArray { len: *len },
                    _ => OutputPtrTarget::PrimitiveId,
                }
            } else {
                let mut cur_ty = &pointee_ty;
                let mut array_levels = 0u32;
                let mut outer_len = None;
                while let InterfaceType::Array { elem, len, .. } = cur_ty {
                    if array_levels == 0 {
                        outer_len = *len;
                    }
                    array_levels += 1;
                    cur_ty = elem;
                }
                if let InterfaceType::Struct { members } = cur_ty
                    && let Some(m) = members
                        .iter()
                        .find(|m| m.decorations.builtin == Some(spv::builtin::PRIMITIVE_ID))
                {
                    has_prim_id_output_decl = true;
                    OutputPtrTarget::StructWithPrimId {
                        prim_member_idx: m.index,
                        array_levels,
                        outer_len,
                        elem_idx: None,
                    }
                } else {
                    OutputPtrTarget::OtherOutput
                }
            };
            global_output_targets.insert(gv.id, target);
        }

        variables.push(InterfaceVariable {
            id: gv.id,
            storage_class: gv.storage_class,
            ty: pointee_ty,
            decorations: dec,
            in_entry_interface: in_entry,
        });
    }

    let output_ptr_types: HashSet<u32> = raw_types
        .iter()
        .filter_map(|(&id, ty)| match ty {
            RawType::Pointer {
                storage_class: spv::storage::OUTPUT,
                ..
            } => Some(id),
            _ => None,
        })
        .collect();

    let mut tracer = TraceContext {
        words,
        functions: &functions,
        const_u32: &const_u32,
        global_desc_origins: &global_desc_origins,
        global_image_decls: &global_image_decls,
        global_output_targets: &global_output_targets,
        output_ptr_types: &output_ptr_types,
        image_uses: Vec::new(),
        seen_uses: HashSet::new(),
        prim_id_written: false,
        prim_id_unprovable: false,
        call_stack: Vec::new(),
    };
    tracer.eval_function(matched_ep.entry_function_id, &[], &[], true);

    let needs_prim_id = matches!(
        execution_model,
        spv::exec_model::GEOMETRY | spv::exec_model::MESH_EXT | spv::exec_model::MESH_NV
    );
    let primitive_id_write = if !needs_prim_id {
        PrimitiveIdWriteStatus::NotRequired
    } else if !has_prim_id_output_decl {
        PrimitiveIdWriteStatus::NotWritten
    } else {
        prove_entry_primitive_id_write(
            words,
            functions.get(&matched_ep.entry_function_id),
            &raw_types,
            &global_output_targets,
            &output_ptr_types,
            &const_u32,
            tracer.prim_id_written,
            tracer.prim_id_unprovable,
        )
    };

    Ok(ProgramInterface {
        version,
        execution_model: matched_ep.execution_model,
        entry_function_id: matched_ep.entry_function_id,
        entry_name: matched_ep.name,
        entry_interface_ids: matched_ep.interface_ids,
        capabilities,
        execution_modes,
        reachable_functions,
        variables,
        push_constants,
        image_decls,
        image_uses: tracer.image_uses,
        primitive_id_write,
    })
}

fn prove_entry_primitive_id_write(
    words: &[u32],
    entry: Option<&RawFunction>,
    raw_types: &HashMap<u32, RawType>,
    global_output_targets: &HashMap<u32, OutputPtrTarget>,
    output_ptr_types: &HashSet<u32>,
    const_u32: &HashMap<u32, u32>,
    any_written: bool,
    any_unprovable: bool,
) -> PrimitiveIdWriteStatus {
    const OP_LABEL: u16 = 248;
    const OP_BRANCH: u16 = 249;
    const OP_BRANCH_CONDITIONAL: u16 = 250;
    const OP_SWITCH: u16 = 251;
    const OP_KILL: u16 = 252;
    const OP_RETURN: u16 = 253;
    const OP_RETURN_VALUE: u16 = 254;
    const OP_UNREACHABLE: u16 = 255;
    const OP_EMIT_VERTEX: u16 = 218;
    const OP_EMIT_STREAM_VERTEX: u16 = 220;
    const OP_TERMINATE_INVOCATION: u16 = 4416;
    const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
    let Some(func) = entry else {
        return if any_written || any_unprovable {
            PrimitiveIdWriteStatus::Unprovable
        } else {
            PrimitiveIdWriteStatus::NotWritten
        };
    };
    let mut required_mask: u64 = 1;
    let mut prim_decl_count = 0usize;
    let mut decl_unprovable = false;
    for &t in global_output_targets.values() {
        match t {
            OutputPtrTarget::PrimitiveId => {
                prim_decl_count += 1;
                required_mask = 1;
            }
            OutputPtrTarget::StructWithPrimId { array_levels: 0, .. } => {
                prim_decl_count += 1;
                required_mask = 1;
            }
            OutputPtrTarget::PrimitiveIdArray { len: Some(n) }
            | OutputPtrTarget::StructWithPrimId {
                array_levels: 1,
                outer_len: Some(n),
                ..
            } => {
                prim_decl_count += 1;
                if n == 0 || n > 64 {
                    decl_unprovable = true;
                } else {
                    required_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
                }
            }
            OutputPtrTarget::PrimitiveIdArray { len: None }
            | OutputPtrTarget::StructWithPrimId {
                array_levels: 1..,
                ..
            } => {
                prim_decl_count += 1;
                decl_unprovable = true;
            }
            OutputPtrTarget::OtherOutput
            | OutputPtrTarget::PrimitiveIdElem { .. }
            | OutputPtrTarget::AmbiguousOutput => {}
        }
    }
    if prim_decl_count > 1 {
        decl_unprovable = true;
    }
    let mut out_vals = global_output_targets.clone();
    let mut val_types: HashMap<u32, u32> = HashMap::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let head = words[idx];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        if wc == 0 || idx + wc > words.len() {
            break;
        }
        let ops = &words[idx + 1..idx + wc];
        if matches!(op, OP_CONSTANT | OP_CONSTANT_NULL | OP_VARIABLE | OP_FUNCTION_PARAMETER)
            && let (Some(&ty), Some(&res)) = (ops.first(), ops.get(1))
        {
            val_types.insert(res, ty);
        }
        idx += wc;
    }
    let mut blocks: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut label_to_idx: HashMap<u32, usize> = HashMap::new();
    for (i, inst) in func.insts.iter().enumerate() {
        let ops = &words[inst.operand_start..inst.operand_end];
        if inst.opcode == OP_LABEL {
            if let Some(&lbl) = ops.first() {
                let idx = blocks.len();
                label_to_idx.insert(lbl, idx);
                blocks.push((lbl, Vec::new()));
            }
            continue;
        }
        if let Some((_, list)) = blocks.last_mut() {
            list.push(i);
        }
        if let (Some(&ty), Some(&res)) = (ops.first(), ops.get(1))
            && !matches!(inst.opcode, OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_RETURN_VALUE)
        {
            val_types.insert(res, ty);
        }
        match inst.opcode {
            OP_COPY_OBJECT => {
                if let (Some(&res), Some(&src)) = (ops.get(1), ops.get(2))
                    && let Some(&t) = out_vals.get(&src)
                {
                    out_vals.insert(res, t);
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if let (Some(&res), Some(&base)) = (ops.get(1), ops.get(2))
                    && let Some(&bt) = out_vals.get(&base)
                {
                    let next = apply_output_access_chain(bt, ops.get(3..).unwrap_or(&[]), const_u32);
                    out_vals.insert(res, next);
                }
            }
            _ => {}
        }
    }
    if blocks.is_empty() {
        return if any_written || any_unprovable {
            PrimitiveIdWriteStatus::Unprovable
        } else {
            PrimitiveIdWriteStatus::NotWritten
        };
    }
    let n = blocks.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut block_gen = vec![0u64; n];
    let mut block_kill = vec![false; n];
    let mut block_exits = vec![false; n];
    let mut block_first_emit_needs_mask = vec![0u64; n];
    let mut block_emit_after_emit_without_write = vec![false; n];
    let mut block_has_emit = vec![false; n];
    let mut block_unprovable = vec![false; n];
    let mut saw_unprovable = any_unprovable || decl_unprovable;
    let mut saw_write = any_written;
    for (bi, (_, inst_idxs)) in blocks.iter().enumerate() {
        let mut wrote_since_emit: u64 = 0;
        let mut seen_emit = false;
        let mut terminated = false;
        for &ii in inst_idxs {
            let inst = &func.insts[ii];
            let ops = &words[inst.operand_start..inst.operand_end];
            match inst.opcode {
                OP_STORE => {
                    if let Some(&ptr) = ops.first() {
                        match out_vals.get(&ptr).copied() {
                            Some(OutputPtrTarget::PrimitiveId)
                            | Some(OutputPtrTarget::StructWithPrimId {
                                array_levels: 0,
                                outer_len: None,
                                ..
                            }) => {
                                wrote_since_emit |= 1u64;
                                saw_write = true;
                            }
                            Some(OutputPtrTarget::PrimitiveIdElem { idx, len })
                            | Some(OutputPtrTarget::StructWithPrimId {
                                array_levels: 0,
                                outer_len: Some(len),
                                elem_idx: Some(idx),
                                ..
                            }) => {
                                saw_write = true;
                                if idx < 64 && idx < len {
                                    wrote_since_emit |= 1u64 << idx;
                                } else {
                                    saw_unprovable = true;
                                    block_unprovable[bi] = true;
                                }
                            }
                            Some(OutputPtrTarget::PrimitiveIdArray { .. })
                            | Some(OutputPtrTarget::StructWithPrimId { .. })
                            | Some(OutputPtrTarget::AmbiguousOutput) => {
                                saw_unprovable = true;
                                block_unprovable[bi] = true;
                            }
                            None if val_types.get(&ptr).is_some_and(|t| output_ptr_types.contains(t)) => {
                                saw_unprovable = true;
                                block_unprovable[bi] = true;
                            }
                            _ => {}
                        }
                    }
                }
                OP_FUNCTION_CALL => {
                    saw_unprovable = true;
                    block_unprovable[bi] = true;
                }
                OP_EMIT_VERTEX | OP_EMIT_STREAM_VERTEX => {
                    block_has_emit[bi] = true;
                    let missing = required_mask & !wrote_since_emit;
                    if missing != 0 {
                        if seen_emit {
                            block_emit_after_emit_without_write[bi] = true;
                        } else {
                            block_first_emit_needs_mask[bi] |= missing;
                        }
                    }
                    wrote_since_emit = 0;
                    seen_emit = true;
                }
                OP_BRANCH => {
                    terminated = true;
                    if let Some(&t) = ops.first()
                        && let Some(&ti) = label_to_idx.get(&t)
                    {
                        succs[bi].push(ti);
                    }
                }
                OP_BRANCH_CONDITIONAL => {
                    terminated = true;
                    for &t in ops.iter().skip(1).take(2) {
                        if let Some(&ti) = label_to_idx.get(&t)
                            && !succs[bi].contains(&ti)
                        {
                            succs[bi].push(ti);
                        }
                    }
                }
                OP_SWITCH => {
                    terminated = true;
                    if let Some(&def) = ops.get(1)
                        && let Some(&ti) = label_to_idx.get(&def)
                        && !succs[bi].contains(&ti)
                    {
                        succs[bi].push(ti);
                    }
                    let lit_words = ops
                        .first()
                        .and_then(|sel| val_types.get(sel))
                        .and_then(|ty| raw_types.get(ty))
                        .and_then(|rt| match rt {
                            RawType::Int { width, .. } if *width > 0 && *width <= 64 => {
                                Some((*width as usize).div_ceil(32))
                            }
                            _ => None,
                        });
                    if let Some(lw) = lit_words {
                        let mut k = 2usize;
                        while k + lw < ops.len() {
                            let target = ops[k + lw];
                            if let Some(&ti) = label_to_idx.get(&target)
                                && !succs[bi].contains(&ti)
                            {
                                succs[bi].push(ti);
                            }
                            k += lw + 1;
                        }
                    } else {
                        saw_unprovable = true;
                        block_unprovable[bi] = true;
                    }
                }
                OP_RETURN | OP_RETURN_VALUE | OP_EMIT_MESH_TASKS_EXT => {
                    terminated = true;
                    block_exits[bi] = true;
                }
                OP_KILL | OP_UNREACHABLE | OP_TERMINATE_INVOCATION => {
                    terminated = true;
                }
                _ => {}
            }
        }
        block_gen[bi] = wrote_since_emit;
        block_kill[bi] = seen_emit;
        if !terminated {
            block_exits[bi] = true;
        }
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            preds[v].push(u);
            if !reachable[v] {
                reachable[v] = true;
                stack.push(v);
            }
        }
    }
    let mut must_in = vec![0u64; n];
    let mut must_out = vec![0u64; n];
    for bi in 0..n {
        if reachable[bi] {
            must_in[bi] = if bi == 0 { 0 } else { u64::MAX };
            must_out[bi] = block_gen[bi] | if block_kill[bi] { 0 } else { must_in[bi] };
        }
    }
    for _ in 0..=n {
        let mut changed = false;
        for bi in 0..n {
            if !reachable[bi] {
                continue;
            }
            let new_in = if bi == 0 {
                0
            } else {
                let mut has_pred = false;
                let mut acc = u64::MAX;
                for &p in &preds[bi] {
                    if reachable[p] {
                        has_pred = true;
                        acc &= must_out[p];
                    }
                }
                if has_pred { acc } else { 0 }
            };
            let new_out = block_gen[bi] | if block_kill[bi] { 0 } else { new_in };
            if new_in != must_in[bi] || new_out != must_out[bi] {
                must_in[bi] = new_in;
                must_out[bi] = new_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let any_reachable_emit = (0..n).any(|bi| reachable[bi] && block_has_emit[bi]);
    let any_reachable_unprovable =
        any_unprovable || decl_unprovable || (0..n).any(|bi| reachable[bi] && block_unprovable[bi]);
    let mut has_reachable_exit = false;
    let mut all_paths_proven = true;
    for bi in 0..n {
        if !reachable[bi] {
            continue;
        }
        if block_emit_after_emit_without_write[bi] {
            all_paths_proven = false;
        }
        if (block_first_emit_needs_mask[bi] & !must_in[bi]) != 0 {
            all_paths_proven = false;
        }
        if block_exits[bi] {
            has_reachable_exit = true;
            if !any_reachable_emit && (must_out[bi] & required_mask) != required_mask {
                all_paths_proven = false;
            }
        }
    }
    if has_reachable_exit && all_paths_proven && !any_reachable_unprovable {
        PrimitiveIdWriteStatus::ProvenWritten
    } else if saw_write || saw_unprovable {
        PrimitiveIdWriteStatus::Unprovable
    } else {
        PrimitiveIdWriteStatus::NotWritten
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    fn spv_inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let wc = (operands.len() + 1) as u32;
        let mut out = Vec::with_capacity(operands.len() + 1);
        out.push((wc << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
        out
    }

    fn spv_string_words(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while (bytes.len() & 3) != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn spv_module(bound: u32, insts: &[Vec<u32>]) -> Vec<u32> {
        let mut words = vec![spv::MAGIC, 0x0001_0600, 0, bound, 0];
        for inst in insts {
            words.extend_from_slice(inst);
        }
        words
    }

    #[test]
    fn parity_gate_disabled_does_not_evaluate_closure() {
        let _guard = ThreadOverrideGuard::set(false);
        let gate = ParityGate::with_env("VSV_PARITY_TEST_UNSET_NEVER_SET");
        assert!(!gate.is_enabled());
        gate.run_if_enabled(
            || panic!("register_local must not run when disabled"),
            || panic!("closure must not run when disabled"),
        );

        let mut registered = false;
        let mut ran = false;
        {
            let _on = ThreadOverrideGuard::set(true);
            assert!(gate.is_enabled());
            gate.run_if_enabled(
                || registered = true,
                || ran = true,
            );
        }
        assert!(registered);
        assert!(ran);
        assert!(!gate.is_enabled());
    }

    #[test]
    fn parity_gate_override_restores_on_unwind() {
        let _outer = ThreadOverrideGuard::set(false);
        let gate = ParityGate::with_env("VSV_PARITY_TEST_UNSET_UNWIND");
        let res = std::panic::catch_unwind(|| {
            let _inner = ThreadOverrideGuard::set(true);
            assert!(gate.is_enabled());
            panic!("intentional unwind");
        });
        assert!(res.is_err());
        assert!(!gate.is_enabled());
    }

    #[test]
    fn parity_lease_reentrant_same_thread_does_not_block() {
        let tracker = LeaseTracker::new();
        assert!(!tracker.current_thread_holds_lease());
        let lease_outer = tracker.try_acquire().expect("first lease");
        assert!(tracker.current_thread_holds_lease());
        assert_eq!(tracker.active_count(), 1);
        assert_eq!(tracker.begin_drain(), DrainOutcome::ReentrantSameThread);
        assert!(!tracker.is_draining());

        let lease_inner = tracker.try_acquire().expect("nested lease");
        assert_eq!(tracker.active_count(), 2);
        drop(lease_inner);
        assert!(tracker.current_thread_holds_lease());
        assert_eq!(tracker.begin_drain(), DrainOutcome::ReentrantSameThread);

        drop(lease_outer);
        assert!(!tracker.current_thread_holds_lease());
        assert_eq!(tracker.active_count(), 0);
        assert_eq!(tracker.begin_drain(), DrainOutcome::Drained);
        assert!(tracker.is_draining());
        assert!(tracker.try_acquire().is_none());
    }

    #[test]
    fn parity_lease_cross_thread_drains_cleanly() {
        let tracker = Arc::new(LeaseTracker::new());
        let acquired = Arc::new(Barrier::new(2));
        let release_tx_rx = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = release_tx_rx;

        let t_worker = Arc::clone(&tracker);
        let b_worker = Arc::clone(&acquired);
        let worker = std::thread::spawn(move || {
            let lease = t_worker.try_acquire().expect("worker lease");
            assert!(t_worker.current_thread_holds_lease());
            b_worker.wait();
            release_rx.recv().expect("release signal");
            drop(lease);
            assert!(!t_worker.current_thread_holds_lease());
            assert!(t_worker.try_acquire().is_none());
        });

        acquired.wait();
        assert!(!tracker.current_thread_holds_lease());
        assert_eq!(tracker.active_count(), 1);

        let t_drain = Arc::clone(&tracker);
        let (drained_tx, drained_rx) = std::sync::mpsc::channel();
        let drainer = std::thread::spawn(move || {
            let outcome = t_drain.begin_drain();
            drained_tx.send(outcome).expect("send drain outcome");
        });

        while !tracker.is_draining() {
            std::thread::yield_now();
        }
        assert!(drained_rx.try_recv().is_err());
        assert!(tracker.try_acquire().is_none());
        release_tx.send(()).expect("signal worker release");

        assert_eq!(drained_rx.recv().expect("drain result"), DrainOutcome::Drained);
        worker.join().expect("worker join");
        drainer.join().expect("drainer join");
        assert_eq!(tracker.active_count(), 0);
    }

    #[test]
    fn parity_summary_emits_all_nine_rows_and_status() {
        let entries = vec![
            ("parity.replacement".to_owned(), "witness".to_owned(), 12),
            ("parity.view".to_owned(), "witness".to_owned(), 5),
            ("parity.view".to_owned(), "incomplete_dynamic".to_owned(), 2),
            ("parity.heap".to_owned(), "witness".to_owned(), 3),
            ("parity.heap".to_owned(), "slot_mismatch".to_owned(), 1),
            ("parity.heap".to_owned(), "incomplete".to_owned(), 4),
            ("unrelated.sub".to_owned(), "fault".to_owned(), 99),
        ];
        let report = build_report(
            &entries,
            true,
            Some("reentrant drain on shutdown".to_owned()),
        );
        assert_eq!(report.rows.len(), 9);
        assert_eq!(
            report.rows.iter().map(|r| r.validator).collect::<Vec<_>>(),
            vec![
                "replacement",
                "view",
                "heap",
                "indirect",
                "linkage",
                "pso",
                "sampler",
                "war",
                "tlas"
            ]
        );
        assert_eq!(report.rows[0].status, RowStatus::Clean);
        assert_eq!(report.rows[0].witness, 12);
        assert_eq!(report.rows[1].status, RowStatus::Incomplete);
        assert_eq!(report.rows[1].incomplete, 2);
        assert_eq!(report.rows[2].status, RowStatus::Fault);
        assert_eq!(report.rows[2].fault, 1);
        assert_eq!(report.rows[2].incomplete, 4);
        for row in &report.rows[3..] {
            assert_eq!(row.status, RowStatus::Unseen);
            assert_eq!((row.witness, row.fault, row.incomplete), (0, 0, 0));
        }
        assert!(report.has_faults());
        let summary = report.format_summary();
        assert!(summary.contains("replacement"));
        assert!(summary.contains("tlas"));
        assert!(summary.contains("shutdown: incomplete (reentrant drain on shutdown)"));
    }

    #[test]
    fn parity_test_sink_records_and_reports() {
        let sink = TestSink::new();
        sink.record_witness(Validator::Sampler);
        sink.record_witness(Validator::Sampler);
        sink.record_incomplete(
            Validator::View,
            IncompleteReason::DynamicIndexing,
            "runtime array idx",
        );
        sink.record_fault(Validator::Linkage, "interp_mismatch", "flat vs smooth");

        assert_eq!(sink.witness(Validator::Sampler), 2);
        assert_eq!(sink.incomplete_count(Validator::View), 1);
        assert_eq!(sink.fault_count(Validator::Linkage), 1);
        assert_eq!(
            sink.incompletes(Validator::View),
            vec![(
                IncompleteReason::DynamicIndexing,
                "runtime array idx".to_owned()
            )]
        );
        assert_eq!(
            sink.faults(Validator::Linkage),
            vec![("interp_mismatch", "flat vs smooth".to_owned())]
        );
        let report = sink.report();
        assert_eq!(report.row(Validator::Sampler).unwrap().status, RowStatus::Clean);
        assert_eq!(report.row(Validator::View).unwrap().status, RowStatus::Incomplete);
        assert_eq!(report.row(Validator::Linkage).unwrap().status, RowStatus::Fault);
    }

    #[test]
    fn parity_spirv_reflect_valid_and_malformed() {
        let mut ep_ops = vec![spv::exec_model::FRAGMENT, 10];
        ep_ops.extend(spv_string_words("main"));
        ep_ops.extend([30, 31]);

        let words = spv_module(
            60,
            &[
                spv_inst(OP_CAPABILITY, &[spv::cap::RUNTIME_DESCRIPTOR_ARRAY]),
                spv_inst(OP_CAPABILITY, &[spv::cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT]),
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_EXECUTION_MODE, &[10, 7]),
                spv_inst(OP_DECORATE, &[30, spv::dec::LOCATION, 0]),
                spv_inst(OP_DECORATE, &[30, spv::dec::PER_PRIMITIVE_EXT]),
                spv_inst(OP_DECORATE, &[31, spv::dec::LOCATION, 1]),
                spv_inst(OP_DECORATE, &[31, spv::dec::PER_VERTEX_KHR]),
                spv_inst(OP_MEMBER_DECORATE, &[22, 0, spv::dec::OFFSET, 0]),
                spv_inst(OP_MEMBER_DECORATE, &[22, 1, spv::dec::OFFSET, 16]),
                spv_inst(OP_DECORATE, &[32, spv::dec::DESCRIPTOR_SET, 0]),
                spv_inst(OP_DECORATE, &[32, spv::dec::BINDING, 0]),
                spv_inst(OP_DECORATE, &[33, spv::dec::DESCRIPTOR_SET, 1]),
                spv_inst(OP_DECORATE, &[33, spv::dec::BINDING, 2]),
                spv_inst(OP_DECORATE, &[34, spv::dec::DESCRIPTOR_SET, 0]),
                spv_inst(OP_DECORATE, &[34, spv::dec::BINDING, 1]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_FLOAT, &[3, 32]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_VECTOR, &[5, 3, 4]),
                spv_inst(OP_TYPE_VECTOR, &[6, 3, 2]),
                spv_inst(OP_TYPE_VECTOR, &[7, 4, 2]),
                spv_inst(OP_TYPE_STRUCT, &[22, 5, 4]),
                spv_inst(OP_TYPE_POINTER, &[23, spv::storage::INPUT, 22]),
                spv_inst(OP_TYPE_POINTER, &[24, spv::storage::INPUT, 5]),
                spv_inst(OP_TYPE_IMAGE, &[25, 3, spv::dim::DIM_2D, 0, 0, 0, 1, 6]),
                spv_inst(OP_TYPE_RUNTIME_ARRAY, &[26, 25]),
                spv_inst(OP_TYPE_POINTER, &[27, spv::storage::UNIFORM_CONSTANT, 26]),
                spv_inst(OP_TYPE_POINTER, &[28, spv::storage::UNIFORM_CONSTANT, 25]),
                spv_inst(OP_TYPE_SAMPLER, &[29]),
                spv_inst(OP_TYPE_POINTER, &[35, spv::storage::UNIFORM_CONSTANT, 29]),
                spv_inst(OP_TYPE_SAMPLED_IMAGE, &[36, 25]),
                spv_inst(OP_TYPE_IMAGE, &[37, 3, spv::dim::DIM_2D, 0, 0, 0, 2, 6]),
                spv_inst(OP_TYPE_POINTER, &[38, spv::storage::UNIFORM_CONSTANT, 37]),
                spv_inst(OP_CONSTANT, &[4, 40, 3]),
                spv_inst(OP_VARIABLE, &[23, 30, spv::storage::INPUT]),
                spv_inst(OP_VARIABLE, &[24, 31, spv::storage::INPUT]),
                spv_inst(OP_VARIABLE, &[27, 32, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_VARIABLE, &[35, 33, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_VARIABLE, &[38, 34, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_ACCESS_CHAIN, &[28, 41, 32, 40]),
                spv_inst(OP_LOAD, &[25, 42, 41]),
                spv_inst(OP_LOAD, &[29, 43, 33]),
                spv_inst(OP_SAMPLED_IMAGE, &[36, 44, 42, 43]),
                spv_inst(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[5, 45, 44, 46]),
                spv_inst(OP_ACCESS_CHAIN, &[28, 47, 32, 48]),
                spv_inst(OP_LOAD, &[25, 49, 47]),
                spv_inst(OP_SAMPLED_IMAGE, &[36, 50, 49, 43]),
                spv_inst(OP_IMAGE_SAMPLE_EXPLICIT_LOD, &[5, 51, 50, 46, 2, 46]),
                spv_inst(OP_LOAD, &[37, 52, 34]),
                spv_inst(OP_IMAGE_SPARSE_READ, &[22, 53, 52, 54]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );

        let iface = reflect_spirv(&words, spv::exec_model::FRAGMENT, Some("main"))
            .expect("valid SPIR-V should reflect");
        assert_eq!(iface.entry_name, "main");
        assert_eq!(iface.entry_interface_ids, vec![30, 31]);
        assert!(iface.has_capability(spv::cap::RUNTIME_DESCRIPTOR_ARRAY));
        assert!(iface.has_capability(spv::cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT));
        assert!(iface.has_execution_mode(7));
        assert_eq!(iface.primitive_id_write, PrimitiveIdWriteStatus::NotRequired);

        let v30 = iface.variables.iter().find(|v| v.id == 30).unwrap();
        assert!(v30.in_entry_interface);
        assert!(v30.decorations.per_primitive);
        assert_eq!(v30.decorations.location, Some(0));
        match &v30.ty {
            InterfaceType::Struct { members } => {
                assert_eq!(members.len(), 2);
                assert_eq!(members[0].decorations.offset, Some(0));
                assert_eq!(members[1].decorations.offset, Some(16));
            }
            other => panic!("expected struct for v30, got {other:?}"),
        }

        let v31 = iface.variables.iter().find(|v| v.id == 31).unwrap();
        assert!(v31.in_entry_interface);
        assert!(v31.decorations.per_vertex);

        assert_eq!(spirv_image_format_to_vk_format(6), Some(103));
        assert_eq!(vk_format_numeric_class(103, false), Some(NumericClass::Float));
        assert_eq!(vk_format_numeric_class(130, false), Some(NumericClass::Float));
        assert_eq!(vk_format_numeric_class(130, true), Some(NumericClass::Uint));

        assert_eq!(iface.image_uses.len(), 3);
        assert_eq!(
            iface.image_uses[0].image,
            DescriptorOrigin::Direct {
                set: 0,
                binding: 0,
                elem: ElemIndex::Fixed(3),
            }
        );
        assert_eq!(
            iface.image_uses[0].sampler,
            Some(DescriptorOrigin::Direct {
                set: 1,
                binding: 2,
                elem: ElemIndex::Fixed(0),
            })
        );
        assert_eq!(iface.image_uses[0].op, ImageOpKind::SampleImplicit);
        assert_eq!(iface.image_uses[0].decl.unwrap().format, 6);

        assert_eq!(
            iface.image_uses[1].image,
            DescriptorOrigin::Direct {
                set: 0,
                binding: 0,
                elem: ElemIndex::Dynamic,
            }
        );
        assert_eq!(iface.image_uses[1].op, ImageOpKind::SampleExplicit);

        assert_eq!(
            iface.image_uses[2].image,
            DescriptorOrigin::Direct {
                set: 0,
                binding: 1,
                elem: ElemIndex::Fixed(0),
            }
        );
        assert_eq!(iface.image_uses[2].sampler, None);
        assert_eq!(iface.image_uses[2].op, ImageOpKind::SparseRead);
        assert!(iface.image_uses[2].is_sparse);
        assert!(iface.image_uses[2].is_read);
        assert!(!iface.image_uses[2].is_write);

        assert!(matches!(
            reflect_spirv(&[spv::MAGIC, 0x0001_0600], 4, None),
            Err(SpirvReflectError::TooShort { .. })
        ));
        assert!(matches!(
            reflect_spirv(&[0xDEAD_BEEF, 0x0001_0600, 0, 10, 0], 4, None),
            Err(SpirvReflectError::BadMagic(0xDEAD_BEEF))
        ));
        assert!(matches!(
            reflect_spirv(&[spv::MAGIC, 0x0001_0600, 0, 10, 0, 0x0000_0011], 4, None),
            Err(SpirvReflectError::ZeroWordCount { word_index: 5 })
        ));
        assert!(matches!(
            reflect_spirv(&[spv::MAGIC, 0x0001_0600, 0, 10, 0, (10 << 16) | 17], 4, None),
            Err(SpirvReflectError::TruncatedInstruction { word_index: 5, .. })
        ));
    }

    #[test]
    fn parity_spirv_reflect_primitive_id_and_push_constants() {
        let mut ep_ops = vec![spv::exec_model::MESH_EXT, 10];
        ep_ops.extend(spv_string_words("main"));
        ep_ops.push(30);

        let words = spv_module(
            50,
            &[
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_DECORATE, &[20, spv::dec::BLOCK]),
                spv_inst(OP_MEMBER_DECORATE, &[20, 0, spv::dec::OFFSET, 0]),
                spv_inst(OP_MEMBER_DECORATE, &[20, 1, spv::dec::OFFSET, 16]),
                spv_inst(OP_MEMBER_DECORATE, &[20, 1, spv::dec::MATRIX_STRIDE, 16]),
                spv_inst(OP_MEMBER_DECORATE, &[20, 1, spv::dec::COL_MAJOR]),
                spv_inst(OP_MEMBER_DECORATE, &[25, 0, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_DECORATE, &[30, spv::dec::PER_PRIMITIVE_EXT]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_FLOAT, &[3, 32]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_VECTOR, &[5, 3, 4]),
                spv_inst(OP_TYPE_MATRIX, &[6, 5, 4]),
                spv_inst(OP_TYPE_STRUCT, &[20, 5, 6]),
                spv_inst(OP_TYPE_POINTER, &[21, spv::storage::PUSH_CONSTANT, 20]),
                spv_inst(OP_CONSTANT, &[4, 22, 0]),
                spv_inst(OP_CONSTANT, &[4, 23, 64]),
                spv_inst(OP_TYPE_STRUCT, &[25, 4]),
                spv_inst(OP_TYPE_ARRAY, &[26, 25, 23]),
                spv_inst(OP_TYPE_POINTER, &[27, spv::storage::OUTPUT, 26]),
                spv_inst(OP_TYPE_POINTER, &[28, spv::storage::OUTPUT, 4]),
                spv_inst(OP_VARIABLE, &[21, 29, spv::storage::PUSH_CONSTANT]),
                spv_inst(OP_VARIABLE, &[27, 30, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_ACCESS_CHAIN, &[28, 31, 30, 40, 22]),
                spv_inst(OP_STORE, &[31, 22]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );

        let iface = reflect_spirv(&words, spv::exec_model::MESH_EXT, Some("main"))
            .expect("mesh shader should reflect");
        assert_eq!(iface.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);
        let pc = iface.push_constant().expect("push constant layout");
        assert_eq!(pc.total_size, Some(80));
        assert_eq!(pc.members.len(), 2);
        assert_eq!(pc.members[0].offset, 0);
        assert_eq!(pc.members[0].size, Some(16));
        assert_eq!(pc.members[1].offset, 16);
        assert_eq!(pc.members[1].size, Some(64));
        assert_eq!(pc.members[1].matrix_stride, Some(16));
        assert!(pc.members[1].col_major);
    }

    #[test]
    fn parity_spirv_reflect_correlated_select_and_helper_call() {
        let mut ep_ops = vec![spv::exec_model::FRAGMENT, 10];
        ep_ops.extend(spv_string_words("main"));

        let words = spv_module(
            60,
            &[
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_DECORATE, &[30, spv::dec::DESCRIPTOR_SET, 0]),
                spv_inst(OP_DECORATE, &[30, spv::dec::BINDING, 0]),
                spv_inst(OP_DECORATE, &[31, spv::dec::DESCRIPTOR_SET, 0]),
                spv_inst(OP_DECORATE, &[31, spv::dec::BINDING, 1]),
                spv_inst(OP_DECORATE, &[32, spv::dec::DESCRIPTOR_SET, 1]),
                spv_inst(OP_DECORATE, &[32, spv::dec::BINDING, 0]),
                spv_inst(OP_DECORATE, &[33, spv::dec::DESCRIPTOR_SET, 1]),
                spv_inst(OP_DECORATE, &[33, spv::dec::BINDING, 1]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_FLOAT, &[3, 32]),
                spv_inst(OP_TYPE_VECTOR, &[4, 3, 4]),
                spv_inst(OP_TYPE_IMAGE, &[5, 3, spv::dim::DIM_2D, 0, 0, 0, 1, 0]),
                spv_inst(OP_TYPE_SAMPLER, &[6]),
                spv_inst(OP_TYPE_SAMPLED_IMAGE, &[7, 5]),
                spv_inst(OP_TYPE_POINTER, &[8, spv::storage::UNIFORM_CONSTANT, 5]),
                spv_inst(OP_TYPE_POINTER, &[9, spv::storage::UNIFORM_CONSTANT, 6]),
                spv_inst(33, &[12, 1, 7]),
                spv_inst(OP_VARIABLE, &[8, 30, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_VARIABLE, &[8, 31, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_VARIABLE, &[9, 32, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_VARIABLE, &[9, 33, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_FUNCTION, &[1, 15, 0, 12]),
                spv_inst(OP_FUNCTION_PARAMETER, &[7, 16]),
                spv_inst(248, &[17]),
                spv_inst(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[4, 18, 16, 19]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_LOAD, &[5, 40, 30]),
                spv_inst(OP_LOAD, &[6, 41, 32]),
                spv_inst(OP_SAMPLED_IMAGE, &[7, 42, 40, 41]),
                spv_inst(OP_LOAD, &[5, 43, 31]),
                spv_inst(OP_LOAD, &[6, 44, 33]),
                spv_inst(OP_SAMPLED_IMAGE, &[7, 45, 43, 44]),
                spv_inst(OP_SELECT, &[7, 46, 50, 42, 45]),
                spv_inst(OP_FUNCTION_CALL, &[1, 47, 15, 46]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );

        let iface = reflect_spirv(&words, spv::exec_model::FRAGMENT, Some("main"))
            .expect("shader with select and helper call should reflect");
        assert_eq!(iface.reachable_functions, vec![10, 15]);
        assert_eq!(iface.image_uses.len(), 2);
        assert_eq!(
            (iface.image_uses[0].image, iface.image_uses[0].sampler),
            (
                DescriptorOrigin::Direct {
                    set: 0,
                    binding: 0,
                    elem: ElemIndex::Fixed(0),
                },
                Some(DescriptorOrigin::Direct {
                    set: 1,
                    binding: 0,
                    elem: ElemIndex::Fixed(0),
                }),
            )
        );
        assert_eq!(
            (iface.image_uses[1].image, iface.image_uses[1].sampler),
            (
                DescriptorOrigin::Direct {
                    set: 0,
                    binding: 1,
                    elem: ElemIndex::Fixed(0),
                },
                Some(DescriptorOrigin::Direct {
                    set: 1,
                    binding: 1,
                    elem: ElemIndex::Fixed(0),
                }),
            )
        );
    }

    #[test]
    fn parity_vk_format_tables_match_spec() {
        assert_eq!(spirv_image_format_to_vk_format(0), None);
        assert_eq!(spirv_image_format_to_vk_format(42), None);
        for fmt in 1..=41 {
            let vk = spirv_image_format_to_vk_format(fmt)
                .unwrap_or_else(|| panic!("missing VkFormat mapping for SPIR-V ImageFormat {fmt}"));
            let cls = vk_format_numeric_class(vk, false)
                .unwrap_or_else(|| panic!("missing NumericClass for VkFormat {vk}"));
            let expected = match fmt {
                1..=20 => NumericClass::Float,
                21..=29 | 41 => NumericClass::Sint,
                30..=40 => NumericClass::Uint,
                _ => unreachable!(),
            };
            assert_eq!(cls, expected, "format {fmt} -> VkFormat {vk}");
        }
    }

    #[test]
    fn parity_parse_env_switch_and_object_safety() {
        assert!(!parse_env_switch(None));
        for off in ["", "0", "off", "OFF", "false", "no", " 0 ", "maybe"] {
            assert!(!parse_env_switch(Some(OsStr::new(off))), "{off:?}");
        }
        for on in ["1", "on", "ON", "true", "True", "yes", " YES "] {
            assert!(parse_env_switch(Some(OsStr::new(on))), "{on:?}");
        }
        fn _assert_host_backend_object_safe(_: &dyn crate::HostBackend) {}
        assert!(!global_leases().is_draining());
        let _ = global_parity_enabled();
    }

    #[test]
    fn parity_spirv_reflect_atomic_and_unprovable_primitive_id() {
        let mut ep_ops = vec![spv::exec_model::GEOMETRY, 10];
        ep_ops.extend(spv_string_words("main"));
        ep_ops.extend([30, 31]);

        let words = spv_module(
            60,
            &[
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_DECORATE, &[31, spv::dec::LOCATION, 0]),
                spv_inst(OP_DECORATE, &[32, spv::dec::DESCRIPTOR_SET, 0]),
                spv_inst(OP_DECORATE, &[32, spv::dec::BINDING, 4]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_IMAGE, &[5, 4, spv::dim::DIM_2D, 0, 0, 0, 2, 33]),
                spv_inst(OP_TYPE_POINTER, &[6, spv::storage::UNIFORM_CONSTANT, 5]),
                spv_inst(OP_TYPE_POINTER, &[7, spv::storage::OUTPUT, 4]),
                spv_inst(OP_TYPE_POINTER, &[8, 11, 4]),
                spv_inst(OP_CONSTANT, &[4, 9, 1]),
                spv_inst(OP_VARIABLE, &[7, 30, spv::storage::OUTPUT]),
                spv_inst(OP_VARIABLE, &[7, 31, spv::storage::OUTPUT]),
                spv_inst(OP_VARIABLE, &[6, 32, spv::storage::UNIFORM_CONSTANT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_IMAGE_TEXEL_POINTER, &[8, 40, 32, 41, 9]),
                spv_inst(OP_COPY_OBJECT, &[8, 42, 40]),
                spv_inst(234, &[4, 43, 42, 9, 9, 9]),
                spv_inst(OP_SELECT, &[7, 44, 45, 30, 31]),
                spv_inst(OP_STORE, &[44, 9]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );

        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let iface = reflect_spirv_bytes(&bytes, spv::exec_model::GEOMETRY, Some("main"))
            .expect("geometry shader with texel atomic should reflect");
        assert_eq!(iface.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);
        assert_eq!(iface.image_uses.len(), 1);
        assert_eq!(iface.image_uses[0].op, ImageOpKind::Atomic);
        assert!(iface.image_uses[0].is_read);
        assert!(iface.image_uses[0].is_write);
        assert_eq!(
            iface.image_uses[0].image,
            DescriptorOrigin::Direct {
                set: 0,
                binding: 4,
                elem: ElemIndex::Fixed(0),
            }
        );
        assert!(matches!(
            reflect_spirv_bytes(&[1, 2, 3], spv::exec_model::GEOMETRY, None),
            Err(SpirvReflectError::UnalignedBytes { bytes: 3 })
        ));
    }

    #[test]
    fn parity_spirv_reflect_conditional_primitive_id_is_unprovable() {
        let mut ep_ops = vec![spv::exec_model::GEOMETRY, 10];
        ep_ops.extend(spv_string_words("main"));
        ep_ops.push(30);

        let cond_words = spv_module(
            40,
            &[
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(20, &[3]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_POINTER, &[5, spv::storage::OUTPUT, 4]),
                spv_inst(OP_CONSTANT, &[4, 6, 1]),
                spv_inst(41, &[3, 7]),
                spv_inst(OP_VARIABLE, &[5, 30, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(250, &[7, 12, 13]),
                spv_inst(248, &[12]),
                spv_inst(OP_STORE, &[30, 6]),
                spv_inst(249, &[13]),
                spv_inst(248, &[13]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );
        let cond_iface = reflect_spirv(&cond_words, spv::exec_model::GEOMETRY, Some("main"))
            .expect("conditional GS should reflect");
        assert_eq!(cond_iface.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);

        let linear_words = spv_module(
            40,
            &[
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_POINTER, &[5, spv::storage::OUTPUT, 4]),
                spv_inst(OP_CONSTANT, &[4, 6, 1]),
                spv_inst(OP_VARIABLE, &[5, 30, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_STORE, &[30, 6]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );
        let linear_iface = reflect_spirv(&linear_words, spv::exec_model::GEOMETRY, Some("main"))
            .expect("unconditional GS should reflect");
        assert_eq!(linear_iface.primitive_id_write, PrimitiveIdWriteStatus::ProvenWritten);
    }

    #[test]
    fn parity_spirv_reflect_geometry_emit_resets_primitive_id_proof() {
        let mut ep_ops = vec![spv::exec_model::GEOMETRY, 10];
        ep_ops.extend(spv_string_words("main"));
        ep_ops.push(30);
        let mk_gs = |body: &[Vec<u32>]| {
            let mut insts = vec![
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_POINTER, &[5, spv::storage::OUTPUT, 4]),
                spv_inst(OP_CONSTANT, &[4, 6, 1]),
                spv_inst(OP_VARIABLE, &[5, 30, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
            ];
            insts.extend_from_slice(body);
            insts.push(spv_inst(OP_FUNCTION_END, &[]));
            spv_module(40, &insts)
        };

        const OP_EMIT_VERTEX: u16 = 218;
        let single_store_two_emits = mk_gs(&[
            spv_inst(248, &[11]),
            spv_inst(OP_STORE, &[30, 6]),
            spv_inst(OP_EMIT_VERTEX, &[]),
            spv_inst(OP_EMIT_VERTEX, &[]),
            spv_inst(253, &[]),
        ]);
        let iface_bad = reflect_spirv(&single_store_two_emits, spv::exec_model::GEOMETRY, Some("main"))
            .expect("two emits with one store should reflect");
        assert_eq!(iface_bad.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);

        let cross_block_emit = mk_gs(&[
            spv_inst(248, &[11]),
            spv_inst(OP_STORE, &[30, 6]),
            spv_inst(OP_EMIT_VERTEX, &[]),
            spv_inst(249, &[12]),
            spv_inst(248, &[12]),
            spv_inst(OP_EMIT_VERTEX, &[]),
            spv_inst(253, &[]),
        ]);
        let iface_cross = reflect_spirv(&cross_block_emit, spv::exec_model::GEOMETRY, Some("main"))
            .expect("cross-block emit after emit should reflect");
        assert_eq!(iface_cross.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);

        let store_before_each_emit = mk_gs(&[
            spv_inst(248, &[11]),
            spv_inst(OP_STORE, &[30, 6]),
            spv_inst(OP_EMIT_VERTEX, &[]),
            spv_inst(OP_STORE, &[30, 6]),
            spv_inst(OP_EMIT_VERTEX, &[]),
            spv_inst(253, &[]),
        ]);
        let iface_ok = reflect_spirv(&store_before_each_emit, spv::exec_model::GEOMETRY, Some("main"))
            .expect("store before each emit should reflect");
        assert_eq!(iface_ok.primitive_id_write, PrimitiveIdWriteStatus::ProvenWritten);

        let helper_emit_words = spv_module(
            45,
            &[
                spv_inst(OP_ENTRY_POINT, &ep_ops),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_POINTER, &[5, spv::storage::OUTPUT, 4]),
                spv_inst(OP_CONSTANT, &[4, 6, 1]),
                spv_inst(OP_VARIABLE, &[5, 30, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 20, 0, 2]),
                spv_inst(248, &[21]),
                spv_inst(OP_EMIT_VERTEX, &[]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_FUNCTION_CALL, &[1, 22, 20]),
                spv_inst(OP_STORE, &[30, 6]),
                spv_inst(OP_EMIT_VERTEX, &[]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );
        let iface_call = reflect_spirv(&helper_emit_words, spv::exec_model::GEOMETRY, Some("main"))
            .expect("GS calling helper that emits must reflect");
        assert_eq!(iface_call.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);
    }

    #[test]
    fn parity_spirv_reflect_switch_64bit_and_mesh_per_primitive_coverage() {
        const OP_EMIT_VERTEX: u16 = 218;
        const OP_SWITCH: u16 = 251;
        let mut gs_ep = vec![spv::exec_model::GEOMETRY, 10];
        gs_ep.extend(spv_string_words("main"));
        gs_ep.push(30);
        let switch_64_words = spv_module(
            50,
            &[
                spv_inst(OP_ENTRY_POINT, &gs_ep),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_TYPE_INT, &[7, 64, 0]),
                spv_inst(OP_TYPE_POINTER, &[5, spv::storage::OUTPUT, 4]),
                spv_inst(OP_CONSTANT, &[4, 6, 1]),
                spv_inst(OP_CONSTANT, &[7, 8, 1, 0]),
                spv_inst(OP_VARIABLE, &[5, 30, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_SWITCH, &[8, 12, 1, 0, 13]),
                spv_inst(248, &[12]),
                spv_inst(OP_STORE, &[30, 6]),
                spv_inst(OP_EMIT_VERTEX, &[]),
                spv_inst(253, &[]),
                spv_inst(248, &[13]),
                spv_inst(OP_EMIT_VERTEX, &[]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );
        let sw_iface = reflect_spirv(&switch_64_words, spv::exec_model::GEOMETRY, Some("main"))
            .expect("64-bit switch GS should reflect");
        assert_eq!(sw_iface.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);

        let mut ms_ep = vec![spv::exec_model::MESH_EXT, 10];
        ms_ep.extend(spv_string_words("main"));
        ms_ep.push(30);
        let mk_mesh_two_prims = |write_second: bool| {
            let mut insts = vec![
                spv_inst(OP_ENTRY_POINT, &ms_ep),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_CONSTANT, &[4, 20, 0]),
                spv_inst(OP_CONSTANT, &[4, 21, 1]),
                spv_inst(OP_CONSTANT, &[4, 22, 2]),
                spv_inst(OP_TYPE_ARRAY, &[23, 4, 22]),
                spv_inst(OP_TYPE_POINTER, &[24, spv::storage::OUTPUT, 23]),
                spv_inst(OP_TYPE_POINTER, &[25, spv::storage::OUTPUT, 4]),
                spv_inst(OP_VARIABLE, &[24, 30, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_ACCESS_CHAIN, &[25, 31, 30, 20]),
                spv_inst(OP_STORE, &[31, 20]),
            ];
            if write_second {
                insts.push(spv_inst(OP_ACCESS_CHAIN, &[25, 32, 30, 21]));
                insts.push(spv_inst(OP_STORE, &[32, 21]));
            }
            insts.push(spv_inst(253, &[]));
            insts.push(spv_inst(OP_FUNCTION_END, &[]));
            spv_module(40, &insts)
        };
        let partial_mesh = reflect_spirv(&mk_mesh_two_prims(false), spv::exec_model::MESH_EXT, Some("main"))
            .expect("2-primitive mesh writing only elem 0 should reflect");
        assert_eq!(partial_mesh.primitive_id_write, PrimitiveIdWriteStatus::Unprovable);
        let full_mesh = reflect_spirv(&mk_mesh_two_prims(true), spv::exec_model::MESH_EXT, Some("main"))
            .expect("2-primitive mesh writing elems 0 and 1 should reflect");
        assert_eq!(full_mesh.primitive_id_write, PrimitiveIdWriteStatus::ProvenWritten);

        // Two-entry module regression: a 1-primitive sibling entry point must not overwrite the 2-primitive entry point's required mask.
        let mut ep_two = vec![spv::exec_model::MESH_EXT, 10];
        ep_two.extend(spv_string_words("ep_two"));
        ep_two.push(30);
        let mut ep_one = vec![spv::exec_model::MESH_EXT, 15];
        ep_one.extend(spv_string_words("ep_one"));
        ep_one.push(35);
        let two_entry_mesh = spv_module(
            50,
            &[
                spv_inst(OP_ENTRY_POINT, &ep_two),
                spv_inst(OP_ENTRY_POINT, &ep_one),
                spv_inst(OP_DECORATE, &[30, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_DECORATE, &[35, spv::dec::BUILTIN, spv::builtin::PRIMITIVE_ID]),
                spv_inst(OP_TYPE_VOID, &[1]),
                spv_inst(33, &[2, 1]),
                spv_inst(OP_TYPE_INT, &[4, 32, 0]),
                spv_inst(OP_CONSTANT, &[4, 20, 0]),
                spv_inst(OP_CONSTANT, &[4, 21, 1]),
                spv_inst(OP_CONSTANT, &[4, 22, 2]),
                spv_inst(OP_TYPE_ARRAY, &[23, 4, 22]),
                spv_inst(OP_TYPE_POINTER, &[24, spv::storage::OUTPUT, 23]),
                spv_inst(OP_TYPE_ARRAY, &[26, 4, 21]),
                spv_inst(OP_TYPE_POINTER, &[27, spv::storage::OUTPUT, 26]),
                spv_inst(OP_TYPE_POINTER, &[25, spv::storage::OUTPUT, 4]),
                spv_inst(OP_VARIABLE, &[24, 30, spv::storage::OUTPUT]),
                spv_inst(OP_VARIABLE, &[27, 35, spv::storage::OUTPUT]),
                spv_inst(OP_FUNCTION, &[1, 10, 0, 2]),
                spv_inst(248, &[11]),
                spv_inst(OP_ACCESS_CHAIN, &[25, 31, 30, 20]),
                spv_inst(OP_STORE, &[31, 20]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
                spv_inst(OP_FUNCTION, &[1, 15, 0, 2]),
                spv_inst(248, &[16]),
                spv_inst(OP_ACCESS_CHAIN, &[25, 36, 35, 20]),
                spv_inst(OP_STORE, &[36, 20]),
                spv_inst(253, &[]),
                spv_inst(OP_FUNCTION_END, &[]),
            ],
        );
        let iface_two = reflect_spirv(&two_entry_mesh, spv::exec_model::MESH_EXT, Some("ep_two"))
            .expect("ep_two should reflect");
        assert_eq!(
            iface_two.primitive_id_write,
            PrimitiveIdWriteStatus::Unprovable,
            "2-primitive entry writing only elem 0 must not be certified by sibling 1-primitive entry"
        );
        let iface_one = reflect_spirv(&two_entry_mesh, spv::exec_model::MESH_EXT, Some("ep_one"))
            .expect("ep_one should reflect");
        assert_eq!(iface_one.primitive_id_write, PrimitiveIdWriteStatus::ProvenWritten);
    }
}
