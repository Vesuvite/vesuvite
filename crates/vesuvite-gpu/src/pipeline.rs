//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::list::releases::Released;
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Arc<Vec<u8>>,
    translated: OnceLock<Option<Translated>>,
    /// Pixel shader variants ([`Shader::ps_translated`]).
    quad: OnceLock<Option<Translated>>,
    dual_src: OnceLock<Option<Translated>>,
    quad_dual_src: OnceLock<Option<Translated>>,
    /// The interface it is translated for; the title's own shader is of the lists.
    under: interface::Under,
}

impl Shader {
    /// The title's name for it, if its container carries one.
    pub(crate) fn title_name(&self) -> Option<&str> {
        vesuvite_perf_format::title_shader_name(&self.container)
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers and translations kept, their bytes, and the host code bytes the table holds.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, bytes, blake3::hash(bytes))
}

/// `full` was computed from these bytes, not from a pipeline's short recorded name.
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: Arc::new(bytes.to_vec()),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                dual_src: OnceLock::new(),
                quad_dual_src: OnceLock::new(),
                under: Default::default(),
            })
        })
        .clone()
}

pub(crate) mod interface;
mod translate;
#[allow(unused_imports)]
pub use translate::*;
mod final_code;
pub(crate) use final_code::{FinalBytecodeMemo, late_reads, memo_bytes};
pub use final_code::allocator_collects;

static NEXT_PIPELINE_LIFETIME_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

struct ShaderParityErrorNode {
    stage: &'static str,
    hash: String,
    dual_src: bool,
    error: String,
    next: *const ShaderParityErrorNode,
}

static SHADER_PARITY_ERRORS_HEAD: std::sync::atomic::AtomicPtr<ShaderParityErrorNode> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

const INDIRECT_LOG_PENDING: u8 = 1 << 0;
const INDIRECT_LOG_TRANSLATE_ERR: u8 = 1 << 1;
const INDIRECT_LOG_BACKEND_REFUSED: u8 = 1 << 2;
const INDIRECT_LOG_MISSING: u8 = 1 << 3;

fn indirect_cause_log_bit(cause: &IndirectFailureCause) -> u8 {
    match cause {
        IndirectFailureCause::PendingCompilation => INDIRECT_LOG_PENDING,
        IndirectFailureCause::TranslationFailed(_) => INDIRECT_LOG_TRANSLATE_ERR,
        IndirectFailureCause::BackendRefused(_) => INDIRECT_LOG_BACKEND_REFUSED,
        IndirectFailureCause::MissingPipeline => INDIRECT_LOG_MISSING,
    }
}

fn claim_indirect_log_slot(mask: &std::sync::atomic::AtomicU8, cause: &IndirectFailureCause) -> bool {
    let bit = indirect_cause_log_bit(cause);
    (mask.fetch_or(bit, std::sync::atomic::Ordering::AcqRel) & bit) == 0
}

static MISSING_NULL_INDIRECT_LOGGED: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

pub(super) fn record_shader_parity_error_if(
    enabled: bool,
    stage: &'static str,
    hash: &str,
    dual_src: bool,
    error: &str,
) {
    if !enabled {
        return;
    }
    if lookup_shader_parity_error(stage, hash, dual_src).is_some() {
        return;
    }
    let node = Box::into_raw(Box::new(ShaderParityErrorNode {
        stage,
        hash: hash.to_owned(),
        dual_src,
        error: error.to_owned(),
        next: std::ptr::null(),
    }));
    let mut head = SHADER_PARITY_ERRORS_HEAD.load(std::sync::atomic::Ordering::Acquire);
    loop {
        unsafe { (*node).next = head };
        match SHADER_PARITY_ERRORS_HEAD.compare_exchange_weak(
            head,
            node,
            std::sync::atomic::Ordering::Release,
            std::sync::atomic::Ordering::Acquire,
        ) {
            Ok(_) => return,
            Err(cur) => head = cur,
        }
    }
}

pub(super) fn lookup_shader_parity_error(
    stage: &'static str,
    hash: &str,
    dual_src: bool,
) -> Option<String> {
    let mut cur = SHADER_PARITY_ERRORS_HEAD.load(std::sync::atomic::Ordering::Acquire)
        as *const ShaderParityErrorNode;
    while !cur.is_null() {
        let node = unsafe { &*cur };
        if node.stage == stage && node.hash == hash && node.dual_src == dual_src {
            return Some(node.error.clone());
        }
        cur = node.next;
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum IndirectFailureCause {
    PendingCompilation,
    TranslationFailed(String),
    BackendRefused(String),
    MissingPipeline,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IndirectPipelineDiag {
    pub(crate) pipeline_id: u64,
    pub(crate) indirect_kind: vesuvite_gpu_abi::IndirectKind,
    pub(crate) vs: Option<String>,
    pub(crate) ms: Option<String>,
    pub(crate) ps: Option<String>,
    pub(crate) cs: Option<String>,
    pub(crate) cause: IndirectFailureCause,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_indirect_pipeline_diag(
    pipeline_id: u64,
    indirect_kind: vesuvite_gpu_abi::IndirectKind,
    shaders: &[Arc<Shader>],
    has_graphics: bool,
    ps_dual_src: bool,
    left_out: bool,
    maker_started: bool,
    waiting_now: bool,
    diag_missing: Option<&str>,
    error_lookup: impl Fn(&'static str, &str, bool) -> Option<String>,
) -> IndirectPipelineDiag {
    let mut vs = None;
    let mut ms = None;
    let mut ps = None;
    let mut cs = None;
    for s in shaders {
        match s.stage {
            "vertex" => vs = Some(s.hash.clone()),
            "mesh" => ms = Some(s.hash.clone()),
            "pixel" => ps = Some(s.hash.clone()),
            "compute" => cs = Some(s.hash.clone()),
            _ => {}
        }
    }
    let cause = if shaders.is_empty() {
        IndirectFailureCause::MissingPipeline
    } else {
        let mut failed = Vec::new();
        for s in shaders {
            let want_dual = s.stage == "pixel" && ps_dual_src;
            let cell = if want_dual { &s.dual_src } else { &s.translated };
            if matches!(cell.get(), Some(None)) {
                let err = error_lookup(s.stage, &s.hash, want_dual)
                    .or_else(|| {
                        (want_dual && matches!(s.translated.get(), Some(None)))
                            .then(|| error_lookup(s.stage, &s.hash, false))
                            .flatten()
                    })
                    .unwrap_or_else(|| "translation failed".to_owned());
                failed.push(format!("{} {}: {err}", s.stage, s.hash));
            } else if want_dual && matches!(s.translated.get(), Some(None)) {
                let err = error_lookup(s.stage, &s.hash, false)
                    .unwrap_or_else(|| "translation failed".to_owned());
                failed.push(format!("{} {}: {err}", s.stage, s.hash));
            }
        }
        if !failed.is_empty() {
            IndirectFailureCause::TranslationFailed(failed.join("; "))
        } else if left_out {
            IndirectFailureCause::BackendRefused("pipeline left out".to_owned())
        } else {
            let is_compute = matches!(shaders, [s] if s.stage == "compute");
            if !is_compute && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
                IndirectFailureCause::BackendRefused("unsupported shader stage".to_owned())
            } else if !is_compute && !has_graphics {
                IndirectFailureCause::BackendRefused("graphics state not kept".to_owned())
            } else if !is_compute && vs.is_none() && ms.is_none() {
                IndirectFailureCause::BackendRefused("no vertex or mesh shader".to_owned())
            } else if shaders.iter().any(|s| {
                let cell = if s.stage == "pixel" && ps_dual_src { &s.dual_src } else { &s.translated };
                cell.get().is_none()
            }) {
                IndirectFailureCause::PendingCompilation
            } else if let Some(why) = diag_missing {
                if why == "being made" {
                    IndirectFailureCause::PendingCompilation
                } else {
                    IndirectFailureCause::BackendRefused(why.to_owned())
                }
            } else if !maker_started || waiting_now {
                IndirectFailureCause::PendingCompilation
            } else {
                IndirectFailureCause::BackendRefused(
                    "host pipeline refused or unavailable after shader translation".to_owned(),
                )
            }
        }
    };
    IndirectPipelineDiag {
        pipeline_id,
        indirect_kind,
        vs,
        ms,
        ps,
        cs,
        cause,
    }
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
    lifetime_id: u64,
    indirect_parity_logged: std::sync::atomic::AtomicU8,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

impl Pipeline {
    pub(crate) fn indirect_pipeline_diagnostic(
        &self,
        indirect_kind: vesuvite_gpu_abi::IndirectKind,
    ) -> (IndirectPipelineDiag, bool) {
        #[cfg(feature = "diagnostics")]
        let diag_missing = make::missing(&self.host);
        #[cfg(not(feature = "diagnostics"))]
        let diag_missing: Option<String> = None;
        let maker_started =
            self.host.maker.load(std::sync::atomic::Ordering::Acquire) != make::MAKER_UNKNOWN;
        let waiting_now =
            self.host.title_waiting.load(std::sync::atomic::Ordering::Acquire) > 0;
        let eff_gfx = self.host.effective_graphics();
        let ps_dual_src = eff_gfx
            .as_ref()
            .is_some_and(|g| host::ps_uses_dual_src(&g.blend, &g.targets));
        let diag = classify_indirect_pipeline_diag(
            self.lifetime_id,
            indirect_kind,
            self.host.shaders(),
            eff_gfx.is_some(),
            ps_dual_src,
            self.host.is_left_out(),
            maker_started,
            waiting_now,
            diag_missing.as_deref(),
            lookup_shader_parity_error,
        );
        let first_time = claim_indirect_log_slot(&self.indirect_parity_logged, &diag.cause);
        (diag, first_time)
    }
}

pub(crate) fn indirect_pipeline_diagnostic(
    this: This,
    indirect_kind: vesuvite_gpu_abi::IndirectKind,
) -> (IndirectPipelineDiag, bool) {
    if this.is_null() {
        let cause = IndirectFailureCause::MissingPipeline;
        let first_time = claim_indirect_log_slot(&MISSING_NULL_INDIRECT_LOGGED, &cause);
        return (
            IndirectPipelineDiag {
                pipeline_id: 0,
                indirect_kind,
                vs: None,
                ms: None,
                ps: None,
                cs: None,
                cause,
            },
            first_time,
        );
    }
    pipeline(this).indirect_pipeline_diagnostic(indirect_kind)
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.load(std::sync::atomic::Ordering::Relaxed)
        || p.bound.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Of a title pipeline that has no host pipeline, or no quad mask variant with `quad`, and never will for want of a form that reads records: its shaders, whether it dispatches, and why.
pub(crate) fn left_out<'a>(this: This, quad: bool) -> Option<(&'a [Arc<Shader>], bool, interface::Why)> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let asked = if quad { p.quad.get()? } else { &p.host };
    asked.why_left_out().map(|why| (asked.shaders(), asked.is_compute(), why))
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VSV_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VSV_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Box<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let lifetime_id = if crate::backend::parity_enabled() {
        NEXT_PIPELINE_LIFETIME_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    } else {
        0
    };
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
        lifetime_id,
        indirect_parity_logged: std::sync::atomic::AtomicU8::new(0),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "win64" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "win64" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "win64" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => 328,
        17 => 8,
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "win64" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                total = desc.size,
                "pipeline subobject: unknown kind, the description is rejected"
            );
            return E_INVALIDARG;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Box::new(graphics)), record, iid, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
impl object::Titles for Pipeline {
    /// Its shaders' containers and its host pipeline are shared with the caches, which keep them longer.
    fn released(&self) -> Released {
        Released { what: "pipeline", ..Released::default() }
    }
}

extern "win64" fn release(this: This) -> u32 {
    object::release_titles::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
mod created;
pub(crate) mod host;
mod make;
pub mod prepare;
pub mod prepared_for;
pub use prepare::{PrepareOptions, PrepareReport, prepare_pipelines};

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`vesuvite_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

pub use make::configure_graphics_pipeline_residency;
pub(crate) use make::notice_changed;
#[cfg(test)]
pub(crate) use make::notice_panel;

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`vesuvite_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`).
pub fn holding_input() -> bool {
    make::holding_input()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`vesuvite_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

#[cfg(test)]
mod stream_tests {
    use super::{subobject_data_size, subobject_end};

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        // Blend (336 padded, 332 read) and sample description (16 padded,
        // 12 read) may omit their final 4-byte alignment tail.
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));

        // Rasterizer's 48 bytes are its 4-byte type plus 44-byte data, not
        // trailing padding; other subobjects have no optional tail either.
        assert_eq!(subobject_data_size(10, 48), 48);
        assert_eq!(subobject_data_size(9, 8), 8);
        assert_eq!(subobject_end(0, 48, 48, 48), Some(48));
        assert_eq!(subobject_end(0, 8, 8, 8), Some(8));
        assert_eq!(subobject_end(8, 8, 8, 16), Some(16));

        // Partial padding is not enough to start another subobject.
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 336, 332, 335), None);
        assert_eq!(subobject_end(0, 336, 332, 331), None);
        assert_eq!(subobject_end(0, 16, 12, 13), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);

        // Checked arithmetic still rejects wrapped offsets and ends.
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
        assert_eq!(subobject_end(usize::MAX - 3, 8, 4, usize::MAX), None);
    }

    #[test]
    fn create_stream_rejects_unknown_subobject_kind() {
        use super::{E_INVALIDARG, PIPELINE_IIDS, StreamDesc, create_stream};

        let unknown_only: [u32; 4] = [99, 0, 0, 0];
        let desc = StreamDesc {
            size: std::mem::size_of_val(&unknown_only),
            stream: unknown_only.as_ptr().cast(),
        };
        let iid = PIPELINE_IIDS[0];
        let mut out: crate::object::This = std::ptr::null_mut();
        let hr = create_stream(
            std::ptr::null_mut(),
            &raw const desc,
            &raw const iid,
            &raw mut out,
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());

        let after_valid: [u32; 4] = [9, u32::MAX, 25, 0];
        let desc2 = StreamDesc {
            size: std::mem::size_of_val(&after_valid),
            stream: after_valid.as_ptr().cast(),
        };
        let mut out2: crate::object::This = std::ptr::null_mut();
        let hr2 = create_stream(
            std::ptr::null_mut(),
            &raw const desc2,
            &raw const iid,
            &raw mut out2,
        );
        assert_eq!(hr2, E_INVALIDARG);
        assert!(out2.is_null());
    }
}

#[cfg(test)]
mod parity_indirect_diag_tests {
    use super::*;
    use vesuvite_gpu_abi::IndirectKind;

    fn dummy_translated(stage: vesuvite_shader::HwStage) -> Translated {
        Translated {
            host: vesuvite_shader::emit::HostShader {
                stage,
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
            },
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            spirv: None,
            spirv_bytes: None,
            final_memo: FinalBytecodeMemo::default(),
            layout: crate::pipeline::interface::tests::stage_layout(stage),
            roots: Vec::new(),
        }
    }

    fn make_shader(stage: &'static str, hash: &str, state: Option<Option<Translated>>) -> Arc<Shader> {
        let translated = OnceLock::new();
        if let Some(val) = state {
            let _ = translated.set(val);
        }
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container: Default::default(),
            translated,
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records(stage, &hash),
        })
    }

    #[test]
    fn parity_indirect_diag_null_pipeline_is_missing_and_non_blocking() {
        let (diag, _) = indirect_pipeline_diagnostic(std::ptr::null_mut(), IndirectKind::DispatchMesh);
        let (_, second_time) = indirect_pipeline_diagnostic(std::ptr::null_mut(), IndirectKind::DispatchMesh);
        assert!(!second_time);
        assert_eq!(diag.pipeline_id, 0);
        assert_eq!(diag.indirect_kind, IndirectKind::DispatchMesh);
        assert_eq!(diag.cause, IndirectFailureCause::MissingPipeline);
        assert!(diag.vs.is_none() && diag.ms.is_none() && diag.ps.is_none() && diag.cs.is_none());
    }

    #[test]
    fn parity_indirect_diag_preserves_f13_ps_error_and_never_triggers_translation() {
        let ms = make_shader("mesh", "f130000000000001", None);
        let ps = make_shader("pixel", "f130000000000002", Some(None));
        record_shader_parity_error_if(false, "pixel", "f130000000000009", false, "ignored when disabled");
        assert!(lookup_shader_parity_error("pixel", "f130000000000009", false).is_none());
        record_shader_parity_error_if(true, "pixel", "f130000000000002", false, "F13: malformed PS opcode");

        let diag = classify_indirect_pipeline_diag(
            99,
            IndirectKind::DispatchMesh,
            &[Arc::clone(&ms), Arc::clone(&ps)],
            true,
            false,
            false,
            true,
            false,
            None,
            lookup_shader_parity_error,
        );
        assert!(ms.translated.get().is_none(), "diagnostic must never trigger translation");
        assert_eq!(diag.pipeline_id, 99);
        assert_eq!(diag.ms.as_deref(), Some("f130000000000001"));
        assert_eq!(diag.ps.as_deref(), Some("f130000000000002"));
        assert_eq!(
            diag.cause,
            IndirectFailureCause::TranslationFailed(
                "pixel f130000000000002: F13: malformed PS opcode".to_owned()
            )
        );
    }

    #[test]
    fn parity_indirect_diag_distinguishes_pending_vs_backend_refusal() {
        let cs_pending = make_shader("compute", "c500000000000001", None);
        let pending = classify_indirect_pipeline_diag(
            1,
            IndirectKind::Dispatch,
            &[Arc::clone(&cs_pending)],
            false,
            false,
            false,
            true,
            false,
            None,
            |_, _, _| None,
        );
        assert!(cs_pending.translated.get().is_none());
        assert_eq!(pending.cause, IndirectFailureCause::PendingCompilation);

        let cs_ready = make_shader(
            "compute",
            "c500000000000002",
            Some(Some(dummy_translated(vesuvite_shader::HwStage::Cs))),
        );
        let pending_driver = classify_indirect_pipeline_diag(
            2,
            IndirectKind::Dispatch,
            &[Arc::clone(&cs_ready)],
            false,
            false,
            false,
            true,
            false,
            Some("being made"),
            |_, _, _| None,
        );
        assert_eq!(pending_driver.cause, IndirectFailureCause::PendingCompilation);

        let refused_driver = classify_indirect_pipeline_diag(
            3,
            IndirectKind::Dispatch,
            &[Arc::clone(&cs_ready)],
            false,
            false,
            false,
            true,
            false,
            Some("refused [compute c500000000000002]"),
            |_, _, _| None,
        );
        assert_eq!(
            refused_driver.cause,
            IndirectFailureCause::BackendRefused("refused [compute c500000000000002]".to_owned())
        );

        let refused_left_out = classify_indirect_pipeline_diag(
            4,
            IndirectKind::Dispatch,
            &[Arc::clone(&cs_ready)],
            false,
            false,
            true,
            false,
            false,
            None,
            |_, _, _| None,
        );
        assert_eq!(
            refused_left_out.cause,
            IndirectFailureCause::BackendRefused("pipeline left out".to_owned())
        );

        // Two PSOs sharing one pixel shader: plain succeeded, dual_src failed. Plain PSO must not blame dual_src.
        let vs_ok = make_shader(
            "vertex",
            "d001000000000001",
            Some(Some(dummy_translated(vesuvite_shader::HwStage::Vs))),
        );
        let shared_ps = make_shader(
            "pixel",
            "d001000000000002",
            Some(Some(dummy_translated(vesuvite_shader::HwStage::Ps))),
        );
        let _ = shared_ps.dual_src.set(None);
        record_shader_parity_error_if(true, "pixel", "d001000000000002", true, "dual_src blend unsupported");
        let plain_pso = classify_indirect_pipeline_diag(
            5,
            IndirectKind::Draw,
            &[Arc::clone(&vs_ok), Arc::clone(&shared_ps)],
            true,
            false,
            false,
            true,
            false,
            Some("vkCreateGraphicsPipelines failed"),
            lookup_shader_parity_error,
        );
        assert_eq!(
            plain_pso.cause,
            IndirectFailureCause::BackendRefused("vkCreateGraphicsPipelines failed".to_owned())
        );
        let dual_pso = classify_indirect_pipeline_diag(
            6,
            IndirectKind::Draw,
            &[Arc::clone(&vs_ok), Arc::clone(&shared_ps)],
            true,
            true,
            false,
            true,
            false,
            None,
            lookup_shader_parity_error,
        );
        assert_eq!(
            dual_pso.cause,
            IndirectFailureCause::TranslationFailed(
                "pixel d001000000000002: dual_src blend unsupported".to_owned()
            )
        );

        // Plain prerequisite failure before dual_src starts: exact plain error must propagate to dual_src PSO.
        let prereq_fail_ps = make_shader("pixel", "d001000000000003", Some(None));
        let _ = prereq_fail_ps.dual_src.set(None);
        record_shader_parity_error_if(true, "pixel", "d001000000000003", false, "plain DXBC decode failed");
        let dual_prereq_pso = classify_indirect_pipeline_diag(
            7,
            IndirectKind::Draw,
            &[Arc::clone(&vs_ok), Arc::clone(&prereq_fail_ps)],
            true,
            true,
            false,
            true,
            false,
            None,
            lookup_shader_parity_error,
        );
        assert_eq!(
            dual_prereq_pso.cause,
            IndirectFailureCause::TranslationFailed(
                "pixel d001000000000003: plain DXBC decode failed".to_owned()
            )
        );

        let handles: Vec<_> = (0..4u32)
            .map(|i| {
                std::thread::spawn(move || {
                    let h = format!("conc00000000000{i}");
                    let msg = format!("exact concurrent error {i}");
                    record_shader_parity_error_if(true, "pixel", &h, false, &msg);
                    assert_eq!(lookup_shader_parity_error("pixel", &h, false).as_deref(), Some(msg.as_str()));
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        let mask = std::sync::atomic::AtomicU8::new(0);
        assert!(claim_indirect_log_slot(&mask, &IndirectFailureCause::PendingCompilation));
        assert!(!claim_indirect_log_slot(&mask, &IndirectFailureCause::PendingCompilation));
        assert!(claim_indirect_log_slot(
            &mask,
            &IndirectFailureCause::TranslationFailed("F13 exact error".to_owned()),
        ));
        assert!(!claim_indirect_log_slot(
            &mask,
            &IndirectFailureCause::TranslationFailed("F13 exact error".to_owned()),
        ));
    }
}
