use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::identity::{
    CACHE_MODE_TABLE, CacheModeSet, ComputeId, FragId, FragOutId, GraphicsId, IdentityCaps,
    MsId, PreRastId, RasterId, digest,
};
use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::{
    ComputePipelineDesc, DeviceCapabilities, GraphicsPipelineDesc, ShaderStage,
    StageBindingSchema, StaticSamplerDesc,
};

use super::super::interface;
use super::{GraphicsState, RECTANGLES, Shader, ps_uses_dual_src};

/// Bound sidecars carry evidence tying them to their alias, realized digests and stored content keys.
pub(crate) const SIDECAR_VERSION: u8 = 3;
/// Unbound sidecars decode for inspection but never pass exact admission.
pub(crate) const LEGACY_SIDECAR_VERSION: u8 = 2;
const SIDECAR_EVIDENCE_DOMAIN: &[u8] = b"vesuvite-sidecar-evidence-v3";
const STAGE_SIDECAR_EVIDENCE_DOMAIN: &[u8] = b"vesuvite-stage-sidecar-evidence-v2";

const FLAG_COMPUTE: u8 = 1 << 0;
const FLAG_MESH: u8 = 1 << 1;
const FLAG_RECTS: u8 = 1 << 2;
const FLAG_QUAD_STAGE: u8 = 1 << 3;
const FLAG_HAS_WORKGROUP: u8 = 1 << 4;
const VALID_PIPELINE_FLAGS: u8 =
    FLAG_COMPUTE | FLAG_MESH | FLAG_RECTS | FLAG_QUAD_STAGE | FLAG_HAS_WORKGROUP;

const STAGE_FLAG_BDA_USER_DATA: u8 = 1 << 0;
const STAGE_FLAG_RT_INSTANCES: u8 = 1 << 1;
/// The stage reads records: the upper word of K follows the flags. Lists have no mark, so their sidecars stay as they were.
const STAGE_FLAG_RECORDS: u8 = 1 << 2;
const VALID_STAGE_FLAGS: u8 = STAGE_FLAG_BDA_USER_DATA | STAGE_FLAG_RT_INSTANCES | STAGE_FLAG_RECORDS;

const STATIC_SAMPLER_WORDS: usize = 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AliasKind {
    Compute = 1,
    Gpl = 2,
    Monolithic = 3,
}

impl AliasKind {
    pub(crate) fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Compute),
            2 => Some(Self::Gpl),
            3 => Some(Self::Monolithic),
            _ => None,
        }
    }

    pub(crate) const fn expected_ids_len(self) -> usize {
        match self {
            Self::Compute | Self::Monolithic => 1,
            Self::Gpl => 3,
        }
    }

    pub(crate) fn keys_valid(self, key_count: usize, has_stage0: bool, has_ps: bool) -> bool {
        match self {
            Self::Compute | Self::Monolithic => key_count == 1,
            Self::Gpl if has_stage0 && !has_ps => matches!(key_count, 1 | 2),
            Self::Gpl => key_count == usize::from(has_stage0) + usize::from(has_ps),
        }
    }

    pub(crate) const fn identity_kinds(self) -> &'static [IdentityKind] {
        match self {
            Self::Compute => &[IdentityKind::Compute],
            Self::Gpl => &[IdentityKind::Pre, IdentityKind::Frag, IdentityKind::Out],
            Self::Monolithic => &[IdentityKind::Mono],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum IdentityKind {
    Pre = 0,
    Frag = 1,
    Out = 2,
    Mono = 3,
    Compute = 4,
}

impl IdentityKind {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Pre => "pre",
            Self::Frag => "frag",
            Self::Out => "out",
            Self::Mono => "mono",
            Self::Compute => "compute",
        }
    }
}

#[cfg(test)]
pub(crate) static ALIAS_COUNTER_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Why a warm alias failed to resolve; the discriminant indexes the per-reason counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AliasMissReason {
    /// `alias_keys == None && get_sidecar == None`: an absent alias or a corrupt alias record evicted on read.
    MissingOrCorrupt,
    MissingContent,
    Sidecar,
    Arity,
    /// The decoded sidecar's realized stages or graphics state differ from the request (missing GS/PS, samples, slots, mesh).
    StageIdentity,
}

static ALIAS_MISS: [FaultCounter; 5] = [
    FaultCounter::new(FaultKind::Fault, "gpu.pipeline_alias", "miss_missing_or_corrupt")
        .what("warm alias record absent or corrupt"),
    FaultCounter::new(FaultKind::Fault, "gpu.pipeline_alias", "miss_content")
        .what("warm alias record references missing content"),
    FaultCounter::new(FaultKind::Fault, "gpu.pipeline_alias", "miss_sidecar")
        .what("warm alias sidecar missing or inconsistent"),
    FaultCounter::new(FaultKind::Fault, "gpu.pipeline_alias", "miss_arity")
        .what("warm alias key count does not match sidecar"),
    FaultCounter::new(FaultKind::Fault, "gpu.pipeline_alias", "miss_stage_identity")
        .what("warm alias sidecar stage identity differs from request"),
];
static MISSED_ALIASES: OnceLock<Mutex<HashSet<[u8; 32]>>> = OnceLock::new();
static ALIAS_IDENTITY_MISMATCH: [FaultCounter; 5] = [const {
    FaultCounter::new(FaultKind::Fault, "gpu.pipeline_alias", "identity_mismatch")
        .what("alias ids differ from fresh translation")
}; 5];
static BOUND_BY_ALIAS: OnceLock<Mutex<HashMap<[u8; 32], Vec<[u8; 32]>>>> = OnceLock::new();
static LOGGED_MISMATCHES: OnceLock<Mutex<HashSet<[u8; 32]>>> = OnceLock::new();

fn bound_by_alias() -> &'static Mutex<HashMap<[u8; 32], Vec<[u8; 32]>>> {
    BOUND_BY_ALIAS.get_or_init(Default::default)
}

fn logged_mismatches() -> &'static Mutex<HashSet<[u8; 32]>> {
    LOGGED_MISMATCHES.get_or_init(Default::default)
}

fn missed_aliases() -> &'static Mutex<HashSet<[u8; 32]>> {
    MISSED_ALIASES.get_or_init(Default::default)
}

#[cfg(test)]
thread_local! {
    static THREAD_ALIAS_MISS: [std::cell::Cell<u64>; 5] =
        const { [const { std::cell::Cell::new(0) }; 5] };
    static THREAD_ALIAS_IDENTITY_MISMATCH: [std::cell::Cell<u64>; 5] =
        const { [std::cell::Cell::new(0), std::cell::Cell::new(0), std::cell::Cell::new(0), std::cell::Cell::new(0), std::cell::Cell::new(0)] };
}

/// Counts the first miss per alias globally; the thread-local test tally counts every miss event.
pub(crate) fn record_alias_miss(alias: &[u8; 32], reason: AliasMissReason) {
    if missed_aliases().lock().unwrap_or_else(|e| e.into_inner()).insert(*alias) {
        ALIAS_MISS[reason as usize].hit();
    }
    #[cfg(test)]
    THREAD_ALIAS_MISS.with(|arr| {
        let c = &arr[reason as usize];
        c.set(c.get() + 1);
    });
}

#[cfg(test)]
pub(crate) fn thread_alias_miss_count() -> u64 {
    THREAD_ALIAS_MISS.with(|arr| arr.iter().map(|c| c.get()).sum())
}

#[cfg(test)]
pub(crate) fn thread_alias_miss_count_by(reason: AliasMissReason) -> u64 {
    THREAD_ALIAS_MISS.with(|arr| arr[reason as usize].get())
}

#[cfg(test)]
pub(crate) fn thread_alias_identity_mismatch_count(kind: IdentityKind) -> u64 {
    THREAD_ALIAS_IDENTITY_MISMATCH.with(|arr| arr[kind as usize].get())
}

pub(crate) fn alias_miss_count() -> u64 {
    ALIAS_MISS.iter().map(|c| c.get()).sum()
}

#[cfg(test)]
pub(crate) fn alias_miss_count_by(reason: AliasMissReason) -> u64 {
    ALIAS_MISS[reason as usize].get()
}

pub(crate) fn alias_identity_mismatch_count(kind: IdentityKind) -> u64 {
    ALIAS_IDENTITY_MISMATCH[kind as usize].get()
}

#[allow(dead_code)]
pub(crate) fn total_alias_identity_mismatches() -> u64 {
    ALIAS_IDENTITY_MISMATCH.iter().map(|c| c.get()).sum()
}

pub(crate) fn record_bound_alias_ids(alias: [u8; 32], ids: Vec<[u8; 32]>) {
    if !ids.is_empty() {
        bound_by_alias().lock().unwrap_or_else(|e| e.into_inner()).insert(alias, ids);
    }
}

pub(crate) fn validate_post_translate(
    alias: &[u8; 32],
    kinds: &[IdentityKind],
    fresh_ids: &[[u8; 32]],
) -> bool {
    let stored = bound_by_alias().lock().unwrap_or_else(|e| e.into_inner()).remove(alias);
    let Some(stored_ids) = stored else {
        return true;
    };
    let mut matched = stored_ids.len() == fresh_ids.len();
    let mut any_counted = false;
    for (i, &kind) in kinds.iter().enumerate() {
        if stored_ids.get(i) != fresh_ids.get(i) {
            matched = false;
            any_counted = true;
            ALIAS_IDENTITY_MISMATCH[kind as usize].hit();
            #[cfg(test)]
            THREAD_ALIAS_IDENTITY_MISMATCH.with(|arr| {
                let c = &arr[kind as usize];
                c.set(c.get() + 1);
            });
        }
    }
    if !matched && !any_counted && let Some(&kind) = kinds.first() {
        ALIAS_IDENTITY_MISMATCH[kind as usize].hit();
        #[cfg(test)]
        THREAD_ALIAS_IDENTITY_MISMATCH.with(|arr| {
            let c = &arr[kind as usize];
            c.set(c.get() + 1);
        });
    }
    if !matched && logged_mismatches().lock().unwrap_or_else(|e| e.into_inner()).insert(*alias) {
        let kind_names: Vec<&str> = kinds.iter().map(|k| k.name()).collect();
        tracing::warn!(
            kinds = ?kind_names,
            stored_len = stored_ids.len(),
            fresh_len = fresh_ids.len(),
            "pipeline alias identity mismatch after translation; rebinding from fresh ids"
        );
    }
    matched
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedAlias {
    pub(crate) alias: [u8; 32],
    pub(crate) keys: Vec<[u8; 32]>,
    pub(crate) sidecar: PipelineSidecar,
}

pub(crate) fn classify_warm_alias(
    alias: &[u8; 32],
    expected: AliasKind,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Result<ResolvedAlias, AliasMissReason> {
    classify_with(alias, expected, None, alias_keys, get_sidecar)
}

fn classify_with(
    alias: &[u8; 32],
    kind: AliasKind,
    stage: Option<&ExpectedStageIdentity>,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Result<ResolvedAlias, AliasMissReason> {
    let Some(keys) = alias_keys(alias) else {
        return Err(if get_sidecar(alias).is_some() {
            AliasMissReason::MissingContent
        } else {
            AliasMissReason::MissingOrCorrupt
        });
    };
    resolve_with_keys(alias, kind, stage, keys, get_sidecar)
}

fn resolve_with_keys(
    alias: &[u8; 32],
    expected: AliasKind,
    stage: Option<&ExpectedStageIdentity>,
    keys: Vec<[u8; 32]>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Result<ResolvedAlias, AliasMissReason> {
    let sidecar = get_sidecar(alias)
        .and_then(|raw| decode(&raw))
        .filter(|sc| sc.kind == expected && sc.ids.len() == expected.expected_ids_len())
        .ok_or(AliasMissReason::Sidecar)?;
    if stage.is_some_and(|want| !sidecar.matches_expected(want)) {
        return Err(AliasMissReason::StageIdentity);
    }
    if stage.and_then(|want| want.expected_keys).is_some_and(|want| !want.matches(&keys)) {
        return Err(AliasMissReason::StageIdentity);
    }
    if !expected.keys_valid(keys.len(), sidecar.has_stage0(), sidecar.has_ps()) {
        return Err(AliasMissReason::Arity);
    }
    if stage.is_some() && !sidecar.has_valid_evidence(alias, &keys) {
        return Err(AliasMissReason::StageIdentity);
    }
    Ok(ResolvedAlias {
        alias: *alias,
        keys,
        sidecar,
    })
}

/// Key-first probe: never reads the sidecar when the alias keys are absent.
pub(crate) fn check_warm_alias(
    alias: &[u8; 32],
    expected: AliasKind,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<ResolvedAlias> {
    let keys = alias_keys(alias)?;
    resolve_with_keys(alias, expected, None, keys, get_sidecar).ok()
}

pub(crate) fn resolve_warm_alias(
    alias: &[u8; 32],
    expected: AliasKind,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<ResolvedAlias> {
    match classify_warm_alias(alias, expected, alias_keys, get_sidecar) {
        Ok(resolved) => Some(resolved),
        Err(reason) => {
            record_alias_miss(alias, reason);
            None
        }
    }
}

/// What a request requires the realized pipeline to contain, compared field for field with a decoded sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpectedStageIdentity {
    pub(crate) kind: AliasKind,
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    pub(crate) has_stage0: bool,
    pub(crate) has_ps: bool,
    pub(crate) rects: bool,
    pub(crate) quad_stage: bool,
    pub(crate) slots: u32,
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// The canonical identity digests the sidecar must carry, in order; `None` checks shape only.
    pub(crate) expected_ids: Option<InlineIds>,
    /// The content keys the alias must name, in order; `None` checks arity only.
    pub(crate) expected_keys: Option<InlineIds>,
}

/// Room for the most ids (GPL: pre, frag, out) and keys (GPL: pre, frag) any alias carries.
const MAX_INLINE_IDS: usize = 3;

/// Up to [`MAX_INLINE_IDS`] 32-byte ids held inline so [`ExpectedStageIdentity`] stays `Copy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InlineIds {
    len: usize,
    ids: [[u8; 32]; MAX_INLINE_IDS],
}

impl InlineIds {
    /// A list longer than any alias carries keeps its length and so never matches.
    pub(crate) fn of(list: &[[u8; 32]]) -> Self {
        let mut ids = [[0; 32]; MAX_INLINE_IDS];
        for (slot, id) in ids.iter_mut().zip(list) {
            *slot = *id;
        }
        Self { len: list.len(), ids }
    }

    pub(crate) fn matches(&self, got: &[[u8; 32]]) -> bool {
        self.ids.get(..self.len) == Some(got)
    }
}

impl ExpectedStageIdentity {
    /// Also require the sidecar's canonical identity digests to equal `ids` exactly.
    pub(crate) fn with_ids(mut self, ids: Vec<[u8; 32]>) -> Self {
        self.expected_ids = Some(InlineIds::of(&ids));
        self
    }

    /// Also require the alias's content keys to equal `keys` exactly.
    pub(crate) fn with_keys(mut self, keys: Vec<[u8; 32]>) -> Self {
        self.expected_keys = Some(InlineIds::of(&keys));
        self
    }

    /// Mirrors [`from_compute_stage`]: one compute stage (no vertex/mesh stage0) and an all-ones sample mask.
    pub(crate) fn compute() -> Self {
        Self {
            kind: AliasKind::Compute,
            compute: true,
            mesh: false,
            has_stage0: false,
            has_ps: false,
            rects: false,
            quad_stage: false,
            slots: 0,
            samples: 1,
            sample_mask: u32::MAX,
            expected_ids: None,
            expected_keys: None,
        }
    }

    /// Mirrors the graphics sidecars `host::build` writes: rect topology needs the GS, a quad request needs a PS.
    pub(crate) fn graphics(kind: AliasKind, shaders: &[Arc<Shader>], g: &GraphicsState, quad: bool) -> Self {
        let mesh = shaders.iter().any(|s| s.stage == "mesh");
        let has_explicit_ps = shaders.iter().any(|s| s.stage == "pixel");
        Self {
            kind,
            compute: false,
            mesh,
            has_stage0: true,
            has_ps: has_explicit_ps || quad,
            rects: !mesh && g.topology == RECTANGLES as u32,
            quad_stage: quad && !has_explicit_ps,
            slots: if mesh { 0 } else { g.slots() },
            samples: g.samples.count.max(1),
            sample_mask: g.sample_mask,
            expected_ids: None,
            expected_keys: None,
        }
    }
}

pub(crate) fn classify_warm_alias_exact(
    alias: &[u8; 32],
    expected: &ExpectedStageIdentity,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Result<ResolvedAlias, AliasMissReason> {
    classify_with(alias, expected.kind, Some(expected), alias_keys, get_sidecar)
}

/// Key-first exact probe: never reads the sidecar when the alias keys are absent.
pub(crate) fn check_warm_alias_exact(
    alias: &[u8; 32],
    expected: &ExpectedStageIdentity,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<ResolvedAlias> {
    let keys = alias_keys(alias)?;
    resolve_with_keys(alias, expected.kind, Some(expected), keys, get_sidecar).ok()
}

pub(crate) fn resolve_warm_alias_exact(
    alias: &[u8; 32],
    expected: &ExpectedStageIdentity,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<ResolvedAlias> {
    classify_warm_alias_exact(alias, expected, alias_keys, get_sidecar)
        .inspect_err(|&reason| record_alias_miss(alias, reason))
        .ok()
}

pub(crate) fn record_warm_alias_bound(resolved: &ResolvedAlias) {
    record_bound_alias_ids(resolved.alias, resolved.sidecar.ids.clone());
}

/// The mode `backend` makes pipelines under. Every lookup of a stored one takes it from here: the uuid alone does not say what the final set is.
pub(crate) fn cache_mode_of<B: vesuvite_gpu_abi::HostBackend + ?Sized>(backend: &B) -> CacheModeSet {
    cache_mode_from_uuid(backend.pipeline_cache_uuid_hex().as_deref()).with_plain_records(backend.plain_records())
}

fn cache_mode_from_uuid(uuid_hex: Option<&str>) -> CacheModeSet {
    let Some(mut s) = uuid_hex else {
        return CacheModeSet::EMPTY;
    };
    let mut mode = CacheModeSet::EMPTY;
    while let Some((bit, stripped)) = CACHE_MODE_TABLE
        .iter()
        .find_map(|&(bit, suffix, _)| s.strip_suffix(suffix).map(|rest| (bit, rest)))
    {
        mode = mode.with_bit(bit, true);
        s = stripped;
    }
    mode
}

pub(crate) fn gpl_identity_digests(
    desc: &GraphicsPipelineDesc,
    caps: &IdentityCaps,
    mode: CacheModeSet,
) -> Vec<[u8; 32]> {
    vec![
        digest(&PreRastId::of(desc, caps), mode),
        digest(&FragId::of(desc), mode),
        digest(&FragOutId::of(desc, caps), mode),
    ]
}

pub(crate) fn mono_identity_digests(
    desc: &GraphicsPipelineDesc,
    caps: &IdentityCaps,
    mode: CacheModeSet,
) -> Vec<[u8; 32]> {
    vec![digest(&GraphicsId::of(desc, caps), mode)]
}

pub(crate) fn compute_identity_digests(
    desc: &ComputePipelineDesc,
    mode: CacheModeSet,
) -> Vec<[u8; 32]> {
    vec![digest(&ComputeId::of(desc), mode)]
}

fn stage_title_hash(hash: &str) -> u64 {
    u64::from_str_radix(hash, 16).unwrap_or_else(|_| {
        let h = blake3::hash(hash.as_bytes());
        u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RequestKey(pub(crate) [u8; 32]);

impl RequestKey {
    #[cfg(test)]
    pub(crate) fn of(pending_key: &str, shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Self {
        Self::of_layout(pending_key, shaders, g, quad, &interface::driver_key_bytes_in(interface::of(shaders), CacheModeSet::EMPTY))
    }

    /// `driver`: [`interface::driver_key_bytes_in`] of the layout the binary is made for.
    pub(crate) fn of_layout(pending_key: &str, shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool, driver: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"vesuvite-req-v2");
        h.update(pending_key.as_bytes());
        h.update(&[u8::from(quad)]);
        for s in shaders {
            h.update(&stage_title_hash(&s.hash).to_le_bytes());
        }
        let has_mesh = shaders.iter().any(|s| s.stage == "mesh");
        let has_stage0 = has_mesh || shaders.iter().any(|s| s.stage == "vertex");
        let has_ps = shaders.iter().any(|s| s.stage == "pixel");
        let quad_mask_ps = quad && !has_ps && has_stage0;
        let rect_gs = !has_mesh && g.is_some_and(|st| st.topology == RECTANGLES as u32);
        let dual_src = has_ps && g.is_some_and(|st| ps_uses_dual_src(&st.blend, &st.targets));
        h.update(&[u8::from(quad_mask_ps), u8::from(rect_gs), u8::from(dual_src)]);
        h.update(driver);
        // The folder's digest in every alias is of today's forms alone.
        for form in shaders.iter().filter_map(|s| s.records_replacement()) {
            h.update(&form.digest.to_le_bytes());
        }
        Self(*h.finalize().as_bytes())
    }
}

pub(crate) fn alias_v2(
    req: &RequestKey,
    build_hash: &str,
    replace_hash: &[u8; 32],
    mode: CacheModeSet,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-alias-v2");
    h.update(&req.0);
    h.update(build_hash.as_bytes());
    h.update(replace_hash);
    h.update(&mode.bits().to_le_bytes());
    h.update(&[mode.tail() as u8]);
    *h.finalize().as_bytes()
}

pub(crate) fn alias_for_request(req: &RequestKey, mode: CacheModeSet) -> [u8; 32] {
    alias_v2(
        req,
        crate::shader_cache::build_hash_hex(),
        &crate::shader_replace::replace_hash(),
        mode,
    )
}

pub(crate) fn alias_of_pending(
    pending_key: &str,
    shaders: &[Arc<Shader>],
    g: Option<&GraphicsState>,
    quad: bool,
    mode: CacheModeSet,
) -> [u8; 32] {
    let of = interface::of(shaders);
    let driver = interface::driver_key_bytes_in(of, mode);
    alias_for_request(&RequestKey::of_layout(pending_key, shaders, g, quad, &driver), interface::mode_under(of, mode))
}

pub(crate) fn ms_id_of_graphics(g: &GraphicsState, quad: bool) -> MsId {
    let desc = GraphicsPipelineDesc {
        vs: None,
        ms: None,
        ps: None,
        gs: None,
        stage0_schema: Default::default(),
        ps_schema: Default::default(),
        blend: g.blend,
        sample_mask: if quad { u32::MAX } else { g.sample_mask },
        rasterizer: Default::default(),
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: Default::default(),
        topology_type: Default::default(),
        rt_formats: Default::default(),
        dsv_format: Default::default(),
        sample_desc: g.samples,
        quad_mask: None,
        cache_key: 0,
    };
    MsId::of(&desc)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PreRastRequestKey {
    pub(crate) stage0_hash: String,
    pub(crate) is_mesh: bool,
    pub(crate) is_rect_topo: bool,
    pub(crate) raster: RasterId,
    pub(crate) interface: Option<ShaderInterface>,
}

impl PreRastRequestKey {
    pub(crate) fn of(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        caps: &DeviceCapabilities,
    ) -> Option<Self> {
        if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return None;
        }
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let (first_shader, is_mesh) = match (find("mesh"), find("vertex")) {
            (Some(ms), _) => (ms, true),
            (None, Some(vs)) => (vs, false),
            (None, None) => return None,
        };
        let icaps = IdentityCaps::of(caps);
        Some(Self {
            stage0_hash: first_shader.hash.clone(),
            is_mesh,
            is_rect_topo: !is_mesh && g.topology == RECTANGLES as u32,
            raster: RasterId::of(&g.rasterizer, &icaps),
            interface: first_shader.interface(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FragProducer {
    None,
    Stage0(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FragRequestKey {
    /// [`Shader::name`] of the pixel stage: under records not its hash alone, as the pixel stages' libraries are grouped by it.
    pub(crate) ps_hash: Option<String>,
    pub(crate) producer: FragProducer,
    pub(crate) ps_from_stage0: bool,
    pub(crate) quad: bool,
    pub(crate) dual_src: bool,
    pub(crate) ms: Option<MsId>,
    pub(crate) interface: Option<ShaderInterface>,
}

impl FragRequestKey {
    pub(crate) fn of(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
    ) -> Option<Self> {
        if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return None;
        }
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let first_shader = find("mesh").or_else(|| find("vertex"))?;
        let dual_src = ps_uses_dual_src(&g.blend, &g.targets);
        let interface = first_shader.interface();
        let key = match find("pixel") {
            Some(p) => Self {
                ps_hash: Some(p.name().to_owned()),
                producer: FragProducer::Stage0(first_shader.hash.clone()),
                ps_from_stage0: false,
                quad,
                dual_src,
                ms: Some(ms_id_of_graphics(g, quad)),
                interface,
            },
            None if quad => Self {
                ps_hash: Some(first_shader.name().to_owned()),
                producer: FragProducer::None,
                ps_from_stage0: true,
                quad: true,
                dual_src: false,
                ms: None,
                interface,
            },
            None => Self {
                ps_hash: None,
                producer: FragProducer::None,
                ps_from_stage0: false,
                quad: false,
                dual_src: false,
                ms: None,
                interface,
            },
        };
        Some(key)
    }
}

pub(crate) fn pre_stage_alias(key: &PreRastRequestKey, mode: CacheModeSet) -> [u8; 32] {
    pre_stage_alias_of_layout(key, mode, &interface::driver_key_bytes_in(key.interface, mode))
}

/// [`pre_stage_alias`] of a binary made for the layout of `driver` ([`interface::driver_key_bytes_in`]).
pub(crate) fn pre_stage_alias_of_layout(key: &PreRastRequestKey, mode: CacheModeSet, driver: &[u8]) -> [u8; 32] {
    let mode = interface::mode_under(key.interface, mode);
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-stage-pre-v3");
    h.update(crate::shader_cache::build_hash_hex().as_bytes());
    h.update(&crate::shader_replace::replace_hash());
    h.update(&mode.bits().to_le_bytes());
    h.update(&[mode.tail() as u8]);
    h.update(&(key.stage0_hash.len() as u32).to_le_bytes());
    h.update(key.stage0_hash.as_bytes());
    h.update(&[
        u8::from(key.is_mesh),
        u8::from(key.is_rect_topo),
        key.raster.fill as u8,
        key.raster.depth_clip as u8,
        u8::from(key.raster.conservative),
    ]);
    h.update(driver);
    *h.finalize().as_bytes()
}

pub(crate) fn frag_stage_alias(key: &FragRequestKey, mode: CacheModeSet) -> [u8; 32] {
    frag_stage_alias_of_layout(key, mode, &interface::driver_key_bytes_in(key.interface, mode))
}

/// As [`pre_stage_alias_of_layout`].
pub(crate) fn frag_stage_alias_of_layout(key: &FragRequestKey, mode: CacheModeSet, driver: &[u8]) -> [u8; 32] {
    let mode = interface::mode_under(key.interface, mode);
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-stage-frag-v3");
    h.update(crate::shader_cache::build_hash_hex().as_bytes());
    h.update(&crate::shader_replace::replace_hash());
    h.update(&mode.bits().to_le_bytes());
    h.update(&[mode.tail() as u8]);
    match key.ps_hash.as_deref() {
        Some(ps) => {
            h.update(&[1]);
            h.update(&(ps.len() as u32).to_le_bytes());
            h.update(ps.as_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    match &key.producer {
        FragProducer::None => {
            h.update(&[0]);
        }
        FragProducer::Stage0(prod) => {
            h.update(&[2]);
            h.update(&(prod.len() as u32).to_le_bytes());
            h.update(prod.as_bytes());
        }
    }
    h.update(&[
        u8::from(key.ps_from_stage0),
        u8::from(key.quad),
        u8::from(key.dual_src),
    ]);
    match key.ms {
        Some(ms) => {
            h.update(&[1]);
            h.update(&ms.samples.to_le_bytes());
            h.update(&ms.mask.to_le_bytes());
            h.update(&[u8::from(ms.alpha_to_coverage)]);
        }
        None => {
            h.update(&[0]);
        }
    }
    h.update(driver);
    *h.finalize().as_bytes()
}

/// `ps_hash` is a [`Shader::name`], so a stage under records has an alias of its own, and one for each layout ([`interface::driver_key_text`]). Of no pixel stage nothing is ever stored here.
pub(crate) fn frag_ps_alias(ps_hash: Option<&str>, mode: CacheModeSet) -> [u8; 32] {
    let plain_layout = interface::plain_layout_of_name(ps_hash.unwrap_or_default(), mode);
    let mode = interface::mode_of_name(ps_hash.unwrap_or_default(), mode);
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-stage-frag-ps-v2");
    h.update(crate::shader_cache::build_hash_hex().as_bytes());
    h.update(&crate::shader_replace::replace_hash());
    h.update(&mode.bits().to_le_bytes());
    h.update(&[mode.tail() as u8]);
    match ps_hash {
        Some(ps) => {
            h.update(&[1]);
            h.update(&(ps.len() as u32).to_le_bytes());
            h.update(ps.as_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    if let Some(layout) = plain_layout {
        h.update(&layout);
    }
    *h.finalize().as_bytes()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FragCoverageEntry<'a> {
    pub(crate) stage0_hash: &'a str,
    pub(crate) dual_src: bool,
    pub(crate) ms: MsId,
}

pub(crate) fn frag_coverage_entry_of<'a>(
    shaders: &'a [Arc<Shader>],
    g: &GraphicsState,
) -> Option<(Option<String>, FragCoverageEntry<'a>)> {
    if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
        return None;
    }
    let first_shader = shaders
        .iter()
        .find(|s| s.stage == "mesh")
        .or_else(|| shaders.iter().find(|s| s.stage == "vertex"))?;
    let ps = shaders.iter().find(|s| s.stage == "pixel");
    let ps_hash = ps.map(|s| s.name().to_owned());
    let entry = FragCoverageEntry {
        stage0_hash: first_shader.hash.as_str(),
        dual_src: ps.is_some() && ps_uses_dual_src(&g.blend, &g.targets),
        ms: ms_id_of_graphics(g, false),
    };
    Some((ps_hash, entry))
}

pub(crate) fn frag_ps_coverage_sidecar(
    ps_hash: Option<&str>,
    mut entries: Vec<FragCoverageEntry<'_>>,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-ps-cov-v4");
    if ps_hash.is_none() {
        h.update(&[0]);
        return *h.finalize().as_bytes();
    }
    h.update(&[1]);
    entries.sort_unstable_by(|a, b| {
        a.stage0_hash
            .cmp(b.stage0_hash)
            .then_with(|| a.dual_src.cmp(&b.dual_src))
            .then_with(|| a.ms.samples.cmp(&b.ms.samples))
            .then_with(|| a.ms.mask.cmp(&b.ms.mask))
            .then_with(|| a.ms.alpha_to_coverage.cmp(&b.ms.alpha_to_coverage))
    });
    entries.dedup();
    for entry in entries {
        h.update(&(entry.stage0_hash.len() as u32).to_le_bytes());
        h.update(entry.stage0_hash.as_bytes());
        h.update(&[u8::from(entry.dual_src)]);
        h.update(&entry.ms.samples.to_le_bytes());
        h.update(&entry.ms.mask.to_le_bytes());
        h.update(&[u8::from(entry.ms.alpha_to_coverage)]);
    }
    *h.finalize().as_bytes()
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StageBindingMeta {
    pub(crate) stage: ShaderStage,
    pub(crate) schema: StageBindingSchema,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PipelineSidecar {
    pub(crate) kind: AliasKind,
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    pub(crate) slots: u32,
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    pub(crate) rects: bool,
    pub(crate) quad_stage: bool,
    pub(crate) workgroup: Option<[u32; 3]>,
    pub(crate) stages: Vec<StageBindingMeta>,
    pub(crate) ids: Vec<[u8; 32]>,
    /// [`compute_sidecar_evidence`] as stored by a v3 sidecar; `None` for a legacy v2 one.
    pub(crate) evidence: Option<[u8; 32]>,
}

impl PipelineSidecar {
    /// Whether the stored evidence binds this exact sidecar to `alias` and the alias's stored content `keys`.
    pub(crate) fn has_valid_evidence(&self, alias: &[u8; 32], keys: &[[u8; 32]]) -> bool {
        self.evidence == Some(compute_sidecar_evidence(alias, self, keys))
    }

    pub(crate) fn has_stage0(&self) -> bool {
        self.stages
            .iter()
            .any(|s| matches!(s.stage, ShaderStage::Vertex | ShaderStage::Mesh))
    }

    pub(crate) fn has_ps(&self) -> bool {
        self.stages.iter().any(|s| s.stage == ShaderStage::Pixel)
    }

    pub(crate) fn matches_expected(&self, expected: &ExpectedStageIdentity) -> bool {
        self.kind == expected.kind
            && self.ids.len() == expected.kind.expected_ids_len()
            && self.compute == expected.compute
            && self.mesh == expected.mesh
            && self.has_stage0() == expected.has_stage0
            && self.has_ps() == expected.has_ps
            && self.rects == expected.rects
            && self.quad_stage == expected.quad_stage
            && self.slots == expected.slots
            && self.samples == expected.samples
            && self.sample_mask == expected.sample_mask
            && expected.expected_ids.is_none_or(|want| want.matches(&self.ids))
    }
}

pub(crate) fn from_compute_stage(
    schema: &StageBindingSchema,
    workgroup: Option<[u32; 3]>,
    ids: Vec<[u8; 32]>,
) -> PipelineSidecar {
    PipelineSidecar {
        kind: AliasKind::Compute,
        compute: true,
        mesh: false,
        slots: 0,
        samples: 1,
        sample_mask: u32::MAX,
        rects: false,
        quad_stage: false,
        workgroup,
        stages: vec![StageBindingMeta {
            stage: ShaderStage::Compute,
            schema: schema.clone(),
        }],
        ids,
        evidence: None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn from_graphics_stages(
    kind: AliasKind,
    mesh: bool,
    stage0_schema: &StageBindingSchema,
    ps_schema: Option<&StageBindingSchema>,
    slots: u32,
    samples: u32,
    sample_mask: u32,
    rects: bool,
    quad_stage: bool,
    ids: Vec<[u8; 32]>,
) -> PipelineSidecar {
    let first_stage = if mesh { ShaderStage::Mesh } else { ShaderStage::Vertex };
    let mut stages = Vec::with_capacity(if ps_schema.is_some() { 2 } else { 1 });
    stages.push(StageBindingMeta {
        stage: first_stage,
        schema: stage0_schema.clone(),
    });
    if let Some(ps) = ps_schema {
        stages.push(StageBindingMeta {
            stage: ShaderStage::Pixel,
            schema: ps.clone(),
        });
    }
    PipelineSidecar {
        kind,
        compute: false,
        mesh,
        slots,
        samples,
        sample_mask,
        rects,
        quad_stage,
        workgroup: None,
        stages,
        ids,
        evidence: None,
    }
}

fn encode_stage_tag(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Pixel => 1,
        ShaderStage::Geometry => 2,
        ShaderStage::Compute => 3,
        ShaderStage::Mesh => 4,
        ShaderStage::Amplification => 5,
    }
}

fn decode_stage_tag(tag: u8) -> Option<ShaderStage> {
    match tag {
        0 => Some(ShaderStage::Vertex),
        1 => Some(ShaderStage::Pixel),
        2 => Some(ShaderStage::Geometry),
        3 => Some(ShaderStage::Compute),
        4 => Some(ShaderStage::Mesh),
        5 => Some(ShaderStage::Amplification),
        _ => None,
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32_slice(out: &mut Vec<u8>, values: &[u32]) {
    push_len(out, values.len());
    for &v in values {
        push_u32(out, v);
    }
}

fn push_sampler(out: &mut Vec<u8>, s: &StaticSamplerDesc) {
    for word in [
        s.filter,
        s.address_u,
        s.address_v,
        s.address_w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison_func,
        s.border_color,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
        s.shader_register,
        s.register_space,
        s.shader_visibility,
    ] {
        push_u32(out, word);
    }
}

/// Encodes a v3 sidecar when it carries evidence (round-tripping [`decode`] exactly) and a legacy v2 one otherwise.
pub(crate) fn encode(sidecar: &PipelineSidecar) -> Vec<u8> {
    encode_with(sidecar, sidecar.evidence.as_ref())
}

/// Encodes a v3 sidecar whose evidence binds `meta` to `alias` and the content `keys` stored under it.
pub(crate) fn encode_bound(alias: &[u8; 32], meta: &PipelineSidecar, keys: &[[u8; 32]]) -> Vec<u8> {
    encode_with(meta, Some(&compute_sidecar_evidence(alias, meta, keys)))
}

fn encode_with(sidecar: &PipelineSidecar, evidence: Option<&[u8; 32]>) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    out.push(if evidence.is_some() { SIDECAR_VERSION } else { LEGACY_SIDECAR_VERSION });
    encode_body(&mut out, sidecar);
    if let Some(evidence) = evidence {
        out.extend_from_slice(evidence);
    }
    out
}

fn push_len(out: &mut Vec<u8>, len: usize) {
    push_u32(out, u32::try_from(len).unwrap_or(u32::MAX));
}

/// The digest a v3 sidecar stores: the request `alias`, every realized field and digest in `meta`, and the stored content `keys`.
pub(crate) fn compute_sidecar_evidence(
    alias: &[u8; 32],
    meta: &PipelineSidecar,
    keys: &[[u8; 32]],
) -> [u8; 32] {
    let mut body = Vec::with_capacity(128);
    encode_body(&mut body, meta);
    let mut h = blake3::Hasher::new();
    h.update(SIDECAR_EVIDENCE_DOMAIN);
    h.update(alias);
    h.update(&(body.len() as u64).to_le_bytes());
    h.update(&body);
    h.update(&(keys.len() as u64).to_le_bytes());
    for key in keys {
        h.update(key);
    }
    *h.finalize().as_bytes()
}

fn encode_body(out: &mut Vec<u8>, sidecar: &PipelineSidecar) {
    out.push(sidecar.kind as u8);
    let mut flags = 0u8;
    if sidecar.compute {
        flags |= FLAG_COMPUTE;
    }
    if sidecar.mesh {
        flags |= FLAG_MESH;
    }
    if sidecar.rects {
        flags |= FLAG_RECTS;
    }
    if sidecar.quad_stage {
        flags |= FLAG_QUAD_STAGE;
    }
    if sidecar.workgroup.is_some() {
        flags |= FLAG_HAS_WORKGROUP;
    }
    out.push(flags);
    push_u32(out, sidecar.slots);
    push_u32(out, sidecar.samples);
    push_u32(out, sidecar.sample_mask);
    if let Some(wg) = sidecar.workgroup {
        push_u32(out, wg[0]);
        push_u32(out, wg[1]);
        push_u32(out, wg[2]);
    }
    push_len(out, sidecar.stages.len());
    for stage in &sidecar.stages {
        out.push(encode_stage_tag(stage.stage));
        let mut sflags = 0u8;
        if stage.schema.uses_bda_user_data {
            sflags |= STAGE_FLAG_BDA_USER_DATA;
        }
        if stage.schema.uses_rt_instances {
            sflags |= STAGE_FLAG_RT_INSTANCES;
        }
        if let Some(ShaderInterface::Records { k_high }) = stage.schema.interface {
            out.push(sflags | STAGE_FLAG_RECORDS);
            push_u32(out, k_high);
        } else {
            out.push(sflags);
        }
        push_u32(out, stage.schema.user_data_dwords);
        push_u32_slice(out, &stage.schema.root_cbv_slots);
        push_u32_slice(out, &stage.schema.root_srv_slots);
        push_u32_slice(out, &stage.schema.root_uav_slots);
        push_u32_slice(out, &stage.schema.rtas_slots);
        push_len(out, stage.schema.static_samplers.len());
        for sampler in &stage.schema.static_samplers {
            push_sampler(out, sampler);
        }
    }
    push_len(out, sidecar.ids.len());
    for id in &sidecar.ids {
        out.extend_from_slice(id);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_id(&mut self) -> Option<[u8; 32]> {
        self.take(32)?.try_into().ok()
    }

    fn read_u32_vec(&mut self) -> Option<Vec<u32>> {
        let len = usize::try_from(self.read_u32()?).ok()?;
        let byte_len = len.checked_mul(4)?;
        if byte_len > self.remaining() {
            return None;
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_u32()?);
        }
        Some(out)
    }

    fn read_sampler(&mut self) -> Option<StaticSamplerDesc> {
        let mut w = [0u32; STATIC_SAMPLER_WORDS];
        for slot in &mut w {
            *slot = self.read_u32()?;
        }
        Some(StaticSamplerDesc {
            filter: w[0],
            address_u: w[1],
            address_v: w[2],
            address_w: w[3],
            mip_lod_bias: f32::from_bits(w[4]),
            max_anisotropy: w[5],
            comparison_func: w[6],
            border_color: w[7],
            min_lod: f32::from_bits(w[8]),
            max_lod: f32::from_bits(w[9]),
            shader_register: w[10],
            register_space: w[11],
            shader_visibility: w[12],
        })
    }
}

/// Decodes a bound v3 or legacy v2 sidecar; only [`PipelineSidecar::has_valid_evidence`] makes it admissible.
pub(crate) fn decode(bytes: &[u8]) -> Option<PipelineSidecar> {
    let mut r = Reader::new(bytes);
    let bound = match r.read_u8()? {
        SIDECAR_VERSION => true,
        LEGACY_SIDECAR_VERSION => false,
        _ => return None,
    };
    let mut sidecar = decode_body(&mut r)?;
    if bound {
        sidecar.evidence = Some(r.read_id()?);
    }
    (r.remaining() == 0).then_some(sidecar)
}

fn decode_body(r: &mut Reader<'_>) -> Option<PipelineSidecar> {
    let kind = AliasKind::from_tag(r.read_u8()?)?;
    let flags = r.read_u8()?;
    if flags & !VALID_PIPELINE_FLAGS != 0 {
        return None;
    }
    let compute = flags & FLAG_COMPUTE != 0;
    if compute != (kind == AliasKind::Compute) {
        return None;
    }
    let slots = r.read_u32()?;
    let samples = r.read_u32()?;
    let sample_mask = r.read_u32()?;
    let workgroup = if flags & FLAG_HAS_WORKGROUP != 0 {
        Some([r.read_u32()?, r.read_u32()?, r.read_u32()?])
    } else {
        None
    };
    let stage_count = usize::try_from(r.read_u32()?).ok()?;
    let min_stage_bytes = 2 + 6 * 4;
    if stage_count.checked_mul(min_stage_bytes)? > r.remaining() {
        return None;
    }
    let mut stages = Vec::with_capacity(stage_count);
    for _ in 0..stage_count {
        let stage = decode_stage_tag(r.read_u8()?)?;
        let sflags = r.read_u8()?;
        if sflags & !VALID_STAGE_FLAGS != 0 {
            return None;
        }
        // One made for slot lists by an older build is of no use: its pipeline is made anew.
        if sflags & STAGE_FLAG_RECORDS == 0 {
            return None;
        }
        let interface = Some(ShaderInterface::Records { k_high: r.read_u32()? });
        let user_data_dwords = r.read_u32()?;
        let root_cbv_slots = r.read_u32_vec()?;
        let root_srv_slots = r.read_u32_vec()?;
        let root_uav_slots = r.read_u32_vec()?;
        let rtas_slots = r.read_u32_vec()?;
        let sampler_count = usize::try_from(r.read_u32()?).ok()?;
        let sampler_bytes = sampler_count.checked_mul(STATIC_SAMPLER_WORDS * 4)?;
        if sampler_bytes > r.remaining() {
            return None;
        }
        let mut static_samplers = Vec::with_capacity(sampler_count);
        for _ in 0..sampler_count {
            static_samplers.push(r.read_sampler()?);
        }
        stages.push(StageBindingMeta {
            stage,
            schema: StageBindingSchema {
                interface,
                user_data_dwords,
                uses_bda_user_data: sflags & STAGE_FLAG_BDA_USER_DATA != 0,
                root_cbv_slots,
                root_srv_slots,
                root_uav_slots,
                rtas_slots,
                uses_rt_instances: sflags & STAGE_FLAG_RT_INSTANCES != 0,
                static_samplers,
            },
        });
    }
    let id_count = usize::try_from(r.read_u32()?).ok()?;
    if id_count.checked_mul(32)? > r.remaining() {
        return None;
    }
    let mut ids = Vec::with_capacity(id_count);
    for _ in 0..id_count {
        ids.push(r.read_id()?);
    }
    if ids.len() != kind.expected_ids_len() {
        return None;
    }
    Some(PipelineSidecar {
        kind,
        compute,
        mesh: flags & FLAG_MESH != 0,
        slots,
        samples,
        sample_mask,
        rects: flags & FLAG_RECTS != 0,
        quad_stage: flags & FLAG_QUAD_STAGE != 0,
        workgroup,
        stages,
        ids,
        evidence: None,
    })
}

/// Tags no executable sidecar (version byte first) or legacy empty stage sidecar can begin with.
const PRE_RAST_STAGE_TAG: &[u8; 5] = b"LSPR\x02";
const FRAG_STAGE_TAG: &[u8; 5] = b"LSFR\x02";
const PRE_RAST_STAGE_TAG_V1: &[u8; 5] = b"LSPR\x01";
const FRAG_STAGE_TAG_V1: &[u8; 5] = b"LSFR\x01";
const STAGE_SIDECAR_V1_LEN: usize = 5 + 1 + 32;
const STAGE_SIDECAR_LEN: usize = STAGE_SIDECAR_V1_LEN + 32;
const STAGE_FLAG_A: u8 = 1 << 0;
const STAGE_FLAG_B: u8 = 1 << 1;

/// A stage sidecar's bound (v2) and unbound (v1) tags.
struct StageTags {
    bound: &'static [u8; 5],
    unbound: &'static [u8; 5],
}

const PRE_RAST_STAGE: StageTags = StageTags { bound: PRE_RAST_STAGE_TAG, unbound: PRE_RAST_STAGE_TAG_V1 };
const FRAG_STAGE: StageTags = StageTags { bound: FRAG_STAGE_TAG, unbound: FRAG_STAGE_TAG_V1 };

struct DecodedStage {
    a: bool,
    b: bool,
    id: [u8; 32],
    evidence: Option<[u8; 32]>,
}

const fn stage_flags(a: bool, b: bool) -> u8 {
    (if a { STAGE_FLAG_A } else { 0 }) | if b { STAGE_FLAG_B } else { 0 }
}

/// Binds a stage sidecar's tag, realized flags and digest to its request `alias` and the one content `key` stored under it.
fn stage_sidecar_evidence(tag: &[u8; 5], alias: &[u8; 32], flags: u8, id: &[u8; 32], key: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(STAGE_SIDECAR_EVIDENCE_DOMAIN);
    h.update(tag);
    h.update(alias);
    h.update(&[flags]);
    h.update(id);
    h.update(key);
    *h.finalize().as_bytes()
}

fn encode_stage_sidecar_v1(tags: &StageTags, a: bool, b: bool, id: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(STAGE_SIDECAR_V1_LEN);
    out.extend_from_slice(tags.unbound);
    out.push(stage_flags(a, b));
    out.extend_from_slice(id);
    out
}

fn encode_stage_sidecar_bound(
    tags: &StageTags,
    alias: &[u8; 32],
    a: bool,
    b: bool,
    id: &[u8; 32],
    key: &[u8; 32],
) -> Vec<u8> {
    let flags = stage_flags(a, b);
    let mut out = Vec::with_capacity(STAGE_SIDECAR_LEN);
    out.extend_from_slice(tags.bound);
    out.push(flags);
    out.extend_from_slice(id);
    out.extend_from_slice(&stage_sidecar_evidence(tags.bound, alias, flags, id, key));
    out
}

fn decode_stage_sidecar(tags: &StageTags, raw: &[u8]) -> Option<DecodedStage> {
    let bound = match raw.len() {
        STAGE_SIDECAR_LEN if raw.starts_with(tags.bound) => true,
        STAGE_SIDECAR_V1_LEN if raw.starts_with(tags.unbound) => false,
        _ => return None,
    };
    let mut r = Reader::new(raw);
    r.take(5)?;
    let flags = r.read_u8()?;
    if flags & !(STAGE_FLAG_A | STAGE_FLAG_B) != 0 {
        return None;
    }
    let id = r.read_id()?;
    let evidence = if bound { Some(r.read_id()?) } else { None };
    Some(DecodedStage { a: flags & STAGE_FLAG_A != 0, b: flags & STAGE_FLAG_B != 0, id, evidence })
}

/// Key-first: the decoded stage sidecar only when the alias holds exactly one content key and the v2 evidence binds both to `alias`.
fn verified_stage_sidecar(
    tags: &StageTags,
    alias: &[u8; 32],
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<(Vec<[u8; 32]>, DecodedStage)> {
    let keys = alias_keys(alias).filter(|keys| keys.len() == 1)?;
    let meta = get_sidecar(alias).as_deref().and_then(|raw| decode_stage_sidecar(tags, raw))?;
    let want = stage_sidecar_evidence(tags.bound, alias, stage_flags(meta.a, meta.b), &meta.id, &keys[0]);
    (meta.evidence == Some(want)).then_some((keys, meta))
}

/// What a GPL pre-rasterization stage alias realized: a mesh stage, the rectangle GS, and its `PreRastId` digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreRastStageSidecar {
    pub(crate) mesh: bool,
    pub(crate) rects: bool,
    pub(crate) pre_rast_id: [u8; 32],
}

/// Unbound v1 encoding, which [`verify_pre_rast_stage_alias`] always rejects.
#[allow(dead_code)]
pub(crate) fn encode_pre_rast_stage_sidecar(meta: &PreRastStageSidecar) -> Vec<u8> {
    encode_stage_sidecar_v1(&PRE_RAST_STAGE, meta.mesh, meta.rects, &meta.pre_rast_id)
}

/// Encodes a v2 pre-raster stage sidecar bound to `alias` and the one content `key` stored under it.
pub(crate) fn encode_pre_rast_stage_sidecar_bound(alias: &[u8; 32], meta: &PreRastStageSidecar, key: &[u8; 32]) -> Vec<u8> {
    encode_stage_sidecar_bound(&PRE_RAST_STAGE, alias, meta.mesh, meta.rects, &meta.pre_rast_id, key)
}

/// Decodes a bound v2 or unbound v1 pre-raster stage sidecar for inspection; only the verifier checks its evidence.
pub(crate) fn decode_pre_rast_stage_sidecar(raw: &[u8]) -> Option<PreRastStageSidecar> {
    let d = decode_stage_sidecar(&PRE_RAST_STAGE, raw)?;
    Some(PreRastStageSidecar { mesh: d.a, rects: d.b, pre_rast_id: d.id })
}

/// Key-first: a pre-raster stage alias is a hit only with one content key and an exact sidecar bound to both; an unbound or legacy empty one never is.
pub(crate) fn verify_pre_rast_stage_alias(
    alias: &[u8; 32],
    expected_mesh: bool,
    expected_rects: bool,
    expected_id: Option<[u8; 32]>,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> bool {
    verified_stage_sidecar(&PRE_RAST_STAGE, alias, alias_keys, get_sidecar).is_some_and(|(_, meta)| {
        meta.a == expected_mesh && meta.b == expected_rects && expected_id.is_none_or(|id| meta.id == id)
    })
}

/// What a GPL fragment stage alias realized: a pixel stage, the synthetic quad PS, and its `FragId` digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FragStageSidecar {
    pub(crate) has_ps: bool,
    pub(crate) quad_stage: bool,
    pub(crate) frag_id: [u8; 32],
}

/// Unbound v1 encoding, which [`verify_frag_stage_alias`] always rejects.
#[allow(dead_code)]
pub(crate) fn encode_frag_stage_sidecar(meta: &FragStageSidecar) -> Vec<u8> {
    encode_stage_sidecar_v1(&FRAG_STAGE, meta.has_ps, meta.quad_stage, &meta.frag_id)
}

/// Encodes a v2 fragment stage sidecar bound to `alias` and the one content `key` stored under it.
pub(crate) fn encode_frag_stage_sidecar_bound(alias: &[u8; 32], meta: &FragStageSidecar, key: &[u8; 32]) -> Vec<u8> {
    encode_stage_sidecar_bound(&FRAG_STAGE, alias, meta.has_ps, meta.quad_stage, &meta.frag_id, key)
}

/// Decodes a bound v2 or unbound v1 fragment stage sidecar for inspection; only the verifier checks its evidence.
pub(crate) fn decode_frag_stage_sidecar(raw: &[u8]) -> Option<FragStageSidecar> {
    let d = decode_stage_sidecar(&FRAG_STAGE, raw)?;
    Some(FragStageSidecar { has_ps: d.a, quad_stage: d.b, frag_id: d.id })
}

/// Key-first: the fragment stage alias's one content key when its sidecar matches exactly and is bound to both; an unbound or legacy empty one never is.
pub(crate) fn verify_frag_stage_alias(
    alias: &[u8; 32],
    expected_has_ps: bool,
    expected_quad_stage: bool,
    expected_id: Option<[u8; 32]>,
    alias_keys: impl FnOnce(&[u8; 32]) -> Option<Vec<[u8; 32]>>,
    get_sidecar: impl FnOnce(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<Vec<[u8; 32]>> {
    let (keys, meta) = verified_stage_sidecar(&FRAG_STAGE, alias, alias_keys, get_sidecar)?;
    let exact = meta.a == expected_has_ps
        && meta.b == expected_quad_stage
        && expected_id.is_none_or(|id| meta.id == id);
    exact.then_some(keys)
}

#[cfg(test)]
pub(crate) mod test_containers {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;

    fn put32(buf: &mut [u8], at: usize, v: u32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put64(buf: &mut [u8], at: usize, v: u64) {
        buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn wrap_dxbc(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let header_len = 32 + 4 * parts.len();
        let mut offsets = Vec::with_capacity(parts.len());
        let mut cur = header_len;
        for (_, data) in parts {
            offsets.push(cur as u32);
            cur += 8 + data.len();
        }
        let mut out = Vec::with_capacity(cur);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(cur as u32).to_le_bytes());
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for (fourcc, data) in parts {
            out.extend_from_slice(*fourcc);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    fn wrap_xdat_fssm(payload: &[u8]) -> Vec<u8> {
        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(payload);
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &fssm {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        let n = u16::try_from(fssm.len()).expect("stored deflate block <= 64 KiB");
        let mut z = vec![0x78, 0x01, 0x01];
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(&fssm);
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());
        let mut blob = b"XBCH".to_vec();
        blob.extend_from_slice(&3u32.to_le_bytes());
        blob.extend_from_slice(&(z.len() as u64).to_le_bytes());
        blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        blob.extend_from_slice(&z);
        let mut dxil = vec![0u8; 0x30];
        dxil[0x18..0x1c].copy_from_slice(b"XDAT");
        put32(&mut dxil, 0x1c, 1);
        put32(&mut dxil, 0x20, 0x24);
        put32(&mut dxil, 0x24, 0x0d);
        put32(&mut dxil, 0x28, 0x30);
        put32(&mut dxil, 0x2c, blob.len() as u32);
        dxil.extend_from_slice(&blob);
        dxil
    }

    pub(crate) fn minimal_cs_container() -> Vec<u8> {
        const REC: usize = 0x80;
        const CODE: usize = 0x200;
        let code = words_to_le_bytes(&[0xbf81_0000]);
        let mut p = vec![0u8; CODE + code.len()];
        put64(&mut p, 0, 6);
        for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
            put64(&mut p, off, ABSENT);
        }
        put64(&mut p, 0x60, REC as u64);
        put64(&mut p, REC, CODE as u64);
        put64(&mut p, REC + 0x08, code.len() as u64);
        put32(&mut p, REC + 0x50, 16);
        let stage = REC + 0x54;
        put32(&mut p, stage + 0x28, 8);
        put32(&mut p, stage + 0x2c, 8);
        put32(&mut p, stage + 0x30, 1);
        p[CODE..].copy_from_slice(&code);
        let dxil = wrap_xdat_fssm(&p);
        wrap_dxbc(&[(b"DXIL", &dxil)])
    }

    pub(crate) fn minimal_vs_container() -> Vec<u8> {
        const REC: usize = 0x80;
        const CODE: usize = 0x280;
        let code = words_to_le_bytes(&[0x7e00_0280, 0xf800_08cf, 0x0000_0000, 0xbf81_0000]);
        let mut p = vec![0u8; CODE + code.len()];
        put64(&mut p, 0, 6);
        for off in [0x08, 0x10, 0x18, 0x20, 0x30, 0x48, 0x60] {
            put64(&mut p, off, ABSENT);
        }
        put64(&mut p, 0x28, REC as u64);
        put64(&mut p, REC, CODE as u64);
        put64(&mut p, REC + 0x08, code.len() as u64);
        put32(&mut p, REC + 0x50, 4);
        p[CODE..].copy_from_slice(&code);
        let dxil = wrap_xdat_fssm(&p);

        let mut osg1 = Vec::new();
        osg1.extend_from_slice(&1u32.to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&40u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&1u32.to_le_bytes());
        osg1.extend_from_slice(&3u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&[0x0Fu8, 0x0Fu8, 0, 0]);
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(b"SV_Position\0");

        wrap_dxbc(&[(b"OSG1", &osg1), (b"DXIL", &dxil)])
    }

    pub(crate) fn minimal_ps_dual_target_container() -> Vec<u8> {
        const REC: usize = 0x80;
        const CODE: usize = 0xf00;
        const PS_PATCHES: usize = 0x14c;
        const PATCH_BYTES: usize = 4 + 10 * 10 * 4;
        let code = words_to_le_bytes(&[
            0x7e00_0281,
            0x7e02_0282,
            0x7e04_0283,
            0x7e06_0284,
            0xf800_000f,
            0x0302_0100,
            0xf800_081f,
            0x0302_0100,
            0xbf81_0000,
        ]);
        let mut p = vec![0u8; CODE + code.len()];
        put64(&mut p, 0, 6);
        for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x48, 0x60] {
            put64(&mut p, off, ABSENT);
        }
        put64(&mut p, 0x30, REC as u64);
        put64(&mut p, REC, CODE as u64);
        put64(&mut p, REC + 0x08, code.len() as u64);
        put32(&mut p, REC + 0x50, 4);
        let stage = REC + 0x54;
        for mrt in 0..8usize {
            put32(&mut p, stage + PS_PATCHES + mrt * PATCH_BYTES, u32::MAX);
        }
        p[CODE..].copy_from_slice(&code);
        let dxil = wrap_xdat_fssm(&p);

        let entries: &[(u32, u32, u8)] = &[(0, 0, 0x0F), (1, 1, 0x0F)];
        let mut osg1 = Vec::new();
        let names_off = 8u32 + (entries.len() as u32) * 32;
        osg1.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        for &(sem_idx, reg, mask) in entries {
            osg1.extend_from_slice(&0u32.to_le_bytes());
            osg1.extend_from_slice(&names_off.to_le_bytes());
            osg1.extend_from_slice(&sem_idx.to_le_bytes());
            osg1.extend_from_slice(&64u32.to_le_bytes());
            osg1.extend_from_slice(&3u32.to_le_bytes());
            osg1.extend_from_slice(&reg.to_le_bytes());
            osg1.extend_from_slice(&[mask, mask, 0, 0]);
            osg1.extend_from_slice(&0u32.to_le_bytes());
        }
        osg1.extend_from_slice(b"SV_Target\0");

        wrap_dxbc(&[(b"OSG1", &osg1), (b"DXIL", &dxil)])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use vesuvite_gpu_abi::identity::{CacheModeBit, CacheTail};

    use super::*;
    use crate::pipeline::interface::tests::records_schema;

    fn test_shader(stage: &'static str, hash: &str, container: Vec<u8>) -> Arc<Shader> {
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

    fn sample_sampler(reg: u32, vis: u32) -> StaticSamplerDesc {
        StaticSamplerDesc {
            filter: 0x15,
            address_u: 1,
            address_v: 2,
            address_w: 3,
            mip_lod_bias: -0.5,
            max_anisotropy: 8,
            comparison_func: 4,
            border_color: 2,
            min_lod: 0.25,
            max_lod: 12.75,
            shader_register: reg,
            register_space: 0,
            shader_visibility: vis,
        }
    }

    fn sample_schema(vis: u32) -> StageBindingSchema {
        StageBindingSchema {
            interface: Some(ShaderInterface::Records { k_high: 0 }),
            user_data_dwords: 19,
            uses_bda_user_data: true,
            root_cbv_slots: vec![0, 2],
            root_srv_slots: vec![1, 4, 7],
            root_uav_slots: vec![3],
            rtas_slots: vec![9, 10],
            uses_rt_instances: true,
            static_samplers: vec![sample_sampler(0, vis), sample_sampler(1, vis)],
        }
    }

    #[test]
    fn a_sidecar_keeps_the_upper_word_of_k_and_one_without_an_interface_is_refused() {
        let records = |k_high| {
            let mut sidecar = from_compute_stage(&sample_schema(0), Some([8, 8, 1]), vec![[2; 32]]);
            sidecar.stages[0].schema.interface = Some(ShaderInterface::Records { k_high });
            sidecar
        };
        for sidecar in [records(0), records(7)] {
            assert_eq!(decode(&encode(&sidecar)), Some(sidecar));
        }
        let mut unnamed = records(0);
        unnamed.stages[0].schema.interface = None;
        assert_eq!(encode(&unnamed).len() + 4, encode(&records(0)).len(), "the mark is a bit and the upper word of K");
        assert_eq!(decode(&encode(&unnamed)), None);
        let sealed = encode_bound(&[1; 32], &records(0), &[[3; 32]]);
        assert!(!decode(&sealed).unwrap().has_valid_evidence(&[4; 32], &[[3; 32]]), "bound to the alias, which has the interface");
    }

    #[test]
    fn sidecar_roundtrip_all_fields() {
        let cs = from_compute_stage(&sample_schema(0), Some([8, 8, 1]), vec![[0x11; 32]]);
        let cs_bytes = encode(&cs);
        assert_eq!(decode(&cs_bytes), Some(cs));

        let gfx = from_graphics_stages(
            AliasKind::Gpl,
            true,
            &sample_schema(1),
            Some(&sample_schema(5)),
            4,
            8,
            0xaa55_00ff,
            true,
            true,
            vec![[0x22; 32], [0x33; 32], [0x44; 32]],
        );
        let gfx_bytes = encode(&gfx);
        assert_eq!(decode(&gfx_bytes), Some(gfx));

        let mono = from_graphics_stages(
            AliasKind::Monolithic,
            false,
            &records_schema(),
            None,
            2,
            1,
            u32::MAX,
            false,
            false,
            vec![[0x55; 32]],
        );
        let mono_bytes = encode(&mono);
        assert_eq!(decode(&mono_bytes), Some(mono));
    }

    #[test]
    fn sidecar_rejects_v1_bad_version_unknown_kind_and_truncation() {
        let sc = from_compute_stage(&sample_schema(0), Some([16, 1, 1]), vec![[0xaa; 32]]);
        let encoded = encode(&sc);
        assert!(decode(&[]).is_none());

        let mut v1 = encoded.clone();
        v1[0] = 1;
        assert!(decode(&v1).is_none());

        let mut bad_ver = encoded.clone();
        bad_ver[0] = SIDECAR_VERSION + 1;
        assert!(decode(&bad_ver).is_none());

        let mut bad_kind = encoded.clone();
        bad_kind[1] = 99;
        assert!(decode(&bad_kind).is_none());

        let mut mismatched_kind = encoded.clone();
        mismatched_kind[1] = AliasKind::Monolithic as u8;
        assert!(decode(&mismatched_kind).is_none());

        let mut bad_flags = encoded.clone();
        bad_flags[2] |= 0x80;
        assert!(decode(&bad_flags).is_none());

        let bad_gpl_ids = from_graphics_stages(
            AliasKind::Gpl,
            false,
            &records_schema(),
            None,
            0,
            1,
            u32::MAX,
            false,
            false,
            vec![[0x55; 32]],
        );
        assert!(decode(&encode(&bad_gpl_ids)).is_none());

        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(decode(&trailing).is_none());

        for cut in 0..encoded.len() {
            assert!(decode(&encoded[..cut]).is_none(), "truncated at {cut} must fail");
        }
    }

    #[test]
    fn bound_sidecar_roundtrips_evidence_and_rejects_malformed_bytes() {
        let alias = [0x41u8; 32];
        let keys = [[0x42u8; 32]];
        let sc = from_compute_stage(&sample_schema(0), Some([8, 8, 1]), vec![[0x11; 32]]);
        let bound = encode_bound(&alias, &sc, &keys);
        assert_eq!(bound[0], SIDECAR_VERSION);
        assert_eq!(bound.len(), encode(&sc).len() + 32);
        let decoded = decode(&bound).expect("v3 decodes");
        assert_eq!(decoded.evidence, Some(compute_sidecar_evidence(&alias, &sc, &keys)));
        assert!(decoded.has_valid_evidence(&alias, &keys));
        assert_eq!(PipelineSidecar { evidence: None, ..decoded.clone() }, sc);
        assert_eq!(encode(&decoded), bound, "encode preserves decoded evidence");

        let legacy = decode(&encode(&sc)).expect("v2 decodes");
        assert_eq!(legacy.evidence, None);
        assert!(!legacy.has_valid_evidence(&alias, &keys));

        let mut trailing = bound.clone();
        trailing.push(0);
        assert!(decode(&trailing).is_none());
        let mut v2_with_evidence = bound.clone();
        v2_with_evidence[0] = LEGACY_SIDECAR_VERSION;
        assert!(decode(&v2_with_evidence).is_none(), "v2 header never carries trailing evidence");
        for cut in 0..bound.len() {
            assert!(decode(&bound[..cut]).is_none(), "v3 truncated at {cut} must fail");
        }

        let base = compute_sidecar_evidence(&alias, &sc, &keys);
        let mut schema = sc.clone();
        schema.stages[0].schema.user_data_dwords += 1;
        let mut wg = sc.clone();
        wg.workgroup = Some([8, 8, 2]);
        let mut ids = sc.clone();
        ids.ids[0][31] ^= 1;
        for (why, other) in [
            ("alias", compute_sidecar_evidence(&[0x43; 32], &sc, &keys)),
            ("key", compute_sidecar_evidence(&alias, &sc, &[[0x44; 32]])),
            ("extra key", compute_sidecar_evidence(&alias, &sc, &[keys[0], keys[0]])),
            ("no key", compute_sidecar_evidence(&alias, &sc, &[])),
            ("binding schema", compute_sidecar_evidence(&alias, &schema, &keys)),
            ("workgroup", compute_sidecar_evidence(&alias, &wg, &keys)),
            ("ids", compute_sidecar_evidence(&alias, &ids, &keys)),
        ] {
            assert_ne!(base, other, "{why}");
        }
        let stale = PipelineSidecar { evidence: Some([0; 32]), ..sc.clone() };
        assert_eq!(compute_sidecar_evidence(&alias, &stale, &keys), base, "stored evidence never feeds its own digest");
    }

    #[test]
    fn resolve_warm_alias_is_pure_and_enforces_kind_and_key_arity() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alias = [0x66u8; 32];
        let gpl_sc = encode(&from_graphics_stages(
            AliasKind::Gpl,
            false,
            &records_schema(),
            Some(&records_schema()),
            0,
            1,
            u32::MAX,
            false,
            false,
            vec![[1u8; 32], [2u8; 32], [3u8; 32]],
        ));
        let mono_sc = encode(&from_graphics_stages(
            AliasKind::Monolithic,
            false,
            &records_schema(),
            None,
            0,
            1,
            u32::MAX,
            false,
            false,
            vec![[4u8; 32]],
        ));

        let mut gpl_no_stage0_meta = from_graphics_stages(
            AliasKind::Gpl,
            false,
            &records_schema(),
            Some(&records_schema()),
            0,
            1,
            u32::MAX,
            false,
            false,
            vec![[1u8; 32], [2u8; 32], [3u8; 32]],
        );
        gpl_no_stage0_meta.stages.retain(|s| s.stage == ShaderStage::Pixel);
        let gpl_no_stage0_sc = encode(&gpl_no_stage0_meta);

        let misses0 = thread_alias_miss_count();
        assert!(resolve_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32]]), |_| Some(gpl_sc.clone())).is_none());
        assert!(resolve_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32], [2; 32], [3; 32]]), |_| Some(gpl_sc.clone())).is_none());
        assert!(resolve_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32], [2; 32]]), |_| Some(gpl_no_stage0_sc.clone())).is_none());
        assert!(resolve_warm_alias(&alias, AliasKind::Monolithic, |_| Some(vec![[1; 32], [2; 32]]), |_| Some(mono_sc.clone())).is_none());
        assert!(resolve_warm_alias(&alias, AliasKind::Monolithic, |_| Some(vec![[1; 32]]), |_| Some(gpl_sc.clone())).is_none());
        assert_eq!(thread_alias_miss_count(), misses0 + 5);

        assert!(
            resolve_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32]]), |_| Some(gpl_no_stage0_sc)).is_some(),
            "gpl record without stage0 accepts 1-key fragment binary"
        );

        let resolved = resolve_warm_alias(
            &alias,
            AliasKind::Gpl,
            |_| Some(vec![[1; 32], [2; 32]]),
            |_| Some(gpl_sc),
        )
        .expect("gpl 2-key alias must resolve");
        let fresh_diff = vec![[9u8; 32], [2u8; 32], [3u8; 32]];
        let pre_before = alias_identity_mismatch_count(IdentityKind::Pre);
        assert!(validate_post_translate(&alias, AliasKind::Gpl.identity_kinds(), &fresh_diff));
        assert_eq!(alias_identity_mismatch_count(IdentityKind::Pre), pre_before);

        record_warm_alias_bound(&resolved);
        assert!(!validate_post_translate(&alias, AliasKind::Gpl.identity_kinds(), &fresh_diff));
        assert_eq!(alias_identity_mismatch_count(IdentityKind::Pre), pre_before + 1);
    }

    fn gpl_sidecar_bytes(with_ps: bool) -> Vec<u8> {
        let ps = records_schema();
        encode(&from_graphics_stages(
            AliasKind::Gpl,
            false,
            &records_schema(),
            with_ps.then_some(&ps),
            0,
            1,
            u32::MAX,
            false,
            false,
            vec![[1u8; 32], [2u8; 32], [3u8; 32]],
        ))
    }

    #[test]
    fn stage0_without_ps_resolves_one_key_gpl_alias() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alias = [0x71u8; 32];
        let sc = gpl_sidecar_bytes(false);
        let resolved = classify_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32]]), |_| Some(sc.clone()))
            .expect("stage0-only gpl alias resolves with its single pre-raster key");
        assert_eq!(resolved.keys, vec![[1u8; 32]]);
        assert!(resolved.sidecar.has_stage0() && !resolved.sidecar.has_ps());
        let legacy = classify_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32], [2; 32]]), |_| Some(sc.clone()))
            .expect("intact legacy 2-key depth-only alias still resolves");
        assert_eq!(legacy.keys, vec![[1u8; 32], [2u8; 32]]);
        for keys in [Vec::new(), vec![[1; 32], [2; 32], [3; 32]]] {
            assert_eq!(
                classify_warm_alias(&alias, AliasKind::Gpl, |_| Some(keys), |_| Some(sc.clone())),
                Err(AliasMissReason::Arity)
            );
        }
    }

    #[test]
    fn check_warm_alias_skips_sidecar_read_when_keys_absent() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alias = [0x73u8; 32];
        let sc = gpl_sidecar_bytes(false);
        let reads = std::cell::Cell::new(0u32);
        let counting = |_: &[u8; 32]| {
            reads.set(reads.get() + 1);
            Some(sc.clone())
        };
        assert!(check_warm_alias(&alias, AliasKind::Gpl, |_| None, counting).is_none());
        assert_eq!(reads.get(), 0, "check_warm_alias is key-first");
        assert_eq!(
            classify_warm_alias(&alias, AliasKind::Gpl, |_| None, counting),
            Err(AliasMissReason::MissingContent)
        );
        assert_eq!(reads.get(), 1, "classify reads the sidecar to split the miss");
        assert_eq!(
            classify_warm_alias(&alias, AliasKind::Gpl, |_| None, |_| None),
            Err(AliasMissReason::MissingOrCorrupt)
        );
        assert!(check_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32]]), counting).is_some());
        assert_eq!(reads.get(), 2);
    }

    #[test]
    fn stage0_with_ps_rejects_one_key_gpl_alias_as_arity() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alias = [0x72u8; 32];
        let sc = gpl_sidecar_bytes(true);
        assert_eq!(
            classify_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32]]), |_| Some(sc.clone())),
            Err(AliasMissReason::Arity)
        );
        assert!(classify_warm_alias(&alias, AliasKind::Gpl, |_| Some(vec![[1; 32], [2; 32]]), |_| Some(sc)).is_ok());
    }

    fn sidecar_realizing(want: &ExpectedStageIdentity) -> PipelineSidecar {
        let ps = records_schema();
        from_graphics_stages(
            want.kind,
            want.mesh,
            &records_schema(),
            want.has_ps.then_some(&ps),
            want.slots,
            want.samples,
            want.sample_mask,
            want.rects,
            want.quad_stage,
            vec![[7u8; 32]; want.kind.expected_ids_len()],
        )
    }

    fn exact_keys(sc: &PipelineSidecar) -> Vec<[u8; 32]> {
        match sc.kind {
            AliasKind::Gpl if sc.has_ps() => vec![[1; 32], [2; 32]],
            _ => vec![[1; 32]],
        }
    }

    fn assert_exact_rejects(alias: &[u8; 32], want: &ExpectedStageIdentity, sc: &PipelineSidecar, why: &str) {
        let keys = exact_keys(sc);
        assert_exact_rejects_bytes(alias, want, &keys, &encode_bound(alias, sc, &keys), why);
    }

    fn assert_exact_rejects_bytes(alias: &[u8; 32], want: &ExpectedStageIdentity, keys: &[[u8; 32]], bytes: &[u8], why: &str) {
        let (keys, bytes) = (keys.to_vec(), bytes.to_vec());
        assert!(
            classify_warm_alias(alias, want.kind, |_| Some(keys.clone()), |_| Some(bytes.clone())).is_ok(),
            "{why}: legacy admission accepts it, so only the exact check stands between it and a hit"
        );
        assert_eq!(
            classify_warm_alias_exact(alias, want, |_| Some(keys.clone()), |_| Some(bytes.clone())),
            Err(AliasMissReason::StageIdentity),
            "{why}"
        );
        assert!(check_warm_alias_exact(alias, want, |_| Some(keys.clone()), |_| Some(bytes.clone())).is_none(), "{why}");
        let before = thread_alias_miss_count_by(AliasMissReason::StageIdentity);
        assert!(resolve_warm_alias_exact(alias, want, |_| Some(keys.clone()), |_| Some(bytes.clone())).is_none(), "{why}");
        assert_eq!(thread_alias_miss_count_by(AliasMissReason::StageIdentity), before + 1, "{why}");
    }

    fn assert_exact_accepts(alias: &[u8; 32], want: &ExpectedStageIdentity) {
        let sc = sidecar_realizing(want);
        assert!(sc.matches_expected(want));
        let keys = exact_keys(&sc);
        let bytes = encode_bound(alias, &sc, &keys);
        let resolved = classify_warm_alias_exact(alias, want, |_| Some(keys.clone()), |_| Some(bytes.clone()))
            .expect("exact sidecar must resolve");
        assert_eq!(resolved.sidecar.evidence, Some(compute_sidecar_evidence(alias, &sc, &keys)));
        assert_eq!(PipelineSidecar { evidence: None, ..resolved.sidecar }, sc);
        assert!(check_warm_alias_exact(alias, want, |_| Some(keys.clone()), |_| Some(bytes.clone())).is_some());
        assert!(resolve_warm_alias_exact(alias, want, |_| Some(keys.clone()), |_| Some(bytes.clone())).is_some());
    }

    #[test]
    fn exact_warm_alias_rejects_missing_rect_gs_ps_and_quad_ps_for_gpl_and_mono() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let vs = test_shader("vertex", "exact_vs", Vec::new());
        let ps = test_shader("pixel", "exact_ps", Vec::new());
        let ms = test_shader("mesh", "exact_ms", Vec::new());
        let mut rect = GraphicsState::default();
        rect.topology = RECTANGLES as u32;
        let mut msaa = GraphicsState::default();
        msaa.samples.count = 4;
        msaa.sample_mask = 0xf;
        let alias = [0x91u8; 32];
        for kind in [AliasKind::Gpl, AliasKind::Monolithic] {
            let rect_req = ExpectedStageIdentity::graphics(kind, &[vs.clone(), ps.clone()], &rect, false);
            assert!(rect_req.rects && rect_req.has_ps && !rect_req.quad_stage);
            assert_exact_accepts(&alias, &rect_req);
            let gs_less = PipelineSidecar { rects: false, ..sidecar_realizing(&rect_req) };
            assert_exact_rejects(&alias, &rect_req, &gs_less, "rect request with GS-less sidecar");

            let mesh_rect = ExpectedStageIdentity::graphics(kind, &[ms.clone(), ps.clone()], &rect, false);
            assert!(mesh_rect.mesh && !mesh_rect.rects && mesh_rect.slots == 0);
            assert_exact_accepts(&alias, &mesh_rect);

            let ps_req = ExpectedStageIdentity::graphics(kind, &[vs.clone(), ps.clone()], &msaa, false);
            assert_exact_accepts(&alias, &ps_req);
            let mut ps_less = sidecar_realizing(&ps_req);
            ps_less.stages.retain(|s| s.stage != ShaderStage::Pixel);
            assert_exact_rejects(&alias, &ps_req, &ps_less, "explicit PS request with PS-less sidecar");
            for (why, sc) in [
                ("samples", PipelineSidecar { samples: 1, ..sidecar_realizing(&ps_req) }),
                ("sample mask", PipelineSidecar { sample_mask: u32::MAX, ..sidecar_realizing(&ps_req) }),
                ("slots", PipelineSidecar { slots: 0b101, ..sidecar_realizing(&ps_req) }),
                ("rects", PipelineSidecar { rects: true, ..sidecar_realizing(&ps_req) }),
                ("quad stage", PipelineSidecar { quad_stage: true, ..sidecar_realizing(&ps_req) }),
            ] {
                assert_exact_rejects(&alias, &ps_req, &sc, why);
            }
            let mut wrong_mesh = sidecar_realizing(&ps_req);
            wrong_mesh.mesh = true;
            wrong_mesh.stages[0].stage = ShaderStage::Mesh;
            assert_exact_rejects(&alias, &ps_req, &wrong_mesh, "mesh");

            let quad_req = ExpectedStageIdentity::graphics(kind, std::slice::from_ref(&vs), &msaa, true);
            assert!(quad_req.has_ps && quad_req.quad_stage);
            assert_exact_accepts(&alias, &quad_req);
            let unsynthesized = PipelineSidecar { quad_stage: false, ..sidecar_realizing(&quad_req) };
            assert_exact_rejects(&alias, &quad_req, &unsynthesized, "quad request without synthetic PS flag");
            let mut no_ps = unsynthesized.clone();
            no_ps.stages.retain(|s| s.stage != ShaderStage::Pixel);
            assert_exact_rejects(&alias, &quad_req, &no_ps, "quad request with no PS at all");

            let explicit_quad = ExpectedStageIdentity::graphics(kind, &[vs.clone(), ps.clone()], &msaa, true);
            assert!(explicit_quad.has_ps && !explicit_quad.quad_stage);
            assert_exact_accepts(&alias, &explicit_quad);
        }
    }

    #[test]
    fn exact_warm_alias_accepts_real_compute_sidecars_and_rejects_cross_kind() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alias = [0x92u8; 32];
        let want = ExpectedStageIdentity::compute();
        let sc = from_compute_stage(&sample_schema(0), Some([8, 8, 1]), vec![[3u8; 32]]);
        assert!(sc.matches_expected(&want));
        let bytes = encode_bound(&alias, &sc, &[[1; 32]]);
        assert!(resolve_warm_alias_exact(&alias, &want, |_| Some(vec![[1; 32]]), |_| Some(bytes.clone())).is_some());
        let vs = test_shader("vertex", "exact_cs_vs", Vec::new());
        let gfx = ExpectedStageIdentity::graphics(AliasKind::Monolithic, &[vs], &GraphicsState::default(), false);
        assert_eq!(
            classify_warm_alias_exact(&alias, &gfx, |_| Some(vec![[1; 32]]), |_| Some(bytes.clone())),
            Err(AliasMissReason::Sidecar)
        );
        assert!(!sc.matches_expected(&gfx));
        assert_eq!(
            classify_warm_alias_exact(&alias, &want, |_| None, |_| Some(bytes.clone())),
            Err(AliasMissReason::MissingContent)
        );
    }

    #[test]
    fn exact_warm_alias_rejects_same_shape_wrong_digest_or_content_key_for_gpl_and_mono() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let vs = test_shader("vertex", "digest_vs", Vec::new());
        let ps = test_shader("pixel", "digest_ps", Vec::new());
        let alias = [0x93u8; 32];
        for kind in [AliasKind::Gpl, AliasKind::Monolithic] {
            let shape = ExpectedStageIdentity::graphics(kind, &[vs.clone(), ps.clone()], &GraphicsState::default(), false);
            let sc = sidecar_realizing(&shape);
            let keys = exact_keys(&sc);
            let exact = shape.with_ids(sc.ids.clone()).with_keys(keys.clone());
            assert_exact_accepts(&alias, &exact);

            let mut wrong_ids = sc.ids.clone();
            wrong_ids[0][0] ^= 1;
            let wrong_digest = shape.with_ids(wrong_ids);
            assert!(!sc.matches_expected(&wrong_digest));
            assert_exact_rejects(&alias, &wrong_digest, &sc, "same shape, wrong canonical digest");
            let short = shape.with_ids(sc.ids[..sc.ids.len() - 1].to_vec());
            for (why, want) in [("missing digest", short), ("too many digests", shape.with_ids(vec![[7; 32]; 4]))] {
                assert_exact_rejects(&alias, &want, &sc, why);
            }

            let mut other_keys = keys.clone();
            other_keys[0][0] ^= 1;
            let wrong_key = shape.with_keys(other_keys);
            assert!(sc.matches_expected(&wrong_key), "the shape alone still matches");
            assert_exact_rejects(&alias, &wrong_key, &sc, "same shape, wrong content key");
            let bytes = encode_bound(&alias, &sc, &keys);
            let extra = keys.iter().copied().chain([[9; 32]]).collect::<Vec<_>>();
            assert_eq!(
                classify_warm_alias_exact(&alias, &exact, |_| Some(extra.clone()), |_| Some(bytes.clone())),
                Err(AliasMissReason::StageIdentity),
                "keys beyond the expected list"
            );
        }
    }

    #[test]
    fn exact_warm_alias_requires_evidence_binding_alias_digests_and_stored_keys() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let vs = test_shader("vertex", "evidence_vs", Vec::new());
        let ps = test_shader("pixel", "evidence_ps", Vec::new());
        let alias = [0x96u8; 32];
        let other_alias = [0x97u8; 32];
        let mut cases = vec![(ExpectedStageIdentity::compute(), from_compute_stage(&sample_schema(0), Some([8, 8, 1]), vec![[3u8; 32]]))];
        for kind in [AliasKind::Gpl, AliasKind::Monolithic] {
            let want = ExpectedStageIdentity::graphics(kind, &[vs.clone(), ps.clone()], &GraphicsState::default(), false);
            cases.push((want, sidecar_realizing(&want)));
        }
        for (shape, sc) in cases {
            let keys = exact_keys(&sc);
            let exact = shape.with_ids(sc.ids.clone()).with_keys(keys.clone());
            for want in [shape, exact] {
                let bound = encode_bound(&alias, &sc, &keys);
                assert!(resolve_warm_alias_exact(&alias, &want, |_| Some(keys.clone()), |_| Some(bound.clone())).is_some());

                assert_exact_rejects_bytes(&alias, &want, &keys, &encode(&sc), "legacy v2 sidecar without evidence");

                let mut other_keys = keys.clone();
                other_keys[0][0] ^= 1;
                let paired_elsewhere = encode_bound(&alias, &sc, &other_keys);
                assert_exact_rejects_bytes(&alias, &want, &keys, &paired_elsewhere, "evidence names a different stored binary");
                if want.expected_keys.is_none() {
                    assert_exact_rejects_bytes(&alias, &want, &other_keys, &bound, "alias now stores a different binary");
                }

                let copied = encode_bound(&other_alias, &sc, &keys);
                assert_exact_rejects_bytes(&alias, &want, &keys, &copied, "sidecar copied from another alias");

                if want.expected_ids.is_none() {
                    let mut tampered = decode(&bound).expect("bound decodes");
                    tampered.ids[0][0] ^= 1;
                    assert_exact_rejects_bytes(&alias, &want, &keys, &encode(&tampered), "tampered realized digest");
                }
                let mut schema = decode(&bound).expect("bound decodes");
                schema.stages[0].schema.user_data_dwords += 1;
                assert_exact_rejects_bytes(&alias, &want, &keys, &encode(&schema), "tampered binding schema");
            }
        }
    }

    #[test]
    fn stage_alias_verifiers_require_evidence_bound_to_alias_and_key() {
        let alias = [0x98u8; 32];
        let other_alias = [0x99u8; 32];
        let key = [0x21u8; 32];
        let other_key = [0x22u8; 32];
        let id = [0x5cu8; 32];
        let pre = PreRastStageSidecar { mesh: false, rects: true, pre_rast_id: id };
        let verify_pre = |want_rects: bool, want_id: Option<[u8; 32]>, keys: Vec<[u8; 32]>, sc: Vec<u8>| {
            verify_pre_rast_stage_alias(&alias, false, want_rects, want_id, |_| Some(keys), |_| Some(sc))
        };
        let bound = encode_pre_rast_stage_sidecar_bound(&alias, &pre, &key);
        assert_eq!(bound.len(), STAGE_SIDECAR_LEN);
        assert!(verify_pre(true, Some(id), vec![key], bound.clone()), "bound v2 sidecar passes");
        let unbound = encode_pre_rast_stage_sidecar(&pre);
        assert_eq!(decode_pre_rast_stage_sidecar(&unbound), Some(pre), "v1 still decodes for inspection");
        assert!(!verify_pre(true, Some(id), vec![key], unbound), "unbound v1 sidecar");
        assert!(!verify_pre(true, Some(id), vec![other_key], bound.clone()), "alias stores a different binary");
        let swapped = encode_pre_rast_stage_sidecar_bound(&alias, &pre, &other_key);
        assert!(!verify_pre(true, Some(id), vec![key], swapped), "evidence names a different binary");
        let copied = encode_pre_rast_stage_sidecar_bound(&other_alias, &pre, &key);
        assert!(!verify_pre(true, Some(id), vec![key], copied), "copied from another alias");
        let mut tampered_id = bound.clone();
        tampered_id[PRE_RAST_STAGE_TAG.len() + 1] ^= 1;
        assert!(!verify_pre(true, None, vec![key], tampered_id), "tampered digest");
        let mut tampered_rects = bound.clone();
        tampered_rects[PRE_RAST_STAGE_TAG.len()] ^= STAGE_FLAG_B;
        assert!(!verify_pre(false, Some(id), vec![key], tampered_rects), "tampered rects flag");
        let mut v1_tag = bound.clone();
        v1_tag[..5].copy_from_slice(PRE_RAST_STAGE_TAG_V1);
        assert_eq!(decode_pre_rast_stage_sidecar(&v1_tag), None, "v1 tag never carries evidence");

        let frag = FragStageSidecar { has_ps: true, quad_stage: false, frag_id: id };
        let verify_frag = |want_quad: bool, want_id: Option<[u8; 32]>, keys: Vec<[u8; 32]>, sc: Vec<u8>| {
            verify_frag_stage_alias(&alias, true, want_quad, want_id, |_| Some(keys), |_| Some(sc))
        };
        let bound = encode_frag_stage_sidecar_bound(&alias, &frag, &key);
        assert_eq!(verify_frag(false, Some(id), vec![key], bound.clone()), Some(vec![key]), "bound v2 sidecar passes");
        let unbound = encode_frag_stage_sidecar(&frag);
        assert_eq!(decode_frag_stage_sidecar(&unbound), Some(frag), "v1 still decodes for inspection");
        assert_eq!(verify_frag(false, Some(id), vec![key], unbound), None, "unbound v1 sidecar");
        assert_eq!(verify_frag(false, Some(id), vec![other_key], bound.clone()), None, "alias stores a different binary");
        let swapped = encode_frag_stage_sidecar_bound(&alias, &frag, &other_key);
        assert_eq!(verify_frag(false, Some(id), vec![key], swapped), None, "evidence names a different binary");
        let copied = encode_frag_stage_sidecar_bound(&other_alias, &frag, &key);
        assert_eq!(verify_frag(false, Some(id), vec![key], copied), None, "copied from another alias");
        let mut tampered_id = bound.clone();
        tampered_id[FRAG_STAGE_TAG.len() + 1] ^= 1;
        assert_eq!(verify_frag(false, None, vec![key], tampered_id), None, "tampered digest");
        let mut tampered_quad = bound.clone();
        tampered_quad[FRAG_STAGE_TAG.len()] ^= STAGE_FLAG_B;
        assert_eq!(verify_frag(true, Some(id), vec![key], tampered_quad), None, "tampered quad flag");
        let as_pre = encode_pre_rast_stage_sidecar_bound(&alias, &PreRastStageSidecar { mesh: true, rects: false, pre_rast_id: id }, &key);
        assert_eq!(verify_frag(false, Some(id), vec![key], as_pre), None, "a pre-raster sidecar is not a fragment one");
        assert_eq!(verify_frag(false, Some(id), vec![key], Vec::new()), None, "legacy empty sidecar");
    }

    #[test]
    fn pre_rast_stage_alias_needs_one_key_and_an_exact_sidecar() {
        let alias = [0x94u8; 32];
        let id = [0x5au8; 32];
        let rect = PreRastStageSidecar { mesh: false, rects: true, pre_rast_id: id };
        let bytes = encode_pre_rast_stage_sidecar_bound(&alias, &rect, &[1; 32]);
        assert_eq!(decode_pre_rast_stage_sidecar(&bytes), Some(rect));
        let key = || Some(vec![[1u8; 32]]);
        let verify = |rects: bool, want_id: Option<[u8; 32]>, keys: Option<Vec<[u8; 32]>>, sc: Option<Vec<u8>>| {
            verify_pre_rast_stage_alias(&alias, false, rects, want_id, |_| keys, |_| sc)
        };
        assert!(verify(true, Some(id), key(), Some(bytes.clone())));
        assert!(verify(true, None, key(), Some(bytes.clone())));
        assert!(!verify(true, Some(id), key(), Some(Vec::new())), "legacy empty sidecar");
        assert!(!verify(true, Some(id), key(), None), "missing sidecar");
        let gs_less = encode_pre_rast_stage_sidecar_bound(&alias, &PreRastStageSidecar { rects: false, ..rect }, &[1; 32]);
        assert!(!verify(true, Some(id), key(), Some(gs_less.clone())), "GS-less binary for a rect request");
        assert!(verify(false, Some(id), key(), Some(gs_less)));
        assert!(!verify(true, Some([0x5b; 32]), key(), Some(bytes.clone())), "wrong pre-raster digest");
        assert!(!verify_pre_rast_stage_alias(&alias, true, true, Some(id), |_| key(), |_| Some(bytes.clone())), "mesh");
        for keys in [None, Some(Vec::new()), Some(vec![[1; 32], [2; 32]])] {
            assert!(!verify(true, Some(id), keys, Some(bytes.clone())), "content keys");
        }
        let reads = std::cell::Cell::new(0);
        assert!(!verify_pre_rast_stage_alias(&alias, false, true, None, |_| None, |_| {
            reads.set(reads.get() + 1);
            Some(bytes.clone())
        }));
        assert_eq!(reads.get(), 0, "key-first");
        let frag = encode_frag_stage_sidecar_bound(&alias, &FragStageSidecar { has_ps: false, quad_stage: true, frag_id: id }, &[1; 32]);
        let exec = encode_bound(&alias, &from_compute_stage(&records_schema(), None, vec![id]), &[[1; 32]]);
        for foreign in [frag, exec] {
            assert_eq!(decode_pre_rast_stage_sidecar(&foreign), None);
            assert!(!verify(true, None, key(), Some(foreign)));
        }
        let mut bad_flags = bytes.clone();
        bad_flags[PRE_RAST_STAGE_TAG.len()] |= 1 << 2;
        let mut long = bytes.clone();
        long.push(0);
        for bad in [bad_flags, long, bytes[..bytes.len() - 1].to_vec()] {
            assert_eq!(decode_pre_rast_stage_sidecar(&bad), None);
        }
        assert_eq!(decode(&bytes), None, "never read as an executable sidecar");
    }

    #[test]
    fn frag_stage_alias_returns_its_key_only_for_an_exact_sidecar() {
        let alias = [0x95u8; 32];
        let id = [0x6bu8; 32];
        let quad = FragStageSidecar { has_ps: true, quad_stage: true, frag_id: id };
        let bytes = encode_frag_stage_sidecar_bound(&alias, &quad, &[3; 32]);
        assert_eq!(decode_frag_stage_sidecar(&bytes), Some(quad));
        let keys = vec![[3u8; 32]];
        let verify = |has_ps: bool, quad_stage: bool, want_id: Option<[u8; 32]>, sc: Option<Vec<u8>>| {
            verify_frag_stage_alias(&alias, has_ps, quad_stage, want_id, |_| Some(keys.clone()), |_| sc)
        };
        assert_eq!(verify(true, true, Some(id), Some(bytes.clone())), Some(keys.clone()));
        assert_eq!(verify(true, true, None, Some(bytes.clone())), Some(keys.clone()));
        assert_eq!(verify(true, true, Some(id), Some(Vec::new())), None, "legacy empty sidecar");
        assert_eq!(verify(true, true, Some(id), None), None, "missing sidecar");
        assert_eq!(verify(true, false, Some(id), Some(bytes.clone())), None, "wrong quad stage");
        let unsynthesized = encode_frag_stage_sidecar_bound(&alias, &FragStageSidecar { quad_stage: false, ..quad }, &[3; 32]);
        assert_eq!(verify(true, true, Some(id), Some(unsynthesized)), None, "quad request without the synthetic PS");
        assert_eq!(verify(false, true, Some(id), Some(bytes.clone())), None, "has_ps");
        assert_eq!(verify(true, true, Some([0x6c; 32]), Some(bytes.clone())), None, "wrong frag digest");
        for wrong in [None, Some(Vec::new()), Some(vec![[3; 32], [4; 32]])] {
            assert_eq!(verify_frag_stage_alias(&alias, true, true, Some(id), |_| wrong, |_| Some(bytes.clone())), None);
        }
        let pre = encode_pre_rast_stage_sidecar_bound(&alias, &PreRastStageSidecar { mesh: true, rects: true, pre_rast_id: id }, &[3; 32]);
        assert_eq!(decode_frag_stage_sidecar(&pre), None);
        assert_eq!(verify(true, true, Some(id), Some(pre)), None, "a pre-raster sidecar is not a fragment one");
        assert_eq!(decode(&bytes), None, "never read as an executable sidecar");
    }

    #[test]
    fn alias_miss_counters_dedupe_per_alias_and_split_by_reason() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpl_ps_sc = gpl_sidecar_bytes(true);
        let total_before = alias_miss_count();
        let thread_before = thread_alias_miss_count();

        let repeated = [0x81u8; 32];
        for _ in 0..3 {
            assert!(resolve_warm_alias(&repeated, AliasKind::Gpl, |_| None, |_| None).is_none());
        }
        assert_eq!(alias_miss_count(), total_before + 1);
        assert_eq!(thread_alias_miss_count(), thread_before + 3);

        let by_before = [
            AliasMissReason::MissingOrCorrupt,
            AliasMissReason::MissingContent,
            AliasMissReason::Sidecar,
            AliasMissReason::Arity,
        ]
        .map(|r| (alias_miss_count_by(r), thread_alias_miss_count_by(r)));

        let missing_content = [0x82u8; 32];
        let bad_sidecar = [0x83u8; 32];
        let bad_arity = [0x84u8; 32];
        let no_record = [0x85u8; 32];
        assert!(resolve_warm_alias(&no_record, AliasKind::Gpl, |_| None, |_| None).is_none());
        assert!(resolve_warm_alias(&missing_content, AliasKind::Gpl, |_| None, |_| Some(gpl_ps_sc.clone())).is_none());
        assert!(resolve_warm_alias(&bad_sidecar, AliasKind::Gpl, |_| Some(vec![[1; 32]]), |_| Some(vec![0xff])).is_none());
        assert!(resolve_warm_alias(&bad_arity, AliasKind::Gpl, |_| Some(vec![[1; 32]]), |_| Some(gpl_ps_sc.clone())).is_none());

        for (i, r) in [
            AliasMissReason::MissingOrCorrupt,
            AliasMissReason::MissingContent,
            AliasMissReason::Sidecar,
            AliasMissReason::Arity,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(alias_miss_count_by(r), by_before[i].0 + 1, "{r:?} global");
            assert_eq!(thread_alias_miss_count_by(r), by_before[i].1 + 1, "{r:?} thread");
        }
    }

    #[test]
    fn cache_mode_from_uuid_roundtrips_all_suffixes() {
        let uuid = "0123456789abcdef0123456789abcdef";
        assert_eq!(cache_mode_from_uuid(None), CacheModeSet::EMPTY);
        assert_eq!(cache_mode_from_uuid(Some(uuid)), CacheModeSet::EMPTY);
        let mode = CacheModeSet::EMPTY
            .with_bit(CacheModeBit::Maint8, true)
            .with_bit(CacheModeBit::Descbuf, true)
            .with_bit(CacheModeBit::Eds3DepthClip, true)
            .with_bit(CacheModeBit::Eds3PolygonMode, true)
            .with_bit(CacheModeBit::Lto, true)
            .with_bit(CacheModeBit::DepthBiasControl, true)
            .with_bit(CacheModeBit::DepthClampZeroOne, true)
            .with_bit(CacheModeBit::Rba, true)
            .with_bit(CacheModeBit::Rba2, true)
            .with_bit(CacheModeBit::Ria2, true)
            .with_tail(CacheTail::Pbin);
        let key = mode.key(uuid);
        assert_eq!(cache_mode_from_uuid(Some(&key)), mode);
        let drv = mode.with_tail(CacheTail::Drv);
        assert_eq!(cache_mode_from_uuid(Some(&drv.key(uuid))), drv);
    }

    #[test]
    fn alias_v2_changes_with_build_replace_mode_and_request() {
        let vs = test_shader("vertex", "0123456789abcdef", vec![1, 2, 3]);
        let req_a = RequestKey::of("deadbeef01234567", &[vs.clone()], None, false);
        let req_q = RequestKey::of("deadbeef01234567", &[vs], None, true);
        let rep0 = [0u8; 32];
        let rep1 = [1u8; 32];
        let m0 = CacheModeSet::EMPTY;
        let m1 = CacheModeSet::EMPTY.with_bit(CacheModeBit::Descbuf, true);
        let m2 = CacheModeSet::EMPTY.with_tail(CacheTail::Pbin);
        let base = alias_v2(&req_a, "build_a", &rep0, m0);
        assert_eq!(base, alias_v2(&req_a, "build_a", &rep0, m0));
        assert_ne!(base, alias_v2(&req_q, "build_a", &rep0, m0));
        assert_ne!(base, alias_v2(&req_a, "build_b", &rep0, m0));
        assert_ne!(base, alias_v2(&req_a, "build_a", &rep1, m0));
        assert_ne!(base, alias_v2(&req_a, "build_a", &rep0, m1));
        assert_ne!(base, alias_v2(&req_a, "build_a", &rep0, m2));
    }

    #[test]
    fn frag_ps_coverage_sidecar_order_dedup_and_sensitivity() {
        let ms1 = MsId { samples: 1, mask: 1, alpha_to_coverage: false };
        let ms4 = MsId { samples: 4, mask: 0xf, alpha_to_coverage: true };
        let entry = |stage0_hash, dual_src, ms| FragCoverageEntry { stage0_hash, dual_src, ms };
        let e1 = entry("vs_1", false, ms1);
        let e2 = entry("vs_2", false, ms4);
        let ab = frag_ps_coverage_sidecar(Some("ps_a"), vec![e1, e2]);
        let ba = frag_ps_coverage_sidecar(Some("ps_a"), vec![e2, e1]);
        let dup = frag_ps_coverage_sidecar(Some("ps_a"), vec![e2, e1, e1]);
        let extra = frag_ps_coverage_sidecar(
            Some("ps_a"),
            vec![e1, e2, entry("vs_3", false, ms1)],
        );
        let stage0_changed = frag_ps_coverage_sidecar(Some("ps_a"), vec![entry("vs_9", false, ms1), e2]);
        let dual_src_changed = frag_ps_coverage_sidecar(Some("ps_a"), vec![entry("vs_1", true, ms1), e2]);
        let none_a = frag_ps_coverage_sidecar(None, vec![entry("vs_1", false, ms1)]);
        let none_b = frag_ps_coverage_sidecar(None, vec![entry("vs_2", false, ms4)]);
        assert_eq!(ab, ba);
        assert_eq!(ab, dup);
        assert_ne!(ab, extra);
        assert_ne!(ab, stage0_changed);
        assert_ne!(ab, dual_src_changed);
        assert_eq!(none_a, none_b);
        assert_ne!(ab, none_a);
    }

    #[test]
    fn frag_request_key_and_stage_alias_match_before_and_after_translation() {
        use vesuvite_shader::emit::HostShader;
        use vesuvite_shader::emit_spirv::{IoSemantic, SpirvCapabilities, SpirvShader};

        let vs = test_shader("vertex", "parity_vs_1", vec![1, 2, 3]);
        let ps = test_shader("pixel", "parity_ps_1", vec![4, 5, 6]);
        let mut g = GraphicsState::default();
        g.samples.count = 4;
        g.sample_mask = 0xf;
        let shaders = [vs.clone(), ps.clone()];
        let mode = CacheModeSet::EMPTY;

        let cold_key = FragRequestKey::of(&shaders, &g, false).expect("pre-translate key");
        let cold_alias = frag_stage_alias(&cold_key, mode);

        let make_tr = |stage, outs, ins, caps| {
            let spv = SpirvShader {
                stage,
                spirv: Vec::new(),
                entry_point: "main",
                workgroup_size: None,
                required_subgroup_size: None,
                mesh_info: None,
                capabilities: caps,
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_bindings: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                input_semantics: ins,
                output_semantics: outs,
                prim_output_semantics: Vec::new(),
                push_plan: None,
            };
            super::super::Translated {
                host: HostShader {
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
                spirv: Some(Arc::new(spv)),
                spirv_bytes: None,
                final_memo: super::super::super::FinalBytecodeMemo::default(),
                layout: crate::pipeline::interface::tests::stage_layout(stage),
                roots: Vec::new(),
            }
        };
        let sem = IoSemantic {
            name: "TEXCOORD".to_owned(),
            index: 0,
            kind: 0,
            comp: 0,
            row: 0,
            col: 0,
            cols: 4,
            location: 2,
            component: 0,
            per_primitive: false,
            var_id: 1,
        };
        let _ = vs.translated.set(Some(make_tr(
            vesuvite_shader::HwStage::Vs,
            vec![sem.clone()],
            Vec::new(),
            SpirvCapabilities::default(),
        )));
        let _ = ps.translated.set(Some(make_tr(
            vesuvite_shader::HwStage::Ps,
            Vec::new(),
            vec![sem],
            SpirvCapabilities::default(),
        )));

        let warm_key = FragRequestKey::of(&shaders, &g, false).expect("post-translate key");
        let warm_alias = frag_stage_alias(&warm_key, mode);
        assert_eq!(cold_key, warm_key);
        assert_eq!(cold_alias, warm_alias);
    }

    #[test]
    fn post_translate_validation_counts_per_kind_mismatch() {
        let _lock = ALIAS_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alias = [0x77u8; 32];
        let kinds = [IdentityKind::Pre, IdentityKind::Frag, IdentityKind::Out];
        let stored = vec![[1u8; 32], [2u8; 32], [3u8; 32]];
        let fresh = vec![[1u8; 32], [9u8; 32], [3u8; 32]];
        let before_pre = alias_identity_mismatch_count(IdentityKind::Pre);
        let before_frag = alias_identity_mismatch_count(IdentityKind::Frag);
        let before_out = alias_identity_mismatch_count(IdentityKind::Out);
        record_bound_alias_ids(alias, stored);
        assert!(!validate_post_translate(&alias, &kinds, &fresh));
        assert_eq!(alias_identity_mismatch_count(IdentityKind::Pre), before_pre);
        assert_eq!(alias_identity_mismatch_count(IdentityKind::Frag), before_frag + 1);
        assert_eq!(alias_identity_mismatch_count(IdentityKind::Out), before_out);
        assert!(validate_post_translate(&alias, &kinds, &fresh));
    }
}
