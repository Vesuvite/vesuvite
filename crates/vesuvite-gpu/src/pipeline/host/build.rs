#[allow(unused_imports)]
use super::*;

use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::identity::{
    CacheModeSet, ComputeId, FragId, FragOutId, GraphicsId, IdentityCaps, PreRastId, digest,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrecompileAttempt {
    Ok(vesuvite_gpu_abi::PrecompileResult),
    Untranslated,
    Failed,
}

impl PrecompileAttempt {
    pub(crate) fn ok(self) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        match self {
            Self::Ok(res) => Some(res),
            Self::Untranslated | Self::Failed => None,
        }
    }
}

/// How a graphics pipeline's warm ended: already resident, compiled now (with its fingerprint if known), or failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmOutcome {
    Resident,
    Warmed(Option<[u8; 16]>),
    Failed,
}

impl WarmOutcome {
    pub(crate) fn ok(self) -> bool {
        !matches!(self, Self::Failed)
    }
}

pub(crate) static STAGE_LINKS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) static WARM_LIBS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) static WARM_DRIVER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LinkOutcome {
    Linked,
    Unchanged,
    Skipped,
    Failed(String),
}

pub(super) fn link_pixel_stage_spv(
    first_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    ps_bc: &vesuvite_gpu_abi::ShaderBytecode,
    ps_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
) -> (vesuvite_gpu_abi::ShaderBytecode, LinkOutcome) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(prod) = first_spv else {
        return (ps_bc.clone(), LinkOutcome::Skipped);
    };
    if ps_bc.bytes().len() < 20 || !ps_bc.bytes().len().is_multiple_of(4) {
        STAGE_LINKS[2].fetch_add(1, Relaxed);
        return (
            ps_bc.clone(),
            LinkOutcome::Failed(format!("malformed pixel SPIR-V ({} bytes)", ps_bc.bytes().len())),
        );
    }
    let prod_outs: std::borrow::Cow<'_, [vesuvite_shader::emit_spirv::IoSemantic]> =
        if prod.prim_output_semantics.is_empty() {
            std::borrow::Cow::Borrowed(&prod.output_semantics)
        } else {
            let mut all = Vec::with_capacity(prod.output_semantics.len() + prod.prim_output_semantics.len());
            all.extend_from_slice(&prod.output_semantics);
            all.extend_from_slice(&prod.prim_output_semantics);
            std::borrow::Cow::Owned(all)
        };
    let ps_inputs = ps_spv.map_or(&[][..], |s| &s.input_semantics[..]);
    let linked = vesuvite_shader::emit_spirv::link_stage_io(
        &[],
        &prod_outs,
        &spirv_words(ps_bc.bytes()),
        ps_inputs,
    );
    match linked {
        Ok(Some(linked)) => {
            let bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
            STAGE_LINKS[0].fetch_add(1, Relaxed);
            (ps_bc.with_bytes(Arc::from(bytes)), LinkOutcome::Linked)
        }
        Ok(None) => {
            STAGE_LINKS[1].fetch_add(1, Relaxed);
            (ps_bc.clone(), LinkOutcome::Unchanged)
        }
        Err(e) => {
            STAGE_LINKS[2].fetch_add(1, Relaxed);
            (ps_bc.clone(), LinkOutcome::Failed(e.to_string()))
        }
    }
}

/// Relocates `ps_bc`'s inputs onto the producer's output locations, the same way for live draws and prewarm.
#[allow(dead_code)]
pub(super) fn link_pixel_stage(
    _first_bc: &vesuvite_gpu_abi::ShaderBytecode,
    first_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    ps_bc: &vesuvite_gpu_abi::ShaderBytecode,
    ps_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
) -> (vesuvite_gpu_abi::ShaderBytecode, LinkOutcome) {
    link_pixel_stage_spv(first_spv, ps_bc, ps_spv)
}

/// The synthetic rectangle-list geometry stage; `None` (logged) fails the whole key, never a GS-less build.
pub(super) fn rect_list_gs(
    first_bc: &vesuvite_gpu_abi::ShaderBytecode,
    first_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    ps_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    shaders: &[Arc<Shader>],
) -> Option<vesuvite_gpu_abi::ShaderBytecode> {
    let Some(vs_spv) = first_spv else {
        tracing::warn!(?shaders, "rectangle geometry stage: no vertex SPIR-V reflection, the pipeline fails");
        return None;
    };
    let vs_words = spirv_words(first_bc.bytes());
    match vesuvite_shader::emit_spirv::rect_list_gs_for_spirv_words(vs_spv, &vs_words, ps_spv) {
        Ok(words) => {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let h = blake3::hash(&bytes);
            let hash = u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default());
            Some(vesuvite_gpu_abi::ShaderBytecode::new(
                vesuvite_gpu_abi::ShaderTarget::Spirv,
                vesuvite_gpu_abi::ShaderStage::Geometry,
                Arc::from(bytes),
                hash,
                None,
            )
            .with_source(None))
        }
        Err(e) => {
            tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the pipeline fails");
            None
        }
    }
}

/// The synthetic quad-mask pixel stage; `None` (logged) fails the whole key, never a PS-less quad build.
fn quad_mask_ps(
    first_shader: &Shader,
    title_hash: u64,
    shaders: &[Arc<Shader>],
) -> Option<vesuvite_gpu_abi::ShaderBytecode> {
    match interface::quad_stage(first_shader) {
        Ok(spv) => Some(vesuvite_gpu_abi::ShaderBytecode::new(
            vesuvite_gpu_abi::ShaderTarget::Spirv,
            vesuvite_gpu_abi::ShaderStage::Pixel,
            Arc::from(spv.spirv_bytes()),
            title_hash ^ 0x51a4_0001,
            spv.required_subgroup_size,
        )
        .with_source(None)),
        Err(why) => {
            // A refusal left the pipeline out by now (`interface::choose`), so whatever comes here is ours.
            interface::fault("", shaders, &format!("our quad mask stage: {why:?}"));
            None
        }
    }
}

fn active_cache_mode() -> CacheModeSet {
    host().map_or(CacheModeSet::EMPTY, |h| sidecar::cache_mode_of(h.backend()))
}

fn digest16_pair(pre: &PreRastId, frag: &FragId, mode: CacheModeSet) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-stage-pair-v1");
    h.update(&digest(pre, mode));
    h.update(&digest(frag, mode));
    let mut out = [0u8; 16];
    out.copy_from_slice(&h.finalize().as_bytes()[..16]);
    out
}

fn digest16_compute(id: &ComputeId, mode: CacheModeSet) -> [u8; 16] {
    let d = digest(id, mode);
    let mut out = [0u8; 16];
    out.copy_from_slice(&d[..16]);
    out
}

/// Why a pipeline descriptor was not built: no vertex/mesh stage, an untranslated stage, or a refused stage set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DescMiss {
    NoStage0,
    Untranslated,
    Failed,
}

impl DescMiss {
    fn attempt(self) -> PrecompileAttempt {
        match self {
            Self::Untranslated => PrecompileAttempt::Untranslated,
            Self::NoStage0 | Self::Failed => PrecompileAttempt::Failed,
        }
    }
}

/// The one full graphics descriptor every path compiles: live build, monolithic precompile, warm and expected digests.
struct FullGraphics {
    desc: vesuvite_gpu_abi::GraphicsPipelineDesc,
    stages: Vec<Stage>,
    layout: PipelineLayout,
    mesh: bool,
    quad_stage: bool,
}

impl FullGraphics {
    fn slots(&self, g: &GraphicsState) -> u32 {
        if self.mesh { 0 } else { g.slots() }
    }

    fn sidecar_meta(&self, kind: sidecar::AliasKind, g: &GraphicsState, ids: Vec<[u8; 32]>) -> sidecar::PipelineSidecar {
        sidecar::from_graphics_stages(
            kind,
            self.mesh,
            &self.desc.stage0_schema,
            self.desc.ps.as_ref().map(|_| &self.desc.ps_schema),
            self.slots(g),
            g.samples.count.max(1),
            g.sample_mask,
            self.desc.gs.is_some(),
            self.quad_stage,
            ids,
        )
    }
}

/// A GPL fragment stage descriptor and whether its pixel stage is the synthetic quad-mask PS.
struct FragStage {
    desc: vesuvite_gpu_abi::GraphicsPipelineDesc,
    quad_stage: bool,
}

fn only_translated_stages(shaders: &[Arc<Shader>]) -> Result<(), DescMiss> {
    if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
        return Err(DescMiss::Failed);
    }
    Ok(())
}

fn topology_type_of(topology: u32) -> vesuvite_gpu_abi::PrimitiveTopologyType {
    match topology {
        1 => vesuvite_gpu_abi::PrimitiveTopologyType::Point,
        2 => vesuvite_gpu_abi::PrimitiveTopologyType::Line,
        3 | 19 | 32 => vesuvite_gpu_abi::PrimitiveTopologyType::Triangle,
        4 => vesuvite_gpu_abi::PrimitiveTopologyType::Patch,
        _ => vesuvite_gpu_abi::PrimitiveTopologyType::Undefined,
    }
}

const REFUSED_BY_PLAN: &str = "a stage has no form under records, or their plans speak against it (the shader's own line says why)";

/// What [`refuse`] says of a miss.
fn reason_of(miss: DescMiss) -> &'static str {
    match miss {
        DescMiss::NoStage0 => "no vertex or mesh shader",
        DescMiss::Untranslated => "a stage does not translate (the shader's own line says why)",
        DescMiss::Failed => "its stages make no pipeline (the line before says why)",
    }
}

/// How a pipeline of these stages is bound; one whose push plans do not hold together is not made.
fn join(shaders: &[Arc<Shader>], first: &Translated, pixel: Option<&Translated>) -> Result<PipelineLayout, DescMiss> {
    Layout::join(&first.layout, pixel.map(|t| &t.layout)).map_err(|why| {
        interface::fault("", shaders, &why);
        DescMiss::Failed
    })
}

fn compute_desc(cs: &Arc<Shader>) -> Result<(vesuvite_gpu_abi::ComputePipelineDesc, Stage, PipelineLayout), DescMiss> {
    let translated = cs.translated().ok_or(DescMiss::Untranslated)?;
    let (bc, spv) = spirv_bytecode(cs, translated, vesuvite_gpu_abi::ShaderStage::Compute, false, false)
        .ok_or(DescMiss::Untranslated)?;
    let schema = stage_schema(&translated.host, spv.as_deref(), interface_of(cs)?, 0, true);
    let layout = join(std::slice::from_ref(cs), translated, None)?;
    let stage = build_stage_meta(cs, translated, spv.as_deref(), false, false, true);
    Ok((vesuvite_gpu_abi::ComputePipelineDesc { cs: bc, schema, cache_key: 0 }, stage, layout))
}

/// The schema of a stage that reads nothing of the title's, or is not part of the library: it names the interface all the same, as a pipeline has one.
fn no_bindings(interface: Option<ShaderInterface>) -> vesuvite_gpu_abi::StageBindingSchema {
    vesuvite_gpu_abi::StageBindingSchema { interface, ..Default::default() }
}

/// How the code of `shader` is bound; the title's own program has none.
fn interface_of(shader: &Shader) -> Result<Option<ShaderInterface>, DescMiss> {
    shader.interface().map(Some).ok_or(DescMiss::Untranslated)
}

fn link_pixel_for_desc(
    ps: &Shader,
    ps_tr: &Translated,
    first_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    quad: bool,
    dual_src: bool,
    shaders: &[Arc<Shader>],
) -> Result<(vesuvite_gpu_abi::ShaderBytecode, Option<Arc<vesuvite_shader::emit_spirv::SpirvShader>>), DescMiss> {
    if !(!quad && !dual_src && ps_tr.replaced) && ps_tr.spirv.is_none() {
        return Err(DescMiss::Untranslated);
    }
    if let Some(linked) = linked_pixel_bytecode(ps, ps_tr, first_spv, quad, dual_src, shaders) {
        return Ok(linked);
    }
    if ps_tr.code(ps).is_none() {
        return Err(DescMiss::Untranslated);
    }
    Err(DescMiss::Failed)
}

fn full_graphics(
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    quad: bool,
    icaps: &IdentityCaps,
) -> Result<FullGraphics, DescMiss> {
    let find = |stage| shaders.iter().find(|s| s.stage == stage);
    let mesh = find("mesh");
    let (first_shader, first_stage) = match (mesh, find("vertex")) {
        (Some(ms), _) => (ms, vesuvite_gpu_abi::ShaderStage::Mesh),
        (None, Some(vs)) => (vs, vesuvite_gpu_abi::ShaderStage::Vertex),
        (None, None) => return Err(DescMiss::NoStage0),
    };
    let dual_src = ps_uses_dual_src(&g.blend, &g.targets);
    let rt_formats = host_rt_formats_abi(&g.blend, &g.targets);
    let first_tr = first_shader.translated().ok_or(DescMiss::Untranslated)?;
    let (first_bc, first_spv) =
        spirv_bytecode(first_shader, first_tr, first_stage, false, false).ok_or(DescMiss::Untranslated)?;
    let stage0_schema = stage_schema(&first_tr.host, first_spv.as_deref(), interface_of(first_shader)?, 1, false);
    let mut stages = vec![build_stage_meta(first_shader, first_tr, first_spv.as_deref(), false, false, false)];
    let ps_tr = match find("pixel") {
        Some(ps) => Some((ps, ps.ps_translated(quad, dual_src).ok_or(DescMiss::Untranslated)?)),
        None => None,
    };
    let layout = join(shaders, first_tr, ps_tr.map(|(_, t)| t))?;
    let (ps_bc, ps_spv, ps_schema, quad_stage) = if let Some((ps, ps_tr)) = ps_tr {
        let (bc, spv) = link_pixel_for_desc(ps, ps_tr, first_spv.as_deref(), quad, dual_src, shaders)?;
        let schema = stage_schema(&ps_tr.host, spv.as_deref(), interface_of(ps)?, 5, false);
        stages.push(build_stage_meta(ps, ps_tr, spv.as_deref(), quad, dual_src, false));
        (Some(bc), spv, schema, false)
    } else if quad {
        let bc = quad_mask_ps(first_shader, first_bc.title_hash(), shaders).ok_or(DescMiss::Failed)?;
        (Some(bc), None, no_bindings(interface_of(first_shader)?), true)
    } else {
        (None, None, no_bindings(interface_of(first_shader)?), false)
    };
    let gs = if mesh.is_none() && g.topology == RECTANGLES as u32 {
        Some(rect_list_gs(&first_bc, first_spv.as_deref(), ps_spv.as_deref(), shaders).ok_or(DescMiss::Failed)?)
    } else {
        None
    };
    let input_layout = if mesh.is_some() {
        Vec::new()
    } else {
        let sems = first_spv.as_deref().map_or(&[][..], |s| &s.input_semantics[..]);
        match_input_layout(&g.inputs, sems).map_err(|why| {
            tracing::warn!(error = %why, ?shaders, "input layout matching failed, refusing graphics pipeline");
            DescMiss::Failed
        })?
    };
    let (vs, ms) = if mesh.is_some() { (None, Some(first_bc)) } else { (Some(first_bc), None) };
    let desc = vesuvite_gpu_abi::GraphicsPipelineDesc {
        vs,
        ms,
        ps: ps_bc,
        gs,
        stage0_schema,
        ps_schema,
        blend: host_blend_abi(&g.blend, &rt_formats),
        sample_mask: if quad { u32::MAX } else { g.sample_mask },
        rasterizer: g.rasterizer,
        depth_stencil: g.depth1(g.depth_bounds && icaps.depth_bounds),
        input_layout,
        strip_cut: g.strip_cut,
        topology_type: topology_type_of(g.topology),
        rt_formats,
        dsv_format: g.depth_format,
        sample_desc: g.samples,
        quad_mask: quad.then_some(0xff),
        cache_key: 0,
    };
    Ok(FullGraphics { desc, stages, layout, mesh: mesh.is_some(), quad_stage })
}

fn pre_rast_desc(
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    caps: &vesuvite_gpu_abi::DeviceCapabilities,
) -> Result<vesuvite_gpu_abi::GraphicsPipelineDesc, DescMiss> {
    only_translated_stages(shaders)?;
    let find = |stage| shaders.iter().find(|s| s.stage == stage);
    let mesh = find("mesh");
    if mesh.is_some() && !caps.mesh_shaders {
        return Err(DescMiss::Failed);
    }
    let (first_shader, first_stage) = match (mesh, find("vertex")) {
        (Some(ms), _) => (ms, vesuvite_gpu_abi::ShaderStage::Mesh),
        (None, Some(vs)) => (vs, vesuvite_gpu_abi::ShaderStage::Vertex),
        (None, None) => return Err(DescMiss::NoStage0),
    };
    let first_tr = first_shader.translated().ok_or(DescMiss::Untranslated)?;
    let (first_bc, first_spv) =
        spirv_bytecode(first_shader, first_tr, first_stage, false, false).ok_or(DescMiss::Untranslated)?;
    let gs = if mesh.is_none() && g.topology == RECTANGLES as u32 {
        Some(rect_list_gs(&first_bc, first_spv.as_deref(), None, shaders).ok_or(DescMiss::Failed)?)
    } else {
        None
    };
    let (vs, ms) = if mesh.is_some() { (None, Some(first_bc)) } else { (Some(first_bc), None) };
    Ok(vesuvite_gpu_abi::GraphicsPipelineDesc {
        vs,
        ms,
        ps: None,
        gs,
        stage0_schema: stage_schema_warm(&first_tr.host, interface_of(first_shader)?, 1),
        ps_schema: no_bindings(interface_of(first_shader)?),
        blend: Default::default(),
        sample_mask: u32::MAX,
        rasterizer: g.rasterizer,
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: g.strip_cut,
        topology_type: vesuvite_gpu_abi::PrimitiveTopologyType::Triangle,
        rt_formats: Default::default(),
        dsv_format: Default::default(),
        sample_desc: Default::default(),
        quad_mask: None,
        cache_key: 0,
    })
}

fn frag_desc(shaders: &[Arc<Shader>], g: &GraphicsState, quad: bool) -> Result<FragStage, DescMiss> {
    only_translated_stages(shaders)?;
    let find = |stage| shaders.iter().find(|s| s.stage == stage);
    let first_shader = find("mesh").or_else(|| find("vertex")).ok_or(DescMiss::NoStage0)?;
    let dual_src = ps_uses_dual_src(&g.blend, &g.targets);
    let (ps_bc, ps_schema, quad_stage) = if let Some(ps) = find("pixel") {
        let ps_tr = ps.ps_translated(quad, dual_src).ok_or(DescMiss::Untranslated)?;
        let first_tr = first_shader.translated().ok_or(DescMiss::Untranslated)?;
        let first_spv = if first_tr.replaced {
            first_tr.spirv.as_deref()
        } else {
            Some(first_tr.spirv.as_deref().ok_or(DescMiss::Untranslated)?)
        };
        join(shaders, first_tr, Some(ps_tr))?;
        let (bc, _) = link_pixel_for_desc(ps, ps_tr, first_spv, quad, dual_src, shaders)?;
        (Some(bc), stage_schema_warm(&ps_tr.host, interface_of(ps)?, 5), false)
    } else if quad {
        let first_hash = u64::from_str_radix(&first_shader.hash, 16).unwrap_or(0);
        let bc = quad_mask_ps(first_shader, first_hash, shaders).ok_or(DescMiss::Failed)?;
        (Some(bc), no_bindings(interface_of(first_shader)?), true)
    } else {
        (None, no_bindings(interface_of(first_shader)?), false)
    };
    let desc = vesuvite_gpu_abi::GraphicsPipelineDesc {
        vs: None,
        ms: None,
        ps: ps_bc,
        gs: None,
        stage0_schema: no_bindings(interface_of(first_shader)?),
        ps_schema,
        blend: vesuvite_gpu_abi::BlendDesc {
            alpha_to_coverage_enable: g.blend.alpha_to_coverage_enable,
            ..Default::default()
        },
        sample_mask: if quad { u32::MAX } else { g.sample_mask },
        rasterizer: Default::default(),
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: Default::default(),
        topology_type: vesuvite_gpu_abi::PrimitiveTopologyType::Triangle,
        rt_formats: Default::default(),
        dsv_format: Default::default(),
        sample_desc: g.samples,
        quad_mask: quad.then_some(0xff),
        cache_key: 0,
    };
    Ok(FragStage { desc, quad_stage })
}

/// The stage alias names exactly the one content key the precompile just stored.
fn stage_alias_keys(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    res: &vesuvite_gpu_abi::PrecompileResult,
    alias: &[u8; 32],
) -> Option<Vec<[u8; 32]>> {
    backend.pipeline_binary_alias_keys(alias).filter(|keys| res.binary_key.is_some_and(|k| keys[..] == [k]))
}

/// Persists `meta` under `alias` with v3 evidence over exactly `keys`; the sealed bytes only when the store now holds both.
fn bind_sealed(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    alias: &[u8; 32],
    meta: &sidecar::PipelineSidecar,
    keys: &[[u8; 32]],
) -> Option<Vec<u8>> {
    if keys.is_empty() || !meta.kind.keys_valid(keys.len(), meta.has_stage0(), meta.has_ps()) {
        return None;
    }
    let bound = sidecar::encode_bound(alias, meta, keys);
    backend.pipeline_binary_bind_keys(alias, keys, &bound);
    let stored = backend.pipeline_binary_alias_keys(alias).as_deref() == Some(keys)
        && backend.pipeline_binary_get_sidecar(alias).as_deref() == Some(bound.as_slice());
    stored.then_some(bound)
}

/// Re-seals `alias` over the content keys the backend just persisted for it.
fn seal_bound_sidecar(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    alias: &[u8; 32],
    meta: &sidecar::PipelineSidecar,
) -> Option<Vec<u8>> {
    let keys = backend.pipeline_binary_alias_keys(alias)?;
    bind_sealed(backend, alias, meta, &keys)
}

/// The stored sidecar when it already seals `meta` to `alias` and the keys stored under it.
fn already_sealed(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    alias: &[u8; 32],
    meta: &sidecar::PipelineSidecar,
) -> Option<Vec<u8>> {
    let keys = backend.pipeline_binary_alias_keys(alias)?;
    let bound = sidecar::encode_bound(alias, meta, &keys);
    (backend.pipeline_binary_get_sidecar(alias).as_deref() == Some(bound.as_slice())).then_some(bound)
}

/// A v2 sidecar shaped like `meta` (so the store's arity gate still applies) whose ids are a per-call nonce no stored record can equal.
fn provisional_marker(alias: &[u8; 32], meta: &sidecar::PipelineSidecar) -> Vec<u8> {
    use std::hash::BuildHasher;
    static PROCESS_SALT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static PROVISIONAL_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let salt = *PROCESS_SALT.get_or_init(|| std::collections::hash_map::RandomState::new().hash_one(std::process::id()));
    let nonce = PROVISIONAL_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tag = [0u8; 32];
    tag[..8].copy_from_slice(b"LSPRV1\x00\x00");
    tag[8..16].copy_from_slice(&salt.to_le_bytes());
    tag[16..24].copy_from_slice(&nonce.to_le_bytes());
    tag[24..].copy_from_slice(&alias[..8]);
    let mut provisional = meta.clone();
    provisional.ids = vec![tag; meta.ids.len().max(1)];
    provisional.evidence = None;
    sidecar::encode(&provisional)
}

/// Seals a live executable alias whose keys only `bind` (pipeline- or desc-keyed) knows; keys are trusted only when `bind` just wrote them.
pub(super) fn bind_live_sealed(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    alias: &[u8; 32],
    meta: &sidecar::PipelineSidecar,
    bind: impl FnOnce(&[u8]),
) -> Option<Vec<u8>> {
    if let Some(bound) = already_sealed(backend, alias, meta) {
        return Some(bound);
    }
    let provisional = provisional_marker(alias, meta);
    bind(&provisional);
    if backend.pipeline_binary_get_sidecar(alias).as_deref() != Some(provisional.as_slice()) {
        return None;
    }
    seal_bound_sidecar(backend, alias, meta)
}

/// Seals a precompiled executable alias over exactly `keys` and reopens it through the exact warm resolver.
fn seal_precompiled(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    alias: &[u8; 32],
    meta: &sidecar::PipelineSidecar,
    keys: &[[u8; 32]],
    expected: sidecar::ExpectedStageIdentity,
) -> bool {
    bind_sealed(backend, alias, meta, keys).is_some()
        && sidecar::check_warm_alias_exact(
            alias,
            &expected.with_ids(meta.ids.clone()).with_keys(keys.to_vec()),
            |a| backend.pipeline_binary_alias_keys(a),
            |a| backend.pipeline_binary_get_sidecar(a),
        )
        .is_some()
}

fn cache_key_of_name(name: &str) -> u64 {
    let h = blake3::hash(name.as_bytes());
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
}

fn compute_blob_name(d: &vesuvite_gpu_abi::ComputePipelineDesc) -> String {
    super::super::blobs::name("compute-spv", &[], &[d.cs.bytes()], &interface::kept_name_text(d.schema.interface))
}

fn graphics_blob_name(d: &vesuvite_gpu_abi::GraphicsPipelineDesc, kind: &str, state: &str) -> String {
    let state = &format!("{state}{}", interface::kept_name_text(d.stage0_schema.interface));
    let first_bytes: &[u8] = d.vs.as_ref().or(d.ms.as_ref()).map_or(&[], |b| b.bytes());
    let ps_bytes: &[u8] = d.ps.as_ref().map_or(&[], |b| b.bytes());
    match d.gs.as_ref() {
        Some(gs) => super::super::blobs::name("graphics rectangles", &[], &[first_bytes, ps_bytes, gs.bytes()], state),
        None => super::super::blobs::name(kind, &[], &[first_bytes, ps_bytes], state),
    }
}

impl HostPipeline {
    #[allow(dead_code)]
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&Arc<GraphicsState>>, quad: bool) -> Option<HostPipeline> {
        Self::new_with_alias(shaders, g, quad, None)
    }

    pub(crate) fn new_with_alias(
        shaders: &[Arc<Shader>],
        g: Option<&Arc<GraphicsState>>,
        quad: bool,
        alias_key: Option<&str>,
    ) -> Option<HostPipeline> {
        Self::new_with_alias_and_sidecar(shaders, g, quad, alias_key).map(|(hp, _)| hp)
    }

    pub(crate) fn new_with_alias_and_sidecar(
        shaders: &[Arc<Shader>],
        g: Option<&Arc<GraphicsState>>,
        quad: bool,
        alias_key: Option<&str>,
    ) -> Option<(HostPipeline, Option<Vec<u8>>)> {
        let host = host()?;
        Self::build_with_backend(host.backend(), host.caps(), shaders, g, quad, alias_key)
    }

    // Frozen HostBackend has no alias-only create; warm boot skips translate in prewarm and live builds restore by content key.
    pub(crate) fn build_with_backend(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: Option<&Arc<GraphicsState>>,
        quad: bool,
        alias_key: Option<&str>,
    ) -> Option<(HostPipeline, Option<Vec<u8>>)> {
        let _zone = vesuvite_tracy::zone!("host pipeline", "{shaders:?}");
        super::super::blobs::label(format!("{shaders:?}"));
        if interface::settled(shaders, g.map(Arc::as_ref), quad, alias_key).is_err() {
            return refuse(REFUSED_BY_PLAN, alias_key, shaders);
        }
        if interface::one(shaders).is_none() {
            interface::fault(alias_key.unwrap_or_default(), shaders, "stages that are not of one interface");
            return None;
        }
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse("only vertex, mesh, pixel and compute stages are translated", alias_key, shaders);
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", alias_key, shaders);
        }
        let icaps = IdentityCaps::of(&caps);
        let mode = sidecar::cache_mode_of(backend);
        if mesh.is_some() && !caps.mesh_shaders {
            return refuse("the host GPU has no mesh shaders", alias_key, shaders);
        }
        if let Some(cs) = compute {
            let (mut desc, stage_meta, layout) = match compute_desc(cs) {
                Ok(built) => built,
                Err(miss) => return refuse(reason_of(miss), alias_key, shaders),
            };
            let name = compute_blob_name(&desc);
            desc.cache_key = cache_key_of_name(&name);
            let id = match super::super::blobs::pipeline(&name, "compute", || backend.create_compute_pipeline(&desc)) {
                Ok(id) => id,
                Err(_) if super::super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host compute pipeline: refused");
                    backend.flush_debug_messages();
                    return None;
                }
            };
            record_warmed_compute(ComputeId::of(&desc));
            let mut encoded_sidecar = None;
            if backend.pipeline_binary_active()
                && let Some(k) = alias_key
            {
                let alias = sidecar::alias_of_pending(k, shaders, None, quad, mode);
                let ids = sidecar::compute_identity_digests(&desc, mode);
                let matched = sidecar::validate_post_translate(
                    &alias,
                    sidecar::AliasKind::Compute.identity_kinds(),
                    &ids,
                );
                let meta = sidecar::from_compute_stage(
                    &desc.schema,
                    stage_meta.spv.workgroup_size,
                    ids.clone(),
                );
                encoded_sidecar =
                    bind_live_sealed(backend, &alias, &meta, |bytes| backend.pipeline_binary_bind_alias(id, &alias, bytes));
                if !matched && encoded_sidecar.is_some() {
                    sidecar::record_bound_alias_ids(alias, ids);
                }
            }
            interface::note_made(&layout);
            return Some((
                HostPipeline {
                    compute: true,
                    mesh: false,
                    id,
                    layout,
                    stages: vec![stage_meta],
                    name: format!("{shaders:?}"),
                    slots: 0,
                    inputs: Vec::new(),
                    rects: false,
                    state: String::new(),
                    samples: 1,
                    sample_mask: u32::MAX,
                    quad_stage: false,
                    graphics: None,
                    card_name: std::sync::OnceLock::new(),
                    of_binds: Default::default(),
                },
                encoded_sidecar,
            ));
        }
        let Some(gs) = g else {
            return refuse("graphics state not kept (plain description)", alias_key, shaders);
        };
        let g = gs.as_ref();
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        let mut built = match full_graphics(shaders, g, quad, &icaps) {
            Ok(built) => built,
            Err(miss) => return refuse(reason_of(miss), alias_key, shaders),
        };
        let kind = if built.mesh { "mesh" } else { "graphics" };
        let name = graphics_blob_name(&built.desc, kind, &state);
        built.desc.cache_key = cache_key_of_name(&name);
        let desc = &built.desc;
        let id = match super::super::blobs::pipeline(&name, kind, || backend.create_graphics_pipeline(desc)) {
            Ok(id) => id,
            Err(_) if super::super::blobs::passed_over() => return None,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, kind, rects = desc.gs.is_some(), "host pipeline: refused");
                backend.flush_debug_messages();
                return None;
            }
        };
        let pre_id = PreRastId::of(desc, &icaps);
        let frag_id = FragId::of(desc);
        let out_id = FragOutId::of(desc, &icaps);
        let gfx_id = GraphicsId::of(desc, &icaps);
        record_warmed_stages(Some(pre_id), frag_id);
        record_warmed_frag_out(out_id);
        record_warmed_graphics(gfx_id);
        let rects = desc.gs.is_some();
        let mut encoded_sidecar = None;
        if backend.pipeline_binary_active()
            && let Some(k) = alias_key
        {
            let alias = sidecar::alias_of_pending(k, shaders, Some(g), quad, mode);
            let mono_key = format!("{k}:mono");
            let mono_alias = sidecar::alias_of_pending(&mono_key, shaders, Some(g), quad, mode);
            let mono_ids = sidecar::mono_identity_digests(desc, &icaps, mode);
            let mono_meta = built.sidecar_meta(sidecar::AliasKind::Monolithic, g, mono_ids.clone());
            let bind_mono = |a: &[u8; 32]| {
                bind_live_sealed(backend, a, &mono_meta, |bytes| backend.pipeline_binary_bind_alias(id, a, bytes))
            };
            if caps.graphics_pipeline_library {
                let gpl_ids = sidecar::gpl_identity_digests(desc, &icaps, mode);
                let gpl_meta = built.sidecar_meta(sidecar::AliasKind::Gpl, g, gpl_ids.clone());
                let gpl_matched = sidecar::validate_post_translate(
                    &alias,
                    sidecar::AliasKind::Gpl.identity_kinds(),
                    &gpl_ids,
                );
                let mono_matched = sidecar::validate_post_translate(
                    &mono_alias,
                    sidecar::AliasKind::Monolithic.identity_kinds(),
                    &mono_ids,
                );
                let gpl_sealed = bind_live_sealed(backend, &alias, &gpl_meta, |bytes| {
                    backend.pipeline_binary_bind_alias_desc(desc, &alias, bytes)
                });
                if !gpl_matched && gpl_sealed.is_some() {
                    sidecar::record_bound_alias_ids(alias, gpl_ids);
                }
                let mono_sealed = bind_mono(&mono_alias);
                if !mono_matched && mono_sealed.is_some() {
                    sidecar::record_bound_alias_ids(mono_alias, mono_ids);
                }
                encoded_sidecar = gpl_sealed;
            } else {
                let primary_matched = sidecar::validate_post_translate(
                    &alias,
                    sidecar::AliasKind::Monolithic.identity_kinds(),
                    &mono_ids,
                );
                let mono_matched = sidecar::validate_post_translate(
                    &mono_alias,
                    sidecar::AliasKind::Monolithic.identity_kinds(),
                    &mono_ids,
                );
                let primary_sealed = bind_mono(&alias);
                let mono_sealed = bind_mono(&mono_alias);
                if !primary_matched && primary_sealed.is_some() {
                    sidecar::record_bound_alias_ids(alias, mono_ids.clone());
                }
                if !mono_matched && mono_sealed.is_some() {
                    sidecar::record_bound_alias_ids(mono_alias, mono_ids);
                }
                encoded_sidecar = primary_sealed;
            }
        }
        let slots = built.slots(g);
        let sample_mask = built.desc.sample_mask;
        let FullGraphics { stages, layout, mesh, quad_stage, .. } = built;
        interface::note_made(&layout);
        Some((
            HostPipeline {
                compute: false,
                mesh,
                id,
                layout,
                stages,
                name: format!("{shaders:?}"),
                slots,
                inputs: if mesh { Vec::new() } else { g.elements() },
                rects,
                state: String::new(),
                samples: g.samples.count.max(1),
                sample_mask,
                quad_stage,
                graphics: Some(Arc::clone(gs)),
                card_name: std::sync::OnceLock::new(),
                of_binds: Default::default(),
            },
            encoded_sidecar,
        ))
    }

    #[allow(dead_code)]
    pub(crate) fn probe_compute_desc(&self) -> Option<vesuvite_gpu_abi::ComputePipelineDesc> {
        if !self.compute {
            return None;
        }
        let cs = self.stages.iter().find(|s| s.shader.stage == "compute")?;
        let (mut desc, ..) = compute_desc(&cs.shader).ok()?;
        let name = compute_blob_name(&desc);
        desc.cache_key = cache_key_of_name(&name);
        Some(desc)
    }

    #[allow(dead_code)]
    pub(crate) fn probe_graphics_desc(&self) -> Option<vesuvite_gpu_abi::GraphicsPipelineDesc> {
        self.probe_graphics_desc_with_caps(&active_device_caps())
    }

    #[allow(dead_code)]
    pub(crate) fn probe_graphics_desc_with_caps(
        &self,
        caps: &vesuvite_gpu_abi::DeviceCapabilities,
    ) -> Option<vesuvite_gpu_abi::GraphicsPipelineDesc> {
        if self.compute {
            return None;
        }
        let g = self.graphics.as_deref()?;
        let shaders: Vec<Arc<Shader>> = self.stages.iter().map(|s| Arc::clone(&s.shader)).collect();
        let quad = self.quad_stage || self.stages.iter().any(|s| s.quad);
        let icaps = IdentityCaps::of(caps);
        let mut built = full_graphics(&shaders, g, quad, &icaps).ok()?;
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        let kind = if built.mesh { "mesh" } else { "graphics" };
        let name = graphics_blob_name(&built.desc, kind, &state);
        built.desc.cache_key = cache_key_of_name(&name);
        Some(built.desc)
    }

    pub(crate) fn canonical_fingerprint(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
    ) -> Option<[u8; 16]> {
        let mode = active_cache_mode();
        interface::settled(shaders, g, quad, None).ok()?;
        if let [cs] = shaders
            && cs.stage == "compute"
        {
            let (desc, ..) = compute_desc(cs).ok()?;
            return Some(digest16_compute(&ComputeId::of(&desc), mode));
        }
        let g = g?;
        let icaps = IdentityCaps::of(&active_device_caps());
        let desc = Self::warm_desc(shaders, g, quad, &icaps)?;
        let pre = PreRastId::of(&desc, &icaps);
        let frag = FragId::of(&desc);
        Some(digest16_pair(&pre, &frag, mode))
    }

    pub(crate) fn ready_stage_ids(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
    ) -> Option<(PreRastId, FragId)> {
        interface::settled_already(shaders, Some(g), quad, None).ok()?;
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let mesh = find("mesh");
        let first_shader = mesh.or_else(|| find("vertex"))?;
        if first_shader.translated_if_ready().is_none() {
            return None;
        }
        let dual_src = ps_uses_dual_src(&g.blend, &g.targets);
        if let Some(ps) = find("pixel")
            && ps.ps_translated_if_ready(quad, dual_src).is_none()
        {
            return None;
        }
        let icaps = IdentityCaps::of(&active_device_caps());
        let desc = Self::warm_desc(shaders, g, quad, &icaps)?;
        Some((PreRastId::of(&desc, &icaps), FragId::of(&desc)))
    }

    pub(crate) fn stage_pair_fingerprint(pre: &PreRastId, frag: &FragId) -> [u8; 16] {
        digest16_pair(pre, frag, active_cache_mode())
    }

    #[allow(dead_code)]
    pub(crate) fn warm_graphics(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> WarmOutcome {
        Self::warm_graphics_pinned(shaders, g, quad, false)
    }

    #[allow(dead_code)]
    pub(crate) fn warm_graphics_pinned(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        pin: bool,
    ) -> WarmOutcome {
        Self::warm_graphics_pinned_with_alias(shaders, g, quad, pin, None)
    }

    pub(crate) fn warm_graphics_pinned_with_alias(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        pin: bool,
        alias_key: Option<&str>,
    ) -> WarmOutcome {
        use std::sync::atomic::Ordering::Relaxed;
        let _zone = vesuvite_tracy::zone!("host pipeline warm", "{shaders:?}");
        if interface::settled(shaders, g, quad, alias_key).is_err() {
            return WarmOutcome::Failed;
        }
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return WarmOutcome::Failed;
        }
        let mesh = find("mesh");
        let Some(host) = host() else { return WarmOutcome::Failed };
        let backend = host.backend();
        let caps = host.caps();
        let icaps = IdentityCaps::of(&caps);
        let mode = sidecar::cache_mode_of(backend);
        if mesh.is_some() && !caps.mesh_shaders {
            return WarmOutcome::Failed;
        }
        let Some(g) = g else { return WarmOutcome::Failed };
        let Ok(built) = full_graphics(shaders, g, quad, &icaps) else { return WarmOutcome::Failed };
        let desc = &built.desc;
        let pre_id = PreRastId::of(desc, &icaps);
        let frag_id = FragId::of(desc);
        if stages_already_warmed(&pre_id, &frag_id) {
            return WarmOutcome::Resident;
        }
        let start = std::time::Instant::now();
        let warmed = backend.warm_graphics_pipeline_pinned(desc, pin).is_ok();
        WARM_DRIVER_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        if warmed {
            if backend.pipeline_binary_active()
                && let Some(k) = alias_key
            {
                let alias = sidecar::alias_of_pending(k, shaders, Some(g), quad, mode);
                let (alias_kind, ids) = if caps.graphics_pipeline_library {
                    (sidecar::AliasKind::Gpl, sidecar::gpl_identity_digests(desc, &icaps, mode))
                } else {
                    (sidecar::AliasKind::Monolithic, sidecar::mono_identity_digests(desc, &icaps, mode))
                };
                let matched = sidecar::validate_post_translate(&alias, alias_kind.identity_kinds(), &ids);
                let meta = built.sidecar_meta(alias_kind, g, ids.clone());
                let sealed = bind_live_sealed(backend, &alias, &meta, |bytes| {
                    backend.pipeline_binary_bind_alias_desc(desc, &alias, bytes)
                });
                if !matched && sealed.is_some() {
                    sidecar::record_bound_alias_ids(alias, ids);
                }
            }
            record_warmed_stages(Some(pre_id), frag_id);
            WARM_LIBS[0].fetch_add(1, Relaxed);
            return WarmOutcome::Warmed(Some(digest16_pair(&pre_id, &frag_id, mode)));
        }
        if desc.gs.is_some() {
            tracing::warn!(?shaders, "host pipeline warm: refused with the rectangle geometry stage, the pipeline fails");
        }
        if !super::super::blobs::linux_probing() {
            WARM_LIBS[1].fetch_add(1, Relaxed);
        }
        WarmOutcome::Failed
    }

    pub(crate) fn precompile_compute(
        shaders: &[Arc<Shader>],
        alias_key: &str,
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        let host = host()?;
        Self::precompile_compute_with_backend(host.backend(), shaders, alias_key)
    }

    pub(crate) fn precompile_compute_with_backend(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        shaders: &[Arc<Shader>],
        alias_key: &str,
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        Self::precompile_compute_attempt(backend, shaders, alias_key).ok()
    }

    pub(crate) fn precompile_compute_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        shaders: &[Arc<Shader>],
        alias_key: &str,
    ) -> PrecompileAttempt {
        let mode = sidecar::cache_mode_of(backend);
        let alias = sidecar::alias_of_pending(alias_key, shaders, None, false, mode);
        Self::precompile_compute_aliases_attempt(backend, shaders, &[&alias])
    }

    pub(crate) fn precompile_compute_aliases_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        shaders: &[Arc<Shader>],
        aliases: &[&[u8; 32]],
    ) -> PrecompileAttempt {
        let [cs] = shaders else { return PrecompileAttempt::Failed };
        if cs.stage != "compute" {
            return PrecompileAttempt::Failed;
        }
        let mode = sidecar::cache_mode_of(backend);
        let (desc, stage_meta, _) = match compute_desc(cs) {
            Ok(built) => built,
            Err(miss) => return miss.attempt(),
        };
        let mut res = match backend.precompile_compute_pipeline(&desc, &[]) {
            Ok(res) => res,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "prepare-pipelines: compute precompile failed");
                return PrecompileAttempt::Failed;
            }
        };
        if !backend.pipeline_binary_active() || aliases.is_empty() {
            return PrecompileAttempt::Ok(res);
        }
        let ids = sidecar::compute_identity_digests(&desc, mode);
        let meta = sidecar::from_compute_stage(&desc.schema, stage_meta.spv.workgroup_size, ids);
        let sealed = res.binary_key.is_some_and(|key| {
            aliases.iter().all(|&alias| {
                seal_precompiled(backend, alias, &meta, &[key], sidecar::ExpectedStageIdentity::compute())
            })
        });
        if !sealed {
            tracing::warn!(?shaders, "prepare-pipelines: compute alias not sealed to the exact stored binary");
            return PrecompileAttempt::Failed;
        }
        res.alias_bound = true;
        PrecompileAttempt::Ok(res)
    }

    pub(crate) fn precompile_pre_rast(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        let host = host()?;
        Self::precompile_pre_rast_with_backend(host.backend(), host.caps(), shaders, g, alias)
    }

    pub(crate) fn precompile_pre_rast_with_backend(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        Self::precompile_pre_rast_attempt(backend, caps, shaders, g, alias).ok()
    }

    pub(crate) fn precompile_pre_rast_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        alias: &[u8; 32],
    ) -> PrecompileAttempt {
        Self::precompile_pre_rast_aliases_attempt(backend, caps, shaders, g, &[alias])
    }

    pub(crate) fn precompile_pre_rast_aliases_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> PrecompileAttempt {
        let desc = match pre_rast_desc(shaders, g, &caps) {
            Ok(desc) => desc,
            Err(miss) => return miss.attempt(),
        };
        let binary_active = backend.pipeline_binary_active();
        let mode = sidecar::cache_mode_of(backend);
        let meta = sidecar::PreRastStageSidecar {
            mesh: desc.ms.is_some(),
            rects: desc.gs.is_some(),
            pre_rast_id: digest(&PreRastId::of(&desc, &IdentityCaps::of(&caps)), mode),
        };
        let mut res = match backend.precompile_graphics_stage(&desc, vesuvite_gpu_abi::GraphicsPrecompileStage::PreRast, &[]) {
            Ok(res) => res,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, rects = meta.rects, "prepare-pipelines: pre-rast compile failed");
                return PrecompileAttempt::Failed;
            }
        };
        if !binary_active || aliases.is_empty() {
            return PrecompileAttempt::Ok(res);
        }
        let bound = res.binary_key.is_some_and(|key| {
            aliases.iter().all(|&alias| {
                let sealed = sidecar::encode_pre_rast_stage_sidecar_bound(alias, &meta, &key);
                backend.pipeline_binary_bind_keys(alias, &[key], &sealed);
                sidecar::verify_pre_rast_stage_alias(
                    alias,
                    meta.mesh,
                    meta.rects,
                    Some(meta.pre_rast_id),
                    |a| stage_alias_keys(backend, &res, a),
                    |a| backend.pipeline_binary_get_sidecar(a),
                )
            })
        });
        if !bound {
            tracing::warn!(?shaders, rects = meta.rects, "prepare-pipelines: pre-rast stage alias not bound to the exact stage");
            return PrecompileAttempt::Failed;
        }
        res.alias_bound = true;
        PrecompileAttempt::Ok(res)
    }

    pub(crate) fn precompile_frag(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        aliases: &[&[u8; 32]],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        let host = host()?;
        Self::precompile_frag_with_backend(host.backend(), host.caps(), shaders, g, quad, aliases)
    }

    pub(crate) fn precompile_frag_with_backend(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        aliases: &[&[u8; 32]],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        Self::precompile_frag_attempt(backend, caps, shaders, g, quad, aliases).ok()
    }

    pub(crate) fn precompile_frag_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        aliases: &[&[u8; 32]],
    ) -> PrecompileAttempt {
        if shaders.iter().any(|s| s.stage == "mesh") && !caps.mesh_shaders {
            return PrecompileAttempt::Failed;
        }
        let FragStage { desc, quad_stage } = match frag_desc(shaders, g, quad) {
            Ok(frag) => frag,
            Err(miss) => return miss.attempt(),
        };
        let binary_active = backend.pipeline_binary_active();
        let mode = sidecar::cache_mode_of(backend);
        let meta = sidecar::FragStageSidecar {
            has_ps: desc.ps.is_some(),
            quad_stage,
            frag_id: digest(&FragId::of(&desc), mode),
        };
        let mut res = match backend.precompile_graphics_stage(&desc, vesuvite_gpu_abi::GraphicsPrecompileStage::Frag, &[]) {
            Ok(res) => res,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, quad, "prepare-pipelines: frag compile failed");
                return PrecompileAttempt::Failed;
            }
        };
        if !binary_active || aliases.is_empty() {
            return PrecompileAttempt::Ok(res);
        }
        let bound = res.binary_key.is_some_and(|key| {
            aliases.iter().all(|&alias| {
                let sealed = sidecar::encode_frag_stage_sidecar_bound(alias, &meta, &key);
                backend.pipeline_binary_bind_keys(alias, &[key], &sealed);
                sidecar::verify_frag_stage_alias(
                    alias,
                    meta.has_ps,
                    meta.quad_stage,
                    Some(meta.frag_id),
                    |a| stage_alias_keys(backend, &res, a),
                    |a| backend.pipeline_binary_get_sidecar(a),
                )
                .is_some()
            })
        });
        if !bound {
            tracing::warn!(?shaders, quad, "prepare-pipelines: frag stage alias not bound to the exact stage");
            return PrecompileAttempt::Failed;
        }
        res.alias_bound = true;
        PrecompileAttempt::Ok(res)
    }

    pub(crate) fn precompile_monolithic_with_backend(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        Self::precompile_monolithic_attempt(backend, caps, shaders, g, quad, alias_key, mono_alias).ok()
    }

    /// Resolves already-stored GPL stage keys via verified stage aliases or compiles any missing stage once and binds its stage alias.
    #[allow(clippy::too_many_arguments)]
    fn resolve_or_compile_gpl_stage_keys(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        built: &FullGraphics,
        gpl_ids: &[[u8; 32]],
        mode: CacheModeSet,
        alias_key: &str,
    ) -> Result<(Vec<[u8; 32]>, bool), PrecompileAttempt> {
        let desc = &built.desc;
        let rects = desc.gs.is_some();
        let has_ps = desc.ps.is_some();
        let mut any_compiled = false;
        let mut gpl_keys = Vec::with_capacity(if has_ps { 2 } else { 1 });

        let pre_stage_alias = sidecar::PreRastRequestKey::of(shaders, g, &caps)
            .map(|pk| sidecar::pre_stage_alias(&pk, mode));
        let pre_key = pre_stage_alias
            .and_then(|stage_alias| {
                let verified = sidecar::verify_pre_rast_stage_alias(
                    &stage_alias,
                    built.mesh,
                    rects,
                    Some(gpl_ids[0]),
                    |a| backend.pipeline_binary_alias_keys(a),
                    |a| backend.pipeline_binary_get_sidecar(a),
                );
                verified.then(|| backend.pipeline_binary_alias_keys(&stage_alias)).flatten()
            })
            .and_then(|keys| (keys.len() == 1).then(|| keys[0]));
        match pre_key {
            Some(key) => gpl_keys.push(key),
            None => match backend.precompile_graphics_stage(desc, vesuvite_gpu_abi::GraphicsPrecompileStage::PreRast, &[]) {
                Ok(vesuvite_gpu_abi::PrecompileResult { outcome, binary_key: Some(key), .. }) => {
                    any_compiled |= outcome == vesuvite_gpu_abi::PrecompileOutcome::Compiled;
                    if let Some(stage_alias) = pre_stage_alias {
                        let meta = sidecar::PreRastStageSidecar {
                            mesh: built.mesh,
                            rects,
                            pre_rast_id: gpl_ids[0],
                        };
                        let sealed = sidecar::encode_pre_rast_stage_sidecar_bound(&stage_alias, &meta, &key);
                        backend.pipeline_binary_bind_keys(&stage_alias, &[key], &sealed);
                    }
                    gpl_keys.push(key);
                }
                Ok(_) => {
                    tracing::warn!(key = alias_key, quad, rects, "prepare-pipelines: GPL pre-rast stage stored no binary");
                    return Err(PrecompileAttempt::Failed);
                }
                Err(e) => {
                    tracing::warn!(error = %e, key = alias_key, quad, rects, "prepare-pipelines: GPL pre-rast stage compile failed");
                    return Err(PrecompileAttempt::Failed);
                }
            },
        }

        if has_ps {
            let frag_stage_alias = sidecar::FragRequestKey::of(shaders, g, quad)
                .map(|fk| sidecar::frag_stage_alias(&fk, mode));
            let frag_key = frag_stage_alias
                .and_then(|stage_alias| {
                    sidecar::verify_frag_stage_alias(
                        &stage_alias,
                        true,
                        built.quad_stage,
                        Some(gpl_ids[1]),
                        |a| backend.pipeline_binary_alias_keys(a),
                        |a| backend.pipeline_binary_get_sidecar(a),
                    )
                })
                .and_then(|keys| (keys.len() == 1).then(|| keys[0]));
            match frag_key {
                Some(key) => gpl_keys.push(key),
                None => match backend.precompile_graphics_stage(desc, vesuvite_gpu_abi::GraphicsPrecompileStage::Frag, &[]) {
                    Ok(vesuvite_gpu_abi::PrecompileResult { outcome, binary_key: Some(key), .. }) => {
                        any_compiled |= outcome == vesuvite_gpu_abi::PrecompileOutcome::Compiled;
                        if let Some(stage_alias) = frag_stage_alias {
                            let meta = sidecar::FragStageSidecar {
                                has_ps: true,
                                quad_stage: built.quad_stage,
                                frag_id: gpl_ids[1],
                            };
                            let sealed = sidecar::encode_frag_stage_sidecar_bound(&stage_alias, &meta, &key);
                            backend.pipeline_binary_bind_keys(&stage_alias, &[key], &sealed);
                        }
                        gpl_keys.push(key);
                    }
                    Ok(_) => {
                        tracing::warn!(key = alias_key, quad, rects, "prepare-pipelines: GPL frag stage stored no binary");
                        return Err(PrecompileAttempt::Failed);
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, key = alias_key, quad, rects, "prepare-pipelines: GPL frag stage compile failed");
                        return Err(PrecompileAttempt::Failed);
                    }
                },
            }
        }

        Ok((gpl_keys, any_compiled))
    }

    /// Seals a GPL primary alias directly from already-stored PreRastLib + FragLib keys without monolithic compilation.
    pub(crate) fn seal_gpl_drawn_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        alias_key: &str,
    ) -> PrecompileAttempt {
        if !caps.graphics_pipeline_library || !backend.pipeline_binary_active() {
            return PrecompileAttempt::Failed;
        }
        if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return PrecompileAttempt::Failed;
        }
        if shaders.iter().any(|s| s.stage == "mesh") && !caps.mesh_shaders {
            return PrecompileAttempt::Failed;
        }
        let icaps = IdentityCaps::of(&caps);
        let mode = sidecar::cache_mode_of(backend);
        let built = match full_graphics(shaders, g, quad, &icaps) {
            Ok(built) => built,
            Err(miss) => return miss.attempt(),
        };
        let desc = &built.desc;
        let alias = sidecar::alias_of_pending(alias_key, shaders, Some(g), quad, mode);
        let rects = desc.gs.is_some();
        let gpl_ids = sidecar::gpl_identity_digests(desc, &icaps, mode);
        let (gpl_keys, any_compiled) = match Self::resolve_or_compile_gpl_stage_keys(
            backend, caps, shaders, g, quad, &built, &gpl_ids, mode, alias_key,
        ) {
            Ok(resolved) => resolved,
            Err(failed) => return failed,
        };
        let expected = sidecar::ExpectedStageIdentity::graphics(sidecar::AliasKind::Gpl, shaders, g, quad);
        let gpl_meta = built.sidecar_meta(sidecar::AliasKind::Gpl, g, gpl_ids);
        let bound = seal_precompiled(backend, &alias, &gpl_meta, &gpl_keys, expected);
        if !bound {
            tracing::warn!(key = alias_key, quad, rects, "prepare-pipelines: GPL primary alias not sealed to exact stage keys");
            return PrecompileAttempt::Failed;
        }
        let outcome = if any_compiled {
            vesuvite_gpu_abi::PrecompileOutcome::Compiled
        } else {
            vesuvite_gpu_abi::PrecompileOutcome::AlreadyStored
        };
        PrecompileAttempt::Ok(vesuvite_gpu_abi::PrecompileResult {
            outcome,
            binary_key: Some(gpl_keys[0]),
            alias_bound: true,
        })
    }

    pub(crate) fn precompile_monolithic_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
    ) -> PrecompileAttempt {
        Self::precompile_monolithic_attempt_with(backend, caps, shaders, g, quad, alias_key, mono_alias, true)
    }

    /// Compiles only the monolithic binary and seals `mono_alias`, leaving GPL primary sealing to post-merge parent finalization.
    pub(crate) fn precompile_monolithic_only_attempt(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
    ) -> PrecompileAttempt {
        Self::precompile_monolithic_attempt_with(backend, caps, shaders, g, quad, alias_key, mono_alias, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn precompile_monolithic_attempt_with(
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        alias_key: &str,
        mono_alias: &[u8; 32],
        seal_gpl_primary: bool,
    ) -> PrecompileAttempt {
        if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return PrecompileAttempt::Failed;
        }
        let icaps = IdentityCaps::of(&caps);
        let mode = sidecar::cache_mode_of(backend);
        if shaders.iter().any(|s| s.stage == "mesh") && !caps.mesh_shaders {
            return PrecompileAttempt::Failed;
        }
        let built = match full_graphics(shaders, g, quad, &icaps) {
            Ok(built) => built,
            Err(miss) => return miss.attempt(),
        };
        let desc = &built.desc;
        let alias = sidecar::alias_of_pending(alias_key, shaders, Some(g), quad, mode);
        let binary_active = backend.pipeline_binary_active();
        let rects = desc.gs.is_some();
        let mut res = match backend.precompile_graphics_stage(desc, vesuvite_gpu_abi::GraphicsPrecompileStage::Monolithic, &[]) {
            Ok(res) => res,
            Err(e) => {
                tracing::warn!(error = %e, key = alias_key, quad, rects, "prepare-pipelines: monolithic compile failed");
                return PrecompileAttempt::Failed;
            }
        };
        if !binary_active {
            return PrecompileAttempt::Ok(res);
        }
        let gpl = caps.graphics_pipeline_library;
        let expected = |kind| sidecar::ExpectedStageIdentity::graphics(kind, shaders, g, quad);
        let mono_meta =
            built.sidecar_meta(sidecar::AliasKind::Monolithic, g, sidecar::mono_identity_digests(desc, &icaps, mode));
        let mono_aliases: &[&[u8; 32]] = if gpl { &[mono_alias] } else { &[mono_alias, &alias] };
        let mono_sealed = res.binary_key.is_some_and(|key| {
            mono_aliases
                .iter()
                .all(|a| seal_precompiled(backend, a, &mono_meta, &[key], expected(sidecar::AliasKind::Monolithic)))
        });
        if !mono_sealed {
            tracing::warn!(key = alias_key, quad, rects, "prepare-pipelines: monolithic alias not sealed to the exact stored binary");
            return PrecompileAttempt::Failed;
        }
        res.alias_bound = true;
        if !gpl || !seal_gpl_primary {
            return PrecompileAttempt::Ok(res);
        }
        let gpl_ids = sidecar::gpl_identity_digests(desc, &icaps, mode);
        let (gpl_keys, _) = match Self::resolve_or_compile_gpl_stage_keys(
            backend, caps, shaders, g, quad, &built, &gpl_ids, mode, alias_key,
        ) {
            Ok(resolved) => resolved,
            Err(failed) => return failed,
        };
        let gpl_meta = built.sidecar_meta(sidecar::AliasKind::Gpl, g, gpl_ids);
        let bound = seal_precompiled(backend, &alias, &gpl_meta, &gpl_keys, expected(sidecar::AliasKind::Gpl));
        if !bound {
            tracing::warn!(key = alias_key, quad, rects, "prepare-pipelines: live GPL alias not bound to the exact stages");
            return PrecompileAttempt::Failed;
        }
        PrecompileAttempt::Ok(res)
    }

    pub(crate) fn trim_pipeline_libraries() -> (usize, usize) {
        host().map_or((0, 0), |h| h.backend().trim_pipeline_libraries())
    }

    /// The exact full descriptor `build_with_backend` and `precompile_monolithic_attempt` compile for this key.
    pub(super) fn warm_desc(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        icaps: &IdentityCaps,
    ) -> Option<vesuvite_gpu_abi::GraphicsPipelineDesc> {
        full_graphics(shaders, g, quad, icaps).ok().map(|built| built.desc)
    }

    /// The canonical compute identity digests `precompile_compute_attempt` writes into its sidecar.
    pub(crate) fn expected_compute_identity_digests(
        shaders: &[Arc<Shader>],
        mode: CacheModeSet,
    ) -> Option<Vec<[u8; 32]>> {
        let [cs] = shaders else { return None };
        if cs.stage != "compute" {
            return None;
        }
        let (desc, ..) = compute_desc(cs).ok()?;
        Some(sidecar::compute_identity_digests(&desc, mode))
    }

    /// The canonical identity digests a `kind` graphics sidecar carries for this key; `None` for compute.
    pub(crate) fn expected_graphics_identity_digests(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        kind: sidecar::AliasKind,
        icaps: &IdentityCaps,
        mode: CacheModeSet,
    ) -> Option<Vec<[u8; 32]>> {
        let digests: fn(&vesuvite_gpu_abi::GraphicsPipelineDesc, &IdentityCaps, CacheModeSet) -> Vec<[u8; 32]> = match kind {
            sidecar::AliasKind::Gpl => sidecar::gpl_identity_digests,
            sidecar::AliasKind::Monolithic => sidecar::mono_identity_digests,
            sidecar::AliasKind::Compute => return None,
        };
        let desc = Self::warm_desc(shaders, g, quad, icaps)?;
        Some(digests(&desc, icaps, mode))
    }

    /// The `PreRastId` digest `precompile_pre_rast_attempt` binds into its stage sidecar.
    pub(crate) fn expected_pre_rast_stage_id(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        caps: vesuvite_gpu_abi::DeviceCapabilities,
        mode: CacheModeSet,
    ) -> Option<[u8; 32]> {
        let desc = pre_rast_desc(shaders, g, &caps).ok()?;
        Some(digest(&PreRastId::of(&desc, &IdentityCaps::of(&caps)), mode))
    }

    /// The `FragId` digest `precompile_frag_attempt` binds into its stage sidecar.
    pub(crate) fn expected_frag_stage_id(
        shaders: &[Arc<Shader>],
        g: &GraphicsState,
        quad: bool,
        mode: CacheModeSet,
    ) -> Option<[u8; 32]> {
        let FragStage { desc, .. } = frag_desc(shaders, g, quad).ok()?;
        Some(digest(&FragId::of(&desc), mode))
    }
}

#[cfg(test)]
mod link_and_id_tests {
    use std::sync::Arc;

    use vesuvite_gpu_abi::identity::{CacheModeSet, FragId, IdentityCaps, PreRastId, digest};
    use vesuvite_gpu_abi::{GraphicsPipelineDesc, ShaderBytecode, ShaderStage, ShaderTarget};
    use vesuvite_shader::emit_spirv::{IoSemantic, SpirvCapabilities, SpirvShader};

    use super::{LinkOutcome, link_pixel_stage};

    const HEADER: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 16, 0];

    fn bytes_of(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn bc(stage: ShaderStage, bytes: Vec<u8>) -> ShaderBytecode {
        ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), 1, None)
    }

    fn desc() -> GraphicsPipelineDesc {
        GraphicsPipelineDesc {
            vs: Some(bc(ShaderStage::Vertex, bytes_of(&HEADER))),
            ms: None,
            ps: Some(bc(ShaderStage::Pixel, bytes_of(&[HEADER[0], HEADER[1], 0, 8, 0]))),
            gs: None,
            stage0_schema: Default::default(),
            ps_schema: Default::default(),
            blend: Default::default(),
            sample_mask: u32::MAX,
            rasterizer: Default::default(),
            depth_stencil: Default::default(),
            input_layout: Vec::new(),
            strip_cut: Default::default(),
            topology_type: Default::default(),
            rt_formats: Default::default(),
            dsv_format: Default::default(),
            sample_desc: Default::default(),
            quad_mask: None,
            cache_key: 0,
        }
    }

    fn semantic(location: u32, var_id: u32) -> IoSemantic {
        IoSemantic {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 0,
            row: 0,
            col: 0,
            cols: 4,
            location,
            component: 0,
            per_primitive: false,
            var_id,
        }
    }

    fn spv(inputs: Vec<IoSemantic>, outputs: Vec<IoSemantic>) -> SpirvShader {
        SpirvShader {
            stage: vesuvite_shader::HwStage::Vs,
            spirv: Vec::new(),
            entry_point: "main",
            workgroup_size: None,
            required_subgroup_size: None,
            mesh_info: None,
            capabilities: SpirvCapabilities::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            input_semantics: inputs,
            output_semantics: outputs,
            prim_output_semantics: Vec::new(),
            push_plan: None,
        }
    }

    #[test]
    fn canonical_ids_ignore_state_outside_backend_keys() {
        let icaps = IdentityCaps {
            eds3_depth_clip: true,
            eds3_polygon_mode: true,
            conservative_tier: 3,
            ..Default::default()
        };
        let base = desc();
        let (pre, frag) = (PreRastId::of(&base, &icaps), FragId::of(&base));
        let mut d = desc();
        d.blend.render_target[0].blend_enable = 1;
        d.blend.render_target[0].render_target_write_mask = 0x3;
        d.blend.independent_blend_enable = 1;
        d.blend.alpha_to_coverage_enable = 1;
        d.rt_formats.rt_formats[0] = vesuvite_gpu_abi::DxgiFormat(28);
        d.rt_formats.num_render_targets = 1;
        d.dsv_format = vesuvite_gpu_abi::DxgiFormat(40);
        d.sample_desc.count = 4;
        d.sample_mask = 0x3;
        d.rasterizer.cull_mode = 3;
        d.rasterizer.fill_mode = 2;
        d.rasterizer.depth_clip_enable = 1;
        d.rasterizer.depth_bias = 7;
        d.depth_stencil.base.depth_enable = 1;
        d.cache_key = 99;
        assert_eq!(PreRastId::of(&d, &icaps), pre);
        assert_eq!(FragId::of(&d), frag);
        assert_eq!(digest(&PreRastId::of(&d, &icaps), CacheModeSet::EMPTY), digest(&pre, CacheModeSet::EMPTY));
        assert_eq!(digest(&FragId::of(&d), CacheModeSet::EMPTY), digest(&frag, CacheModeSet::EMPTY));
    }

    #[test]
    fn link_pixel_stage_skips_without_producer_and_fails_on_malformed_words() {
        use std::sync::atomic::Ordering::Relaxed;

        let producer = spv(Vec::new(), vec![semantic(0, 0)]);
        let first = bc(ShaderStage::Vertex, bytes_of(&HEADER));
        let ps = bc(ShaderStage::Pixel, bytes_of(&HEADER));
        assert_eq!(link_pixel_stage(&first, None, &ps, None).1, LinkOutcome::Skipped);
        let fails_before = super::STAGE_LINKS[2].load(Relaxed);
        let short = bc(ShaderStage::Pixel, bytes_of(&HEADER[..4]));
        assert!(matches!(
            link_pixel_stage(&first, Some(&producer), &short, None).1,
            LinkOutcome::Failed(ref msg) if msg.contains("malformed pixel SPIR-V (16 bytes)")
        ));
        let ragged = bc(ShaderStage::Pixel, [bytes_of(&HEADER), vec![0, 0]].concat());
        assert!(matches!(
            link_pixel_stage(&first, Some(&producer), &ragged, None).1,
            LinkOutcome::Failed(ref msg) if msg.contains("malformed pixel SPIR-V (22 bytes)")
        ));
        assert!(super::STAGE_LINKS[2].load(Relaxed) >= fails_before + 2);
        let bad = bc(ShaderStage::Pixel, bytes_of(&[0, 0, 0, 0, 0]));
        let (out_bad, outcome) = link_pixel_stage(&first, Some(&producer), &bad, None);
        assert!(matches!(outcome, LinkOutcome::Failed(_)));
        assert_eq!(out_bad.bytes().as_ref(), bytes_of(&[0, 0, 0, 0, 0]).as_slice());
    }
}

#[cfg(test)]
#[path = "quad_stage_tests.rs"]
mod quad_stage_tests;
