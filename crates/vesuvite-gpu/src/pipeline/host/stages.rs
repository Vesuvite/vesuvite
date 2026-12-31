#[allow(unused_imports)]
use super::*;

use vesuvite_gpu_abi::identity::{ComputeId, FragId, FragOutId, GraphicsId, PreRastId};
use vesuvite_gpu_abi::interface::ShaderInterface;

fn build_spirv_bytecode(
    shader: &Shader,
    translated: &Translated,
    stage: vesuvite_gpu_abi::ShaderStage,
    quad: bool,
    dual_src: bool,
) -> Option<vesuvite_gpu_abi::ShaderBytecode> {
    let source = u64::from_str_radix(&shader.hash, 16).ok();
    let mut hash = source.unwrap_or(0);
    if quad {
        hash ^= 0x51a4_0002;
    }
    if dual_src {
        hash ^= 0x51a4_0004;
    }
    if !quad && !dual_src && translated.replaced {
        let bytes = translated.code(shader)?;
        return Some(vesuvite_gpu_abi::ShaderBytecode::new(
            vesuvite_gpu_abi::ShaderTarget::Spirv,
            stage,
            bytes,
            hash,
            None,
        )
        .with_source(source));
    }
    let spv = translated.spirv.as_ref()?;
    let bytes = translated.code(shader)?;
    Some(vesuvite_gpu_abi::ShaderBytecode::new(
        vesuvite_gpu_abi::ShaderTarget::Spirv,
        stage,
        bytes,
        hash,
        spv.required_subgroup_size,
    )
    .with_source(source))
}

pub(super) fn spirv_bytecode(
    shader: &Shader,
    translated: &Translated,
    stage: vesuvite_gpu_abi::ShaderStage,
    quad: bool,
    dual_src: bool,
) -> Option<(vesuvite_gpu_abi::ShaderBytecode, Option<Arc<vesuvite_shader::emit_spirv::SpirvShader>>)> {
    let spv = if !quad && !dual_src && translated.replaced {
        None
    } else {
        Some(translated.spirv.as_ref()?.clone())
    };
    // A kept copy would outlive the making; the making's own hold serves its repeated reads.
    let bc = if matches!(stage, vesuvite_gpu_abi::ShaderStage::Pixel | vesuvite_gpu_abi::ShaderStage::Compute) {
        build_spirv_bytecode(shader, translated, stage, quad, dual_src)?
    } else {
        translated.memo_stage_bytecode(quad, || {
            build_spirv_bytecode(shader, translated, stage, quad, dual_src)
        })?
    };
    Some((bc, spv))
}

pub(super) fn linked_pixel_bytecode(
    ps: &Shader,
    ps_tr: &Translated,
    first_spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    quad: bool,
    dual_src: bool,
    shaders: &[Arc<Shader>],
) -> Option<(vesuvite_gpu_abi::ShaderBytecode, Option<Arc<vesuvite_shader::emit_spirv::SpirvShader>>)> {
    let spv = if !quad && !dual_src && ps_tr.replaced {
        None
    } else {
        Some(ps_tr.spirv.as_ref()?.clone())
    };
    let producer_id = super::super::ProducerInterfaceId::of(first_spv);
    let bc = ps_tr.memo_pixel_bytecode(quad, producer_id, || {
        let base = build_spirv_bytecode(ps, ps_tr, vesuvite_gpu_abi::ShaderStage::Pixel, quad, dual_src)?;
        let (linked, outcome) = link_pixel_stage_spv(first_spv, &base, spv.as_deref());
        if let LinkOutcome::Failed(e) = outcome {
            tracing::error!(error = %e, ?shaders, "stage IO linking failed, refusing the pixel stage");
            return None;
        }
        Some(linked)
    })?;
    Some((bc, spv))
}

/// SPIR-V words of little-endian `bytes`, borrowed in place when aligned on a little-endian host.
pub(super) fn spirv_words(bytes: &[u8]) -> std::borrow::Cow<'_, [u32]> {
    if cfg!(target_endian = "little") {
        // SAFETY: every bit pattern is a valid u32 and align_to only reinterprets the aligned middle.
        let (prefix, words, suffix) = unsafe { bytes.align_to::<u32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return std::borrow::Cow::Borrowed(words);
        }
    }
    std::borrow::Cow::Owned(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub(super) fn stage_schema_warm(
    t: &vesuvite_shader::emit::HostShader,
    interface: Option<ShaderInterface>,
    visibility: u32,
) -> vesuvite_gpu_abi::StageBindingSchema {
    let static_samplers = t
        .static_samplers
        .iter()
        .enumerate()
        .map(|(n, s)| vesuvite_gpu_abi::StaticSamplerDesc {
            filter: s.filter,
            address_u: s.address[0],
            address_v: s.address[1],
            address_w: s.address[2],
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison_func: s.comparison,
            border_color: s.border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
            shader_register: n as u32,
            register_space: 0,
            shader_visibility: visibility,
        })
        .collect();
    vesuvite_gpu_abi::StageBindingSchema { interface, static_samplers, ..Default::default() }
}

pub(super) fn stage_schema(
    t: &vesuvite_shader::emit::HostShader,
    spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    interface: Option<ShaderInterface>,
    visibility: u32,
    compute: bool,
) -> vesuvite_gpu_abi::StageBindingSchema {
    let ud = t.user_data_dwords();
    let inline_limit = if compute { vesuvite_gpu_abi::INLINE_USER_DATA_CS } else { vesuvite_gpu_abi::INLINE_USER_DATA_GFX };
    let rtas_slots: Vec<u32> = t
        .root_srvs
        .iter()
        .copied()
        .filter(|&s| s >= vesuvite_shader::emit::sites::SLOT_RTAS && s < vesuvite_shader::emit::sites::SLOT_RTAS + vesuvite_shader::emit::sites::RTAS_VIEWS)
        .map(u32::from)
        .collect();
    let uses_rt_instances = t.root_uavs.iter().any(|&s| crate::rt::is_positions_slot(s));
    let static_samplers = t
        .static_samplers
        .iter()
        .enumerate()
        .map(|(n, s)| vesuvite_gpu_abi::StaticSamplerDesc {
            filter: s.filter,
            address_u: s.address[0],
            address_v: s.address[1],
            address_w: s.address[2],
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison_func: s.comparison,
            border_color: s.border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
            shader_register: n as u32,
            register_space: 0,
            shader_visibility: visibility,
        })
        .collect();
    vesuvite_gpu_abi::StageBindingSchema {
        interface,
        user_data_dwords: ud,
        uses_bda_user_data: spv.is_none() && ud > inline_limit,
        root_cbv_slots: t.root_cbvs.iter().copied().map(u32::from).collect(),
        root_srv_slots: t.root_srvs.iter().copied().map(u32::from).collect(),
        root_uav_slots: t.root_uavs.iter().copied().map(u32::from).collect(),
        rtas_slots,
        uses_rt_instances,
        static_samplers,
    }
}

pub(crate) fn parse_spirv_local_size(bytes: &[u8]) -> Option<[u32; 3]> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let word = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(i * 4..i * 4 + 4)?.try_into().ok()?))
    };
    if word(0)? != 0x0723_0203 {
        return None;
    }
    let total = bytes.len() / 4;
    let mut pos = 5usize;
    while pos < total {
        let header = word(pos)?;
        let count = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        if count == 0 || pos + count > total {
            break;
        }
        if opcode == 16 && count >= 6 && word(pos + 2)? == 17 {
            let wg = [word(pos + 3)?, word(pos + 4)?, word(pos + 5)?];
            if wg[0] > 0 && wg[1] > 0 && wg[2] > 0 {
                return Some(wg);
            }
        }
        pos += count;
    }
    None
}

fn stage_workgroup_size(shader: &Shader, translated: &Translated, compute: bool) -> Option<[u32; 3]> {
    translated
        .threads
        .filter(|&w| w[0] > 0 && w[1] > 0 && w[2] > 0)
        .or_else(|| {
            compute
                .then(|| translated.code(shader))
                .flatten()
                .and_then(|bytes| parse_spirv_local_size(&bytes))
        })
}

fn replacement_stage_meta(shader: &Arc<Shader>, translated: &Translated, compute: bool) -> SpirvStageMeta {
    use vesuvite_shader::emit::sites::{SLOT_RTAS, is_rtas_slot};
    use vesuvite_shader::emit_spirv::{RootBinding, RootDescKind};

    let t = &translated.host;
    let dwords = t.user_data_dwords();
    let inline_limit = if compute {
        vesuvite_gpu_abi::INLINE_USER_DATA_CS
    } else {
        vesuvite_gpu_abi::INLINE_USER_DATA_GFX
    };
    let rtas_mask = t.root_srvs.iter().fold(0u8, |m, &s| {
        if is_rtas_slot(s) { m | (1u8 << (s - SLOT_RTAS)) } else { m }
    });
    let rt_instances_mask = t.root_uavs.iter().fold(0u8, |m, &s| {
        if let Some(k) = crate::rt::instances_view(s) { m | (1u8 << k) } else { m }
    });
    let mut root_bindings = Vec::with_capacity(t.root_cbvs.len() + t.root_srvs.len() + t.root_uavs.len());
    for &slot in &t.root_cbvs {
        root_bindings.push(RootBinding { kind: RootDescKind::Cbv, slot });
    }
    for &slot in &t.root_srvs {
        if !is_rtas_slot(slot) {
            root_bindings.push(RootBinding { kind: RootDescKind::Srv, slot });
        }
    }
    for &slot in &t.root_uavs {
        if crate::rt::instances_view(slot).is_none() {
            root_bindings.push(RootBinding { kind: RootDescKind::Uav, slot });
        }
    }
    SpirvStageMeta {
        user_data: t.user_data.clone(),
        user_data_dwords: dwords,
        uses_bda_user_data: dwords > inline_limit,
        root_bindings,
        rtas_mask,
        rt_instances_mask,
        is_pixel: shader.stage == "pixel",
        workgroup_size: stage_workgroup_size(shader, translated, compute),
    }
}

pub(super) fn build_stage_meta(
    shader: &Arc<Shader>,
    translated: &Translated,
    spv: Option<&vesuvite_shader::emit_spirv::SpirvShader>,
    quad: bool,
    dual_src: bool,
    compute: bool,
) -> Stage {
    let spv_meta = match spv {
        Some(s) => SpirvStageMeta {
            // Its push plan says what it is given.
            user_data: Vec::new(),
            user_data_dwords: 0,
            uses_bda_user_data: false,
            root_bindings: Vec::new(),
            rtas_mask: 0,
            rt_instances_mask: 0,
            is_pixel: shader.stage == "pixel",
            workgroup_size: s.workgroup_size.or_else(|| stage_workgroup_size(shader, translated, compute)),
        },
        None => {
            assert!(
                translated.replaced && !quad && !dual_src,
                "translated stage {}:{} missing SpirvShader reflection",
                shader.stage,
                shader.hash
            );
            replacement_stage_meta(shader, translated, compute)
        }
    };
    let t = &translated.host;
    let mut param = 0u32;
    let user_data = if spv_meta.user_data_dwords > 0 {
        let p = param;
        param += 1;
        Some((p, spv_meta.user_data_dwords))
    } else {
        None
    };
    let mut root_cbvs = Vec::new();
    for &slot in &t.root_cbvs {
        root_cbvs.push((slot, param));
        param += 1;
    }
    let mut root_srvs = Vec::new();
    for &slot in &t.root_srvs {
        root_srvs.push((slot, param));
        param += 1;
    }
    let mut root_uavs = Vec::new();
    for &slot in &t.root_uavs {
        root_uavs.push((slot, param));
        param += 1;
    }
    Stage {
        shader: shader.clone(),
        user_data,
        root_cbvs,
        root_srvs,
        root_uavs,
        heap_structures: crate::shader_replace::heap_structures(&shader.hash),
        quad,
        dual_src,
        plan: Plan::of(translated),
        spv: spv_meta,
    }
}

type WarmedMap<K> = std::sync::RwLock<std::collections::HashMap<K, bool>>;

static WARMED_PRE_RAST: std::sync::OnceLock<WarmedMap<PreRastId>> = std::sync::OnceLock::new();
static WARMED_FRAG: std::sync::OnceLock<WarmedMap<FragId>> = std::sync::OnceLock::new();
static WARMED_FRAG_OUT: std::sync::OnceLock<WarmedMap<FragOutId>> = std::sync::OnceLock::new();
static WARMED_COMPUTE: std::sync::OnceLock<WarmedMap<ComputeId>> = std::sync::OnceLock::new();
static WARMED_GRAPHICS: std::sync::OnceLock<WarmedMap<GraphicsId>> = std::sync::OnceLock::new();

fn warmed_pre_rast() -> &'static WarmedMap<PreRastId> {
    WARMED_PRE_RAST.get_or_init(Default::default)
}

fn warmed_frag() -> &'static WarmedMap<FragId> {
    WARMED_FRAG.get_or_init(Default::default)
}

fn warmed_frag_out() -> &'static WarmedMap<FragOutId> {
    WARMED_FRAG_OUT.get_or_init(Default::default)
}

fn warmed_compute() -> &'static WarmedMap<ComputeId> {
    WARMED_COMPUTE.get_or_init(Default::default)
}

fn warmed_graphics() -> &'static WarmedMap<GraphicsId> {
    WARMED_GRAPHICS.get_or_init(Default::default)
}

thread_local! {
    static PINNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While held, stage ids count as warmed only once pinned, and those recorded on this thread are recorded pinned.
pub(crate) struct PinScope(bool);

impl PinScope {
    pub(crate) fn enter(pin: bool) -> Self {
        PinScope(PINNING.replace(pin))
    }
}

impl Drop for PinScope {
    fn drop(&mut self) {
        PINNING.set(self.0);
    }
}

pub(crate) fn active_device_caps() -> vesuvite_gpu_abi::DeviceCapabilities {
    host().map(|h| h.caps()).unwrap_or_default()
}

fn warmed_in<K: Eq + std::hash::Hash>(map: &WarmedMap<K>, key: &K, pinned_only: bool) -> bool {
    map.read().unwrap_or_else(|e| e.into_inner()).get(key).is_some_and(|&pinned| pinned || !pinned_only)
}

fn record_in<K: Eq + std::hash::Hash>(map: &WarmedMap<K>, key: K, pinned: bool) {
    if warmed_in(map, &key, pinned) {
        return;
    }
    *map.write().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert(pinned) |= pinned;
}

pub(crate) fn stages_already_warmed(pre_rast: &PreRastId, frag: &FragId) -> bool {
    let pinned_only = PINNING.get();
    warmed_in(warmed_pre_rast(), pre_rast, pinned_only) && warmed_in(warmed_frag(), frag, pinned_only)
}

pub(super) fn record_warmed_stages(pre_rast: Option<PreRastId>, frag: FragId) {
    let pinned = PINNING.get();
    if let Some(id) = pre_rast {
        record_in(warmed_pre_rast(), id, pinned);
    }
    record_in(warmed_frag(), frag, pinned);
}

pub(super) fn record_warmed_frag_out(out: FragOutId) {
    record_in(warmed_frag_out(), out, PINNING.get());
}

pub(super) fn record_warmed_graphics(id: GraphicsId) {
    record_in(warmed_graphics(), id, PINNING.get());
}

pub(super) fn record_warmed_compute(id: ComputeId) {
    record_in(warmed_compute(), id, PINNING.get());
}

#[allow(dead_code)]
pub(crate) fn graphics_already_warmed(id: &GraphicsId) -> bool {
    warmed_in(warmed_graphics(), id, PINNING.get())
}

#[allow(dead_code)]
pub(crate) fn compute_already_warmed(id: &ComputeId) -> bool {
    warmed_in(warmed_compute(), id, PINNING.get())
}

fn forget_unpinned<K: Eq + std::hash::Hash>(map: &WarmedMap<K>) -> usize {
    let mut map = map.write().unwrap_or_else(|e| e.into_inner());
    let before = map.len();
    map.retain(|_, pinned| *pinned);
    map.shrink_to_fit();
    before - map.len()
}

/// A trim that evicted libraries may have dropped any unpinned one: forget those ids, keep the pinned survivors.
pub(crate) fn forget_warmed_after_trim(evicted: usize) {
    if evicted == 0 {
        return;
    }
    let forgotten: usize = WARMED_PRE_RAST.get().map_or(0, forget_unpinned)
        + WARMED_FRAG.get().map_or(0, forget_unpinned)
        + WARMED_FRAG_OUT.get().map_or(0, forget_unpinned)
        + WARMED_GRAPHICS.get().map_or(0, forget_unpinned)
        + WARMED_COMPUTE.get().map_or(0, forget_unpinned);
    tracing::debug!(evicted, forgotten, "pipelines: forgot unpinned warmed stage ids after a trim");
}

#[cfg(test)]
mod warmed_trim_tests {
    use std::borrow::Cow;

    use vesuvite_gpu_abi::identity::{DepthClip, Fill, FragId, PreRastId, RasterId, SamplerSetId, StageId};

    use super::{PinScope, WarmedMap, forget_unpinned, record_in, record_warmed_stages, spirv_words, stages_already_warmed, warmed_in};

    fn pre(n: u8) -> PreRastId {
        PreRastId {
            stage0: StageId([n; 16]),
            is_mesh: false,
            gs: None,
            raster: RasterId {
                fill: Fill::Solid,
                depth_clip: DepthClip::On,
                conservative: false,
            },
            samplers: SamplerSetId([0; 16]),
            interface: Default::default(),
        }
    }

    fn frag(n: u8) -> FragId {
        FragId {
            ps: Some(StageId([n.wrapping_add(100); 16])),
            ms: None,
            samplers: SamplerSetId([0; 16]),
            interface: Default::default(),
        }
    }

    #[test]
    fn a_trim_forgets_only_unpinned_ids_and_keeps_pinned_survivors() {
        let pres: WarmedMap<PreRastId> = Default::default();
        let frags: WarmedMap<FragId> = Default::default();
        record_in(&pres, pre(1), true);
        record_in(&pres, pre(2), false);
        record_in(&frags, frag(1), true);
        record_in(&frags, frag(2), false);
        record_in(&frags, frag(3), false);
        assert_eq!(forget_unpinned(&pres) + forget_unpinned(&frags), 3);
        assert!(warmed_in(&pres, &pre(1), true));
        assert!(warmed_in(&frags, &frag(1), true));
        assert!(!warmed_in(&pres, &pre(2), false));
        assert!(!warmed_in(&frags, &frag(2), false));
        assert_eq!(forget_unpinned(&pres) + forget_unpinned(&frags), 0, "pinned survivors stay across trims");
    }

    #[test]
    fn a_pinned_record_upgrades_an_unpinned_id_and_never_downgrades() {
        let frags: WarmedMap<FragId> = Default::default();
        record_in(&frags, frag(4), false);
        assert!(warmed_in(&frags, &frag(4), false));
        assert!(!warmed_in(&frags, &frag(4), true), "an unpinned library does not satisfy a pinning job");
        record_in(&frags, frag(4), true);
        assert!(warmed_in(&frags, &frag(4), true));
        record_in(&frags, frag(4), false);
        assert!(warmed_in(&frags, &frag(4), true));
        assert_eq!(forget_unpinned(&frags), 0);
    }

    #[test]
    fn pin_scope_records_pinned_and_restores_on_drop() {
        let (p, f) = (pre(5), frag(5));
        record_warmed_stages(Some(p), f);
        assert!(stages_already_warmed(&p, &f));
        {
            let _outer = PinScope::enter(true);
            assert!(!stages_already_warmed(&p, &f));
            {
                let _inner = PinScope::enter(false);
                assert!(stages_already_warmed(&p, &f));
            }
            assert!(!stages_already_warmed(&p, &f));
            record_warmed_stages(Some(p), f);
            assert!(stages_already_warmed(&p, &f));
        }
        assert!(stages_already_warmed(&p, &f));
    }

    #[test]
    fn spirv_words_borrows_aligned_and_copies_misaligned() {
        let words: Vec<u32> = vec![0x0723_0203, 0x0001_0500, 7, 0xdead_beef, 0];
        let mut backing: Vec<u32> = vec![0; words.len() + 2];
        let raw = words_as_bytes(&mut backing);
        let le: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        raw[..le.len()].copy_from_slice(&le);
        let aligned = spirv_words(&raw[..le.len()]);
        assert!(matches!(aligned, Cow::Borrowed(_)));
        assert_eq!(&*aligned, &words[..]);
        raw[1..1 + le.len()].copy_from_slice(&le);
        let misaligned = spirv_words(&raw[1..1 + le.len()]);
        assert!(matches!(misaligned, Cow::Owned(_)));
        assert_eq!(&*misaligned, &words[..]);
    }

    fn words_as_bytes(words: &mut [u32]) -> &mut [u8] {
        // SAFETY: u8 has no alignment or validity requirements and the length covers exactly the words.
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 4) }
    }
}
