use super::records_layout::{one_interface, records_only};
use super::writes::DescFault;
use super::*;
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::parity::{
    DescriptorOrigin, ElemIndex, ImageOpKind, ImageUse, IncompleteReason, ParitySink, Validator,
};
use vesuvite_gpu_abi::StageBindingSchema;
use vesuvite_gpu_abi::interface::ShaderInterface;
use std::collections::HashSet;

// Linear-clamp sampler a failed sampler write falls back to; init pre-fills every sampler slot with the same desc.
pub(super) fn fallback_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        filter: 0x15,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: [0.0; 4],
        min_lod: 0.0,
        max_lod: f32::MAX,
    }
}

// Heap size within the set0 slot budget, and whether the request had to be cut.
pub(super) fn clamp_heap_count(kind: DescHeapKind, count: u32, view_slots: u32, sampler_slots: u32) -> (u32, bool) {
    let budget = match kind {
        DescHeapKind::View => view_slots,
        DescHeapKind::Sampler => sampler_slots,
    };
    (count.min(budget), count > budget)
}

pub(super) fn pre_rast_static_sampler_stages(has_mesh: bool) -> vk::ShaderStageFlags {
    let mut flags = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::GEOMETRY
        | vk::ShaderStageFlags::COMPUTE;
    if has_mesh {
        flags |= vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT;
    }
    flags
}

pub(super) fn frag_static_sampler_stages() -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::FRAGMENT
}

pub(super) fn static_sampler_layout_flags(descbuf: bool) -> vk::DescriptorSetLayoutCreateFlags {
    if descbuf {
        vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
            | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT
    } else {
        vk::DescriptorSetLayoutCreateFlags::empty()
    }
}

pub(super) fn unique_sampler_count<'a>(
    existing: impl IntoIterator<Item = &'a Vec<(u32, SamplerKey)>>,
    new: &[(u32, SamplerKey)],
) -> usize {
    existing
        .into_iter()
        .flat_map(|k| k.iter())
        .chain(new.iter())
        .map(|&(_, s)| s)
        .collect::<HashSet<SamplerKey>>()
        .len()
}

static EMBEDDED_SAMPLER_REFUSALS: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.desc", "embedded_sampler_refusals")
    .what("descriptor-buffer static samplers exceed the device's embedded immutable sampler limit; pipeline refused");

pub(super) fn check_embedded_sampler_limits(
    unique_samplers: usize,
    layout_bindings: usize,
    max_samplers: u32,
    max_bindings: u32,
) -> Result<(), String> {
    if unique_samplers > max_samplers as usize {
        return Err(format!(
            "embedded immutable samplers: {unique_samplers} unique samplers exceed maxEmbeddedImmutableSamplers {max_samplers}"
        ));
    }
    if layout_bindings > max_bindings as usize {
        return Err(format!(
            "embedded immutable samplers: {layout_bindings} bindings exceed maxEmbeddedImmutableSamplerBindings {max_bindings}"
        ));
    }
    Ok(())
}

pub(super) fn build_empty_set_layout(
    device: &VkDevice,
    descbuf: bool,
) -> BackendResult<vk::DescriptorSetLayout> {
    let flags = if descbuf {
        vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::DescriptorSetLayoutCreateFlags::empty()
    };
    let info = vk::DescriptorSetLayoutCreateInfo::default().flags(flags);
    unsafe {
        device
            .raw
            .create_descriptor_set_layout(&info, None)
            .map_err(|e| vk_err("create empty descriptor set layout", e))
    }
}

pub(super) fn sampler_create_flags(
    has_non_seamless_cube_map: bool,
    non_seamless_cube: bool,
) -> vk::SamplerCreateFlags {
    if has_non_seamless_cube_map && non_seamless_cube {
        vk::SamplerCreateFlags::NON_SEAMLESS_CUBE_MAP_EXT
    } else {
        vk::SamplerCreateFlags::empty()
    }
}

// Explicit mapping is only needed when borderColorSwizzle is on without borderColorSwizzleFromImage (VUID 06437).
pub(super) fn border_color_swizzle_mapping(
    caps: crate::device::BorderColorSwizzleCaps,
    border_color: vk::BorderColor,
    address_modes: [vk::SamplerAddressMode; 3],
) -> Option<vk::SamplerBorderColorComponentMappingCreateInfoEXT<'static>> {
    if !caps.border_color_swizzle || caps.from_image {
        return None;
    }
    let uses_border = address_modes
        .iter()
        .any(|&m| m == vk::SamplerAddressMode::CLAMP_TO_BORDER);
    let needs_swizzle = matches!(
        border_color,
        vk::BorderColor::FLOAT_OPAQUE_BLACK
            | vk::BorderColor::INT_OPAQUE_BLACK
            | vk::BorderColor::FLOAT_CUSTOM_EXT
            | vk::BorderColor::INT_CUSTOM_EXT
    );
    (uses_border && needs_swizzle).then(|| {
        vk::SamplerBorderColorComponentMappingCreateInfoEXT::default()
            .components(vk::ComponentMapping::default())
            .srgb(false)
    })
}

pub(super) fn with_border_color_swizzle<'a>(
    info: vk::SamplerCreateInfo<'a>,
    mapping_info: &'a mut vk::SamplerBorderColorComponentMappingCreateInfoEXT<'static>,
    mapping: Option<vk::SamplerBorderColorComponentMappingCreateInfoEXT<'static>>,
) -> vk::SamplerCreateInfo<'a> {
    if let Some(m) = mapping {
        *mapping_info = m;
        info.push_next(mapping_info)
    } else {
        info
    }
}

pub(crate) fn resolve_cached_sampler_race(
    cache: &mut HashMap<SamplerKey, CachedSampler>,
    key: SamplerKey,
    created: CachedSampler,
    destroy_loser: impl FnOnce(vk::Sampler),
) -> CachedSampler {
    if let Some(&winner) = cache.get(&key) {
        destroy_loser(created.handle);
        return winner;
    }
    cache.insert(key, created);
    created
}

#[cfg(test)]
pub(crate) fn requested_sampler_info(desc: &SamplerDesc) -> ObservedSamplerInfo {
    let (mag, min, mip, aniso, compare_enable, _) = decode_d3d12_filter(desc.filter);
    let (border_color, _) = classify_border_color(desc.border_color);
    ObservedSamplerInfo {
        mag_filter: mag,
        min_filter: min,
        mipmap_mode: mip,
        address_u: d3d12_address_mode(desc.address_u),
        address_v: d3d12_address_mode(desc.address_v),
        address_w: d3d12_address_mode(desc.address_w),
        mip_lod_bias: desc.mip_lod_bias,
        anisotropy_enable: aniso && desc.max_anisotropy > 1,
        max_anisotropy: desc.max_anisotropy.clamp(1, 16) as f32,
        compare_enable,
        compare_op: d3d12_compare_op(desc.comparison_func),
        min_lod: desc.min_lod,
        max_lod: desc.max_lod,
        border_color,
        unnormalized_coordinates: false,
    }
}

const fn op_uses_sampler_compare(op: ImageOpKind) -> bool {
    matches!(
        op,
        ImageOpKind::SampleImplicit
            | ImageOpKind::SampleExplicit
            | ImageOpKind::SampleDrefImplicit
            | ImageOpKind::SampleDrefExplicit
            | ImageOpKind::Gather
            | ImageOpKind::DrefGather
            | ImageOpKind::SparseSample
            | ImageOpKind::SparseSampleDref
            | ImageOpKind::SparseGather
            | ImageOpKind::SparseDrefGather
    )
}

fn canonical_swizzle(m: vk::ComponentMapping) -> [vk::ComponentSwizzle; 4] {
    let c = |s: vk::ComponentSwizzle, id: vk::ComponentSwizzle| {
        if s == vk::ComponentSwizzle::IDENTITY { id } else { s }
    };
    [
        c(m.r, vk::ComponentSwizzle::R),
        c(m.g, vk::ComponentSwizzle::G),
        c(m.b, vk::ComponentSwizzle::B),
        c(m.a, vk::ComponentSwizzle::A),
    ]
}

fn expected_effective_swizzle(img: &EffectiveImageViewInfo) -> vk::ComponentMapping {
    if img.is_storage {
        return vk::ComponentMapping::default();
    }
    let mut swz = img.requested_swizzle.unwrap_or_default();
    if img.aspect == vk::ImageAspectFlags::STENCIL {
        swz = compose_component_mapping(
            swz,
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            },
        );
    }
    if img.requested_dxgi == Some(DxgiFormat::A8_UNORM) && img.vk_format == vk::Format::R8_UNORM {
        swz = compose_component_mapping(
            swz,
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            },
        );
    }
    if matches!(img.requested_dxgi.map(|f| f.0), Some(88 | 92 | 93)) {
        swz = compose_component_mapping(
            swz,
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::G,
                b: vk::ComponentSwizzle::B,
                a: vk::ComponentSwizzle::ONE,
            },
        );
    }
    swz
}

fn lod_close(a: f32, b: f32) -> bool {
    a == b || (a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-6)
}

pub(crate) fn validate_sampler_and_view_parity(
    image_use: &ImageUse,
    image_obs: Option<&EffectiveImageViewInfo>,
    sampler_obs: Option<&ObservedSamplerInfo>,
    requested_sampler: Option<&ObservedSamplerInfo>,
    sink: &dyn ParitySink,
) {
    if image_obs.is_none() && sampler_obs.is_none() {
        let dyn_idx = matches!(image_use.image, DescriptorOrigin::Direct { elem: ElemIndex::Dynamic, .. })
            || matches!(image_use.sampler, Some(DescriptorOrigin::Direct { elem: ElemIndex::Dynamic, .. }));
        if dyn_idx {
            sink.record_incomplete(Validator::Sampler, IncompleteReason::DynamicIndexing, "dynamic sampler or image index");
        } else {
            sink.record_incomplete(Validator::Sampler, IncompleteReason::AmbiguousProvenance, "missing sampler and image observation");
        }
        return;
    }
    let missing_required_sampler = op_uses_sampler_compare(image_use.op) && sampler_obs.is_none();
    if missing_required_sampler {
        sink.record_incomplete(
            Validator::Sampler,
            IncompleteReason::AmbiguousProvenance,
            "missing bound sampler observation for sampling instruction",
        );
    } else {
        sink.record_witness(Validator::Sampler);
    }
    if let Some(sampler) = sampler_obs {
        if op_uses_sampler_compare(image_use.op) {
            if image_use.is_dref && !sampler.compare_enable {
                sink.record_fault(Validator::Sampler, "sampler_dref_requires_compare", &format!("op={:?} compare_enable=false", image_use.op));
            } else if !image_use.is_dref && sampler.compare_enable {
                sink.record_fault(Validator::Sampler, "sampler_non_dref_forbids_compare", &format!("op={:?} compare_enable=true", image_use.op));
            }
        }
        let invalid_obs = sampler.min_lod.is_nan() || sampler.max_lod.is_nan() || sampler.min_lod > sampler.max_lod;
        let invalid_req = requested_sampler.is_some_and(|r| r.min_lod.is_nan() || r.max_lod.is_nan() || r.min_lod > r.max_lod);
        if invalid_obs || invalid_req {
            sink.record_fault(Validator::Sampler, "sampler_invalid_lod_range", &format!("obs=({}, {}) req={:?}", sampler.min_lod, sampler.max_lod, requested_sampler.map(|r| (r.min_lod, r.max_lod))));
        }
        if let Some(req) = requested_sampler {
            if sampler.mag_filter != req.mag_filter || sampler.min_filter != req.min_filter || sampler.mipmap_mode != req.mipmap_mode {
                sink.record_fault(Validator::Sampler, "sampler_filter_mismatch", &format!("obs=({:?},{:?},{:?}) req=({:?},{:?},{:?})", sampler.mag_filter, sampler.min_filter, sampler.mipmap_mode, req.mag_filter, req.min_filter, req.mipmap_mode));
            }
            if sampler.compare_enable != req.compare_enable {
                sink.record_fault(Validator::Sampler, "sampler_compare_enable_mismatch", &format!("obs={} req={}", sampler.compare_enable, req.compare_enable));
            }
            if sampler.compare_op != req.compare_op {
                sink.record_fault(Validator::Sampler, "sampler_compare_op_mismatch", &format!("obs={:?} req={:?}", sampler.compare_op, req.compare_op));
            }
            if !lod_close(sampler.mip_lod_bias, req.mip_lod_bias) {
                sink.record_fault(Validator::Sampler, "sampler_mip_lod_bias_mismatch", &format!("obs={} req={}", sampler.mip_lod_bias, req.mip_lod_bias));
            }
            if !(invalid_obs || invalid_req) && (!lod_close(sampler.min_lod, req.min_lod) || !lod_close(sampler.max_lod, req.max_lod)) {
                sink.record_fault(Validator::Sampler, "sampler_lod_range_mismatch", &format!("obs=({}, {}) req=({}, {})", sampler.min_lod, sampler.max_lod, req.min_lod, req.max_lod));
            }
        }
    }
    if let Some(img) = image_obs {
        let check_swz = img.requested_swizzle.is_some()
            || img.aspect == vk::ImageAspectFlags::STENCIL
            || (img.requested_dxgi == Some(DxgiFormat::A8_UNORM) && img.vk_format == vk::Format::R8_UNORM)
            || matches!(img.requested_dxgi.map(|f| f.0), Some(88 | 92 | 93));
        if check_swz && canonical_swizzle(img.swizzle) != canonical_swizzle(expected_effective_swizzle(img)) {
            sink.record_fault(Validator::Sampler, "sampler_view_swizzle_mismatch", &format!("obs={:?} expected={:?}", img.swizzle, expected_effective_swizzle(img)));
        }
        if is_srgb_vk_format(img.vk_format) != img.requested_srgb {
            sink.record_fault(Validator::Sampler, "sampler_view_srgb_mismatch", &format!("vk_format={:?} requested_srgb={}", img.vk_format, img.requested_srgb));
        }
        if img.level_count == 0 || img.requested_mip_range.is_some_and(|(b, n)| img.base_mip != b || img.level_count != n) {
            sink.record_fault(Validator::Sampler, "sampler_view_mip_range_mismatch", &format!("obs=({}, {}) req={:?}", img.base_mip, img.level_count, img.requested_mip_range));
        }
    }
}

fn sampler_bind(s: StaticSamplerSet, descbuf: bool) -> SamplerSetBind {
    if descbuf { SamplerSetBind::Embedded } else { SamplerSetBind::Set(s.set) }
}

impl DescriptorManager {
    pub fn get_or_create_sampler(&self, desc: &SamplerDesc) -> BackendResult<vk::Sampler> {
        Ok(self.get_or_create_sampler_observed(desc)?.0)
    }

    pub(crate) fn get_or_create_sampler_observed(
        &self,
        desc: &SamplerDesc,
    ) -> BackendResult<(vk::Sampler, Option<ObservedSamplerInfo>)> {
        let key = SamplerKey::from_desc(desc);
        {
            let cache = self.samplers.read().unwrap();
            if let Some(&entry) = cache.get(&key) {
                return Ok((entry.handle, entry.observed));
            }
        }

        let (mag, min, mip, aniso, compare_enable, reduction) = decode_d3d12_filter(desc.filter);
        let (raw_border_color, wants_custom_border) = classify_border_color(desc.border_color);
        let custom_border = wants_custom_border && self.device.has_custom_border;
        let border_color = if wants_custom_border && !custom_border {
            fallback_standard_border_color(desc.border_color)
        } else {
            raw_border_color
        };
        let max_bias = self.device.max_sampler_lod_bias.abs();
        let mip_lod_bias = if desc.mip_lod_bias.is_finite() {
            desc.mip_lod_bias.clamp(-max_bias, max_bias)
        } else {
            0.0
        };

        let address_u = d3d12_address_mode(desc.address_u);
        let address_v = d3d12_address_mode(desc.address_v);
        let address_w = d3d12_address_mode(desc.address_w);
        let mut reduction_info =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(reduction);
        let mut custom_border_info = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                float32: desc.border_color,
            })
            .format(vk::Format::UNDEFINED);
        let mut border_swizzle_info =
            vk::SamplerBorderColorComponentMappingCreateInfoEXT::default();

        // D3D12 mandates seamless cube filtering; keep non_seamless_cube=false for standard samplers.
        let mut info = vk::SamplerCreateInfo::default()
            .flags(sampler_create_flags(self.device.has_non_seamless_cube_map, false))
            .mag_filter(mag)
            .min_filter(min)
            .mipmap_mode(mip)
            .address_mode_u(address_u)
            .address_mode_v(address_v)
            .address_mode_w(address_w)
            .mip_lod_bias(mip_lod_bias)
            .anisotropy_enable(self.device.has_sampler_anisotropy && aniso && desc.max_anisotropy > 1)
            .max_anisotropy(desc.max_anisotropy.clamp(1, 16) as f32)
            .compare_enable(compare_enable)
            .compare_op(d3d12_compare_op(desc.comparison_func))
            .min_lod(desc.min_lod)
            .max_lod(desc.max_lod.max(desc.min_lod))
            .border_color(border_color);

        if self.device.has_sampler_filter_minmax
            && reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE
        {
            info = info.push_next(&mut reduction_info);
        }
        if custom_border {
            info = info.push_next(&mut custom_border_info);
        }
        info = with_border_color_swizzle(
            info,
            &mut border_swizzle_info,
            border_color_swizzle_mapping(
                self.device.border_color_swizzle,
                border_color,
                [address_u, address_v, address_w],
            ),
        );

        let observed = PipelineManager::parity_enabled().then(|| ObservedSamplerInfo::from_vk(&info));
        let created = unsafe {
            self.device
                .raw
                .create_sampler(&info, None)
                .map_err(|e| vk_err("create sampler", e))?
        };

        let mut cache = self.samplers.write().unwrap();
        let winner = resolve_cached_sampler_race(
            &mut cache,
            key,
            CachedSampler {
                handle: created,
                observed,
            },
            |loser| unsafe {
                self.device.raw.destroy_sampler(loser, None);
            },
        );
        Ok((winner.handle, winner.observed))
    }

    pub fn get_or_create_static_sampler_set(
        &self,
        samplers: &[StaticSamplerDesc],
        stage_flags: vk::ShaderStageFlags,
        descbuf: bool,
    ) -> BackendResult<StaticSamplerSet> {
        Ok(self.get_or_create_static_sampler_set_observed(samplers, stage_flags, descbuf)?.0)
    }

    /// `descbuf`: embedded in the layout, for pipelines whose sets lie in descriptor buffers; else a set of its own.
    pub(crate) fn get_or_create_static_sampler_set_observed(
        &self,
        samplers: &[StaticSamplerDesc],
        stage_flags: vk::ShaderStageFlags,
        descbuf: bool,
    ) -> BackendResult<(StaticSamplerSet, Option<Arc<[(u32, ObservedSamplerInfo)]>>)> {
        let mut samplers_key = Vec::with_capacity(samplers.len());
        let already_ordered = samplers
            .windows(2)
            .all(|w| w[0].shader_register < w[1].shader_register);
        if already_ordered {
            for s in samplers {
                samplers_key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        } else {
            let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
            ordered.sort_by_key(|s| s.shader_register);
            ordered.dedup_by_key(|s| s.shader_register);
            for s in ordered {
                samplers_key.push((s.shader_register, SamplerKey::from_desc(&static_to_sampler_desc(s))));
            }
        }
        let cache_key = (stage_flags.as_raw(), descbuf, samplers_key);

        {
            let cache = self.static_sampler_sets.read().unwrap();
            if let Some(existing) = cache.get(&cache_key) {
                return Ok((existing.set, existing.observed.clone()));
            }
        }

        let capture = PipelineManager::parity_enabled();
        let mut resolved = Vec::with_capacity(cache_key.2.len());
        let mut observed_vec = capture.then(|| Vec::with_capacity(cache_key.2.len()));
        if already_ordered {
            for s in samplers {
                let (vk_sampler, obs) = self.get_or_create_sampler_observed(&static_to_sampler_desc(s))?;
                resolved.push((s.shader_register, vk_sampler));
                if let (Some(vec), Some(info)) = (observed_vec.as_mut(), obs) {
                    vec.push((s.shader_register, info));
                }
            }
        } else {
            let mut ordered: Vec<&StaticSamplerDesc> = samplers.iter().collect();
            ordered.sort_by_key(|s| s.shader_register);
            ordered.dedup_by_key(|s| s.shader_register);
            for s in ordered {
                let (vk_sampler, obs) = self.get_or_create_sampler_observed(&static_to_sampler_desc(s))?;
                resolved.push((s.shader_register, vk_sampler));
                if let (Some(vec), Some(info)) = (observed_vec.as_mut(), obs) {
                    vec.push((s.shader_register, info));
                }
            }
        }

        let mut cache = self.static_sampler_sets.write().unwrap();
        if let Some(existing) = cache.get(&cache_key) {
            return Ok((existing.set, existing.observed.clone()));
        }

        if descbuf && let Some(caps) = self.device.desc_buffer.as_ref() {
            let unique = unique_sampler_count(cache.keys().filter(|(_, embedded, _)| *embedded).map(|(_, _, v)| v), &cache_key.2);
            if let Err(why) = check_embedded_sampler_limits(
                unique,
                resolved.len(),
                caps.max_embedded_samplers,
                caps.max_embedded_sampler_bindings,
            ) {
                let refusals = EMBEDDED_SAMPLER_REFUSALS.hit();
                if should_warn_pow2(refusals) {
                    tracing::warn!(
                        refusals,
                        unique_samplers = unique,
                        layout_bindings = resolved.len(),
                        max_embedded_samplers = caps.max_embedded_samplers,
                        max_embedded_sampler_bindings = caps.max_embedded_sampler_bindings,
                        cached_sets = cache.len(),
                        "descriptor-buffer static samplers exceed the device's embedded immutable sampler limit; pipeline refused: {why}"
                    );
                }
                return Err(BackendError::Unsupported(why));
            }
        }

        let sampler_handles: Vec<[vk::Sampler; 1]> = resolved.iter().map(|&(_, s)| [s]).collect();
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = resolved
            .iter()
            .enumerate()
            .map(|(i, &(reg, _))| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(reg)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .stage_flags(stage_flags)
                    .immutable_samplers(&sampler_handles[i])
            })
            .collect();

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(static_sampler_layout_flags(descbuf))
            .bindings(&bindings);
        let layout = unsafe {
            self.device
                .raw
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| vk_err("create static sampler set layout", e))?
        };

        // Embedded samplers live in the layout itself, so descbuf mode allocates no set.
        let set = if descbuf {
            vk::DescriptorSet::null()
        } else {
            match self.alloc_static_sampler_set(layout) {
                Ok(s) => s,
                Err(err) => {
                    unsafe {
                        self.device.raw.destroy_descriptor_set_layout(layout, None);
                    }
                    return Err(err);
                }
            }
        };

        let result = StaticSamplerSet { layout, set };
        let observed: Option<Arc<[(u32, ObservedSamplerInfo)]>> = observed_vec.map(Arc::from);
        cache.insert(
            cache_key,
            CachedStaticSamplerSet {
                set: result,
                observed: observed.clone(),
            },
        );
        Ok((result, observed))
    }

    pub fn create_pipeline_layout(
        &self,
        stage0: &StageBindingSchema,
        ps: &StageBindingSchema,
    ) -> BackendResult<(
        vk::PipelineLayout,
        Option<SamplerSetBind>,
        Option<SamplerSetBind>,
    )> {
        let (layout, b1, b2, _, _) =
            self.create_pipeline_layout_observed(stage0, ps)?;
        Ok((layout, b1, b2))
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn create_pipeline_layout_observed(
        &self,
        stage0: &StageBindingSchema,
        ps: &StageBindingSchema,
    ) -> BackendResult<(
        vk::PipelineLayout,
        Option<SamplerSetBind>,
        Option<SamplerSetBind>,
        Option<Arc<[(u32, ObservedSamplerInfo)]>>,
        Option<Arc<[(u32, ObservedSamplerInfo)]>>,
    )> {
        let interface = one_interface(stage0, ps)?;
        let descbuf = self.device.binds_buffers();
        let empty = self.empty_set_layout_of(descbuf)?;
        let (stage0_samplers, ps_samplers) = (&stage0.static_samplers[..], &ps.static_samplers[..]);
        let s1_stages = pre_rast_static_sampler_stages(self.device.ext_mesh_shader.is_some());
        let (s1, obs1) = if stage0_samplers.is_empty() {
            (None, None)
        } else {
            let (set, obs) = self.get_or_create_static_sampler_set_observed(stage0_samplers, s1_stages, descbuf)?;
            (Some(set), obs)
        };
        let (s2, obs2) = if ps_samplers.is_empty() {
            (None, None)
        } else {
            let (set, obs) = self.get_or_create_static_sampler_set_observed(ps_samplers, frag_static_sampler_stages(), descbuf)?;
            (Some(set), obs)
        };

        let l1 = s1.map_or(empty, |s| s.layout);
        let l2 = s2.map_or(empty, |s| s.layout);
        let layout = self.get_or_create_pipeline_layout_raw(interface, l1, l2)?;
        Ok((
            layout,
            s1.map(|s| sampler_bind(s, descbuf)),
            s2.map(|s| sampler_bind(s, descbuf)),
            obs1,
            obs2,
        ))
    }

    pub fn create_compute_pipeline_layout(
        &self,
        schema: &StageBindingSchema,
    ) -> BackendResult<(vk::PipelineLayout, Option<SamplerSetBind>)> {
        let (layout, bind, _) = self.create_compute_pipeline_layout_observed(schema)?;
        Ok((layout, bind))
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn create_compute_pipeline_layout_observed(
        &self,
        schema: &StageBindingSchema,
    ) -> BackendResult<(
        vk::PipelineLayout,
        Option<SamplerSetBind>,
        Option<Arc<[(u32, ObservedSamplerInfo)]>>,
    )> {
        let k_high = records_only(schema.interface)?;
        let samplers = &schema.static_samplers[..];
        let descbuf = self.device.binds_buffers();
        let empty = self.empty_set_layout_of(descbuf)?;
        let s1_stages = pre_rast_static_sampler_stages(self.device.ext_mesh_shader.is_some());
        let (s1, obs1) = if samplers.is_empty() {
            (None, None)
        } else {
            let (set, obs) = self.get_or_create_static_sampler_set_observed(samplers, s1_stages, descbuf)?;
            (Some(set), obs)
        };
        let l1 = s1.map_or(empty, |s| s.layout);
        let layout = self.records_pipeline_layout(k_high, l1, empty, true)?;
        Ok((layout, s1.map(|s| sampler_bind(s, descbuf)), obs1))
    }

    /// The layout of a set nobody binds, in the form of the pipeline's other sets.
    pub(super) fn empty_set_layout_of(&self, descbuf: bool) -> BackendResult<vk::DescriptorSetLayout> {
        if descbuf == self.device.uses_descriptor_buffer() {
            return Ok(self.empty_set_layout);
        }
        self.records.plain_empty(&self.device)
    }

    pub fn create_pre_rast_pipeline_layout(
        &self,
        stage0: &StageBindingSchema,
    ) -> BackendResult<vk::PipelineLayout> {
        let stage0_samplers = &stage0.static_samplers[..];
        let s1_stages = pre_rast_static_sampler_stages(self.device.ext_mesh_shader.is_some());
        let descbuf = self.device.binds_buffers();
        let l1 = if stage0_samplers.is_empty() {
            self.empty_set_layout_of(descbuf)?
        } else {
            self.get_or_create_static_sampler_set(stage0_samplers, s1_stages, descbuf)?
                .layout
        };
        self.get_or_create_pipeline_layout_raw(stage0.interface, l1, vk::DescriptorSetLayout::null())
    }

    pub fn create_frag_pipeline_layout(
        &self,
        ps: &StageBindingSchema,
    ) -> BackendResult<vk::PipelineLayout> {
        let ps_samplers = &ps.static_samplers[..];
        let descbuf = self.device.binds_buffers();
        let l2 = if ps_samplers.is_empty() {
            self.empty_set_layout_of(descbuf)?
        } else {
            self.get_or_create_static_sampler_set(ps_samplers, frag_static_sampler_stages(), descbuf)?
                .layout
        };
        self.get_or_create_pipeline_layout_raw(ps.interface, vk::DescriptorSetLayout::null(), l2)
    }

    pub(super) fn get_or_create_pipeline_layout_raw(
        &self,
        interface: Option<ShaderInterface>,
        l1: vk::DescriptorSetLayout,
        l2: vk::DescriptorSetLayout,
    ) -> BackendResult<vk::PipelineLayout> {
        self.records_pipeline_layout(records_only(interface)?, l1, l2, false)
    }

    pub fn create_descriptor_heap(
        &self,
        kind: DescHeapKind,
        count: u32,
    ) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
        let (clamped, was_cut) =
            clamp_heap_count(kind, count, self.view_slots, self.sampler_slots);
        if was_cut {
            self.note_desc_fault(
                DescFault::HeapClamped,
                format_args!(
                    "create_descriptor_heap {kind:?} count {count} clamped to {clamped}"
                ),
            );
        }
        let idx = self.next_heap_id.fetch_add(1, Ordering::Relaxed);
        let handle = DescHeapHandle::from_parts(idx, 1);
        let info = DescHeapInfo {
            gpu_base: handle.raw(),
            descriptor_stride: 32,
            count: clamped,
            kind,
        };
        Ok((handle, info))
    }

    pub fn register_tlas_handle(&self, gpu_va: u64, accel: vk::AccelerationStructureKHR) {
        if gpu_va == 0 {
            return;
        }
        // Descriptor-buffer TLAS descriptors take the AS device address, not the D3D12 VA.
        let addr = match self.device.ext_accel_struct.as_ref() {
            Some(ext) if self.device.uses_descriptor_buffer() => unsafe {
                ext.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(accel),
                )
            },
            _ => 0,
        };
        self.tlas_by_va
            .write()
            .unwrap()
            .insert(gpu_va, (accel, addr));
    }

    pub fn unregister_tlas_handle(&self, gpu_va: u64, accel: vk::AccelerationStructureKHR) {
        let mut map = self.tlas_by_va.write().unwrap();
        if map.get(&gpu_va).map(|e| e.0) == Some(accel) {
            map.remove(&gpu_va);
        }
    }
}

#[cfg(test)]
mod layout_flag_tests {
    use super::*;

    #[test]
    fn heap_clamp_reports_when_the_request_was_cut() {
        assert_eq!(clamp_heap_count(DescHeapKind::View, 100, 100, 8), (100, false));
        assert_eq!(clamp_heap_count(DescHeapKind::View, 101, 100, 8), (100, true));
        assert_eq!(clamp_heap_count(DescHeapKind::Sampler, 9, 100, 8), (8, true));
        assert_eq!(clamp_heap_count(DescHeapKind::Sampler, 0, 100, 8), (0, false));
    }

    #[test]
    fn fallback_sampler_is_the_linear_clamp_init_fills_with() {
        let d = fallback_sampler_desc();
        assert_eq!((d.filter, d.address_u, d.address_v, d.address_w), (0x15, 3, 3, 3));
        assert_eq!(d.max_anisotropy, 1);
    }

    #[test]
    fn embedded_limits_name_the_limit_that_is_exceeded() {
        assert!(check_embedded_sampler_limits(4, 2, 4, 2).is_ok());
        assert!(check_embedded_sampler_limits(5, 2, 4, 2).unwrap_err().contains("maxEmbeddedImmutableSamplers"));
        assert!(check_embedded_sampler_limits(4, 3, 4, 2).unwrap_err().contains("maxEmbeddedImmutableSamplerBindings"));
    }
}

#[cfg(test)]
mod parity_sampler_tests {
    use super::*;
    use vesuvite_gpu_abi::parity::{
        DescriptorOrigin, ElemIndex, ImageOpKind, ImageUse, ParityGate, TestSink, Validator,
    };

    fn sample_use(op: ImageOpKind, is_dref: bool) -> ImageUse {
        ImageUse {
            image: DescriptorOrigin::Direct {
                set: 0,
                binding: BIND_SAMPLED_IMAGE,
                elem: ElemIndex::Fixed(0),
            },
            sampler: Some(DescriptorOrigin::Direct {
                set: 1,
                binding: 0,
                elem: ElemIndex::Fixed(0),
            }),
            op,
            is_read: true,
            is_write: false,
            is_dref,
            is_sparse: false,
            decl: None,
        }
    }

    fn sampler_info(compare_enable: bool, compare_op: vk::CompareOp) -> ObservedSamplerInfo {
        ObservedSamplerInfo {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            mip_lod_bias: 0.0,
            anisotropy_enable: false,
            max_anisotropy: 1.0,
            compare_enable,
            compare_op,
            min_lod: 0.0,
            max_lod: 8.0,
            border_color: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            unnormalized_coordinates: false,
        }
    }

    fn view_info(vk_format: vk::Format, aspect: vk::ImageAspectFlags) -> EffectiveImageViewInfo {
        EffectiveImageViewInfo {
            vk_format,
            aspect,
            swizzle: vk::ComponentMapping::default(),
            view_type: vk::ImageViewType::TYPE_2D,
            base_mip: 0,
            level_count: 4,
            base_layer: 0,
            layer_count: 1,
            min_lod: 0.0,
            is_storage: false,
            requested_dxgi: None,
            requested_swizzle: Some(vk::ComponentMapping::default()),
            requested_srgb: is_srgb_vk_format(vk_format),
            requested_mip_range: Some((0, 4)),
        }
    }

    #[test]
    fn parity_sampler_disabled_gate_skips_closure_and_records_nothing() {
        let gate = ParityGate::with_env("VSV_PARITY_SAMPLER_DISABLED_TEST_UNSET");
        let sink = TestSink::new();
        gate.run_if_enabled(
            || {},
            || {
                panic!("disabled parity gate must never evaluate closure");
            },
        );
        assert_eq!(
            (sink.witness(Validator::Sampler), sink.fault_count(Validator::Sampler)),
            (0, 0)
        );
    }

    #[test]
    fn parity_sampler_valid_fixtures_and_cache_hits_and_concurrent_winner() {
        let sink = TestSink::new();
        let cmp = sampler_info(true, vk::CompareOp::LESS_OR_EQUAL);
        let ord = sampler_info(false, vk::CompareOp::NEVER);

        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleDrefImplicit, true),
            Some(&view_info(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH)),
            Some(&cmp),
            Some(&cmp),
            &sink,
        );
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            Some(&view_info(vk::Format::R8G8B8A8_SRGB, vk::ImageAspectFlags::COLOR)),
            Some(&ord),
            Some(&ord),
            &sink,
        );

        let a8_emulated = EffectiveImageViewInfo {
            vk_format: vk::Format::R8_UNORM,
            swizzle: vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            },
            requested_dxgi: Some(DxgiFormat::A8_UNORM),
            requested_swizzle: Some(vk::ComponentMapping::default()),
            requested_srgb: false,
            ..view_info(vk::Format::R8_UNORM, vk::ImageAspectFlags::COLOR)
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleExplicit, false),
            Some(&a8_emulated),
            Some(&ord),
            None,
            &sink,
        );

        let stencil_emulated = EffectiveImageViewInfo {
            vk_format: vk::Format::D24_UNORM_S8_UINT,
            aspect: vk::ImageAspectFlags::STENCIL,
            swizzle: vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            },
            requested_swizzle: Some(vk::ComponentMapping::default()),
            requested_srgb: false,
            ..view_info(vk::Format::D24_UNORM_S8_UINT, vk::ImageAspectFlags::STENCIL)
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::Fetch, false),
            Some(&stencil_emulated),
            Some(&cmp),
            None,
            &sink,
        );

        for non_sample_op in [
            ImageOpKind::Fetch,
            ImageOpKind::SparseFetch,
            ImageOpKind::Read,
            ImageOpKind::SparseRead,
            ImageOpKind::Write,
            ImageOpKind::Atomic,
            ImageOpKind::Query,
        ] {
            validate_sampler_and_view_parity(
                &sample_use(non_sample_op, false),
                None,
                Some(&cmp),
                None,
                &sink,
            );
        }

        let mut static_cache: HashMap<(u32, Vec<(u32, SamplerKey)>), CachedStaticSamplerSet> =
            HashMap::new();
        let cmp_desc = SamplerDesc {
            filter: 0x95,
            comparison_func: 4,
            ..fallback_sampler_desc()
        };
        let ord_desc = fallback_sampler_desc();
        let key_entries = vec![
            (0, SamplerKey::from_desc(&ord_desc)),
            (1, SamplerKey::from_desc(&cmp_desc)),
        ];
        for (stage_raw, set_handle) in [
            (vk::ShaderStageFlags::FRAGMENT.as_raw(), vk::DescriptorSet::null()),
            (vk::ShaderStageFlags::VERTEX.as_raw(), vk::DescriptorSet::from_raw(0x55)),
        ] {
            let cache_key = (stage_raw, key_entries.clone());
            let obs_slice: Arc<[(u32, ObservedSamplerInfo)]> = Arc::from(vec![
                (0, requested_sampler_info(&ord_desc)),
                (1, requested_sampler_info(&cmp_desc)),
            ]);
            static_cache.insert(
                cache_key.clone(),
                CachedStaticSamplerSet {
                    set: StaticSamplerSet {
                        layout: vk::DescriptorSetLayout::from_raw(u64::from(stage_raw) + 1),
                        set: set_handle,
                    },
                    observed: Some(obs_slice),
                },
            );
            let hit = static_cache.get(&cache_key).expect("static cache hit");
            let map = hit.observed.as_ref().expect("observed retained on hit");
            let s0 = map.iter().find(|&&(r, _)| r == 0).map(|&(_, i)| i).unwrap();
            let s1 = map.iter().find(|&&(r, _)| r == 1).map(|&(_, i)| i).unwrap();
            validate_sampler_and_view_parity(&sample_use(ImageOpKind::SampleImplicit, false), None, Some(&s0), None, &sink);
            validate_sampler_and_view_parity(&sample_use(ImageOpKind::SampleDrefImplicit, true), None, Some(&s1), None, &sink);
        }

        let mut sampler_cache: HashMap<SamplerKey, CachedSampler> = HashMap::new();
        let skey = SamplerKey::from_desc(&cmp_desc);
        let winner_info = ObservedSamplerInfo { mip_lod_bias: 0.25, ..cmp };
        let loser_info = ObservedSamplerInfo { mip_lod_bias: 0.75, ..cmp };
        let mut destroyed = Vec::new();
        let first = resolve_cached_sampler_race(
            &mut sampler_cache,
            skey,
            CachedSampler {
                handle: vk::Sampler::from_raw(100),
                observed: Some(winner_info),
            },
            |h| destroyed.push(h),
        );
        let second = resolve_cached_sampler_race(
            &mut sampler_cache,
            skey,
            CachedSampler {
                handle: vk::Sampler::from_raw(200),
                observed: Some(loser_info),
            },
            |h| destroyed.push(h),
        );
        assert_eq!(destroyed, vec![vk::Sampler::from_raw(200)]);
        assert_eq!(first.handle, vk::Sampler::from_raw(100));
        assert_eq!(second.handle, vk::Sampler::from_raw(100));
        assert_eq!(second.observed, Some(winner_info));
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleDrefExplicit, true),
            None,
            second.observed.as_ref(),
            Some(&winner_info),
            &sink,
        );

        assert!(sink.witness(Validator::Sampler) >= 16);
        assert_eq!(sink.fault_count(Validator::Sampler), 0);
    }

    #[test]
    fn parity_sampler_injected_violations_emit_expected_fault_codes() {
        let cmp = sampler_info(true, vk::CompareOp::LESS_OR_EQUAL);
        let ord = sampler_info(false, vk::CompareOp::NEVER);

        let sink_dref_no_cmp = TestSink::new();
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleDrefImplicit, true),
            None,
            Some(&ord),
            None,
            &sink_dref_no_cmp,
        );
        assert_eq!(sink_dref_no_cmp.witness(Validator::Sampler), 1);
        assert_eq!(sink_dref_no_cmp.faults(Validator::Sampler)[0].0, "sampler_dref_requires_compare");

        let sink_ord_with_cmp = TestSink::new();
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            None,
            Some(&cmp),
            None,
            &sink_ord_with_cmp,
        );
        assert_eq!(sink_ord_with_cmp.witness(Validator::Sampler), 1);
        assert_eq!(sink_ord_with_cmp.faults(Validator::Sampler)[0].0, "sampler_non_dref_forbids_compare");

        let sink_cmp_op = TestSink::new();
        let req_greater = ObservedSamplerInfo {
            compare_op: vk::CompareOp::GREATER,
            ..cmp
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleDrefExplicit, true),
            None,
            Some(&cmp),
            Some(&req_greater),
            &sink_cmp_op,
        );
        assert_eq!(sink_cmp_op.witness(Validator::Sampler), 1);
        assert_eq!(sink_cmp_op.faults(Validator::Sampler)[0].0, "sampler_compare_op_mismatch");

        let sink_lod = TestSink::new();
        let bad_lod = ObservedSamplerInfo {
            min_lod: 5.0,
            max_lod: 2.0,
            ..ord
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            None,
            Some(&bad_lod),
            Some(&bad_lod),
            &sink_lod,
        );
        assert_eq!(sink_lod.witness(Validator::Sampler), 1);
        assert_eq!(sink_lod.faults(Validator::Sampler)[0].0, "sampler_invalid_lod_range");

        let sink_srgb = TestSink::new();
        let lost_srgb = EffectiveImageViewInfo {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            requested_srgb: true,
            ..view_info(vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            Some(&lost_srgb),
            Some(&ord),
            None,
            &sink_srgb,
        );
        assert_eq!(sink_srgb.witness(Validator::Sampler), 1);
        assert_eq!(sink_srgb.faults(Validator::Sampler)[0].0, "sampler_view_srgb_mismatch");

        let sink_swz = TestSink::new();
        let bad_a8_swz = EffectiveImageViewInfo {
            vk_format: vk::Format::R8_UNORM,
            swizzle: vk::ComponentMapping::default(),
            requested_dxgi: Some(DxgiFormat::A8_UNORM),
            requested_swizzle: Some(vk::ComponentMapping::default()),
            requested_srgb: false,
            ..view_info(vk::Format::R8_UNORM, vk::ImageAspectFlags::COLOR)
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            Some(&bad_a8_swz),
            Some(&ord),
            None,
            &sink_swz,
        );
        assert_eq!(sink_swz.witness(Validator::Sampler), 1);
        assert_eq!(sink_swz.faults(Validator::Sampler)[0].0, "sampler_view_swizzle_mismatch");

        let sink_mip = TestSink::new();
        let wrong_mip = EffectiveImageViewInfo {
            base_mip: 0,
            level_count: 4,
            requested_mip_range: Some((1, 3)),
            ..view_info(vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            Some(&wrong_mip),
            Some(&ord),
            None,
            &sink_mip,
        );
        assert_eq!(sink_mip.witness(Validator::Sampler), 1);
        assert_eq!(sink_mip.faults(Validator::Sampler)[0].0, "sampler_view_mip_range_mismatch");

        let sink_zero_mip = TestSink::new();
        let zero_mip = EffectiveImageViewInfo {
            base_mip: 4,
            level_count: 0,
            requested_mip_range: Some((4, 0)),
            ..view_info(vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            Some(&zero_mip),
            Some(&ord),
            None,
            &sink_zero_mip,
        );
        assert_eq!(sink_zero_mip.witness(Validator::Sampler), 1);
        assert_eq!(sink_zero_mip.faults(Validator::Sampler)[0].0, "sampler_view_mip_range_mismatch");

        let sink_stencil_swz = TestSink::new();
        let bad_stencil = EffectiveImageViewInfo {
            vk_format: vk::Format::D24_UNORM_S8_UINT,
            aspect: vk::ImageAspectFlags::STENCIL,
            swizzle: vk::ComponentMapping::default(),
            requested_swizzle: Some(vk::ComponentMapping::default()),
            requested_srgb: false,
            ..view_info(vk::Format::D24_UNORM_S8_UINT, vk::ImageAspectFlags::STENCIL)
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::Fetch, false),
            Some(&bad_stencil),
            None,
            None,
            &sink_stencil_swz,
        );
        assert_eq!(sink_stencil_swz.witness(Validator::Sampler), 1);
        assert_eq!(sink_stencil_swz.faults(Validator::Sampler)[0].0, "sampler_view_swizzle_mismatch");

        let sink_filter_bias = TestSink::new();
        let req_nearest_bias = ObservedSamplerInfo {
            mag_filter: vk::Filter::NEAREST,
            mip_lod_bias: -1.0,
            ..ord
        };
        validate_sampler_and_view_parity(
            &sample_use(ImageOpKind::SampleImplicit, false),
            None,
            Some(&ord),
            Some(&req_nearest_bias),
            &sink_filter_bias,
        );
        assert_eq!(sink_filter_bias.witness(Validator::Sampler), 1);
        let codes: Vec<&str> = sink_filter_bias
            .faults(Validator::Sampler)
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        assert!(codes.contains(&"sampler_filter_mismatch"));
        assert!(codes.contains(&"sampler_mip_lod_bias_mismatch"));
    }

    #[test]
    fn parity_sampler_multithreaded_creator_race_returns_winner_info() {
        let cache = RwLock::new(HashMap::<SamplerKey, CachedSampler>::new());
        let destroyed = Mutex::new(Vec::<vk::Sampler>::new());
        let key = SamplerKey::from_desc(&fallback_sampler_desc());
        let start = std::sync::Barrier::new(4);
        let results: Mutex<Vec<CachedSampler>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for tid in 1u64..=4 {
                let cache = &cache;
                let destroyed = &destroyed;
                let start = &start;
                let results = &results;
                scope.spawn(move || {
                    let candidate = CachedSampler {
                        handle: vk::Sampler::from_raw(tid * 10),
                        observed: Some(ObservedSamplerInfo {
                            mip_lod_bias: tid as f32 * 0.125,
                            ..sampler_info(false, vk::CompareOp::NEVER)
                        }),
                    };
                    start.wait();
                    let mut guard = cache.write().unwrap();
                    let won = resolve_cached_sampler_race(&mut guard, key, candidate, |loser| {
                        destroyed.lock().unwrap().push(loser);
                    });
                    drop(guard);
                    results.lock().unwrap().push(won);
                });
            }
        });
        let got = results.into_inner().unwrap();
        let destroyed = destroyed.into_inner().unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(destroyed.len(), 3);
        let winner = got[0];
        assert!(got.iter().all(|c| c.handle == winner.handle && c.observed == winner.observed));
        assert!(!destroyed.contains(&winner.handle));
    }
}
