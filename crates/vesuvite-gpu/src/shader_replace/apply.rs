#[allow(unused_imports)]
use super::records_decl::fnv1;
use super::*;

pub(crate) fn formatless_requirements(bytes: &[u8]) -> Result<(bool, bool), &'static str> {
    let reqs = spirv_cap_requirements(bytes)?;
    Ok((reqs.storage_read, reqs.storage_write))
}

#[cfg(test)]
pub(crate) fn check_formatless_caps(
    bytes: &[u8],
    caps: Option<vesuvite_gpu_abi::DeviceCapabilities>,
) -> Result<(), &'static str> {
    let reqs = spirv_cap_requirements(bytes)?;
    check_formatless_reqs(reqs, caps)
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface. The file's path when it did.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<&'static [u8]> {
    let base = entry(hash, stage)?;
    let policy = SelectionPolicy::live();
    let refused = pf_binding_refused_snapshot();
    apply_entry_with_policy_and_refusals(hash, stage, base, host, policy, &refused, || {
        record_pf_binding_refusal(hash, stage);
    })
}

fn merge_interface_samplers(host: &mut HostShader, interface: Option<&Interface>) {
    let Some(interface) = interface else {
        return;
    };
    for (slot, &(words, compare)) in interface.samplers.iter().enumerate() {
        if slot < host.static_samplers.len() {
            continue;
        }
        while host.samplers.len() < slot {
            host.samplers.push([0; 4]);
        }
        if slot == host.samplers.len() {
            host.samplers.push(words);
        }
        host.static_samplers.push(build_static_sampler(words, compare));
    }
}

#[cfg(test)]
pub(super) fn apply_file<'a>(hash: &str, stage: &str, file: &'a File, host: &mut HostShader) -> Option<&'a [u8]> {
    let caps = crate::backend::backend().map(|b| b.capabilities());
    apply_file_with_caps(hash, stage, file, host, caps)
}

#[cfg(test)]
pub(super) fn apply_file_with_caps<'a>(
    hash: &str,
    stage: &str,
    file: &'a File,
    host: &mut HostShader,
    caps: Option<vesuvite_gpu_abi::DeviceCapabilities>,
) -> Option<&'a [u8]> {
    apply_file_with_policy(hash, stage, file, host, SelectionPolicy::for_caps(caps))
}

#[cfg(test)]
pub(super) fn apply_file_with_policy<'a>(
    hash: &str,
    stage: &str,
    file: &'a File,
    host: &mut HostShader,
    policy: SelectionPolicy,
) -> Option<&'a [u8]> {
    let empty_refused = HashSet::new();
    apply_entry_with_policy_and_refusals(hash, stage, file, host, policy, &empty_refused, || {})
}

pub(super) fn apply_entry_with_policy_and_refusals<'a>(
    hash: &str,
    stage: &str,
    base: &'a File,
    host: &mut HostShader,
    policy: SelectionPolicy,
    pf_refused: &HashSet<(ReplacementHash, &'static str)>,
    on_pf_binding_refused: impl FnOnce(),
) -> Option<&'a [u8]> {
    let entry_key = STAGES
        .iter()
        .find(|s| s.0 == stage)
        .and_then(|s| ReplacementHash::parse(hash).map(|h| (h, s.0)));
    let plan = select_variant_with_refusals(entry_key, base, policy, pf_refused);
    match plan {
        VariantPlan::PositionFetch { pf, pool } => {
            if let Some(bytes) = try_admit_file(hash, stage, pf, host, policy.caps, true, true) {
                return Some(bytes);
            }
            on_pf_binding_refused();
            try_admit_file(hash, stage, pool, host, policy.caps, false, false)
        }
        VariantPlan::Standard { file, pf_refused } => {
            if let Some(refused) = pf_refused
                && refused.fresh
            {
                REFUSED.fetch_add(1, Relaxed);
                tracing::warn!(
                    hash,
                    stage,
                    file = %refused.file.path.display(),
                    reason = refused.reason,
                    "rt-position-fetch shader replacement refused: {}; falling back to pool-backed replacement",
                    refused.reason
                );
            }
            try_admit_file(hash, stage, file, host, policy.caps, false, false)
        }
    }
}

fn try_admit_file<'a>(
    hash: &str,
    stage: &str,
    file: &'a File,
    host: &mut HostShader,
    caps: Option<vesuvite_gpu_abi::DeviceCapabilities>,
    omit_position_pool_slots: bool,
    fallback_to_pool: bool,
) -> Option<&'a [u8]> {
    let fallback_msg = if fallback_to_pool {
        "falling back to pool-backed replacement"
    } else {
        "the translation is used"
    };
    if let Err(reason) = check_replacement_caps(&file.bytes, caps) {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            reason,
            "shader replacement refused: {reason}; {fallback_msg}"
        );
        return None;
    }
    let bound = bind_user_data(&host.user_data, file.interface.as_ref(), &file.user_reads).and_then(|user_data| {
        let mut pinned = host.clone();
        pinned.user_data = user_data;
        with_views(&pinned, &file.views, omit_position_pool_slots)
    });
    let mut with = match bound {
        Ok(with) => with,
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; {fallback_msg}"
            );
            return None;
        }
    };
    merge_interface_samplers(&mut with, file.interface.as_ref());
    let missing: Vec<u32> = file
        .required_static_samplers
        .iter()
        .copied()
        .filter(|&binding| (binding as usize) >= with.static_samplers.len())
        .collect();
    if !missing.is_empty() {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            ?missing,
            host_static_samplers = with.static_samplers.len(),
            "shader replacement refused: required static sampler bindings are missing from host interface; {fallback_msg}"
        );
        return None;
    }
    *host = with;
    // Replacement code defines its own views without unsigned half-view twins.
    host.half_views.clear();
    host.half_accesses = 0;
    // Replacement code takes every table entry as a view slot alone.
    host.slot_views = host
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Table)
        .map(|u| (u.slot, vesuvite_shader::emit::EVERY_ENTRY))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    // (nor are the translation's meetings its)
    host.lds_meetings = [0; 2];
    REPLACED.fetch_add(1, Relaxed);
    tracing::info!(
        hash,
        stage,
        file = %file.path.display(),
        size = file.bytes.len(),
        blake3 = %&blake3::hash(&file.bytes).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(&file.bytes)),
        structure_views = %views_text(&file.views, omit_position_pool_slots),
        heap_structures = file.heap,
        positions = if !reads_positions(file) {
            "not read"
        } else if omit_position_pool_slots {
            "position-fetch"
        } else {
            "read"
        },
        interface = %interface(host),
        "shader replaced"
    );
    Some(file.bytes.as_slice())
}

#[cfg_attr(test, allow(dead_code))]
pub(crate) fn has_candidate(hash: &str, stage: &str) -> bool {
    FOLDER.get().is_some_and(|r| r.is_ok()) && entry(hash, stage).is_some()
}

pub(crate) fn stage_exec_model(stage: &str) -> Option<u32> {
    use vesuvite_gpu_abi::parity::spv::exec_model;
    match stage {
        "vertex" => Some(exec_model::VERTEX),
        "pixel" => Some(exec_model::FRAGMENT),
        "compute" => Some(exec_model::GL_COMPUTE),
        "mesh" => Some(exec_model::MESH_EXT),
        _ => None,
    }
}

fn hw_stage_exec_model(stage: HwStage) -> Option<u32> {
    use vesuvite_gpu_abi::parity::spv::exec_model;
    match stage {
        HwStage::Vs => Some(exec_model::VERTEX),
        HwStage::Ps => Some(exec_model::FRAGMENT),
        HwStage::Cs => Some(exec_model::GL_COMPUTE),
        HwStage::Ms => Some(exec_model::MESH_EXT),
        _ => None,
    }
}

fn expected_sampler_set(execution_model: u32) -> u32 {
    if execution_model == vesuvite_gpu_abi::parity::spv::exec_model::FRAGMENT {
        vesuvite_gpu_abi::layout::SET_SAMPLERS_PS
    } else {
        vesuvite_gpu_abi::layout::SET_SAMPLERS_STAGE0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DescClass {
    SampledImage,
    StorageImage,
    UniformTexel,
    StorageTexel,
    UniformBuffer,
    StorageBuffer,
    Sampler,
    AccelerationStructure,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DescSummary {
    set: u32,
    binding: u32,
    class: DescClass,
    runtime_array: bool,
    array_len: Option<u32>,
    image: Option<vesuvite_gpu_abi::parity::ImageDecl>,
}

fn summarize_descriptor(v: &vesuvite_gpu_abi::parity::InterfaceVariable) -> Option<DescSummary> {
    use vesuvite_gpu_abi::parity::{ImageDecl, InterfaceType, spv};
    let set = v.decorations.descriptor_set?;
    let binding = v.decorations.binding?;
    let mut runtime_array = false;
    let mut array_len: Option<u32> = None;
    let mut cur = &v.ty;
    while let InterfaceType::Array { elem, len, .. } = cur {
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
    let (class, image) = match cur {
        InterfaceType::Image(info) | InterfaceType::SampledImage(info) => {
            let class = match (info.dim, info.sampled) {
                (spv::dim::BUFFER, 1) => DescClass::UniformTexel,
                (spv::dim::BUFFER, 2) => DescClass::StorageTexel,
                (_, 1) => DescClass::SampledImage,
                (_, 2) => DescClass::StorageImage,
                _ => DescClass::Other,
            };
            let decl = info.numeric.map(|numeric| ImageDecl {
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
            });
            (class, decl)
        }
        InterfaceType::Sampler => (DescClass::Sampler, None),
        InterfaceType::AccelerationStructure => (DescClass::AccelerationStructure, None),
        InterfaceType::Struct { .. } if v.storage_class == spv::storage::STORAGE_BUFFER => {
            (DescClass::StorageBuffer, None)
        }
        InterfaceType::Struct { .. } if v.storage_class == spv::storage::UNIFORM => {
            (DescClass::UniformBuffer, None)
        }
        _ => (DescClass::Other, None),
    };
    Some(DescSummary {
        set,
        binding,
        class,
        runtime_array,
        array_len,
        image,
    })
}

fn desc_compatible(base: DescSummary, repl: DescSummary) -> bool {
    if base.class != repl.class
        || base.runtime_array != repl.runtime_array
        || base.array_len != repl.array_len
    {
        return false;
    }
    match (base.image, repl.image) {
        (Some(bi), Some(ri)) => {
            bi.dim == ri.dim
                && bi.arrayed == ri.arrayed
                && bi.multisampled == ri.multisampled
                && bi.sampled == ri.sampled
                && bi.numeric == ri.numeric
        }
        (None, None) => true,
        _ => false,
    }
}

fn desc_similarity(base: DescSummary, repl: DescSummary) -> u32 {
    let mut score = u32::from(base.class == repl.class) * 4
        + u32::from(base.runtime_array == repl.runtime_array);
    if let (Some(bi), Some(ri)) = (base.image, repl.image) {
        score += 8
            + u32::from(bi.sampled == ri.sampled) * 2
            + u32::from(bi.dim == ri.dim) * 2
            + u32::from(bi.arrayed == ri.arrayed)
            + u32::from(bi.multisampled == ri.multisampled)
            + u32::from(bi.numeric == ri.numeric);
    }
    score
}

fn compare_descriptors(
    base: &vesuvite_gpu_abi::parity::ProgramInterface,
    repl: &vesuvite_gpu_abi::parity::ProgramInterface,
    execution_model: u32,
    replacement_host: &HostShader,
    shader_hash: u64,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    use vesuvite_gpu_abi::layout;
    use vesuvite_gpu_abi::parity::Validator;
    let mut base_by_sb: HashMap<(u32, u32), Vec<DescSummary>> = HashMap::new();
    for v in base.descriptors() {
        if let Some(d) = summarize_descriptor(v) {
            base_by_sb.entry((d.set, d.binding)).or_default().push(d);
        }
    }
    let sampler_set = expected_sampler_set(execution_model);
    for v in repl.descriptors() {
        let Some(r) = summarize_descriptor(v) else {
            sink.record_fault(
                Validator::Replacement,
                "replace_descriptor_undeclared",
                &format!("hash={shader_hash:016x} var={} missing set/binding decoration", v.id),
            );
            continue;
        };
        let Some(candidates) = base_by_sb.get(&(r.set, r.binding)) else {
            let allowed_tlas = r.set == layout::SET_BINDLESS
                && r.binding == layout::BIND_TLAS
                && r.class == DescClass::AccelerationStructure
                && r.runtime_array;
            let allowed_sampler = r.set == sampler_set
                && r.class == DescClass::Sampler
                && !r.runtime_array
                && (r.binding as usize) < replacement_host.static_samplers.len();
            if !allowed_tlas && !allowed_sampler {
                let code = if r.set == layout::SET_SAMPLERS_STAGE0 || r.set == layout::SET_SAMPLERS_PS {
                    "replace_static_sampler_mismatch"
                } else {
                    "replace_descriptor_undeclared"
                };
                sink.record_fault(
                    Validator::Replacement,
                    code,
                    &format!("hash={shader_hash:016x} set={} binding={} repl={r:?}", r.set, r.binding),
                );
            }
            continue;
        };
        if candidates.iter().any(|&b| desc_compatible(b, r)) {
            continue;
        }
        let best = *candidates
            .iter()
            .max_by_key(|&&b| desc_similarity(b, r))
            .expect("non-empty candidate list");
        let code = match (best.image, r.image) {
            (Some(bi), Some(ri)) => {
                if ri.sampled != bi.sampled {
                    "replace_view_sampled_mismatch"
                } else if ri.dim != bi.dim {
                    "replace_view_dim_mismatch"
                } else if ri.arrayed != bi.arrayed {
                    "replace_view_array_mismatch"
                } else if ri.multisampled != bi.multisampled {
                    "replace_view_multisampled_mismatch"
                } else if ri.numeric != bi.numeric {
                    "replace_view_numeric_mismatch"
                } else {
                    "replace_view_array_mismatch"
                }
            }
            _ if r.class != best.class => "replace_descriptor_class_mismatch",
            _ => "replace_view_array_mismatch",
        };
        sink.record_fault(
            Validator::Replacement,
            code,
            &format!(
                "hash={shader_hash:016x} set={} binding={} baseline={best:?} replacement={r:?}",
                r.set, r.binding
            ),
        );
    }
}

fn is_raw_u32_push_slab(pc: &vesuvite_gpu_abi::parity::PushBlockLayout) -> bool {
    use vesuvite_gpu_abi::parity::InterfaceType;
    if pc.members.len() != 1 || pc.members[0].offset != 0 {
        return false;
    }
    matches!(
        &pc.members[0].ty,
        InterfaceType::Array { elem, len: Some(_), stride: Some(4) }
            if matches!(elem.as_ref(), InterfaceType::Int { width: 32, signed: false })
    )
}

fn canonical_dxc_push_ok(
    pc: &vesuvite_gpu_abi::parity::PushBlockLayout,
    execution_model: u32,
    max_bytes: u32,
) -> bool {
    use vesuvite_gpu_abi::parity::spv::exec_model;
    let Some(total) = pc.total_size else {
        return false;
    };
    if total > max_bytes {
        return false;
    }
    let (header_count, ud_base, ud_end) = match execution_model {
        exec_model::GL_COMPUTE => (2u32, 16u32, max_bytes),
        exec_model::FRAGMENT => (4u32, 80u32, max_bytes),
        exec_model::VERTEX | exec_model::MESH_EXT => (4u32, 32u32, 80u32.min(max_bytes)),
        _ => return false,
    };
    let mut header_seen = 0u32;
    for m in &pc.members {
        let Some(sz) = m.size else {
            return false;
        };
        let Some(end) = m.offset.checked_add(sz) else {
            return false;
        };
        if end > total {
            return false;
        }
        if m.member_path.len() == 1 {
            let idx = m.member_path[0];
            if idx < header_count {
                if m.offset != idx * 8 || sz != 8 {
                    return false;
                }
                header_seen += 1;
            } else if m.offset < ud_base || end > ud_end {
                return false;
            }
        }
    }
    header_seen == header_count
}

fn push_blocks_equal(
    base: &vesuvite_gpu_abi::parity::PushBlockLayout,
    repl: &vesuvite_gpu_abi::parity::PushBlockLayout,
) -> bool {
    base.total_size == repl.total_size
        && base.members.len() == repl.members.len()
        && base.members.iter().zip(&repl.members).all(|(b, r)| {
            b.member_path == r.member_path
                && b.offset == r.offset
                && b.size == r.size
                && b.array_stride == r.array_stride
                && b.matrix_stride == r.matrix_stride
                && b.row_major == r.row_major
                && b.col_major == r.col_major
        })
}

fn compare_push_layouts(
    base: &vesuvite_gpu_abi::parity::ProgramInterface,
    repl: &vesuvite_gpu_abi::parity::ProgramInterface,
    execution_model: u32,
    replacement_host: &HostShader,
    shader_hash: u64,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    use vesuvite_gpu_abi::layout::PUSH_CONSTANTS_SIZE;
    use vesuvite_gpu_abi::parity::Validator;
    let Some(r_pc) = repl.push_constant() else {
        return;
    };
    let ok = match base.push_constant() {
        None => {
            replacement_host.root_srvs.iter().any(|&s| is_rtas_slot(s))
                && canonical_dxc_push_ok(r_pc, execution_model, PUSH_CONSTANTS_SIZE)
        }
        Some(b_pc) if is_raw_u32_push_slab(b_pc) => {
            let max_bytes = b_pc.total_size.unwrap_or(PUSH_CONSTANTS_SIZE);
            if is_raw_u32_push_slab(r_pc) {
                r_pc.total_size.is_some_and(|sz| sz <= max_bytes)
                    && r_pc.members.first().is_some_and(|m| m.offset == 0)
            } else {
                canonical_dxc_push_ok(r_pc, execution_model, max_bytes)
            }
        }
        Some(b_pc) => push_blocks_equal(b_pc, r_pc),
    };
    if !ok {
        sink.record_fault(
            Validator::Replacement,
            "replace_push_layout_mismatch",
            &format!(
                "hash={shader_hash:016x} model={execution_model} base_size={:?} repl_size={:?} base_members={} repl_members={}",
                base.push_constant().and_then(|p| p.total_size),
                r_pc.total_size,
                base.push_constant().map_or(0, |p| p.members.len()),
                r_pc.members.len(),
            ),
        );
    }
}

fn compare_host_interface(
    baseline_host: Option<&HostShader>,
    replacement_host: &HostShader,
    repl: &vesuvite_gpu_abi::parity::ProgramInterface,
    execution_model: u32,
    shader_hash: u64,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    use vesuvite_gpu_abi::parity::Validator;
    let sampler_set = expected_sampler_set(execution_model);
    for v in repl.descriptors() {
        if v.decorations.descriptor_set == Some(sampler_set)
            && let Some(binding) = v.decorations.binding
            && (binding as usize) >= replacement_host.static_samplers.len()
        {
            sink.record_fault(
                Validator::Replacement,
                "replace_static_sampler_mismatch",
                &format!(
                    "hash={shader_hash:016x} sampler binding={binding} out of host range {}",
                    replacement_host.static_samplers.len()
                ),
            );
        }
    }
    let Some(bh) = baseline_host else {
        return;
    };
    if bh.stage != replacement_host.stage {
        sink.record_fault(
            Validator::Replacement,
            "replace_exec_model_mismatch",
            &format!(
                "hash={shader_hash:016x} baseline_stage={:?} replacement_stage={:?}",
                bh.stage, replacement_host.stage
            ),
        );
    }
    // Host words are the replacement's own (its `.interface`), not the translation's.
    let console = |h: &HostShader| {
        let mut c: Vec<UserData> = h.user_data.iter().copied().filter(|u| !is_host_word(u.root)).collect();
        c.sort_by_key(|u| u.index);
        c
    };
    let ud_ok = console(bh) == console(replacement_host);
    let cbv_ok = bh.root_cbvs.iter().all(|s| replacement_host.root_cbvs.contains(s))
        && replacement_host.root_cbvs.iter().all(|s| bh.root_cbvs.contains(s));
    let srv_ok = bh.root_srvs.iter().all(|s| replacement_host.root_srvs.contains(s))
        && replacement_host
            .root_srvs
            .iter()
            .all(|&s| bh.root_srvs.contains(&s) || is_rtas_slot(s));
    let uav_ok = bh.root_uavs.iter().all(|s| replacement_host.root_uavs.contains(s))
        && replacement_host.root_uavs.iter().all(|&s| {
            bh.root_uavs.contains(&s)
                || (crate::rt::SLOT_INSTANCES..crate::rt::SLOT_INSTANCES + RTAS_VIEWS).contains(&s)
                || s == crate::rt::SLOT_POOL
                || s == SLOT_RT_COUNTS
        });
    if !(ud_ok && cbv_ok && srv_ok && uav_ok) {
        sink.record_fault(
            Validator::Replacement,
            "replace_host_interface_mismatch",
            &format!(
                "hash={shader_hash:016x} ud_ok={ud_ok} cbv_ok={cbv_ok} srv_ok={srv_ok} uav_ok={uav_ok}"
            ),
        );
    }
    if replacement_host.static_samplers.len() < bh.static_samplers.len()
        || replacement_host.static_samplers[..bh.static_samplers.len()] != bh.static_samplers[..]
    {
        sink.record_fault(
            Validator::Replacement,
            "replace_static_sampler_mismatch",
            &format!(
                "hash={shader_hash:016x} baseline_samplers={} replacement_samplers={}",
                bh.static_samplers.len(),
                replacement_host.static_samplers.len()
            ),
        );
    }
}

pub(crate) fn validate_replacement_vs_translation(
    baseline_spirv: Option<&[u8]>,
    replacement_spirv: &[u8],
    execution_model: u32,
    baseline_host: Option<&HostShader>,
    replacement_host: &HostShader,
    shader_hash: u64,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    use vesuvite_gpu_abi::parity::{IncompleteReason, SpirvReflectError, Validator, reflect_spirv_bytes};
    let repl = match reflect_spirv_bytes(replacement_spirv, execution_model, None) {
        Ok(iface) => iface,
        Err(SpirvReflectError::EntryPointNotFound { .. }) => {
            sink.record_fault(
                Validator::Replacement,
                "replace_exec_model_mismatch",
                &format!("hash={shader_hash:016x} model={execution_model} entry point not found"),
            );
            return;
        }
        Err(err) => {
            sink.record_fault(
                Validator::Replacement,
                "replace_spirv_malformed",
                &format!("hash={shader_hash:016x} model={execution_model} err={err}"),
            );
            return;
        }
    };
    if hw_stage_exec_model(replacement_host.stage) != Some(execution_model) {
        sink.record_fault(
            Validator::Replacement,
            "replace_exec_model_mismatch",
            &format!(
                "hash={shader_hash:016x} host_stage={:?} model={execution_model}",
                replacement_host.stage
            ),
        );
    }
    let Some(base_bytes) = baseline_spirv else {
        compare_host_interface(None, replacement_host, &repl, execution_model, shader_hash, sink);
        sink.record_incomplete(
            Validator::Replacement,
            IncompleteReason::StandaloneReplacement,
            &format!("hash={shader_hash:016x} model={execution_model} standalone replacement without baseline"),
        );
        return;
    };
    let base = match reflect_spirv_bytes(base_bytes, execution_model, None) {
        Ok(iface) => iface,
        Err(err) => {
            sink.record_incomplete(
                Validator::Replacement,
                IncompleteReason::MalformedSpirv,
                &format!("hash={shader_hash:016x} model={execution_model} baseline reflect err={err}"),
            );
            return;
        }
    };
    sink.record_witness(Validator::Replacement);
    compare_descriptors(&base, &repl, execution_model, replacement_host, shader_hash, sink);
    compare_push_layouts(&base, &repl, execution_model, replacement_host, shader_hash, sink);
    compare_host_interface(baseline_host, replacement_host, &repl, execution_model, shader_hash, sink);
}

#[cfg(test)]
pub(crate) fn validate_replacement_if_enabled<F>(
    enabled: bool,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    gather: F,
) where
    F: FnOnce() -> (Option<Vec<u8>>, Vec<u8>, u32, Option<HostShader>, HostShader, u64),
{
    if !enabled {
        return;
    }
    let (base_spv, repl_spv, model, base_host, repl_host, hash) = gather();
    validate_replacement_vs_translation(
        base_spv.as_deref(),
        &repl_spv,
        model,
        base_host.as_ref(),
        &repl_host,
        hash,
        sink,
    );
}

#[cfg(test)]
mod parity_replacement_tests {
    use super::*;
    use vesuvite_gpu_abi::parity::{IncompleteReason, NumericClass, TestSink, Validator, spv};

    fn push_inst(out: &mut Vec<u32>, opcode: u16, ops: &[u32]) {
        let wc = (ops.len() + 1) as u32;
        out.push((wc << 16) | u32::from(opcode));
        out.extend_from_slice(ops);
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[derive(Clone, Copy)]
    struct TestImgSpec {
        set: u32,
        binding: u32,
        dim: u32,
        arrayed: bool,
        multisampled: bool,
        sampled: u32,
        numeric: NumericClass,
        runtime_array: bool,
    }

    #[derive(Clone, Copy)]
    enum TestPushSpec {
        None,
        RawU32Slab(u32),
        Structured { off0: u32, off1: u32 },
        CanonicalCs { off0: u32, off1: u32, ud_off: u32 },
    }

    fn build_test_spirv(
        model: u32,
        id_bias: u32,
        imgs: &[TestImgSpec],
        push: TestPushSpec,
        static_sampler_bindings: &[u32],
    ) -> Vec<u8> {
        let id = |n: u32| n + id_bias;
        let mut w = vec![spv::MAGIC, 0x0001_0600, 0, id(200), 0];
        push_inst(&mut w, 17, &[1]);
        push_inst(&mut w, 17, &[spv::cap::RUNTIME_DESCRIPTOR_ARRAY]);
        push_inst(&mut w, 14, &[0, 1]);
        let ep_name = u32::from_le_bytes(*b"main");
        push_inst(&mut w, 15, &[model, id(10), ep_name, 0]);
        for (i, spec) in imgs.iter().enumerate() {
            let var_id = id(40 + i as u32);
            push_inst(&mut w, 71, &[var_id, spv::dec::DESCRIPTOR_SET, spec.set]);
            push_inst(&mut w, 71, &[var_id, spv::dec::BINDING, spec.binding]);
        }
        let samp_set = expected_sampler_set(model);
        for (i, &binding) in static_sampler_bindings.iter().enumerate() {
            let var_id = id(80 + i as u32);
            push_inst(&mut w, 71, &[var_id, spv::dec::DESCRIPTOR_SET, samp_set]);
            push_inst(&mut w, 71, &[var_id, spv::dec::BINDING, binding]);
        }
        match push {
            TestPushSpec::None => {}
            TestPushSpec::RawU32Slab(_) => {
                push_inst(&mut w, 71, &[id(101), spv::dec::ARRAY_STRIDE, 4]);
                push_inst(&mut w, 71, &[id(102), spv::dec::BLOCK]);
                push_inst(&mut w, 72, &[id(102), 0, spv::dec::OFFSET, 0]);
            }
            TestPushSpec::Structured { off0, off1 } => {
                push_inst(&mut w, 71, &[id(102), spv::dec::BLOCK]);
                push_inst(&mut w, 72, &[id(102), 0, spv::dec::OFFSET, off0]);
                push_inst(&mut w, 72, &[id(102), 1, spv::dec::OFFSET, off1]);
            }
            TestPushSpec::CanonicalCs { off0, off1, ud_off } => {
                push_inst(&mut w, 71, &[id(102), spv::dec::BLOCK]);
                push_inst(&mut w, 72, &[id(102), 0, spv::dec::OFFSET, off0]);
                push_inst(&mut w, 72, &[id(102), 1, spv::dec::OFFSET, off1]);
                push_inst(&mut w, 72, &[id(102), 2, spv::dec::OFFSET, ud_off]);
            }
        }
        push_inst(&mut w, 19, &[id(1)]);
        push_inst(&mut w, 33, &[id(2), id(1)]);
        push_inst(&mut w, 22, &[id(3), 32]);
        push_inst(&mut w, 21, &[id(4), 32, 0]);
        push_inst(&mut w, 21, &[id(5), 32, 1]);
        push_inst(&mut w, 21, &[id(6), 64, 0]);
        push_inst(&mut w, 43, &[id(4), id(7), 4]);
        push_inst(&mut w, 26, &[id(8)]);
        push_inst(&mut w, 32, &[id(9), spv::storage::UNIFORM_CONSTANT, id(8)]);
        for (i, spec) in imgs.iter().enumerate() {
            let base_id = 30 + (i as u32) * 3;
            let sample_ty = match spec.numeric {
                NumericClass::Float => id(3),
                NumericClass::Uint => id(4),
                NumericClass::Sint => id(5),
            };
            let img_ty = id(base_id);
            let arr_ty = id(base_id + 1);
            let ptr_ty = id(base_id + 2);
            let var_id = id(40 + i as u32);
            push_inst(
                &mut w,
                25,
                &[
                    img_ty,
                    sample_ty,
                    spec.dim,
                    0,
                    u32::from(spec.arrayed),
                    u32::from(spec.multisampled),
                    spec.sampled,
                    0,
                ],
            );
            if spec.runtime_array {
                push_inst(&mut w, 29, &[arr_ty, img_ty]);
            } else {
                push_inst(&mut w, 28, &[arr_ty, img_ty, id(7)]);
            }
            push_inst(&mut w, 32, &[ptr_ty, spv::storage::UNIFORM_CONSTANT, arr_ty]);
            push_inst(&mut w, 59, &[ptr_ty, var_id, spv::storage::UNIFORM_CONSTANT]);
        }
        for i in 0..static_sampler_bindings.len() {
            push_inst(&mut w, 59, &[id(9), id(80 + i as u32), spv::storage::UNIFORM_CONSTANT]);
        }
        match push {
            TestPushSpec::None => {}
            TestPushSpec::RawU32Slab(dwords) => {
                push_inst(&mut w, 43, &[id(4), id(100), dwords]);
                push_inst(&mut w, 28, &[id(101), id(4), id(100)]);
                push_inst(&mut w, 30, &[id(102), id(101)]);
                push_inst(&mut w, 32, &[id(103), spv::storage::PUSH_CONSTANT, id(102)]);
                push_inst(&mut w, 59, &[id(103), id(104), spv::storage::PUSH_CONSTANT]);
            }
            TestPushSpec::Structured { .. } => {
                push_inst(&mut w, 30, &[id(102), id(6), id(4)]);
                push_inst(&mut w, 32, &[id(103), spv::storage::PUSH_CONSTANT, id(102)]);
                push_inst(&mut w, 59, &[id(103), id(104), spv::storage::PUSH_CONSTANT]);
            }
            TestPushSpec::CanonicalCs { .. } => {
                push_inst(&mut w, 30, &[id(102), id(6), id(6), id(4)]);
                push_inst(&mut w, 32, &[id(103), spv::storage::PUSH_CONSTANT, id(102)]);
                push_inst(&mut w, 59, &[id(103), id(104), spv::storage::PUSH_CONSTANT]);
            }
        }
        push_inst(&mut w, 54, &[id(1), id(10), 0, id(2)]);
        push_inst(&mut w, 248, &[id(11)]);
        push_inst(&mut w, 253, &[]);
        push_inst(&mut w, 56, &[]);
        words_to_bytes(&w)
    }

    fn base_host_shader(stage: HwStage) -> HostShader {
        HostShader {
            stage,
            user_data: vec![UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            }],
            samplers: vec![[1, 2, 3, 4]],
            static_samplers: vec![StaticSampler::from_words([1, 2, 3, 4])],
            root_cbvs: Vec::new(),
            root_srvs: vec![SLOT_TABLES],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    fn sample_img() -> TestImgSpec {
        TestImgSpec {
            set: 0,
            binding: 0,
            dim: spv::dim::DIM_2D,
            arrayed: false,
            multisampled: false,
            sampled: 1,
            numeric: NumericClass::Float,
            runtime_array: true,
        }
    }

    #[test]
    fn parity_replacement_disabled_gate_skips_work_and_records_zero() {
        let sink = TestSink::new();
        validate_replacement_if_enabled(false, &sink, || {
            panic!("disabled parity gate must not evaluate replacement gather closure");
        });
        assert_eq!(sink.witness(Validator::Replacement), 0);
        assert_eq!(sink.fault_count(Validator::Replacement), 0);
        assert_eq!(sink.incomplete_count(Validator::Replacement), 0);
    }

    #[test]
    fn parity_replacement_valid_equivalent_with_reordered_ids_is_clean() {
        let sink = TestSink::new();
        let host = base_host_shader(HwStage::Cs);
        let base_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            0,
            &[sample_img()],
            TestPushSpec::Structured { off0: 0, off1: 8 },
            &[0],
        );
        let repl_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            37,
            &[sample_img()],
            TestPushSpec::Structured { off0: 0, off1: 8 },
            &[0],
        );
        validate_replacement_vs_translation(
            Some(&base_spv),
            &repl_spv,
            spv::exec_model::GL_COMPUTE,
            Some(&host),
            &host,
            0x1122_3344_5566_7788,
            &sink,
        );
        assert_eq!(sink.witness(Validator::Replacement), 1);
        assert_eq!(sink.fault_count(Validator::Replacement), 0);
        assert_eq!(sink.incomplete_count(Validator::Replacement), 0);
    }

    #[test]
    fn parity_replacement_raw_slab_accepts_canonical_dxc_push_block() {
        let sink = TestSink::new();
        let host = base_host_shader(HwStage::Cs);
        let base_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            0,
            &[sample_img()],
            TestPushSpec::RawU32Slab(32),
            &[0],
        );
        let repl_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            19,
            &[sample_img()],
            TestPushSpec::CanonicalCs { off0: 0, off1: 8, ud_off: 16 },
            &[0],
        );
        validate_replacement_vs_translation(
            Some(&base_spv),
            &repl_spv,
            spv::exec_model::GL_COMPUTE,
            Some(&host),
            &host,
            0xabcd_ef01_2345_6789,
            &sink,
        );
        assert_eq!(sink.witness(Validator::Replacement), 1);
        assert_eq!(sink.fault_count(Validator::Replacement), 0);
    }

    #[test]
    fn parity_replacement_injected_image_mismatches_and_f70_fault() {
        let host = base_host_shader(HwStage::Cs);
        let base_img = sample_img();
        let base_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            0,
            &[base_img],
            TestPushSpec::Structured { off0: 0, off1: 8 },
            &[0],
        );
        let cases = [
            (
                "replace_view_dim_mismatch",
                TestImgSpec { dim: spv::dim::DIM_3D, ..base_img },
            ),
            (
                "replace_view_array_mismatch",
                TestImgSpec { arrayed: true, ..base_img },
            ),
            (
                "replace_view_array_mismatch",
                TestImgSpec { runtime_array: false, ..base_img },
            ),
            (
                "replace_view_sampled_mismatch",
                TestImgSpec { sampled: 2, ..base_img },
            ),
            (
                "replace_view_multisampled_mismatch",
                TestImgSpec { multisampled: true, ..base_img },
            ),
            (
                "replace_view_numeric_mismatch",
                TestImgSpec { numeric: NumericClass::Uint, ..base_img },
            ),
            (
                "replace_view_numeric_mismatch",
                TestImgSpec { numeric: NumericClass::Sint, ..base_img },
            ),
        ];
        for (expected_code, bad_img) in cases {
            let sink = TestSink::new();
            let repl_spv = build_test_spirv(
                spv::exec_model::GL_COMPUTE,
                11,
                &[bad_img],
                TestPushSpec::Structured { off0: 0, off1: 8 },
                &[0],
            );
            validate_replacement_vs_translation(
                Some(&base_spv),
                &repl_spv,
                spv::exec_model::GL_COMPUTE,
                Some(&host),
                &host,
                0xdead_beef_cafe_0001,
                &sink,
            );
            assert_eq!(sink.witness(Validator::Replacement), 1);
            let faults = sink.faults(Validator::Replacement);
            assert!(
                faults.iter().any(|(code, _)| *code == expected_code),
                "expected {expected_code}, got {faults:?}"
            );
        }
    }

    #[test]
    fn parity_replacement_push_member_offset_drift_faults() {
        let host = base_host_shader(HwStage::Cs);
        let base_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            0,
            &[sample_img()],
            TestPushSpec::Structured { off0: 0, off1: 8 },
            &[0],
        );
        let drifted_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            5,
            &[sample_img()],
            TestPushSpec::Structured { off0: 0, off1: 12 },
            &[0],
        );
        let sink = TestSink::new();
        validate_replacement_vs_translation(
            Some(&base_spv),
            &drifted_spv,
            spv::exec_model::GL_COMPUTE,
            Some(&host),
            &host,
            0x0000_0000_0000_00f0,
            &sink,
        );
        assert_eq!(sink.witness(Validator::Replacement), 1);
        let faults = sink.faults(Validator::Replacement);
        assert!(faults.iter().any(|(code, _)| *code == "replace_push_layout_mismatch"), "got {faults:?}");

        let slab_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            0,
            &[sample_img()],
            TestPushSpec::RawU32Slab(32),
            &[0],
        );
        let bad_dxc_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            7,
            &[sample_img()],
            TestPushSpec::CanonicalCs { off0: 0, off1: 12, ud_off: 20 },
            &[0],
        );
        let sink2 = TestSink::new();
        validate_replacement_vs_translation(
            Some(&slab_spv),
            &bad_dxc_spv,
            spv::exec_model::GL_COMPUTE,
            Some(&host),
            &host,
            0x0000_0000_0000_00f1,
            &sink2,
        );
        assert!(sink2.faults(Validator::Replacement).iter().any(|(code, _)| *code == "replace_push_layout_mismatch"));
    }

    #[test]
    fn parity_replacement_standalone_records_incomplete_and_malformed_faults() {
        let host = base_host_shader(HwStage::Cs);
        let valid_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            0,
            &[sample_img()],
            TestPushSpec::CanonicalCs { off0: 0, off1: 8, ud_off: 16 },
            &[0],
        );
        let sink_ok = TestSink::new();
        validate_replacement_vs_translation(
            None,
            &valid_spv,
            spv::exec_model::GL_COMPUTE,
            None,
            &host,
            0x0102_0304_0506_0708,
            &sink_ok,
        );
        assert_eq!(sink_ok.witness(Validator::Replacement), 0);
        assert_eq!(sink_ok.fault_count(Validator::Replacement), 0);
        let incompletes = sink_ok.incompletes(Validator::Replacement);
        assert_eq!(incompletes.len(), 1);
        assert_eq!(incompletes[0].0, IncompleteReason::StandaloneReplacement);

        let sink_bad = TestSink::new();
        validate_replacement_vs_translation(
            None,
            &[0xde, 0xad, 0xbe, 0xef],
            spv::exec_model::GL_COMPUTE,
            None,
            &host,
            0x0102_0304_0506_0709,
            &sink_bad,
        );
        assert_eq!(sink_bad.witness(Validator::Replacement), 0);
        assert_eq!(sink_bad.incomplete_count(Validator::Replacement), 0);
        assert!(
            sink_bad
                .faults(Validator::Replacement)
                .iter()
                .any(|(code, _)| *code == "replace_spirv_malformed")
        );

        let mut bad_standalone_host = host.clone();
        bad_standalone_host.static_samplers.clear();
        let sink_bad_host = TestSink::new();
        validate_replacement_vs_translation(
            None,
            &valid_spv,
            spv::exec_model::GL_COMPUTE,
            None,
            &bad_standalone_host,
            0x0102_0304_0506_070a,
            &sink_bad_host,
        );
        assert!(
            sink_bad_host
                .faults(Validator::Replacement)
                .iter()
                .any(|(code, _)| *code == "replace_static_sampler_mismatch")
        );
        assert!(
            sink_bad_host
                .incompletes(Validator::Replacement)
                .iter()
                .any(|(r, _)| *r == IncompleteReason::StandaloneReplacement)
        );
    }

    #[test]
    fn parity_replacement_aliased_bindless_and_host_interface_checks() {
        let host = base_host_shader(HwStage::Cs);
        let img2d = sample_img();
        let img3d = TestImgSpec { dim: spv::dim::DIM_3D, ..img2d };
        let base_spv = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            0,
            &[img2d, img3d],
            TestPushSpec::RawU32Slab(32),
            &[0],
        );
        let repl_subset = build_test_spirv(
            spv::exec_model::GL_COMPUTE,
            17,
            &[img2d],
            TestPushSpec::CanonicalCs { off0: 0, off1: 8, ud_off: 16 },
            &[0],
        );
        let sink_ok = TestSink::new();
        validate_replacement_vs_translation(
            Some(&base_spv),
            &repl_subset,
            spv::exec_model::GL_COMPUTE,
            Some(&host),
            &host,
            0x2222_3333_4444_5555,
            &sink_ok,
        );
        assert_eq!(sink_ok.witness(Validator::Replacement), 1);
        assert_eq!(sink_ok.fault_count(Validator::Replacement), 0);

        let mut bad_host = host.clone();
        bad_host.root_srvs.push(7);
        bad_host.static_samplers[0].filter ^= 1;
        let sink_host = TestSink::new();
        validate_replacement_vs_translation(
            Some(&base_spv),
            &repl_subset,
            spv::exec_model::GL_COMPUTE,
            Some(&host),
            &bad_host,
            0x2222_3333_4444_5556,
            &sink_host,
        );
        let faults = sink_host.faults(Validator::Replacement);
        assert!(faults.iter().any(|(code, _)| *code == "replace_host_interface_mismatch"));
        assert!(faults.iter().any(|(code, _)| *code == "replace_static_sampler_mismatch"));

        let wrong_stage_spv = build_test_spirv(
            spv::exec_model::FRAGMENT,
            0,
            &[img2d],
            TestPushSpec::None,
            &[],
        );
        let sink_stage = TestSink::new();
        validate_replacement_vs_translation(
            Some(&base_spv),
            &wrong_stage_spv,
            spv::exec_model::GL_COMPUTE,
            Some(&host),
            &host,
            0x2222_3333_4444_5557,
            &sink_stage,
        );
        assert_eq!(stage_exec_model("vertex"), Some(spv::exec_model::VERTEX));
        assert_eq!(stage_exec_model("pixel"), Some(spv::exec_model::FRAGMENT));
        assert_eq!(stage_exec_model("compute"), Some(spv::exec_model::GL_COMPUTE));
        assert_eq!(stage_exec_model("mesh"), Some(spv::exec_model::MESH_EXT));
        assert_eq!(stage_exec_model("geometry"), None);
        assert!(
            sink_stage
                .faults(Validator::Replacement)
                .iter()
                .any(|(code, _)| *code == "replace_exec_model_mismatch")
        );
    }
}
