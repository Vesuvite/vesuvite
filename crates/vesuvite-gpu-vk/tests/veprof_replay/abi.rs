use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use ash::vk;
use vesuvite_gpu_abi::DxgiFormat;
use vesuvite_gpu_vk::resource::{
    dxgi_to_vk_format, texel_view_range, vk_format_texel_block_size,
};
use vesuvite_shader::{RootType, TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, TABLE_HEADER_TAG_MASK};
use vesuvite_shader::emit::{EVERY_ENTRY, USER_GROUP_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS};
use vesuvite_shader::emit_spirv::types::dim;
use vesuvite_shader::emit_spirv::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_IMAGE, HeapImageDims, INLINE_USER_DATA_CS,
    INLINE_USER_DATA_GFX, PC_OFF_CS_UD, PC_OFF_PS_UD, PC_OFF_STAGE0_UD, PUSH_CONSTANTS_SIZE,
    RootDescKind,
};
use vesuvite_perf_format::{ReadError, StringTable, ValidatedPipelineInputs};
use vesuvite_perf_format::v1::{
    BindingSourceKind, BoundResourceInput, PipelineInputSample, ResourceKind, ShaderStageKind,
    StageInputSnapshot,
};

use super::admit::{
    binding_is_required_for_diff, buffer_blob_base_va, captured_buffer_shift,
    check_diff_unsupported_and_truncation_with_strings, is_d24_depth_plane_view,
    is_known_null_table_unsupported, prove_buffer_shift, replay_texture_format, role_proto, sample_has_clean_resource_heap,
    sample_heap_layout, slot_allowed_for_heap, table_binding_is_required_for_mode,
    table_slot_allows_null_substitution, typed_buffer_vk_format,
};
use super::pipeline_state::{
    DRAW_INDEXED_INDIRECT_RECORD_BYTES, DRAW_INDIRECT_RECORD_BYTES, MESH_INDIRECT_RECORD_BYTES,
    captured_dynamic_state, image_block, indirect_effective_count, vertex_binding_stride,
};
use super::types::{
    AdmittedSample, AttachmentPlan, BUF_USAGE_BDA, BUF_USAGE_INDEX, BUF_USAGE_INDIRECT,
    BUF_USAGE_STORAGE, BUF_USAGE_STORAGE_TEXEL, BUF_USAGE_UNIFORM_TEXEL, BUF_USAGE_VERTEX,
    BufferSlice, BufferUploadPlan, DecodedGraphicsState, GuestProvenance, HeapSamplerSlot, ImageViewPlan,
    NullViewEvidence, ObservableOutputKind, ObservableOutputSpec, ProvenSlot, REPLAY_SAMPLER_HEAP_LEN,
    ReflectedImageAccess, ReplayDispatch, ReplayHeapLayout, ReplayMode, ReplayPlan,
    ResolvedVertexAttribute, RootTableBuildPlan, Set0Access, Set0SlotBinding, SplitPartPayload,
    SplitPartPlan, StageCombo, StageRole, TargetDeviceProfile, TexelViewSpec,
    TextureSubresourceUpload, TextureUploadPlan, TranslatedStageModule,
    TranslatedStageRequirements, TranslatedStageSet, ValidatedDispatch, ViewAddressPatch,
};

pub const SPLIT_PART_BYTES: usize = 12;
pub const DXGI_R32_TYPELESS: u32 = 39;
pub const DXGI_R32_UINT: u32 = 42;
pub const DXGI_R16_UINT: u32 = 57;
const INTEGER_DXGI: [u32; 21] = [
    3, 4, 7, 8, 12, 14, 17, 18, 25, 30, 32, 36, 38, 42, 43, 50, 52, 57, 59, 62, 64,
];

#[allow(dead_code)]
pub fn build_replay_plan(
    admitted: &AdmittedSample,
    translated: &TranslatedStageSet,
    inputs: &ValidatedPipelineInputs<'_>,
    profile: &TargetDeviceProfile,
) -> Result<ReplayPlan, String> {
    build_replay_plan_for_mode(admitted, translated, inputs, profile, ReplayMode::Acceptance)
}

pub fn build_replay_plan_for_mode(
    admitted: &AdmittedSample,
    translated: &TranslatedStageSet,
    inputs: &ValidatedPipelineInputs<'_>,
    profile: &TargetDeviceProfile,
    mode: ReplayMode,
) -> Result<ReplayPlan, String> {
    build_replay_plan_for_mode_with_strings(admitted, translated, inputs, profile, mode, None)
}

pub fn build_replay_plan_for_mode_with_strings(
    admitted: &AdmittedSample,
    translated: &TranslatedStageSet,
    inputs: &ValidatedPipelineInputs<'_>,
    profile: &TargetDeviceProfile,
    mode: ReplayMode,
    strings: Option<&StringTable>,
) -> Result<ReplayPlan, String> {
    let ordinal = admitted.candidate.capture_sample_ordinal;
    let sample = inputs.samples.get(ordinal).ok_or_else(|| {
        format!(
            "{}: capture {} has no pipeline input sample #{ordinal}",
            admitted.candidate.case_id, admitted.candidate.capture_tag
        )
    })?;
    build_replay_plan_for_sample_with_mode_and_strings(
        admitted,
        translated,
        sample,
        |sha| inputs.read_blob(sha),
        profile,
        mode,
        strings,
    )
}

pub fn build_replay_plan_for_sample<'b>(
    admitted: &AdmittedSample,
    translated: &TranslatedStageSet,
    sample: &PipelineInputSample,
    blob: impl Fn(&[u8]) -> Option<&'b [u8]>,
    profile: &TargetDeviceProfile,
) -> Result<ReplayPlan, String> {
    build_replay_plan_for_sample_with_mode_and_strings(
        admitted,
        translated,
        sample,
        |sha| Ok(blob(sha).map(Cow::Borrowed)),
        profile,
        ReplayMode::Acceptance,
        None,
    )
}

pub fn build_replay_plan_for_sample_with_mode<'b>(
    admitted: &AdmittedSample,
    translated: &TranslatedStageSet,
    sample: &PipelineInputSample,
    blob: impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
    profile: &TargetDeviceProfile,
    mode: ReplayMode,
) -> Result<ReplayPlan, String> {
    build_replay_plan_for_sample_with_mode_and_strings(
        admitted,
        translated,
        sample,
        blob,
        profile,
        mode,
        None,
    )
}

pub fn build_replay_plan_for_sample_with_mode_and_strings<'b>(
    admitted: &AdmittedSample,
    translated: &TranslatedStageSet,
    sample: &PipelineInputSample,
    blob: impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
    profile: &TargetDeviceProfile,
    mode: ReplayMode,
    strings: Option<&StringTable>,
) -> Result<ReplayPlan, String> {
    let cand = &admitted.candidate;
    let fail = |msg: String| format!("{} on {}: {msg}", cand.case_id, profile.target);
    if sample.pipeline_id != cand.pipeline_id || sample.dispatch_kind != cand.dispatch_kind {
        return Err(fail(format!(
            "sample is pipeline {:#x} kind {}, candidate is pipeline {:#x} kind {}",
            sample.pipeline_id, sample.dispatch_kind, cand.pipeline_id, cand.dispatch_kind
        )));
    }
    if mode.is_diff() {
        check_diff_unsupported_and_truncation_with_strings(
            sample,
            &[translated],
            cand.graphics_state.as_ref(),
            strings,
        )
        .map_err(|r| fail(format!("sample has required unsupported/truncated binding: {r}")))?;
    } else if sample.truncated_by_pass_cap || !sample.unsupported_bindings.is_empty() {
        return Err(fail(
            "sample is truncated or has unsupported bindings".into(),
        ));
    }
    let modules = stage_modules(translated, cand.stage_combo).map_err(fail)?;
    let snapshots = stage_snapshots(sample, &modules).map_err(fail)?;
    let has_clean_resource_heap = sample_has_clean_resource_heap(sample, mode);
    let of_sample = sample_heap_layout(sample, mode).map_err(fail)?;
    let heap_layout = cand.heap_layout;
    if heap_layout != of_sample && heap_layout != of_sample.as_the_game_on_a_4090() {
        return Err(fail(format!("sample heap layout {of_sample:?} != candidate heap layout {heap_layout:?}")));
    }
    let mut accesses = BTreeMap::new();
    for (&role, module) in &modules {
        check_requirements(module, mode, has_clean_resource_heap).map_err(fail)?;
        check_direct_slots(role, &module.requirements, mode, heap_layout, has_clean_resource_heap)
            .map_err(fail)?;
        if let Some(&(slot, _)) = module
            .requirements
            .required_table_slots
            .iter()
            .find(|&&(slot, _)| module.requirements.sampler_table_root_slots.contains(&slot))
        {
            return Err(fail(format!(
                "{role:?} root table {slot} is used as both a view table and a sampler table"
            )));
        }
        let mut stage_accesses = module.requirements.set0_accesses.clone();
        if mode.is_diff() {
            for a in &module.requirements.diff_heap_compat.multi_table_image_accesses {
                if !stage_accesses.contains(a) {
                    stage_accesses.push(*a);
                }
            }
        }
        accesses.insert(role, stage_accesses);
    }

    let bindings =
        BindingSet::collect(sample, translated, &modules, cand.graphics_state.as_ref(), mode).map_err(fail)?;
    let (heap_samplers, sampler_table_bases) =
        allocate_samplers(&modules, &bindings).map_err(fail)?;
    let vertex_attrs = cand
        .graphics_state
        .as_ref()
        .map_or(&[][..], |gs| gs.resolved_vertex_attrs.as_slice());
    let consumed_vbs =
        consumed_vertex_buffers(vertex_attrs, &bindings.vertex_buffers).map_err(fail)?;
    let clusters = build_buffer_clusters(
        &bindings,
        &consumed_vbs,
        &admitted.validated_dispatch,
        sample,
        mode,
        &blob,
    )
    .map_err(fail)?;
    let mut tables = TableLayout::new(&modules, &bindings, mode, heap_layout).map_err(fail)?;
    let mut state = PlanState::new(profile, sample, mode, heap_layout, clusters);
    let mut observed = BTreeMap::new();
    let mut table_buf_slices = BTreeMap::new();
    let mut assigned_table_slots = BTreeSet::new();
    let mut null_views = BTreeMap::new();
    let all_reflected_images: Vec<ReflectedImageAccess> = modules
        .values()
        .flat_map(|m| m.requirements.reflected_images.iter().copied())
        .collect();
    for (&heap_slot, b) in &bindings.heap_buffers {
        state
            .heap_buffer_view(heap_slot, b, &blob, &mut observed)
            .map_err(fail)?;
    }
    let mut table_texture_views = Vec::new();
    for (place, subs) in &bindings.table_views {
        let module = modules[&place.role];
        match resource_kind(subs[0]).map_err(fail)? {
            ResourceKind::Buffer => {
                if subs.len() != 1 {
                    return Err(fail(format!(
                        "{place:?} has {} buffer bindings",
                        subs.len()
                    )));
                }
                let (slot, slice) = state
                    .buffer_view_with_slice(place, subs[0], module, &blob, &mut observed)
                    .map_err(fail)?;
                table_buf_slices.insert((place.role, place.root_slot, place.offset), slice);
                tables.assign(place, slot).map_err(fail)?;
                assigned_table_slots.insert((place.role, place.root_slot, place.offset));
            }
            ResourceKind::Texture1d | ResourceKind::Texture2d | ResourceKind::Texture3d => {
                table_texture_views.push((*place, subs.as_slice(), module));
            }
            other => return Err(fail(format!("{place:?} has resource kind {other:?}"))),
        }
    }
    state
        .plan_shader_textures(
            &bindings.heap_textures,
            &all_reflected_images,
            &table_texture_views,
            &accesses,
            &blob,
            &mut tables,
            &mut assigned_table_slots,
            &mut observed,
        )
        .map_err(fail)?;
    if mode.is_diff() {
        for (&role, module) in &modules {
            let req = &module.requirements;
            let required_slots: BTreeSet<(u8, u32)> = req
                .required_table_slots
                .union(&req.diff_heap_compat.multi_table_slots)
                .copied()
                .collect();
            for (slot, k) in required_slots {
                if assigned_table_slots.contains(&(role, slot, k)) {
                    continue;
                }
                if table_slot_allows_null_substitution(sample, role, slot, k, mode, strings) {
                    tables.assign_null(role, slot, k).map_err(fail)?;
                    null_views.insert((role, slot, k), null_view_evidence(sample, role, slot, k, strings));
                } else {
                    return Err(fail(format!(
                        "{role:?} required table slot ({slot}, {k}) has no captured binding"
                    )));
                }
            }
        }
    }

    let mut root_descs = BTreeMap::new();
    for (&(role, source, slot), b) in &bindings.root_descs {
        let writable = source == BindingSourceKind::RootUav && b.writable_uav;
        let slice = state
            .bind_buffer(b, &blob, BUF_USAGE_STORAGE, writable)
            .map_err(fail)?;
        if writable {
            observed.insert(
                format!("buffer/{}/root_uav/{slot}", role_tag(role)),
                ObservableOutputKind::Buffer {
                    buf_idx: slice.buf_idx,
                },
            );
        }
        root_descs.insert((role, source, slot), slice);
    }
    let mut guest = guest_provenance(&bindings, &tables, &sampler_table_bases, null_views, &root_descs).map_err(fail)?;
    guest.strides_not_recorded = std::mem::take(&mut state.strides_not_recorded);
    if !guest.strides_not_recorded.is_empty() {
        eprintln!("NOTE {}: {} strides are the shader's or 1, as the recording has none: {:?} (root slot, entry)", cand.case_id, guest.strides_not_recorded.len(), guest.strides_not_recorded);
    }

    let mut user_words = BTreeMap::new();
    let mut base_push_constants = [0u8; PUSH_CONSTANTS_SIZE as usize];
    let mut view_address_patches = Vec::new();
    let mut root_tables = Vec::new();
    let mut base_root_table = BTreeMap::new();
    for module in &translated.stages {
        let role = module.role;
        let snapshot = super::records::recorded::stage_words(role, &module.requirements, sample, snapshots[&role]).map_err(fail)?;
        let words = stage_user_words_full(
            module,
            &snapshot,
            &tables,
            &sampler_table_bases,
            sample.quad_bits,
            mode,
            &table_buf_slices,
            &mut view_address_patches,
        )
        .map_err(fail)?;
        write_inline_user_data(&mut base_push_constants, role, &words);
        let req = &module.requirements;
        let spill = req.uses_bda_user_data || words.len() as u32 > inline_cap(role);
        let mut descs = Vec::with_capacity(req.root_bindings.len());
        let mut desc_offsets = Vec::with_capacity(req.root_bindings.len());
        for rb in &req.root_bindings {
            let source = match rb.kind {
                RootDescKind::Cbv => BindingSourceKind::RootCbv,
                RootDescKind::Srv => BindingSourceKind::RootSrv,
                RootDescKind::Uav => BindingSourceKind::RootUav,
            };
            let slice = root_descs
                .get(&(role, source, u32::from(rb.slot)))
                .copied()
                .ok_or_else(|| {
                    fail(format!(
                        "{role:?} reads root {:?} slot {} with no captured buffer",
                        rb.kind, rb.slot
                    ))
                })?;
            descs.push(Some(slice.buf_idx));
            desc_offsets.push(slice.byte_offset);
        }
        if req.uses_root_table || spill {
            base_root_table.insert(role, root_tables.len());
            root_tables.push(RootTableBuildPlan {
                stage: role,
                rtas_zero: true,
                spilled_user_data: spill.then(|| words.clone()),
                root_desc_buf_indices: descs,
                root_desc_buf_offsets: desc_offsets,
            });
        }
        user_words.insert(role, words);
    }

    let dispatch = plan_dispatch(
        admitted,
        &modules,
        &bindings,
        &base_push_constants,
        &base_root_table,
        &mut root_tables,
        &mut state,
        &blob,
        mode,
    )
    .map_err(fail)?;

    let mut vertex_buffers = Vec::new();
    let mut vertex_buffer_offsets = Vec::new();
    for (slot, b) in consumed_vbs {
        let slice = state
            .bind_buffer(b, &blob, BUF_USAGE_VERTEX, false)
            .map_err(fail)?;
        vertex_buffers.push((slot, slice.buf_idx, vertex_binding_stride(b, sample, mode)));
        vertex_buffer_offsets.push(slice.byte_offset);
    }
    let (index_buffer, index_buffer_offset) = match bindings.index_buffer {
        Some(b) => {
            let is_u32 = match b.dxgi_format {
                DXGI_R32_UINT => true,
                DXGI_R16_UINT => false,
                other => return Err(fail(format!("index buffer format {other}"))),
            };
            let slice = state
                .bind_buffer(b, &blob, BUF_USAGE_INDEX, false)
                .map_err(fail)?;
            (Some((slice.buf_idx, is_u32)), slice.byte_offset)
        }
        None => (None, 0),
    };
    if matches!(dispatch, ReplayDispatch::DrawIndexed { .. } | ReplayDispatch::DrawIndexedIndirect { .. })
        != index_buffer.is_some()
    {
        return Err(fail("indexed draw and index buffer disagree".into()));
    }

    let (color_attachments, depth_attachment) =
        plan_attachments(admitted, &bindings, profile).map_err(fail)?;
    let own_depth = match (&depth_attachment, &cand.graphics_state) {
        (Some(target), Some(gs)) if mode.is_diff() => {
            let required = |b: &BoundResourceInput| binding_is_required_for_diff(b, sample, &[translated], Some(gs));
            let read = |b: &BoundResourceInput| blob_of(&blob, b).ok().map(Cow::into_owned);
            let own = super::own_depth::recorded(&sample.bindings, &required, &gs.depth_stencil, &read).map_err(fail)?;
            own.map(|own| own.packed(target)).transpose().map_err(fail)?
        }
        _ => None,
    };
    for (i, att) in color_attachments.iter().enumerate() {
        if let Some(att) = att {
            observed.insert(
                format!("color/{}", att.slot),
                ObservableOutputKind::ColorAttachment { att_idx: i },
            );
        }
    }
    if depth_attachment.is_some() {
        observed.insert(
            "depth".into(),
            ObservableOutputKind::DepthAttachment { att_idx: 0 },
        );
    }

    let dynamic = captured_dynamic_state(sample, mode)
        .map_err(|r| fail(format!("sample carries malformed dynamic state: {r}")))?;
    let (captured_topology, primitive_restart_enable) = cand
        .graphics_state
        .as_ref()
        .map_or((0, false), |gs| (gs.captured_topology, gs.primitive_restart_enable));
    let stage0 = translated
        .stages
        .iter()
        .find(|m| m.role != StageRole::Pixel);
    let pixel = translated
        .stages
        .iter()
        .find(|m| m.role == StageRole::Pixel);
    let set = super::records::requirements::set_of(translated, profile).map_err(fail)?;
    let mut plan = ReplayPlan {
        case_id: cand.case_id.clone(),
        target: profile.target,
        stage_combo: cand.stage_combo,
        stages: translated.stages.clone(),
        rect_list_gs_words: translated.rect_list_gs_words.clone(),
        stage_waves: translated.stage_waves.clone(),
        dispatch,
        base_push_constants,
        view_address_patches,
        heap_layout,
        table_words: tables.words,
        shifts: state.shifts,
        strides: state.strides,
        root_tables,
        buffers: state.buffers,
        textures: state.textures,
        image_views: state.image_views,
        set0_slots: state.set0_slots,
        heap_samplers,
        static_samplers_stage0: stage0
            .map(|m| m.static_samplers.clone())
            .unwrap_or_default(),
        static_samplers_ps: pixel.map(|m| m.static_samplers.clone()).unwrap_or_default(),
        vertex_buffers,
        vertex_buffer_offsets,
        index_buffer,
        index_buffer_offset,
        color_attachments,
        depth_attachment,
        own_depth,
        graphics_state: cand.graphics_state.clone(),
        captured_topology,
        primitive_restart_enable,
        viewport_extent: cand.viewport_extent,
        raster_area: super::raster_area::RasterArea::of(sample),
        stencil_ref: dynamic.stencil_ref,
        blend_constants: dynamic.blend_constants,
        depth_bounds: dynamic.depth_bounds,
        pso_state_hash: if mode.is_diff() { sample.pso_state_hash } else { 0 },
        observable_outputs: canonical_outputs(observed),
        guest,
        records: None,
        recorded: None,
    };
    if let Some(judged) = super::records::judge::judge(sample, &plan, set.as_ref()) {
        for module in &judged.modules {
            eprintln!("NOTE {}: {module}", cand.case_id);
        }
        plan.recorded = Some(judged.verdict().map_err(fail)?);
    }
    let Some(set) = set else { return Ok(plan) };
    super::records::plan::under_records(&plan, &set).map_err(|why| fail(format!("records: {why}")))
}

fn guest_provenance(
    bindings: &BindingSet<'_>,
    tables: &TableLayout,
    sampler_table_bases: &BTreeMap<(StageRole, u8), u32>,
    null_views: BTreeMap<(StageRole, u8, u32), NullViewEvidence>,
    root_descs: &BTreeMap<(StageRole, BindingSourceKind, u32), BufferSlice>,
) -> Result<GuestProvenance, String> {
    let heap = |b: &BoundResourceInput, offset| -> Result<(TablePlace, u32), String> {
        let source = BindingSourceKind::try_from(b.source).map_err(|_| format!("unknown binding source {}", b.source))?;
        Ok((TablePlace { role: role_of(b.stage)?, source, root_slot: 0, offset }, offset))
    };
    let mut guest = GuestProvenance { null_views, ..GuestProvenance::default() };
    let heap_textures = bindings.heap_textures.iter().filter_map(|(&s, subs)| Some((s, *subs.values().next()?)));
    for (slot, b) in bindings.heap_buffers.iter().map(|(&s, &b)| (s, b)).chain(heap_textures) {
        guest.views.extend([heap(b, slot)?]);
    }
    guest.views.extend(bindings.table_views.keys().filter_map(|p| Some((*p, tables.live(p)?))));
    for (&slot, &b) in &bindings.heap_samplers {
        guest.samplers.extend([heap(b, slot)?]);
    }
    for &(role, root_slot, offset) in bindings.table_samplers.keys() {
        let base = sampler_table_bases
            .get(&(role, root_slot))
            .ok_or_else(|| format!("{role:?} TableSampler root {root_slot} has no sampler slice"))?;
        guest.samplers.insert(TablePlace { role, source: BindingSourceKind::TableSampler, root_slot, offset }, base + offset);
    }
    for (key, b) in &bindings.root_descs {
        let slice = root_descs.get(key).ok_or_else(|| format!("root descriptor {key:?} was not planned"))?;
        guest.root_descs.insert(*key, (*slice, b.buffer_shift));
    }
    Ok(guest)
}

fn null_view_evidence(sample: &PipelineInputSample, role: StageRole, root_slot: u8, entry: u32, strings: Option<&StringTable>) -> NullViewEvidence {
    let bound_null = sample.unsupported_bindings.iter().any(|u| {
        (u.stage == role_proto(role) as i32 || u.stage == ShaderStageKind::Unspecified as i32)
            && (u.root_slot, u.table_slot_offset) == (u32::from(root_slot), entry)
            && is_known_null_table_unsupported(u, strings)
    });
    let named = sample.records.as_ref().is_some_and(|records| super::records::recorded::is_named_empty(records, role, root_slot, entry));
    if named { NullViewEvidence::NamedEmpty } else if bound_null { NullViewEvidence::GuestViewNotNull } else { NullViewEvidence::Unrecorded }
}

fn role_tag(role: StageRole) -> &'static str {
    match role {
        StageRole::Compute => "cs",
        StageRole::Vertex => "vs",
        StageRole::Mesh => "ms",
        StageRole::Geometry => "gs",
        StageRole::Pixel => "ps",
    }
}

fn source_tag(source: BindingSourceKind) -> &'static str {
    match source {
        BindingSourceKind::TableCbv => "table_cbv",
        BindingSourceKind::TableSrv => "table_srv",
        BindingSourceKind::TableUav => "table_uav",
        BindingSourceKind::ResourceHeap => "resource_heap",
        _ => "other",
    }
}

fn canonical_outputs(
    observed: BTreeMap<String, ObservableOutputKind>,
) -> Vec<ObservableOutputSpec> {
    let mut seen = BTreeSet::new();
    observed
        .into_iter()
        .filter(|&(_, kind)| seen.insert(kind_key(kind)))
        .map(|(key, kind)| ObservableOutputSpec { key, kind })
        .collect()
}

fn kind_key(kind: ObservableOutputKind) -> (u8, usize) {
    match kind {
        ObservableOutputKind::Buffer { buf_idx } => (0, buf_idx),
        ObservableOutputKind::StorageImage { tex_idx } => (1, tex_idx),
        ObservableOutputKind::ColorAttachment { att_idx } => (2, att_idx),
        ObservableOutputKind::DepthAttachment { att_idx } => (3, att_idx),
    }
}

fn stage_modules(
    translated: &TranslatedStageSet,
    combo: StageCombo,
) -> Result<BTreeMap<StageRole, &TranslatedStageModule>, String> {
    let mut modules = BTreeMap::new();
    for m in &translated.stages {
        if modules.insert(m.role, m).is_some() {
            return Err(format!("{:?} translated twice", m.role));
        }
        if m.requirements.stage != m.role {
            return Err(format!(
                "{:?} module carries {:?} requirements",
                m.role, m.requirements.stage
            ));
        }
    }
    let roles: Vec<StageRole> = modules.keys().copied().collect();
    if StageCombo::from_roles(&roles) != Some(combo) {
        return Err(format!("translated stages {roles:?} are not {combo:?}"));
    }
    Ok(modules)
}

fn role_of(stage: i32) -> Result<StageRole, String> {
    ShaderStageKind::try_from(stage)
        .ok()
        .and_then(StageRole::from_proto)
        .ok_or_else(|| format!("unknown shader stage {stage}"))
}

fn stage_snapshots<'s>(
    sample: &'s PipelineInputSample,
    modules: &BTreeMap<StageRole, &TranslatedStageModule>,
) -> Result<BTreeMap<StageRole, &'s StageInputSnapshot>, String> {
    let mut out = BTreeMap::new();
    for st in &sample.stages {
        let role = role_of(st.stage)?;
        if !modules.contains_key(&role) {
            return Err(format!("captured {role:?} stage has no translated module"));
        }
        if out.insert(role, st).is_some() {
            return Err(format!("{role:?} captured twice"));
        }
    }
    if out.len() != modules.len() {
        return Err(format!(
            "captured stages {:?} != translated {:?}",
            out.keys(),
            modules.keys()
        ));
    }
    Ok(out)
}

fn check_requirements(
    module: &TranslatedStageModule,
    mode: ReplayMode,
    has_clean_resource_heap: bool,
) -> Result<(), String> {
    let r = &module.requirements;
    let dyn_unsafe = r.dynamic_heap_unsafe
        && !has_clean_resource_heap
        && !(mode.is_diff() && r.diff_heap_compat.diff_only_allowed);
    let dyn_sampler_unsafe = r.uses_dynamic_sampler_heap && !mode.is_diff();
    let refusals = [
        (dyn_unsafe, "dynamic heap access"),
        (dyn_sampler_unsafe, "the dynamic sampler heap"),
        (r.uses_rtas, "ray tracing"),
        (r.uses_global_memory_or_pool, "the global memory or pool"),
    ];
    if let Some((_, what)) = refusals.iter().find(|(on, _)| *on) {
        return Err(format!("{:?} uses {what}", module.role));
    }
    if let Some(&(slot, _)) = r
        .required_table_slots
        .iter()
        .find(|&&(_, e)| e == EVERY_ENTRY)
    {
        return Err(format!(
            "{:?} indexes root table {slot} dynamically",
            module.role
        ));
    }
    Ok(())
}

fn check_direct_slots(
    role: StageRole,
    r: &TranslatedStageRequirements,
    mode: ReplayMode,
    heap_layout: ReplayHeapLayout,
    has_clean_resource_heap: bool,
) -> Result<(), String> {
    let first_live = heap_layout.first_live_slot();
    let view_null = heap_layout.view_null;
    for a in &r.set0_accesses {
        if mode.is_diff() && a.binding == BIND_SAMPLER_HEAP {
            match a.slot {
                ProvenSlot::ExactConst(c) if c >= REPLAY_SAMPLER_HEAP_LEN => {
                    return Err(format!(
                        "{role:?} sampler heap const slot {c} exceeds REPLAY_SAMPLER_HEAP_LEN={REPLAY_SAMPLER_HEAP_LEN}"
                    ));
                }
                ProvenSlot::BoundedRange { max, .. } if max >= REPLAY_SAMPLER_HEAP_LEN => {
                    return Err(format!(
                        "{role:?} sampler heap range max {max} exceeds REPLAY_SAMPLER_HEAP_LEN={REPLAY_SAMPLER_HEAP_LEN}"
                    ));
                }
                _ => continue,
            }
        }
        if let Err(reason) = slot_allowed_for_heap(a.binding, a.slot, r, mode, heap_layout, has_clean_resource_heap)
            && !matches!(reason, super::types::ExclusionReason::MissingRequiredBinding)
        {
            return Err(format!(
                "{role:?} set-0 binding {} index {:?} may reach the live slots {first_live}..{view_null}",
                a.binding, a.slot
            ));
        }
    }
    Ok(())
}

fn resource_kind(b: &BoundResourceInput) -> Result<ResourceKind, String> {
    ResourceKind::try_from(b.resource_kind)
        .map_err(|_| format!("unknown resource kind {}", b.resource_kind))
}

fn blob_of<'b>(
    blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
    b: &BoundResourceInput,
) -> Result<Cow<'b, [u8]>, String> {
    let bytes = blob(&b.blob_sha256)
        .map_err(|e| {
            format!(
                "binding at root {} offset {} blob read failed: {e}",
                b.root_slot, b.table_slot_offset
            )
        })?
        .ok_or_else(|| {
            format!(
                "binding at root {} offset {} has no captured blob",
                b.root_slot, b.table_slot_offset
            )
        })?;
    if bytes.len() as u64 != b.byte_len {
        return Err(format!(
            "blob holds {} bytes, binding declares {}",
            bytes.len(),
            b.byte_len
        ));
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TablePlace {
    pub role: StageRole,
    pub source: BindingSourceKind,
    pub root_slot: u8,
    pub offset: u32,
}

fn consumed_vertex_buffers<'s>(
    attrs: &[ResolvedVertexAttribute],
    bound: &BTreeMap<u32, &'s BoundResourceInput>,
) -> Result<Vec<(u32, &'s BoundResourceInput)>, String> {
    let slots: BTreeSet<u32> = attrs.iter().map(|a| a.input_slot).collect();
    slots
        .into_iter()
        .map(|slot| {
            bound
                .get(&slot)
                .map(|&b| (slot, b))
                .ok_or_else(|| format!("vertex attributes read slot {slot}, which the sample does not bind"))
        })
        .collect()
}

struct BindingSet<'s> {
    table_views: BTreeMap<TablePlace, Vec<&'s BoundResourceInput>>,
    table_samplers: BTreeMap<(StageRole, u8, u32), &'s BoundResourceInput>,
    heap_buffers: BTreeMap<u32, &'s BoundResourceInput>,
    heap_textures: BTreeMap<u32, BTreeMap<(u32, u32), &'s BoundResourceInput>>,
    heap_samplers: BTreeMap<u32, &'s BoundResourceInput>,
    has_sampler_heap_source: bool,
    root_descs: BTreeMap<(StageRole, BindingSourceKind, u32), &'s BoundResourceInput>,
    vertex_buffers: BTreeMap<u32, &'s BoundResourceInput>,
    index_buffer: Option<&'s BoundResourceInput>,
    indirect_args: Option<&'s BoundResourceInput>,
    indirect_count: Option<&'s BoundResourceInput>,
    render_targets: BTreeMap<u32, &'s BoundResourceInput>,
    depth_target: Option<&'s BoundResourceInput>,
}

impl<'s> BindingSet<'s> {
    fn collect(
        sample: &'s PipelineInputSample,
        translated: &TranslatedStageSet,
        modules: &BTreeMap<StageRole, &TranslatedStageModule>,
        graphics_state: Option<&DecodedGraphicsState>,
        mode: ReplayMode,
    ) -> Result<Self, String> {
        let mut set = BindingSet {
            table_views: BTreeMap::new(),
            table_samplers: BTreeMap::new(),
            heap_buffers: BTreeMap::new(),
            heap_textures: BTreeMap::new(),
            heap_samplers: BTreeMap::new(),
            has_sampler_heap_source: false,
            root_descs: BTreeMap::new(),
            vertex_buffers: BTreeMap::new(),
            index_buffer: None,
            indirect_args: None,
            indirect_count: None,
            render_targets: BTreeMap::new(),
            depth_target: None,
        };
        for b in &sample.bindings {
            if mode.is_diff() && !binding_is_required_for_diff(b, sample, &[translated], graphics_state) {
                continue;
            }
            let role = role_of(b.stage)?;
            let module = modules
                .get(&role)
                .ok_or_else(|| format!("binding for untranslated stage {role:?}"))?;
            let source = BindingSourceKind::try_from(b.source)
                .map_err(|_| format!("unknown binding source {}", b.source))?;
            let once = |taken: bool, what: &str| {
                if taken {
                    Err(format!("{what} captured twice"))
                } else {
                    Ok(())
                }
            };
            match source {
                BindingSourceKind::TableCbv
                | BindingSourceKind::TableSrv
                | BindingSourceKind::TableUav => {
                    let root_slot = u8::try_from(b.root_slot)
                        .map_err(|_| format!("root slot {} out of range", b.root_slot))?;
                    if !table_binding_is_required_for_mode(&module.requirements, root_slot, b.table_slot_offset, mode) {
                        continue;
                    }
                    let place = TablePlace {
                        role,
                        source,
                        root_slot,
                        offset: b.table_slot_offset,
                    };
                    set.table_views.entry(place).or_default().push(b);
                }
                BindingSourceKind::TableSampler => {
                    if !mode.is_diff() {
                        if module.requirements.uses_dynamic_sampler_heap {
                            return Err(format!(
                                "{role:?} reads a table sampler through the sampler heap"
                            ));
                        }
                        continue;
                    }
                    let root_slot = u8::try_from(b.root_slot)
                        .map_err(|_| format!("sampler root slot {} out of range", b.root_slot))?;
                    let kind = resource_kind(b)?;
                    if kind != ResourceKind::Sampler {
                        return Err(format!(
                            "{role:?} TableSampler ({root_slot}, {}) has resource kind {kind:?}",
                            b.table_slot_offset
                        ));
                    }
                    if let Some(prev) =
                        set.table_samplers.insert((role, root_slot, b.table_slot_offset), b)
                        && prev.sampler_words != b.sampler_words
                    {
                        return Err(format!(
                            "{role:?} TableSampler ({root_slot}, {}) captured with conflicting words",
                            b.table_slot_offset
                        ));
                    }
                }
                BindingSourceKind::SamplerHeap => {
                    if b.root_slot != 0 {
                        return Err(format!(
                            "SamplerHeap binding at offset {} has nonzero root_slot {}",
                            b.table_slot_offset, b.root_slot
                        ));
                    }
                    let slot = b.table_slot_offset;
                    let kind = resource_kind(b)?;
                    if kind != ResourceKind::Sampler {
                        return Err(format!(
                            "SamplerHeap slot {slot} has non-sampler resource kind {kind:?}"
                        ));
                    }
                    set.has_sampler_heap_source = true;
                    if let Some(prev) = set.heap_samplers.insert(slot, b)
                        && prev.sampler_words != b.sampler_words
                    {
                        return Err(format!(
                            "SamplerHeap slot {slot} captured with conflicting words"
                        ));
                    }
                }
                BindingSourceKind::RootCbv
                | BindingSourceKind::RootSrv
                | BindingSourceKind::RootUav => {
                    once(
                        set.root_descs
                            .insert((role, source, b.root_slot), b)
                            .is_some(),
                        "root descriptor",
                    )?;
                }
                BindingSourceKind::VertexBuffer => {
                    once(
                        set.vertex_buffers.insert(b.root_slot, b).is_some(),
                        "vertex buffer slot",
                    )?;
                }
                BindingSourceKind::IndexBuffer => {
                    once(set.index_buffer.replace(b).is_some(), "index buffer")?
                }
                BindingSourceKind::IndirectArgs => {
                    once(set.indirect_args.replace(b).is_some(), "indirect arguments")?
                }
                BindingSourceKind::RenderTarget => {
                    once(
                        set.render_targets.insert(b.root_slot, b).is_some(),
                        "render target slot",
                    )?;
                }
                BindingSourceKind::DepthTarget => {
                    once(set.depth_target.replace(b).is_some(), "depth target")?
                }
                BindingSourceKind::IndirectCount if mode.is_diff() => {
                    once(set.indirect_count.replace(b).is_some(), "indirect count")?
                }
                BindingSourceKind::ResourceHeap => {
                    if b.root_slot != 0 {
                        return Err(format!(
                            "ResourceHeap binding at offset {} has nonzero root_slot {}",
                            b.table_slot_offset, b.root_slot
                        ));
                    }
                    let slot = b.table_slot_offset;
                    let kind = resource_kind(b)?;
                    match kind {
                        ResourceKind::Buffer => {
                            if set.heap_textures.contains_key(&slot) {
                                return Err(format!("ResourceHeap slot {slot} mixes buffer and texture"));
                            }
                            if let Some(prev) = set.heap_buffers.insert(slot, b) {
                                if !heap_entries_match(prev, b) {
                                    return Err(format!("ResourceHeap buffer slot {slot} captured with conflicting descriptors"));
                                }
                            }
                        }
                        ResourceKind::Texture1d | ResourceKind::Texture2d | ResourceKind::Texture3d => {
                            if set.heap_buffers.contains_key(&slot) {
                                return Err(format!("ResourceHeap slot {slot} mixes texture and buffer"));
                            }
                            let sub_key = (b.mip_level, b.array_slice);
                            let entry = set.heap_textures.entry(slot).or_default();
                            if let Some(prev) = entry.insert(sub_key, b) {
                                if !heap_entries_match(prev, b) {
                                    return Err(format!(
                                        "ResourceHeap texture slot {slot} subresource {sub_key:?} captured with conflicting descriptors"
                                    ));
                                }
                            }
                        }
                        ResourceKind::Sampler => {
                            if let Some(prev) = set.heap_samplers.insert(slot, b) {
                                if prev.sampler_words != b.sampler_words {
                                    return Err(format!("ResourceHeap sampler slot {slot} captured with conflicting words"));
                                }
                            }
                        }
                        ResourceKind::Unspecified => {
                            return Err(format!("ResourceHeap slot {slot} has unspecified resource kind"));
                        }
                    }
                }
                BindingSourceKind::TableUavCounter
                | BindingSourceKind::IndirectCount
                | BindingSourceKind::DepthBeforeDraw
                | BindingSourceKind::Unspecified => {
                    return Err(format!("unsupported binding source {source:?}"));
                }
            }
        }
        Ok(set)
    }
}

fn default_fallback_sampler_words() -> Vec<u32> {
    vec![
        0x15,
        3,
        3,
        3,
        0.0f32.to_bits(),
        1,
        1,
        0,
        0,
        0,
        0,
        0.0f32.to_bits(),
        f32::MAX.to_bits(),
    ]
}

fn allocate_samplers(
    modules: &BTreeMap<StageRole, &TranslatedStageModule>,
    bindings: &BindingSet<'_>,
) -> Result<(Vec<HeapSamplerSlot>, BTreeMap<(StageRole, u8), u32>), String> {
    let needs_sampler_heap = modules.values().any(|m| {
        m.requirements.uses_dynamic_sampler_heap
            || !m.requirements.required_sampler_table_slots.is_empty()
            || !m.requirements.sampler_table_root_slots.is_empty()
    }) || bindings.has_sampler_heap_source
        || !bindings.table_samplers.is_empty();
    let mut occupied = [false; REPLAY_SAMPLER_HEAP_LEN as usize];
    let mut allocated: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&heap_slot, b) in &bindings.heap_samplers {
        if heap_slot >= REPLAY_SAMPLER_HEAP_LEN {
            return Err(format!(
                "sampler heap slot {heap_slot} exceeds REPLAY_SAMPLER_HEAP_LEN={REPLAY_SAMPLER_HEAP_LEN}"
            ));
        }
        if !matches!(b.sampler_words.len(), 4 | 13) {
            return Err(format!(
                "sampler heap slot {heap_slot} has {} words (expected 4 or 13)",
                b.sampler_words.len()
            ));
        }
        occupied[heap_slot as usize] = true;
        allocated.insert(heap_slot, b.sampler_words.clone());
    }
    if needs_sampler_heap {
        // Slot 0 is the OOB clamp target for mem_sampler_heap_slot.
        occupied[0] = true;
        allocated
            .entry(0)
            .or_insert_with(default_fallback_sampler_words);
    }
    let mut table_extents: BTreeMap<(StageRole, u8), u32> = BTreeMap::new();
    for (&role, module) in modules {
        for &root_slot in &module.requirements.sampler_table_root_slots {
            table_extents.entry((role, root_slot)).or_insert(1);
        }
        for &(root_slot, offset) in &module.requirements.required_sampler_table_slots {
            if offset != EVERY_ENTRY {
                let end = offset
                    .checked_add(1)
                    .ok_or_else(|| format!("{role:?} sampler table ({root_slot}, {offset}) overflows"))?;
                let e = table_extents.entry((role, root_slot)).or_insert(1);
                *e = (*e).max(end);
            }
        }
    }
    for &(role, root_slot, offset) in bindings.table_samplers.keys() {
        let end = offset
            .checked_add(1)
            .ok_or_else(|| format!("{role:?} TableSampler ({root_slot}, {offset}) overflows"))?;
        let e = table_extents.entry((role, root_slot)).or_insert(1);
        *e = (*e).max(end);
    }
    let mut sampler_table_bases = BTreeMap::new();
    for ((role, root_slot), len) in table_extents {
        if len == 0 || len >= REPLAY_SAMPLER_HEAP_LEN {
            return Err(format!(
                "{role:?} TableSampler root {root_slot} length {len} exceeds 1..{REPLAY_SAMPLER_HEAP_LEN}"
            ));
        }
        let Some(base) = (1..=(REPLAY_SAMPLER_HEAP_LEN - len))
            .find(|&start| (start..start + len).all(|s| !occupied[s as usize]))
        else {
            return Err(format!(
                "{role:?} TableSampler root {root_slot} length {len} cannot fit in 1..{REPLAY_SAMPLER_HEAP_LEN}"
            ));
        };
        for offset in 0..len {
            let slot = base + offset;
            occupied[slot as usize] = true;
            let words = match bindings.table_samplers.get(&(role, root_slot, offset)) {
                Some(b) => {
                    if !matches!(b.sampler_words.len(), 4 | 13) {
                        return Err(format!(
                            "{role:?} TableSampler ({root_slot}, {offset}) has {} words (expected 4 or 13)",
                            b.sampler_words.len()
                        ));
                    }
                    b.sampler_words.clone()
                }
                None => default_fallback_sampler_words(),
            };
            allocated.insert(slot, words);
        }
        sampler_table_bases.insert((role, root_slot), base);
    }
    let heap_samplers = allocated
        .into_iter()
        .map(|(slot, words)| HeapSamplerSlot { slot, words })
        .collect();
    Ok((heap_samplers, sampler_table_bases))
}

/// The §4.0 producer contract: word 0 is the empty table, then each table is `TAG|len` followed by its entries.
pub fn check_table_words(words: &[u32]) -> Result<(), String> {
    if words.first() != Some(&TABLE_HEADER_TAG) {
        return Err(format!("table word 0 is {:?}, not the empty table", words.first()));
    }
    let mut at = 1usize;
    while at < words.len() {
        let header = words[at];
        if header & TABLE_HEADER_TAG_MASK != TABLE_HEADER_TAG {
            return Err(format!("table word {at} is {header:#010x}, not a tagged header"));
        }
        let len = (header & TABLE_HEADER_LEN_MASK) as usize;
        at = at
            .checked_add(1 + len)
            .filter(|&end| end <= words.len())
            .ok_or_else(|| format!("table at word {} runs past the {}-word buffer", at + 1, words.len()))?;
    }
    Ok(())
}

pub struct TableLayout {
    pub slices: BTreeMap<(StageRole, u8), (u32, u32)>,
    pub words: Vec<u32>,
    title_null: u32,
}

impl TableLayout {
    fn new(
        modules: &BTreeMap<StageRole, &TranslatedStageModule>,
        bindings: &BindingSet<'_>,
        mode: ReplayMode,
        heap_layout: ReplayHeapLayout,
    ) -> Result<Self, String> {
        let mut extent: BTreeMap<(StageRole, u8), u32> = BTreeMap::new();
        let mut grow = |key: (StageRole, u8), entry: u32| {
            let e = extent.entry(key).or_insert(1);
            *e = (*e).max(entry + 1);
        };
        for (&role, module) in modules {
            let req = &module.requirements;
            for u in req.user_data.iter().filter(|u| u.root == RootType::Table) {
                if !req.sampler_table_root_slots.contains(&u.slot) {
                    grow((role, u.slot), 0);
                }
            }
            for &(slot, entry) in &req.required_table_slots {
                grow((role, slot), entry);
            }
            if mode.is_diff() {
                for &(slot, entry) in &req.diff_heap_compat.multi_table_slots {
                    grow((role, slot), entry);
                }
            }
            for &(_, s) in &req.proven_set0_slots {
                if let ProvenSlot::Table {
                    root_slot,
                    table_slot,
                } = s
                    && !req.sampler_table_root_slots.contains(&root_slot)
                {
                    grow((role, root_slot), table_slot);
                }
            }
        }
        for place in bindings.table_views.keys() {
            grow((place.role, place.root_slot), place.offset);
        }
        let title_null = heap_layout.title_limit;
        let mut slices = BTreeMap::new();
        let mut words = vec![TABLE_HEADER_TAG];
        for (key, len) in extent {
            if len > TABLE_HEADER_LEN_MASK {
                return Err(format!("{key:?} table has {len} entries, past the header length field"));
            }
            words.push(TABLE_HEADER_TAG | len);
            let start = words.len() as u32;
            slices.insert(key, (start, len));
            words.resize(words.len() + len as usize, title_null);
            if words.len() >= 1 << 27 {
                return Err("table words overflow the table address".into());
            }
        }
        check_table_words(&words)?;
        Ok(Self { slices, words, title_null })
    }

    pub fn base(&self, role: StageRole, slot: u8) -> Result<u32, String> {
        self.slices
            .get(&(role, slot))
            .map(|&(start, _)| start)
            .ok_or_else(|| format!("{role:?} root table {slot} has no table slice"))
    }

    /// The slot assigned to `place`, `None` while its entry is still null.
    fn live(&self, place: &TablePlace) -> Option<u32> {
        let &(start, _) = self.slices.get(&(place.role, place.root_slot))?;
        self.words.get((start + place.offset) as usize).copied().filter(|&w| w != self.title_null)
    }

    fn assign(&mut self, place: &TablePlace, live: u32) -> Result<(), String> {
        let &(start, len) = self
            .slices
            .get(&(place.role, place.root_slot))
            .ok_or_else(|| format!("{place:?} has no table slice"))?;
        if place.offset >= len {
            return Err(format!("{place:?} lies past its {len}-entry table"));
        }
        let word = &mut self.words[(start + place.offset) as usize];
        if *word != self.title_null {
            return Err(format!("{place:?} assigned twice"));
        }
        *word = live;
        Ok(())
    }

    fn assign_null(&mut self, role: StageRole, root_slot: u8, offset: u32) -> Result<(), String> {
        let &(start, len) = self
            .slices
            .get(&(role, root_slot))
            .ok_or_else(|| format!("{role:?} root table {root_slot} has no table slice"))?;
        if offset >= len {
            return Err(format!(
                "{role:?} table ({root_slot}, {offset}) lies past its {len}-entry table"
            ));
        }
        let word = &mut self.words[(start + offset) as usize];
        if *word != self.title_null {
            return Err(format!(
                "{role:?} table ({root_slot}, {offset}) already assigned"
            ));
        }
        *word = self.title_null;
        Ok(())
    }
}

fn heap_entries_match(a: &BoundResourceInput, b: &BoundResourceInput) -> bool {
    a.resource_kind == b.resource_kind
        && a.writable_uav == b.writable_uav
        && a.dxgi_format == b.dxgi_format
        && a.view_dxgi_format == b.view_dxgi_format
        && a.width == b.width
        && a.height == b.height
        && a.depth_or_layers == b.depth_or_layers
        && a.mip_level == b.mip_level
        && a.array_slice == b.array_slice
        && a.row_pitch == b.row_pitch
        && a.sample_count == b.sample_count
        && a.view_mip_count == b.view_mip_count
        && a.view_layer_count == b.view_layer_count
        && a.title_gpu_va == b.title_gpu_va
        && a.byte_offset == b.byte_offset
        && a.byte_len == b.byte_len
        && a.blob_sha256 == b.blob_sha256
        && a.buffer_shift == b.buffer_shift
        && a.buffer_stride == b.buffer_stride
        && a.plane_slice == b.plane_slice
        && a.resource_mip_levels == b.resource_mip_levels
        && a.sampler_words == b.sampler_words
}

fn resource_heap_image_access(
    kind: ResourceKind,
    layers: u32,
    width: u32,
    height: u32,
    uav: bool,
    reflected: &[ReflectedImageAccess],
) -> ReflectedImageAccess {
    let want_sampled = if uav { 2 } else { 1 };
    let is_cube = kind == ResourceKind::Texture2d
        && layers >= 6
        && layers.is_multiple_of(6)
        && width == height
        && reflected.iter().any(|i| i.sampled == want_sampled && !i.multisampled && i.dim == dim::CUBE)
        && !reflected.iter().any(|i| i.sampled == want_sampled && !i.multisampled && i.dim == dim::DIM_2D);
    let (dim_val, arrayed) = match kind {
        ResourceKind::Texture1d => (dim::DIM_1D, layers > 1),
        ResourceKind::Texture2d if is_cube => (dim::CUBE, layers > 6),
        ResourceKind::Texture2d => (dim::DIM_2D, layers > 1),
        ResourceKind::Texture3d => (dim::DIM_3D, false),
        _ => (dim::DIM_2D, layers > 1),
    };
    ReflectedImageAccess {
        binding: if uav { BIND_STORAGE_IMAGE } else { BIND_SAMPLED_IMAGE },
        dim: dim_val,
        arrayed,
        multisampled: false,
        sampled: want_sampled,
    }
}

struct BufferCluster {
    /// Bytes in front of the first view in the replay's buffer, which itself begins on 16 bytes ([`ViewStarts`]).
    front: u64,
    min_va: u64,
    max_end: u64,
    first_byte_offset: u64,
    bytes: Option<Vec<u8>>,
    buf_idx: Option<usize>,
}

/// `title`: [`ViewStarts::OfTheTitle`] for every plan of the process.
const ENV_VIEW_STARTS: &str = "VSV_VEPROF_VIEW_STARTS";

/// Where the views of a plan begin against 16 bytes. Both interfaces get the same buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewStarts {
    /// Every buffer begins with its first view, as a capture's bytes do.
    OfTheCapture,
    /// As in the game.
    OfTheTitle,
    /// The views with an element format, or those without one, this many bytes behind 16, where their grid allows it.
    Moved { by: u64, typed: bool },
}

thread_local! {
    static VIEW_STARTS: std::cell::Cell<Option<ViewStarts>> = const { std::cell::Cell::new(None) };
}

impl ViewStarts {
    /// The plans `make` builds on this thread begin their views so.
    pub fn during<R>(self, make: impl FnOnce() -> R) -> R {
        let before = VIEW_STARTS.replace(Some(self));
        let made = make();
        VIEW_STARTS.set(before);
        made
    }

    fn now() -> Self {
        VIEW_STARTS.get().unwrap_or_else(|| match std::env::var(ENV_VIEW_STARTS).as_deref() {
            Err(_) => Self::OfTheCapture,
            Ok("title") => Self::OfTheTitle,
            Ok(other) => panic!("{ENV_VIEW_STARTS} is title or not set, got {other:?}"),
        })
    }

    /// Bytes to put before the views `group`, the first at `min_va`. Constants, arguments, indices and vertices keep their place: their alignment is not a view's.
    fn front(self, min_va: u64, group: &[(u64, &BoundResourceInput)]) -> u64 {
        use BindingSourceKind::{ResourceHeap, RootSrv, RootUav, TableSrv, TableUav};
        let is_view = |b: &BoundResourceInput| [ResourceHeap, RootSrv, RootUav, TableSrv, TableUav].iter().any(|&s| b.source == s as i32);
        if !group.iter().all(|(_, b)| is_view(b)) {
            return 0;
        }
        let (by, typed) = match self {
            Self::OfTheCapture => return 0,
            Self::OfTheTitle => return min_va % 16,
            Self::Moved { by, typed } => (by, typed),
        };
        // A typed view begins on its element, every other on four bytes.
        let may = |b: &BoundResourceInput| match b.dxgi_format {
            0 | DXGI_R32_TYPELESS => !typed && by.is_multiple_of(4),
            format => typed && typed_buffer_vk_format(format).is_some_and(|f| by.is_multiple_of(vk_format_texel_block_size(f))),
        };
        if group.iter().all(|(_, b)| may(b)) { by } else { 0 }
    }
}

/// The buffers of a plan by title address.
#[derive(Default)]
struct BufferClusters {
    /// In address order, none touching another.
    shared: Vec<BufferCluster>,
    /// Views nothing writes whose bytes differ where they overlap: the draw read them so, each has its own buffer, found by its blob.
    apart: Vec<(Vec<u8>, BufferCluster)>,
}

impl BufferClusters {
    fn holding(&mut self, b: &BoundResourceInput, base_va: u64) -> Option<&mut BufferCluster> {
        let end = base_va.saturating_add(b.byte_len);
        if let Some(at) = self.apart.iter().position(|(sha, c)| *sha == b.blob_sha256 && (c.min_va, c.max_end) == (base_va, end)) {
            return Some(&mut self.apart[at].1);
        }
        let at = self.shared.partition_point(|c| c.min_va <= base_va).checked_sub(1)?;
        self.shared.get_mut(at).filter(|c| end <= c.max_end)
    }
}

fn may_be_written(b: &BoundResourceInput) -> bool {
    b.writable_uav || [BindingSourceKind::RootUav, BindingSourceKind::TableUav].iter().any(|&uav| b.source == uav as i32)
}

fn build_buffer_clusters<'b>(
    bindings: &BindingSet<'_>,
    consumed_vbs: &[(u32, &BoundResourceInput)],
    validated_dispatch: &ValidatedDispatch,
    sample: &PipelineInputSample,
    mode: ReplayMode,
    blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
) -> Result<BufferClusters, String> {
    let mut members: Vec<&BoundResourceInput> = Vec::new();
    members.extend(bindings.heap_buffers.values().copied());
    for (place, subs) in &bindings.table_views {
        if resource_kind(subs[0])? == ResourceKind::Buffer {
            if subs.len() != 1 {
                return Err(format!("{place:?} has {} buffer bindings", subs.len()));
            }
            members.push(subs[0]);
        }
    }
    members.extend(bindings.root_descs.values().copied());
    members.extend(consumed_vbs.iter().map(|&(_, b)| b));
    if let Some(ib) = bindings.index_buffer {
        members.push(ib);
    }
    if matches!(
        validated_dispatch,
        ValidatedDispatch::ComputeIndirectDirect { .. }
            | ValidatedDispatch::DrawIndirect { .. }
            | ValidatedDispatch::DrawIndexedIndirect { .. }
            | ValidatedDispatch::MeshIndirect { .. }
    ) && let Some(args) = bindings.indirect_args
    {
        members.push(args);
    }
    if matches!(
        validated_dispatch,
        ValidatedDispatch::DrawIndirect { has_count: true, .. }
            | ValidatedDispatch::DrawIndexedIndirect { has_count: true, .. }
            | ValidatedDispatch::MeshIndirect { has_count: true, .. }
    ) && let Some(count) = bindings.indirect_count
    {
        members.push(count);
    }

    let mut intervals: Vec<(u64, u64, &BoundResourceInput)> = Vec::new();
    for b in members {
        if b.title_gpu_va == 0 || b.byte_len == 0 {
            continue;
        }
        let base_va = buffer_blob_base_va(b, sample, mode).ok_or_else(|| {
            format!("buffer VA {:#x} underflows buffer_shift {}", b.title_gpu_va, b.buffer_shift)
        })?;
        let end = base_va
            .checked_add(b.byte_len)
            .ok_or_else(|| format!("buffer blob VA {base_va:#x} + {} overflows u64", b.byte_len))?;
        intervals.push((base_va, end, b));
    }
    intervals.sort_by_key(|&(va, end, b)| {
        (va, end, b.stage, b.source, b.root_slot, b.table_slot_offset)
    });

    let mut grouped: Vec<(u64, u64, Vec<(u64, &BoundResourceInput)>)> = Vec::new();
    for (va, end, b) in intervals {
        if let Some(last) = grouped.last_mut()
            && va < last.1
        {
            last.1 = last.1.max(end);
            last.2.push((va, b));
        } else {
            grouped.push((va, end, vec![(va, b)]));
        }
    }

    let starts = ViewStarts::now();
    let mut clusters = BufferClusters::default();
    'groups: for (min_va, max_end, group) in grouped {
        let total_len = usize::try_from(max_end - min_va)
            .map_err(|_| format!("buffer VA cluster [{min_va:#x}, {max_end:#x}) exceeds usize"))?;
        let first_byte_offset = group[0].1.byte_offset;
        let bytes = if group.len() == 1 {
            blob_of(blob, group[0].1)?.into_owned()
        } else {
            let mut merged = vec![0u8; total_len];
            let mut covered_end = 0usize;
            for &(base_va, b) in &group {
                let data = blob_of(blob, b)?;
                let off = (base_va - min_va) as usize;
                let end = off + data.len();
                let overlap_end = end.min(covered_end);
                if overlap_end > off && merged[off..overlap_end] != data[..(overlap_end - off)] {
                    if mode.is_diff() && !group.iter().any(|&(_, b)| may_be_written(b)) {
                        eprintln!("veprof_replay: views at [{min_va:#x}, {max_end:#x}) held different bytes in the game; each is replayed with its own");
                        for &(base_va, b) in &group {
                            let own = BufferCluster {
                                front: starts.front(base_va, &[(base_va, b)]),
                                min_va: base_va,
                                max_end: base_va + b.byte_len,
                                first_byte_offset: b.byte_offset,
                                bytes: Some(blob_of(blob, b)?.into_owned()),
                                buf_idx: None,
                            };
                            if clusters.holding(b, base_va).is_none() {
                                clusters.apart.push((b.blob_sha256.clone(), own));
                            }
                        }
                        continue 'groups;
                    }
                    return Err(format!(
                        "overlapping buffer VA cluster [{min_va:#x}, {max_end:#x}) has conflicting initial bytes at {:#x}..{:#x}",
                        min_va + off as u64,
                        min_va + overlap_end as u64
                    ));
                }
                if end > covered_end {
                    merged[covered_end..end].copy_from_slice(&data[(covered_end - off)..]);
                    covered_end = end;
                }
            }
            if covered_end != total_len {
                return Err(format!(
                    "buffer VA cluster [{min_va:#x}, {max_end:#x}) covered {covered_end} of {total_len} bytes"
                ));
            }
            merged
        };
        clusters.shared.push(BufferCluster {
            front: starts.front(min_va, &group),
            min_va,
            max_end,
            first_byte_offset,
            bytes: Some(bytes),
            buf_idx: None,
        });
    }
    Ok(clusters)
}

enum ImageViewOrigin {
    Heap { heap_slot: u32 },
    Table { place: TablePlace },
}

struct PreparedImageView<'s> {
    origin: ImageViewOrigin,
    label: String,
    output_key: Option<String>,
    title_gpu_va: u64,
    uav: bool,
    writable_uav: bool,
    sampled_twin: bool,
    stored_only: bool,
    vk_format: vk::Format,
    format_layout_dxgi: u32,
    d24_unorm_to_f32: bool,
    aspect_mask: u32,
    swizzle: [i32; 4],
    layout: ImageLayout,
    view_first_mip: u32,
    view_mips: u32,
    view_first_slice: u32,
    view_layers: u32,
    subs: Vec<&'s BoundResourceInput>,
}

struct PlanState<'p> {
    profile: &'p TargetDeviceProfile,
    sample: &'p PipelineInputSample,
    mode: ReplayMode,
    heap_layout: ReplayHeapLayout,
    clusters: BufferClusters,
    buffers: Vec<BufferUploadPlan>,
    buffer_index: BTreeMap<(u64, u64, u64, Vec<u8>), usize>,
    textures: Vec<TextureUploadPlan>,
    image_views: Vec<ImageViewPlan>,
    set0_slots: Vec<Set0SlotBinding>,
    shifts: Vec<u32>,
    strides: Vec<u32>,
    next_slot: u32,
    strides_not_recorded: BTreeSet<(Option<u8>, u32)>,
}

impl<'p> PlanState<'p> {
    fn new(
        profile: &'p TargetDeviceProfile,
        sample: &'p PipelineInputSample,
        mode: ReplayMode,
        heap_layout: ReplayHeapLayout,
        clusters: BufferClusters,
    ) -> Self {
        let len = heap_layout.view_array_len() as usize;
        Self {
            profile,
            sample,
            mode,
            heap_layout,
            clusters,
            buffers: Vec::new(),
            buffer_index: BTreeMap::new(),
            textures: Vec::new(),
            image_views: Vec::new(),
            set0_slots: Vec::new(),
            shifts: vec![0; len],
            strides: vec![0; len],
            next_slot: heap_layout.first_live_slot(),
            strides_not_recorded: BTreeSet::new(),
        }
    }

    fn place_slot(&mut self, slot: u32, words: [u32; 2], binding: Set0SlotBinding) -> Result<(), String> {
        if slot >= self.heap_layout.title_limit {
            return Err(format!(
                "ResourceHeap slot {slot} lies at or past title_limit {}",
                self.heap_layout.title_limit
            ));
        }
        self.shifts[slot as usize] = words[0];
        self.strides[slot as usize] = words[1];
        self.set0_slots.push(Set0SlotBinding { slot, ..binding });
        Ok(())
    }

    fn bind_buffer<'b>(
        &mut self,
        b: &BoundResourceInput,
        blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
        usage: u32,
        writable: bool,
    ) -> Result<BufferSlice, String> {
        if b.title_gpu_va != 0 && b.byte_len > 0 {
            let base_va = buffer_blob_base_va(b, self.sample, self.mode).ok_or_else(|| {
                format!("buffer VA {:#x} underflows buffer_shift {}", b.title_gpu_va, b.buffer_shift)
            })?;
            let cluster = self.clusters.holding(b, base_va).ok_or_else(|| {
                format!(
                    "buffer blob VA {base_va:#x}..{:#x} missing from pre-scanned buffer clusters",
                    base_va.saturating_add(b.byte_len)
                )
            })?;
            let byte_offset = base_va - cluster.min_va + cluster.front;
            let buf_idx = match cluster.buf_idx {
                Some(idx) => {
                    let plan = &mut self.buffers[idx];
                    plan.usage_flags |= usage;
                    plan.writable |= writable;
                    idx
                }
                None => {
                    let mut bytes = cluster
                        .bytes
                        .take()
                        .ok_or_else(|| format!("buffer cluster {:#x} bytes already consumed", cluster.min_va))?;
                    bytes.splice(0..0, std::iter::repeat_n(0, cluster.front as usize));
                    let key = format!(
                        "buf{:03}:{:#x}+{}:{}",
                        self.buffers.len(),
                        cluster.min_va,
                        cluster.first_byte_offset,
                        bytes.len()
                    );
                    let min_va = cluster.min_va - cluster.front;
                    let idx = self.buffers.len();
                    self.buffers.push(BufferUploadPlan {
                        key,
                        bytes,
                        writable,
                        usage_flags: usage | BUF_USAGE_BDA,
                        title_gpu_va: min_va,
                    });
                    cluster.buf_idx = Some(idx);
                    idx
                }
            };
            return Ok(BufferSlice {
                buf_idx,
                byte_offset,
                byte_len: b.byte_len,
            });
        }
        let bytes = blob_of(blob, b)?;
        let buf_idx = self.add_standalone_buffer(b, bytes, usage, writable);
        Ok(BufferSlice {
            buf_idx,
            byte_offset: 0,
            byte_len: b.byte_len,
        })
    }

    fn bind_indirect_buffer<'b>(
        &mut self,
        b: &BoundResourceInput,
        blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
    ) -> Result<usize, String> {
        let slice = self.bind_buffer(b, blob, BUF_USAGE_INDIRECT, false)?;
        if slice.byte_offset == 0 {
            return Ok(slice.buf_idx);
        }
        // ReplayDispatch has no indirect offset field, so isolate a non-zero sub-slice at offset 0.
        let bytes = blob_of(blob, b)?.into_owned();
        Ok(self.add_raw_buffer(
            format!(
                "buf{:03}:indirect:{:#x}+{}:{}",
                self.buffers.len(),
                b.title_gpu_va,
                b.byte_offset,
                b.byte_len
            ),
            bytes,
            BUF_USAGE_INDIRECT,
            false,
            b.title_gpu_va,
        ))
    }

    fn add_standalone_buffer(
        &mut self,
        b: &BoundResourceInput,
        bytes: Cow<'_, [u8]>,
        usage: u32,
        writable: bool,
    ) -> usize {
        let key = (
            b.title_gpu_va,
            b.byte_offset,
            b.byte_len,
            b.blob_sha256.clone(),
        );
        if let Some(&idx) = self.buffer_index.get(&key) {
            let plan = &mut self.buffers[idx];
            plan.usage_flags |= usage;
            plan.writable |= writable;
            return idx;
        }
        let idx = self.add_raw_buffer(
            format!(
                "buf{:03}:{:#x}+{}:{}",
                self.buffers.len(),
                b.title_gpu_va,
                b.byte_offset,
                b.byte_len
            ),
            bytes.into_owned(),
            usage,
            writable,
            b.title_gpu_va,
        );
        self.buffer_index.insert(key, idx);
        idx
    }

    fn add_raw_buffer(
        &mut self,
        key: String,
        bytes: Vec<u8>,
        usage: u32,
        writable: bool,
        title_gpu_va: u64,
    ) -> usize {
        self.buffers.push(BufferUploadPlan {
            key,
            bytes,
            writable,
            usage_flags: usage | BUF_USAGE_BDA,
            title_gpu_va,
        });
        self.buffers.len() - 1
    }

    fn alloc_slot(&mut self, words: [u32; 2], binding: Set0SlotBinding) -> Result<u32, String> {
        let slot = self.next_slot;
        if slot >= self.heap_layout.view_null {
            return Err(format!(
                "more than {} live set-0 slots",
                self.heap_layout.view_null - self.heap_layout.first_live_slot()
            ));
        }
        self.next_slot += 1;
        self.shifts[slot as usize] = words[0];
        self.strides[slot as usize] = words[1];
        self.set0_slots.push(Set0SlotBinding { slot, ..binding });
        Ok(slot)
    }

    fn heap_buffer_view<'b>(
        &mut self,
        heap_slot: u32,
        b: &BoundResourceInput,
        blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
        observed: &mut BTreeMap<String, ObservableOutputKind>,
    ) -> Result<(), String> {
        let uav = b.writable_uav;
        // Only constants have neither stride nor format in a recording of records, whose card record says rows of 16.
        let constants = self.sample.records.is_some() && (b.buffer_stride, b.dxgi_format) == (0, 0);
        let declared = if constants { Some(vesuvite_gpu_abi::CONSTANT_STRIDE) } else { (b.buffer_stride > 0).then_some(b.buffer_stride) };
        if declared.is_none() && b.dxgi_format == 0 {
            self.strides_not_recorded.insert((None, heap_slot));
        }
        let (shift, stride) = prove_buffer_shift(
            BindingSourceKind::ResourceHeap,
            b.dxgi_format,
            b.byte_offset,
            b.byte_len,
            b.title_gpu_va,
            declared,
            false,
            false,
            captured_buffer_shift(b, self.sample, self.mode),
        )
        .map_err(|r| format!("ResourceHeap buffer slot {heap_slot} has no proven shift: {r}"))?;
        let typed = match b.dxgi_format {
            0 | DXGI_R32_TYPELESS => None,
            fmt => Some(fmt),
        };
        let mut usage = BUF_USAGE_STORAGE;
        if typed.is_some() {
            usage |= BUF_USAGE_UNIFORM_TEXEL | if uav { BUF_USAGE_STORAGE_TEXEL } else { 0 };
        }
        let slice = self.bind_buffer(b, blob, usage, uav)?;
        let mut binding = Set0SlotBinding {
            storage_buf_idx: Some(slice.buf_idx),
            storage_buf_offset: slice.byte_offset,
            storage_buf_len: slice.byte_len,
            ..Set0SlotBinding::default()
        };
        if let Some(fmt) = typed {
            let texel = self.texel_view(slice, fmt, uav)?;
            binding.uniform_texel_view = Some(texel);
            if uav {
                binding.storage_texel_view = Some(texel);
            }
        }
        if uav {
            observed.insert(
                format!("buffer/resource_heap/{heap_slot}"),
                ObservableOutputKind::Buffer {
                    buf_idx: slice.buf_idx,
                },
            );
        }
        self.place_slot(heap_slot, [shift, stride], binding)
    }

    fn format_support(
        &self,
        vk_format: vk::Format,
    ) -> Result<super::types::FormatUsageSupport, String> {
        self.profile.format(vk_format).ok_or_else(|| {
            format!(
                "{} reports no support for {vk_format:?}",
                self.profile.target
            )
        })
    }

    fn buffer_view_with_slice<'b>(
        &mut self,
        place: &TablePlace,
        b: &BoundResourceInput,
        module: &TranslatedStageModule,
        blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
        observed: &mut BTreeMap<String, ObservableOutputKind>,
    ) -> Result<(u32, BufferSlice), String> {
        let uav = place.source == BindingSourceKind::TableUav;
        if place.source != BindingSourceKind::TableCbv && (b.buffer_stride, b.dxgi_format) == (0, 0) {
            self.strides_not_recorded.insert((Some(place.root_slot), place.offset));
        }
        let declared = (b.buffer_stride > 0)
            .then_some(b.buffer_stride)
            .or_else(|| {
                module
                    .requirements
                    .structured_strides
                    .get(&(place.root_slot, place.offset))
                    .copied()
            })
            .or_else(|| {
                module
                    .requirements
                    .raw_buffer_table_slots
                    .contains(&(place.root_slot, place.offset))
                    .then_some(1)
            });
        let (shift, stride) = prove_buffer_shift(
            place.source,
            b.dxgi_format,
            b.byte_offset,
            b.byte_len,
            b.title_gpu_va,
            declared,
            module.requirements.uses_shifts_table,
            module.requirements.uses_strides_table,
            captured_buffer_shift(b, self.sample, self.mode),
        )
        .map_err(|r| format!("{place:?} has no proven buffer shift: {r}"))?;
        let typed = match (place.source, b.dxgi_format) {
            (BindingSourceKind::TableCbv, _) | (_, 0 | DXGI_R32_TYPELESS) => None,
            (_, fmt) => Some(fmt),
        };
        let mut usage = BUF_USAGE_STORAGE;
        if typed.is_some() {
            usage |= BUF_USAGE_UNIFORM_TEXEL | if uav { BUF_USAGE_STORAGE_TEXEL } else { 0 };
        }
        let writable = uav && b.writable_uav;
        let slice = self.bind_buffer(b, blob, usage, writable)?;
        let mut binding = Set0SlotBinding {
            storage_buf_idx: Some(slice.buf_idx),
            storage_buf_offset: slice.byte_offset,
            storage_buf_len: slice.byte_len,
            ..Set0SlotBinding::default()
        };
        if let Some(fmt) = typed {
            let texel = self.texel_view(slice, fmt, uav)?;
            binding.uniform_texel_view = Some(texel);
            if uav {
                binding.storage_texel_view = Some(texel);
            }
        }
        let words = [shift, stride];
        if writable {
            let key = format!(
                "buffer/{}/table_uav/{}/{}",
                role_tag(place.role),
                place.root_slot,
                place.offset
            );
            observed.insert(
                key,
                ObservableOutputKind::Buffer {
                    buf_idx: slice.buf_idx,
                },
            );
        }
        self.alloc_slot(words, binding).map(|slot| (slot, slice))
    }

    fn texel_view(
        &self,
        slice: BufferSlice,
        fmt: u32,
        storage: bool,
    ) -> Result<TexelViewSpec, String> {
        let vk_format = typed_buffer_vk_format(fmt)
            .ok_or_else(|| format!("typed buffer format {fmt} has no Vulkan format"))?;
        let support = self.format_support(vk_format)?;
        if !support.uniform_texel || (storage && !support.storage_texel) {
            return Err(format!(
                "{vk_format:?} lacks texel-buffer support on {}",
                self.profile.target
            ));
        }
        let block = vk_format_texel_block_size(vk_format);
        let backing_end = slice
            .byte_offset
            .checked_add(slice.byte_len)
            .ok_or("texel view offset overflow")?;
        // Any start is taken here and no element limit is set: the executor's device has its own checks.
        let at = texel_view_range(slice.byte_offset, slice.byte_len, backing_end, 1, block, 0)
            .map_err(|e| format!("{vk_format:?}: {e}"))?;
        Ok(TexelViewSpec {
            buf_idx: slice.buf_idx,
            vk_format_raw: vk_format.as_raw(),
            byte_offset: at.offset,
            byte_len: at.range,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_image_view<'s>(
        &self,
        origin: ImageViewOrigin,
        label: String,
        output_key: Option<String>,
        uav: bool,
        writable_uav: bool,
        require_sampled_twin: bool,
        access: ReflectedImageAccess,
        subs: Vec<&'s BoundResourceInput>,
    ) -> Result<PreparedImageView<'s>, String> {
        let first = subs[0];
        let kind = resource_kind(first)?;
        let d24_unorm_to_f32 = self.mode.is_diff()
            && is_d24_depth_plane_view(first.dxgi_format, first.view_dxgi_format);
        let format = replay_texture_format(first, uav, self.mode).ok_or_else(|| {
            format!(
                "{label} view format {} cannot read format {}",
                first.view_dxgi_format, first.dxgi_format
            )
        })?;
        for s in &subs {
            let same = s.resource_kind == first.resource_kind
                && s.dxgi_format == first.dxgi_format
                && replay_texture_format(s, uav, self.mode) == Some(format)
                && (self.mode.is_diff() && is_d24_depth_plane_view(s.dxgi_format, s.view_dxgi_format))
                    == d24_unorm_to_f32
                && s.view_mip_count == first.view_mip_count
                && s.view_layer_count == first.view_layer_count
                && s.writable_uav == first.writable_uav
                && (!self.mode.is_diff() || s.title_gpu_va == first.title_gpu_va);
            if !same || s.sample_count > 1 {
                return Err(format!("{label} subresources disagree or are multisampled"));
            }
        }
        let view_first_mip = subs.iter().map(|s| s.mip_level).min().unwrap_or(0);
        let view_first_slice = subs.iter().map(|s| s.array_slice).min().unwrap_or(0);
        let base = subs
            .iter()
            .find(|s| s.mip_level == view_first_mip && s.array_slice == view_first_slice)
            .ok_or_else(|| format!("{label} has no base subresource"))?;
        let view_mips = first.view_mip_count;
        let layout = image_layout(
            kind,
            access,
            base.width,
            base.height,
            base.depth_or_layers,
            first.view_layer_count,
            view_mips,
        )?;
        let vk_format = texture_format_for(format.dxgi, d24_unorm_to_f32)?;
        let support = self.format_support(vk_format)?;
        if !(if uav { support.storage } else { support.sampled }) {
            return Err(format!(
                "{vk_format:?} cannot back a {} view on {}",
                if uav { "storage" } else { "sampled" },
                self.profile.target
            ));
        }
        if uav && require_sampled_twin && !support.sampled {
            return Err(format!(
                "{label} is read through binding {BIND_SAMPLED_IMAGE} but {vk_format:?} cannot be sampled on {}",
                self.profile.target
            ));
        }
        let sampled_twin = uav && support.sampled;
        let mut seen = BTreeSet::new();
        for s in &subs {
            let mip = s.mip_level - view_first_mip;
            let slice = s.array_slice - view_first_slice;
            let want = [
                (layout.width >> mip).max(1),
                (layout.height >> mip).max(1),
                if layout.image_type == vk::ImageType::TYPE_3D {
                    (layout.base_depth >> mip).max(1)
                } else {
                    1
                },
            ];
            let got = [
                s.width,
                s.height,
                if layout.image_type == vk::ImageType::TYPE_3D {
                    s.depth_or_layers
                } else {
                    1
                },
            ];
            if mip >= view_mips
                || slice >= layout.array_layers
                || want != got
                || !seen.insert((mip, slice))
            {
                return Err(format!(
                    "{label} subresource mip {mip} slice {slice} {got:?} does not fit {want:?}"
                ));
            }
        }
        if seen.len() as u64 != u64::from(view_mips) * u64::from(layout.array_layers) {
            return Err(format!(
                "{label} captured {} of {view_mips}x{} subresources",
                seen.len(),
                layout.array_layers
            ));
        }
        Ok(PreparedImageView {
            origin,
            label,
            output_key,
            title_gpu_va: first.title_gpu_va,
            uav,
            writable_uav,
            sampled_twin,
            stored_only: false,
            vk_format,
            format_layout_dxgi: if d24_unorm_to_f32 { 41 } else { format.layout },
            d24_unorm_to_f32,
            aspect_mask: image_view_aspect_mask(vk_format),
            swizzle: super::view_swizzle::of(first, uav),
            layout,
            view_first_mip,
            view_mips,
            view_first_slice,
            view_layers: layout.array_layers,
            subs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_shader_textures<'s, 'b>(
        &mut self,
        heap_textures: &BTreeMap<u32, BTreeMap<(u32, u32), &'s BoundResourceInput>>,
        all_reflected_images: &[ReflectedImageAccess],
        table_texture_views: &[(TablePlace, &[&'s BoundResourceInput], &TranslatedStageModule)],
        accesses: &BTreeMap<StageRole, Vec<Set0Access>>,
        blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
        tables: &mut TableLayout,
        assigned_table_slots: &mut BTreeSet<(StageRole, u8, u32)>,
        observed: &mut BTreeMap<String, ObservableOutputKind>,
    ) -> Result<(), String> {
        let mut prepared = Vec::new();
        for (&heap_slot, subs_map) in heap_textures {
            let ordered: Vec<&BoundResourceInput> = subs_map.values().copied().collect();
            let first = ordered[0];
            let kind = resource_kind(first)?;
            let uav = first.writable_uav;
            let base_mip = ordered.iter().map(|s| s.mip_level).min().unwrap_or(0);
            let base_slice = ordered.iter().map(|s| s.array_slice).min().unwrap_or(0);
            let base = ordered
                .iter()
                .find(|s| s.mip_level == base_mip && s.array_slice == base_slice)
                .ok_or_else(|| format!("ResourceHeap texture slot {heap_slot} has no base subresource"))?;
            let access = resource_heap_image_access(
                kind,
                first.view_layer_count,
                base.width,
                base.height,
                uav,
                all_reflected_images,
            );
            let output_key = uav.then(|| format!("image/resource_heap/{heap_slot}"));
            prepared.push(self.prepare_image_view(
                ImageViewOrigin::Heap { heap_slot },
                format!("resource_heap/{heap_slot}"),
                output_key,
                uav,
                uav,
                false,
                access,
                ordered,
            )?);
        }
        for &(place, subs, module) in table_texture_views {
            if place.source == BindingSourceKind::TableCbv {
                return Err(format!("{place:?} binds a texture as a constant buffer"));
            }
            let Some(access) = resolve_image_type(&place, &accesses[&place.role])? else {
                if table_binding_is_required_for_mode(
                    &module.requirements,
                    place.root_slot,
                    place.offset,
                    self.mode,
                ) {
                    return Err(format!("{place:?} is a required image no proven access types"));
                }
                continue;
            };
            let first = subs[0];
            let uav = place.source == BindingSourceKind::TableUav;
            let writable_uav = uav && first.writable_uav;
            let usage = module
                .requirements
                .table_image_usages
                .get(&(place.root_slot, place.offset))
                .copied()
                .unwrap_or_default();
            let output_key = writable_uav.then(|| {
                format!(
                    "image/{}/table_uav/{}/{}",
                    role_tag(place.role),
                    place.root_slot,
                    place.offset
                )
            });
            let stored_only = uav && super::stored_only::slots(module).contains(&(first.stage, place.root_slot.into(), place.offset));
            let view = self.prepare_image_view(
                ImageViewOrigin::Table { place },
                format!(
                    "{}/{}/{}/{}",
                    role_tag(place.role),
                    source_tag(place.source),
                    place.root_slot,
                    place.offset
                ),
                output_key,
                uav,
                writable_uav,
                usage.sampled,
                access,
                subs.to_vec(),
            )?;
            prepared.push(PreparedImageView { stored_only, ..view });
        }

        // Only share a backing VkImage across same-VA views when at least one view is writable.
        let writable_vas: BTreeSet<u64> = if self.mode.is_diff() {
            prepared
                .iter()
                .filter(|v| v.title_gpu_va != 0 && v.uav)
                .map(|v| v.title_gpu_va)
                .collect()
        } else {
            BTreeSet::new()
        };
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        // Images the shaders only store to share memory only with views of their own texel size, as `one_image_each` admits them.
        let read_vas: BTreeSet<u64> = prepared.iter().filter(|v| !v.stored_only).map(|v| v.title_gpu_va).collect();
        let mode = self.mode;
        let image_of = |v: &PreparedImageView<'_>| {
            let block = image_block(v.format_layout_dxgi, false, mode).filter(|_| !read_vas.contains(&v.title_gpu_va));
            (v.title_gpu_va, block.map(|b| (b.bytes, b.dim)))
        };
        let mut va_to_cluster: BTreeMap<_, usize> = BTreeMap::new();
        for (idx, view) in prepared.iter().enumerate() {
            if self.mode.is_diff() && writable_vas.contains(&view.title_gpu_va) {
                if let Some(&cidx) = va_to_cluster.get(&image_of(view)) {
                    clusters[cidx].push(idx);
                } else {
                    let cidx = clusters.len();
                    va_to_cluster.insert(image_of(view), cidx);
                    clusters.push(vec![idx]);
                }
            } else {
                clusters.push(vec![idx]);
            }
        }

        for view_indices in clusters {
            let first = &prepared[view_indices[0]];
            let image_type = first.layout.image_type;
            let first_block = image_block(first.format_layout_dxgi, false, self.mode);
            for &vi in &view_indices[1..] {
                let v = &prepared[vi];
                if v.layout.image_type != image_type
                    || v.d24_unorm_to_f32 != first.d24_unorm_to_f32
                    || v.aspect_mask != first.aspect_mask
                    || image_block(v.format_layout_dxgi, false, self.mode) != first_block
                {
                    return Err(format!(
                        "shared texture VA {:#x} mixes incompatible image views ({} vs {})",
                        first.title_gpu_va, first.label, v.label
                    ));
                }
            }

            let backing_first_mip = view_indices
                .iter()
                .map(|&vi| prepared[vi].view_first_mip)
                .min()
                .unwrap_or(0);
            let backing_end_mip = view_indices
                .iter()
                .map(|&vi| prepared[vi].view_first_mip + prepared[vi].view_mips)
                .max()
                .unwrap_or(1);
            let backing_mips = backing_end_mip - backing_first_mip;
            let backing_first_slice = view_indices
                .iter()
                .map(|&vi| prepared[vi].view_first_slice)
                .min()
                .unwrap_or(0);
            let backing_end_slice = view_indices
                .iter()
                .map(|&vi| prepared[vi].view_first_slice + prepared[vi].view_layers)
                .max()
                .unwrap_or(1);
            let backing_layers = backing_end_slice - backing_first_slice;
            if image_type == vk::ImageType::TYPE_3D && backing_layers != 1 {
                return Err(format!(
                    "shared 3D texture VA {:#x} spans {backing_layers} slices",
                    first.title_gpu_va
                ));
            }
            let base_sub = view_indices
                .iter()
                .flat_map(|&vi| prepared[vi].subs.iter().copied())
                .find(|s| s.mip_level == backing_first_mip)
                .ok_or_else(|| format!("texture {} has no base mip {backing_first_mip}", first.label))?;
            let w0 = base_sub.width;
            let h0 = base_sub.height;
            let d0 = if image_type == vk::ImageType::TYPE_3D {
                base_sub.depth_or_layers
            } else {
                1
            };
            let cube_compatible = view_indices.iter().any(|&vi| prepared[vi].layout.cube);
            if cube_compatible
                && (image_type != vk::ImageType::TYPE_2D
                    || w0 != h0
                    || backing_layers < 6
                    || !backing_layers.is_multiple_of(6))
            {
                return Err(format!(
                    "shared cube texture VA {:#x} extent {w0}x{h0} layers {backing_layers} is not cube-compatible",
                    first.title_gpu_va
                ));
            }
            let backing_view_type = if view_indices.len() == 1 {
                first.layout.view_type
            } else {
                match image_type {
                    vk::ImageType::TYPE_1D => {
                        if backing_layers > 1 {
                            vk::ImageViewType::TYPE_1D_ARRAY
                        } else {
                            vk::ImageViewType::TYPE_1D
                        }
                    }
                    vk::ImageType::TYPE_2D => {
                        if cube_compatible {
                            if backing_layers == 6 {
                                vk::ImageViewType::CUBE
                            } else {
                                vk::ImageViewType::CUBE_ARRAY
                            }
                        } else if backing_layers > 1 {
                            vk::ImageViewType::TYPE_2D_ARRAY
                        } else {
                            vk::ImageViewType::TYPE_2D
                        }
                    }
                    vk::ImageType::TYPE_3D => vk::ImageViewType::TYPE_3D,
                    _ => first.layout.view_type,
                }
            };

            let mut distinct_formats = Vec::new();
            for &vi in &view_indices {
                let raw = prepared[vi].vk_format.as_raw();
                if !distinct_formats.contains(&raw) {
                    distinct_formats.push(raw);
                }
            }
            let any_uav = view_indices.iter().any(|&vi| prepared[vi].uav);
            let any_writable_uav = view_indices.iter().any(|&vi| prepared[vi].writable_uav);
            let backing_vk_format = if any_uav {
                view_indices
                    .iter()
                    .map(|&vi| &prepared[vi])
                    .find(|v| v.uav)
                    .map(|v| v.vk_format)
                    .unwrap_or(first.vk_format)
            } else {
                first.vk_format
            };
            let sampled_twin = view_indices.iter().any(|&vi| prepared[vi].sampled_twin)
                || (any_uav && view_indices.iter().any(|&vi| !prepared[vi].uav));
            let mutable_view_formats = if distinct_formats.len() > 1 {
                distinct_formats
            } else {
                Vec::new()
            };

            let mut sub_map: BTreeMap<(u32, u32), TextureSubresourceUpload> = BTreeMap::new();
            for &vi in &view_indices {
                let v = &prepared[vi];
                for s in &v.subs {
                    let mip = s.mip_level - backing_first_mip;
                    let slice = s.array_slice - backing_first_slice;
                    let want = [
                        (w0 >> mip).max(1),
                        (h0 >> mip).max(1),
                        if image_type == vk::ImageType::TYPE_3D {
                            (d0 >> mip).max(1)
                        } else {
                            1
                        },
                    ];
                    let got = [
                        s.width,
                        s.height,
                        if image_type == vk::ImageType::TYPE_3D {
                            s.depth_or_layers
                        } else {
                            1
                        },
                    ];
                    if mip >= backing_mips || slice >= backing_layers || got != want {
                        return Err(format!(
                            "shared texture {} subresource mip {mip} slice {slice} {got:?} does not fit {want:?}",
                            v.label
                        ));
                    }
                    let bytes = blob_of(blob, s)?;
                    if let Some(existing) = sub_map.get(&(mip, slice)) {
                        if existing.width != got[0]
                            || existing.height != got[1]
                            || existing.depth != got[2]
                            || existing.bytes.as_slice() != bytes.as_ref()
                        {
                            return Err(format!(
                                "shared texture VA {:#x} subresource mip {mip} slice {slice} has conflicting initial bytes",
                                first.title_gpu_va
                            ));
                        }
                    } else {
                        sub_map.insert(
                            (mip, slice),
                            TextureSubresourceUpload {
                                mip_level: mip,
                                array_slice: slice,
                                width: got[0],
                                height: got[1],
                                depth: got[2],
                                bytes: bytes.into_owned(),
                            },
                        );
                    }
                }
            }
            if sub_map.len() as u64 != u64::from(backing_mips) * u64::from(backing_layers) {
                return Err(format!(
                    "texture {} captured {} of {backing_mips}x{backing_layers} subresources",
                    first.label,
                    sub_map.len()
                ));
            }
            let subresources: Vec<TextureSubresourceUpload> = sub_map.into_values().collect();
            let tex_idx = self.textures.len();
            self.textures.push(TextureUploadPlan {
                key: format!("tex{tex_idx:03}:{}", first.label),
                vk_format_raw: backing_vk_format.as_raw(),
                image_type_dim: image_type.as_raw() as u32,
                view_type_raw: backing_view_type.as_raw(),
                base_width: w0,
                base_height: h0,
                base_depth: d0,
                mip_levels: backing_mips,
                array_layers: backing_layers,
                cube_compatible,
                writable_uav: any_writable_uav,
                sampled_twin,
                mutable_view_formats,
                d24_unorm_to_f32: first.d24_unorm_to_f32,
                subresources,
            });

            for &vi in &view_indices {
                let v = &prepared[vi];
                let view_idx = self.image_views.len();
                self.image_views.push(ImageViewPlan {
                    tex_idx,
                    view_type_raw: v.layout.view_type.as_raw(),
                    vk_format_raw: v.vk_format.as_raw(),
                    aspect_mask: v.aspect_mask,
                    base_mip_level: v.view_first_mip - backing_first_mip,
                    level_count: v.view_mips,
                    base_array_layer: v.view_first_slice - backing_first_slice,
                    layer_count: v.view_layers,
                    swizzle: v.swizzle,
                });
                let binding = if v.uav {
                    Set0SlotBinding {
                        storage_tex_idx: Some(tex_idx),
                        storage_view_idx: Some(view_idx),
                        sampled_tex_idx: v.sampled_twin.then_some(tex_idx),
                        sampled_view_idx: v.sampled_twin.then_some(view_idx),
                        ..Set0SlotBinding::default()
                    }
                } else {
                    Set0SlotBinding {
                        sampled_tex_idx: Some(tex_idx),
                        sampled_view_idx: Some(view_idx),
                        ..Set0SlotBinding::default()
                    }
                };
                if let Some(key) = &v.output_key {
                    observed.insert(key.clone(), ObservableOutputKind::StorageImage { tex_idx });
                }
                match v.origin {
                    ImageViewOrigin::Heap { heap_slot } => {
                        self.place_slot(heap_slot, v.layout.words, binding)?;
                    }
                    ImageViewOrigin::Table { place } => {
                        let slot = self.alloc_slot(v.layout.words, binding)?;
                        tables.assign(&place, slot)?;
                        assigned_table_slots.insert((place.role, place.root_slot, place.offset));
                    }
                }
            }
        }
        Ok(())
    }
}

fn image_view_aspect_mask(vk_format: vk::Format) -> u32 {
    match vk_format {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
            vk::ImageAspectFlags::DEPTH.as_raw()
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL.as_raw(),
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => {
            (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL).as_raw()
        }
        _ => vk::ImageAspectFlags::COLOR.as_raw(),
    }
}

fn texture_format_for(dxgi: u32, d24_unorm_to_f32: bool) -> Result<vk::Format, String> {
    if d24_unorm_to_f32 && matches!(dxgi, 40 | 44..=46) {
        return Ok(vk::Format::D32_SFLOAT);
    }
    texture_format(dxgi)
}

fn texture_format(dxgi: u32) -> Result<vk::Format, String> {
    if matches!(dxgi, 19..=22 | 44..=47) {
        return Err(format!(
            "depth-stencil texture format {dxgi} needs per-aspect uploads"
        ));
    }
    let f = dxgi_to_vk_format(DxgiFormat(dxgi), false);
    if f == vk::Format::UNDEFINED {
        return Err(format!("texture format {dxgi} has no Vulkan format"));
    }
    Ok(f)
}

fn resolve_image_type(
    place: &TablePlace,
    accesses: &[Set0Access],
) -> Result<Option<ReflectedImageAccess>, String> {
    let want = ProvenSlot::Table {
        root_slot: place.root_slot,
        table_slot: place.offset,
    };
    let bindings: &[u32] = if place.source == BindingSourceKind::TableUav {
        &[BIND_STORAGE_IMAGE, BIND_SAMPLED_IMAGE]
    } else {
        &[BIND_SAMPLED_IMAGE]
    };
    let mut kinds: Vec<ReflectedImageAccess> = Vec::new();
    for a in accesses
        .iter()
        .filter(|a| a.slot == want && bindings.contains(&a.binding))
    {
        let Some(img) = a.image else { continue };
        if !kinds
            .iter()
            .any(|k| (k.dim, k.arrayed, k.multisampled) == (img.dim, img.arrayed, img.multisampled))
        {
            kinds.push(img);
        }
    }
    match kinds.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(*one)),
        many => Err(format!(
            "{place:?} is read as {} different image types",
            many.len()
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLayout {
    pub image_type: vk::ImageType,
    pub view_type: vk::ImageViewType,
    pub hw_type: u32,
    pub width: u32,
    pub height: u32,
    pub base_depth: u32,
    pub array_layers: u32,
    pub cube: bool,
    pub words: [u32; 2],
}

pub fn image_layout(
    kind: ResourceKind,
    access: ReflectedImageAccess,
    width: u32,
    height: u32,
    depth: u32,
    layers: u32,
    mips: u32,
) -> Result<ImageLayout, String> {
    if access.multisampled {
        return Err("multisampled images are not replayed".into());
    }
    if mips == 0 || layers == 0 {
        return Err(format!("view has {mips} mips and {layers} layers"));
    }
    let arrayed = access.arrayed;
    let (image_type, view_type, hw_type, cube) = match (kind, access.dim, arrayed) {
        (ResourceKind::Texture1d, dim::DIM_1D, false) if layers == 1 => (
            vk::ImageType::TYPE_1D,
            vk::ImageViewType::TYPE_1D,
            HeapImageDims::HW_TYPE_1D,
            false,
        ),
        (ResourceKind::Texture1d, dim::DIM_1D, true) => (
            vk::ImageType::TYPE_1D,
            vk::ImageViewType::TYPE_1D_ARRAY,
            HeapImageDims::HW_TYPE_1D_ARRAY,
            false,
        ),
        (ResourceKind::Texture2d, dim::DIM_2D, false) if layers == 1 => (
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            HeapImageDims::HW_TYPE_2D,
            false,
        ),
        (ResourceKind::Texture2d, dim::DIM_2D, true) => (
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            HeapImageDims::HW_TYPE_2D_ARRAY,
            false,
        ),
        (ResourceKind::Texture2d, dim::CUBE, false) if layers == 6 && width == height => (
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::CUBE,
            HeapImageDims::HW_TYPE_CUBE,
            true,
        ),
        (ResourceKind::Texture2d, dim::CUBE, true)
            if layers.is_multiple_of(6) && width == height =>
        {
            (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::CUBE_ARRAY,
                HeapImageDims::HW_TYPE_CUBE,
                true,
            )
        }
        (ResourceKind::Texture3d, dim::DIM_3D, false) if layers == 1 => (
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            HeapImageDims::HW_TYPE_3D,
            false,
        ),
        other => {
            return Err(format!(
                "captured {kind:?} with {layers} layers cannot back a {other:?} image access"
            ));
        }
    };
    let three_d = image_type == vk::ImageType::TYPE_3D;
    let base_depth = if three_d { depth } else { 1 };
    let words = HeapImageDims::pack_raw(
        width,
        height,
        if three_d { depth } else { layers },
        0,
        mips - 1,
        hw_type,
    )
    .map_err(|e| format!("heap image dims: {e}"))?;
    Ok(ImageLayout {
        image_type,
        view_type,
        hw_type,
        width,
        height,
        base_depth,
        array_layers: if three_d { 1 } else { layers },
        cube,
        words,
    })
}

pub fn inline_cap(role: StageRole) -> u32 {
    match role {
        StageRole::Compute => INLINE_USER_DATA_CS,
        _ => INLINE_USER_DATA_GFX,
    }
}

pub fn inline_ud_offset(role: StageRole) -> u32 {
    match role {
        StageRole::Compute => PC_OFF_CS_UD,
        StageRole::Pixel => PC_OFF_PS_UD,
        _ => PC_OFF_STAGE0_UD,
    }
}

pub fn write_inline_user_data(
    pc: &mut [u8; PUSH_CONSTANTS_SIZE as usize],
    role: StageRole,
    words: &[u32],
) {
    let base = inline_ud_offset(role) as usize;
    for (i, w) in words.iter().take(inline_cap(role) as usize).enumerate() {
        pc[base + 4 * i..base + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
}

#[allow(dead_code)]
pub fn stage_user_words(
    module: &TranslatedStageModule,
    snapshot: &StageInputSnapshot,
    tables: &TableLayout,
    quad_bits: u32,
) -> Result<Vec<u32>, String> {
    let empty_bufs = BTreeMap::new();
    let mut patches = Vec::new();
    stage_user_words_with_mode(module, snapshot, tables, quad_bits, ReplayMode::Acceptance, &empty_bufs, &mut patches)
}

pub fn stage_user_words_with_mode(
    module: &TranslatedStageModule,
    snapshot: &StageInputSnapshot,
    tables: &TableLayout,
    quad_bits: u32,
    mode: ReplayMode,
    table_buf_indices: &BTreeMap<(StageRole, u8, u32), usize>,
    view_address_patches: &mut Vec<ViewAddressPatch>,
) -> Result<Vec<u32>, String> {
    let slices: BTreeMap<(StageRole, u8, u32), BufferSlice> = table_buf_indices
        .iter()
        .map(|(&k, &buf_idx)| {
            (
                k,
                BufferSlice {
                    buf_idx,
                    byte_offset: 0,
                    byte_len: 0,
                },
            )
        })
        .collect();
    let empty_samplers = BTreeMap::new();
    stage_user_words_full(
        module,
        snapshot,
        tables,
        &empty_samplers,
        quad_bits,
        mode,
        &slices,
        view_address_patches,
    )
}

#[allow(clippy::too_many_arguments)]
fn stage_user_words_full(
    module: &TranslatedStageModule,
    snapshot: &StageInputSnapshot,
    tables: &TableLayout,
    sampler_table_bases: &BTreeMap<(StageRole, u8), u32>,
    quad_bits: u32,
    mode: ReplayMode,
    table_buf_slices: &BTreeMap<(StageRole, u8, u32), BufferSlice>,
    view_address_patches: &mut Vec<ViewAddressPatch>,
) -> Result<Vec<u32>, String> {
    let req = &module.requirements;
    let len = req
        .user_data
        .iter()
        .map(|u| u.index + 1)
        .max()
        .unwrap_or(0)
        .max(req.user_data_dwords);
    let mut words = vec![0u32; len as usize];
    for u in &req.user_data {
        let captured = snapshot.user_data.get(u.index as usize).copied();
        words[u.index as usize] = match u.root {
            RootType::Constants => captured.ok_or_else(|| {
                format!(
                    "{:?} user data {} was not captured ({} words)",
                    module.role,
                    u.index,
                    snapshot.user_data.len()
                )
            })?,
            RootType::Table if req.sampler_table_root_slots.contains(&u.slot) => {
                let first = sampler_table_bases
                    .get(&(module.role, u.slot))
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "{:?} sampler root table {} has no allocated sampler slice",
                            module.role, u.slot
                        )
                    })?;
                first << 4
            }
            RootType::Table => tables.base(module.role, u.slot)? << 5,
            RootType::ResourceHeap | RootType::SamplerHeap if mode.is_diff() => 0,
            RootType::Other(USER_QUAD_MASK) => quad_bits,
            RootType::Other(USER_GROUP_BASE) => {
                if captured.is_some_and(|v| v != 0) {
                    return Err(format!(
                        "captured group base {captured:?} is not the first part"
                    ));
                }
                0
            }
            RootType::Other(k) if mode.is_diff() && (k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1) && u.dword.is_multiple_of(8) => {
                let entry = u.dword / 8;
                if let Some(&slice) = table_buf_slices.get(&(module.role, u.slot, entry)) {
                    view_address_patches.push(ViewAddressPatch {
                        role: module.role,
                        dword_index: u.index,
                        buf_idx: slice.buf_idx,
                        byte_offset: slice.byte_offset,
                        hi: k == USER_VIEW_ADDRESS + 1,
                    });
                } else {
                    eprintln!(
                        "WARN [veprof_replay/diff] shader={:016x} user_view_address: table slot ({}, {}) has no captured buffer; writing 0 to user_data[{}]",
                        req.shader_hash, u.slot, entry, u.index
                    );
                }
                0
            }
            other => {
                return Err(format!(
                    "{:?} user data {} has unsupported root {other:?}",
                    module.role, u.index
                ));
            }
        };
    }
    Ok(words)
}

fn plan_attachments(
    admitted: &AdmittedSample,
    bindings: &BindingSet<'_>,
    profile: &TargetDeviceProfile,
) -> Result<(Vec<Option<AttachmentPlan>>, Option<AttachmentPlan>), String> {
    let Some(gs) = admitted.candidate.graphics_state.as_ref() else {
        if bindings.render_targets.is_empty() && bindings.depth_target.is_none() {
            return Ok((Vec::new(), None));
        }
        return Err("render targets captured without graphics state".into());
    };
    let count = gs.num_render_targets as usize;
    if count > gs.rt_formats.len() || bindings.render_targets.keys().any(|&s| s as usize >= count) {
        return Err(format!(
            "render targets {:?} exceed {count} targets",
            bindings.render_targets.keys()
        ));
    }
    let extent = |b: &BoundResourceInput| {
        (
            (b.width >> b.mip_level).max(1),
            (b.height >> b.mip_level).max(1),
            b.view_layer_count.max(1),
        )
    };
    let mut colors = Vec::with_capacity(count);
    for slot in 0..count {
        let fmt = gs.rt_formats[slot];
        let att = match (fmt, bindings.render_targets.get(&(slot as u32))) {
            (0, None) => None,
            (0, Some(_)) => {
                return Err(format!(
                    "render target {slot} bound without a pipeline format"
                ));
            }
            (_, None) => {
                return Err(format!(
                    "render target {slot} has format {fmt} but no captured target"
                ));
            }
            (fmt, Some(b)) => {
                let vk_format = dxgi_to_vk_format(DxgiFormat(fmt), false);
                if vk_format == vk::Format::UNDEFINED
                    || !profile
                        .format(vk_format)
                        .is_some_and(|s| s.color_attachment)
                {
                    return Err(format!(
                        "render target {slot} format {fmt} ({vk_format:?}) is not a color attachment on {}",
                        profile.target
                    ));
                }
                let (width, height, layers) = extent(b);
                Some(AttachmentPlan {
                    slot: slot as u32,
                    key: format!("color/{slot}"),
                    vk_format_raw: vk_format.as_raw(),
                    width,
                    height,
                    layers,
                    is_depth: false,
                    clear_color_f32: [0.0; 4],
                    clear_color_u32: [0; 4],
                    clear_depth: 0.0,
                    clear_stencil: 0,
                    is_integer: INTEGER_DXGI.contains(&fmt),
                })
            }
        };
        colors.push(att);
    }
    let depth = match (gs.depth_format, bindings.depth_target) {
        (0, None) => None,
        (0, Some(_)) => return Err("depth target bound without a pipeline depth format".into()),
        (fmt, None) => {
            return Err(format!(
                "depth format {fmt} without a captured depth target"
            ));
        }
        (_, Some(b)) => {
            let raw = admitted
                .resolved_depth_format_by_target
                .get(&profile.target)
                .copied()
                .flatten()
                .ok_or_else(|| format!("no resolved depth format for {}", profile.target))?;
            let (width, height, layers) = extent(b);
            Some(AttachmentPlan {
                slot: 0,
                key: "depth".into(),
                vk_format_raw: raw,
                width,
                height,
                layers,
                is_depth: true,
                clear_color_f32: [0.0; 4],
                clear_color_u32: [0; 4],
                clear_depth: gs.clear_depth_value(),
                clear_stencil: 0,
                is_integer: false,
            })
        }
    };
    Ok((colors, depth))
}

pub fn part_x(x: u32, part: u32, index: u32) -> u32 {
    let before = part.saturating_mul(index);
    if x > before {
        (x - before).min(part)
    } else {
        0
    }
}

struct SplitContext<'a> {
    base_pc: &'a [u8; PUSH_CONSTANTS_SIZE as usize],
    cs_root_table: Option<usize>,
    dword: u32,
    uses_bda: bool,
    /// For a records module, which is started whole: its parts are only counted together again, so none has a base.
    whole: bool,
}

impl SplitContext<'_> {
    fn payload(
        &self,
        base: u32,
        root_tables: &mut Vec<RootTableBuildPlan>,
    ) -> Result<SplitPartPayload, String> {
        if self.whole {
            return Ok(SplitPartPayload::PushConstants(*self.base_pc));
        }
        if !self.uses_bda && self.dword < INLINE_USER_DATA_CS {
            let mut pc = *self.base_pc;
            let at = (PC_OFF_CS_UD + 4 * self.dword) as usize;
            pc[at..at + 4].copy_from_slice(&base.to_le_bytes());
            return Ok(SplitPartPayload::PushConstants(pc));
        }
        let idx = self
            .cs_root_table
            .ok_or("spilled group base without a compute root table")?;
        let mut plan = root_tables[idx].clone();
        let spilled = plan
            .spilled_user_data
            .as_mut()
            .ok_or("spilled group base without spilled user data")?;
        let word = spilled
            .get_mut(self.dword as usize)
            .ok_or_else(|| format!("group base dword {} past the spilled user data", self.dword))?;
        *word = base;
        root_tables.push(plan);
        Ok(SplitPartPayload::RootTableSlice(root_tables.len() - 1))
    }
}

fn split_context<'a>(
    module: &TranslatedStageModule,
    base_pc: &'a [u8; PUSH_CONSTANTS_SIZE as usize],
    base_root_table: &BTreeMap<StageRole, usize>,
    dword: u32,
    uses_bda: bool,
) -> Result<SplitContext<'a>, String> {
    let req = &module.requirements;
    if req.push_plan.is_some() {
        return Ok(SplitContext { base_pc, cs_root_table: None, dword, uses_bda, whole: true });
    }
    let declared = req
        .user_data
        .iter()
        .any(|u| u.root == RootType::Other(USER_GROUP_BASE) && u.index == dword);
    if !declared || uses_bda != req.uses_bda_user_data {
        return Err(format!(
            "captured group base dword {dword} bda {uses_bda} does not match the translation (bda {})",
            req.uses_bda_user_data
        ));
    }
    Ok(SplitContext {
        base_pc,
        cs_root_table: base_root_table.get(&StageRole::Compute).copied(),
        dword,
        uses_bda,
        whole: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_dispatch<'b>(
    admitted: &AdmittedSample,
    modules: &BTreeMap<StageRole, &TranslatedStageModule>,
    bindings: &BindingSet<'_>,
    base_pc: &[u8; PUSH_CONSTANTS_SIZE as usize],
    base_root_table: &BTreeMap<StageRole, usize>,
    root_tables: &mut Vec<RootTableBuildPlan>,
    state: &mut PlanState<'_>,
    blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
    mode: ReplayMode,
) -> Result<ReplayDispatch, String> {
    let combo = admitted.candidate.stage_combo;
    let validated = &admitted.validated_dispatch;
    let compute = combo == StageCombo::Compute;
    let vertex = matches!(combo, StageCombo::VertexPixel | StageCombo::VertexOnly);
    let mesh = matches!(combo, StageCombo::MeshPixel | StageCombo::MeshOnly);
    let compute_module = || {
        modules
            .get(&StageRole::Compute)
            .copied()
            .ok_or("compute dispatch without a compute stage")
    };
    let indirect_args = || -> Result<(&BoundResourceInput, Cow<'b, [u8]>), String> {
        let b = bindings
            .indirect_args
            .ok_or("indirect dispatch without captured arguments")?;
        Ok((b, blob_of(blob, b)?))
    };
    match validated {
        &ValidatedDispatch::ComputeDirect { groups } if compute => {
            Ok(ReplayDispatch::ComputeDirect { groups })
        }
        &ValidatedDispatch::ComputeSplit {
            groups: [x, y, z],
            parts,
            part_size,
            dword,
            uses_bda,
        } if compute => {
            let ctx = split_context(compute_module()?, base_pc, base_root_table, dword, uses_bda)?;
            let mut out = Vec::with_capacity(parts as usize);
            for i in 0..parts {
                out.push(SplitPartPlan {
                    groups: [part_x(x, part_size, i), y, z],
                    payload: ctx.payload(i * part_size, root_tables)?,
                });
            }
            Ok(ReplayDispatch::ComputeSplit { parts: out })
        }
        &ValidatedDispatch::ComputeIndirectDirect { stride, count } if compute => {
            let (b, _) = indirect_args()?;
            let args_buf_idx = state.bind_indirect_buffer(b, blob)?;
            Ok(ReplayDispatch::ComputeIndirectDirect {
                args_buf_idx,
                stride,
                count,
            })
        }
        ValidatedDispatch::ComputeIndirectSplit {
            parts,
            part_size,
            dword,
            uses_bda,
            precomputed_parts,
            ..
        } if compute => {
            if precomputed_parts.len() != *parts as usize {
                return Err(format!(
                    "{parts} validated parts but {} precomputed part groups",
                    precomputed_parts.len()
                ));
            }
            let (b, _) = indirect_args()?;
            let ctx = split_context(compute_module()?, base_pc, base_root_table, *dword, *uses_bda)?;
            let mut out = Vec::with_capacity(precomputed_parts.len());
            let mut packed = Vec::with_capacity(precomputed_parts.len() * SPLIT_PART_BYTES);
            for (i, g) in precomputed_parts.iter().enumerate() {
                packed.extend(g.iter().flat_map(|v| v.to_le_bytes()));
                out.push(SplitPartPlan {
                    groups: *g,
                    payload: ctx.payload(i as u32 * part_size, root_tables)?,
                });
            }
            let precomputed_args_buf_idx = state.add_raw_buffer(
                "indirect/split_parts".into(),
                packed,
                BUF_USAGE_INDIRECT,
                false,
                b.title_gpu_va,
            );
            Ok(ReplayDispatch::ComputeIndirectSplit {
                precomputed_args_buf_idx,
                parts: out,
            })
        }
        &ValidatedDispatch::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } if vertex => Ok(ReplayDispatch::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        }),
        &ValidatedDispatch::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        } if vertex => Ok(ReplayDispatch::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        }),
        &ValidatedDispatch::Mesh { groups } if mesh => Ok(ReplayDispatch::Mesh { groups }),
        ValidatedDispatch::DrawIndirect { .. }
        | ValidatedDispatch::DrawIndexedIndirect { .. }
        | ValidatedDispatch::MeshIndirect { .. }
            if !mode.is_diff() =>
        {
            Err(format!("validated {validated:?} replays only in diff mode"))
        }
        &ValidatedDispatch::DrawIndirect { stride, max_count, has_count, effective_count } if vertex => {
            let ind = GraphicsIndirect { stride, max_count, has_count, effective_count, record: DRAW_INDIRECT_RECORD_BYTES };
            let (args_buf_idx, count_buf_idx) = ind.plan(bindings, state, blob)?;
            Ok(ReplayDispatch::DrawIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count })
        }
        &ValidatedDispatch::DrawIndexedIndirect { stride, max_count, has_count, effective_count } if vertex => {
            let record = DRAW_INDEXED_INDIRECT_RECORD_BYTES;
            let ind = GraphicsIndirect { stride, max_count, has_count, effective_count, record };
            let (args_buf_idx, count_buf_idx) = ind.plan(bindings, state, blob)?;
            Ok(ReplayDispatch::DrawIndexedIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count })
        }
        &ValidatedDispatch::MeshIndirect { stride, max_count, has_count, effective_count } if mesh => {
            let ind = GraphicsIndirect { stride, max_count, has_count, effective_count, record: MESH_INDIRECT_RECORD_BYTES };
            let (args_buf_idx, count_buf_idx) = ind.plan(bindings, state, blob)?;
            Ok(ReplayDispatch::MeshIndirect { args_buf_idx, count_buf_idx, stride, max_count, effective_count })
        }
        other => Err(format!("validated {other:?} is not replayable as {combo:?}")),
    }
}

struct GraphicsIndirect {
    stride: u32,
    max_count: u32,
    has_count: bool,
    effective_count: u32,
    record: u32,
}

impl GraphicsIndirect {
    fn plan<'b>(
        &self,
        bindings: &BindingSet<'_>,
        state: &mut PlanState<'_>,
        blob: &impl Fn(&[u8]) -> Result<Option<Cow<'b, [u8]>>, ReadError>,
    ) -> Result<(usize, Option<usize>), String> {
        let &Self { stride, max_count, has_count, effective_count, record } = self;
        if max_count == 0 || stride < record || !stride.is_multiple_of(4) {
            return Err(format!(
                "graphics indirect max_count {max_count} stride {stride} needs >= 1 draw and a 4-aligned stride >= {record}"
            ));
        }
        let args = bindings.indirect_args.ok_or("graphics indirect without captured arguments")?;
        let args_bytes = blob_of(blob, args)?;
        let need = u64::from(max_count) * u64::from(stride);
        if (args_bytes.len() as u64) < need {
            return Err(format!("indirect arguments hold {} bytes, need {need}", args_bytes.len()));
        }
        let count = match (has_count, bindings.indirect_count) {
            (true, Some(b)) => Some((b, blob_of(blob, b)?)),
            (false, None) => None,
            (true, None) => return Err("counted graphics indirect without a captured count buffer".into()),
            (false, Some(_)) => return Err("uncounted graphics indirect captured a count buffer".into()),
        };
        let counted = indirect_effective_count(max_count, has_count, count.as_ref().map(|(_, bytes)| bytes.as_ref()))
            .ok_or("indirect count buffer holds fewer than 4 bytes")?;
        if counted != effective_count {
            return Err(format!("captured count executes {counted} draws, validated {effective_count}"));
        }
        let args_buf_idx = state.bind_indirect_buffer(args, blob)?;
        let count_buf_idx = match count {
            Some((b, _)) => Some(state.bind_indirect_buffer(b, blob)?),
            None => None,
        };
        Ok((args_buf_idx, count_buf_idx))
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::translate::fixtures::profile;
    use super::super::types::{
        CaseId, D3D12_COMPARISON_FUNC_GREATER, DecodedGraphicsState, FormatUsageSupport,
        ImageBindingUsage, LoopCapProvenance, REPLAY_FIRST_LIVE_SLOT, REPLAY_TITLE_NULL,
        REPLAY_VIEW_NULL, Stage1Candidate, TargetId, TranslatedStageRequirements,
    };
    use super::*;
    use ash::vk::ComponentSwizzle as S;
    use vesuvite_shader::emit::UserData;
    use vesuvite_shader::emit_spirv::{BIND_STORAGE_BUFFER, RootBinding};
    use vesuvite_perf_format::v1::{
        DispatchKind, PipelineInputBlob, StringEntry, UnsupportedBinding, UnsupportedBindingReason,
    };

    const UD_CONST: u32 = 0;
    const UD_TABLE: u32 = 1;

    fn ud(index: u32, slot: u8, root: RootType) -> UserData {
        UserData {
            index,
            slot,
            root,
            dword: 0,
        }
    }

    pub fn requirements(role: StageRole, user_data: Vec<UserData>) -> TranslatedStageRequirements {
        let user_data_dwords = user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0)
            .next_multiple_of(4);
        TranslatedStageRequirements {
            push_plan: None,
            stage: role,
            shader_hash: 0x1234,
            user_data,
            user_data_dwords,
            uses_bda_user_data: false,
            uses_root_table: false,
            uses_globals_table: true,
            native_layout_indices: BTreeMap::new(),
            host_word_base: 0,
            root_bindings: Vec::new(),
            required_table_slots: BTreeSet::new(),
            half_views: BTreeSet::new(),
            required_sampler_table_slots: BTreeSet::new(),
            sampler_table_root_slots: BTreeSet::new(),
            sampler_heap_const_slots: BTreeSet::new(),
            sampler_heap_dynamic: false,
            unused_native_layout_dwords: BTreeSet::new(),
            raw_buffer_table_slots: BTreeSet::new(),
            structured_strides: BTreeMap::new(),
            set0_accesses: Vec::new(),
            proven_set0_slots: Vec::new(),
            reflected_images: Vec::new(),
            table_image_usages: BTreeMap::new(),
            dynamic_heap_unsafe: false,
            diff_heap_compat: Default::default(),
            uses_dynamic_sampler_heap: false,
            uses_rtas: false,
            uses_global_memory_or_pool: false,
            uses_shifts_table: false,
            uses_strides_table: true,
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            required_subgroup_size: None,
            compute_workgroup_size: None,
            shared_memory_bytes: 0,
            mesh_output_vertices: None,
            mesh_output_primitives: None,
            loop_report_store_emitted: false,
            has_loop_backedge: false,
            verified_loop_cap_guards: BTreeSet::new(),
            loop_caps: LoopCapProvenance::Scanned,
        }
    }

    pub fn module(
        role: StageRole,
        requirements: TranslatedStageRequirements,
        words: Vec<u32>,
    ) -> TranslatedStageModule {
        TranslatedStageModule {
            role,
            shader_hash: requirements.shader_hash,
            spirv_words: words,
            static_samplers: Vec::new(),
            required_subgroup_size: None,
            requirements,
        }
    }

    fn admitted(
        combo: StageCombo,
        kind: DispatchKind,
        gs: Option<DecodedGraphicsState>,
        validated_dispatch: ValidatedDispatch,
    ) -> AdmittedSample {
        AdmittedSample {
            candidate: Stage1Candidate {
                case_id: CaseId("cap0:test#0".into()),
                capture_index: 0,
                capture_tag: "cap0".into(),
                capture_sample_ordinal: 0,
                pipeline_id: 7,
                stage_combo: combo,
                dispatch_kind: kind as i32,
                stage_hashes: Vec::new(),
                quad_mask_needed: false,
                dual_src_blend: false,
                rect_list_gs_needed: false,
                graphics_state: gs,
                viewport_extent: None,
                heap_layout: ReplayHeapLayout::default(),
            },
            validated_dispatch,
            output_count: 1,
            resolved_depth_format_by_target: BTreeMap::from([(
                TargetId::RadvW64,
                Some(vk::Format::D32_SFLOAT.as_raw()),
            )]),
        }
    }

    fn snapshot(stage: ShaderStageKind, user_data: Vec<u32>) -> StageInputSnapshot {
        StageInputSnapshot {
            stage: stage as i32,
            shader_hash_id: 1,
            inline_dwords: user_data.len() as u32,
            user_data,
        }
    }

    struct Blobs(Vec<PipelineInputBlob>);

    impl Blobs {
        fn add(&mut self, data: Vec<u8>) -> (Vec<u8>, u64) {
            let blob = PipelineInputBlob::from_bytes(data);
            let out = (blob.sha256.clone(), blob.byte_len);
            self.0.push(blob);
            out
        }

        fn get(&self, sha: &[u8]) -> Option<&[u8]> {
            self.0
                .iter()
                .find(|b| b.sha256 == sha)
                .map(|b| b.data.as_slice())
        }
    }

    fn buffer(
        blobs: &mut Blobs,
        stage: ShaderStageKind,
        source: BindingSourceKind,
        root: u32,
        off: u32,
        fmt: u32,
        len: usize,
    ) -> BoundResourceInput {
        let (sha, byte_len) = blobs.add(
            (0..len)
                .map(|i| (i * 7 + root as usize + off as usize) as u8)
                .collect(),
        );
        BoundResourceInput {
            stage: stage as i32,
            source: source as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: root,
            table_slot_offset: off,
            writable_uav: source == BindingSourceKind::TableUav
                || source == BindingSourceKind::RootUav,
            title_gpu_va: 0x1000_0000 + u64::from(root) * 0x10000 + u64::from(off) * 0x100,
            byte_len,
            blob_sha256: sha,
            dxgi_format: fmt,
            ..BoundResourceInput::default()
        }
    }

    fn support(entries: &[vk::Format]) -> BTreeMap<i32, FormatUsageSupport> {
        let all = FormatUsageSupport {
            sampled: true,
            storage: true,
            color_attachment: true,
            depth_stencil_attachment: false,
            transfer_src: true,
            transfer_dst: true,
            uniform_texel: true,
            storage_texel: true,
        };
        entries.iter().map(|f| (f.as_raw(), all)).collect()
    }

    fn read_u32(pc: &[u8], at: u32) -> u32 {
        u32::from_le_bytes(pc[at as usize..at as usize + 4].try_into().unwrap())
    }

    fn cs_case(
        validated: ValidatedDispatch,
        group_base: Option<(u32, bool)>,
    ) -> (
        AdmittedSample,
        TranslatedStageSet,
        PipelineInputSample,
        Blobs,
    ) {
        let mut blobs = Blobs(Vec::new());
        let cs = ShaderStageKind::Compute;
        let mut uds = vec![
            ud(UD_CONST, 0, RootType::Constants),
            ud(UD_TABLE, 3, RootType::Table),
        ];
        let mut captured = vec![0xCAFE_F00D, 0xDEAD_DEAD];
        if let Some((dword, _)) = group_base {
            uds.push(ud(dword, 0, RootType::Other(USER_GROUP_BASE)));
            captured.resize(dword as usize + 1, 0);
        }
        let mut req = requirements(StageRole::Compute, uds);
        if let Some((_, bda)) = group_base {
            req.uses_bda_user_data = bda;
            req.uses_root_table = bda;
        }
        req.structured_strides.insert((3, 2), 32);
        req.required_table_slots
            .extend([(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)]);
        req.set0_accesses = vec![
            Set0Access {
                binding: BIND_STORAGE_IMAGE,
                slot: ProvenSlot::Table {
                    root_slot: 3,
                    table_slot: 4,
                },
                image: Some(ReflectedImageAccess {
                    binding: BIND_STORAGE_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                }),
                stored: false,
            },
            Set0Access {
                binding: BIND_STORAGE_BUFFER,
                slot: ProvenSlot::Table {
                    root_slot: 3,
                    table_slot: 1,
                },
                image: None,
                stored: false,
            },
        ];
        let set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let (img_sha, img_len) = blobs.add(vec![0x5a; 8 * 4 * 4]);
        let bindings = vec![
            buffer(&mut blobs, cs, BindingSourceKind::TableSrv, 3, 0, 42, 64),
            buffer(&mut blobs, cs, BindingSourceKind::TableUav, 3, 1, 42, 64),
            buffer(&mut blobs, cs, BindingSourceKind::TableSrv, 3, 2, 0, 96),
            buffer(
                &mut blobs,
                cs,
                BindingSourceKind::TableSrv,
                3,
                3,
                DXGI_R32_TYPELESS,
                16,
            ),
            BoundResourceInput {
                stage: cs as i32,
                source: BindingSourceKind::TableUav as i32,
                resource_kind: ResourceKind::Texture2d as i32,
                root_slot: 3,
                table_slot_offset: 4,
                writable_uav: true,
                byte_len: img_len,
                blob_sha256: img_sha,
                dxgi_format: 28,
                width: 8,
                height: 4,
                depth_or_layers: 1,
                row_pitch: 32,
                sample_count: 1,
                view_mip_count: 1,
                view_layer_count: 1,
                ..BoundResourceInput::default()
            },
        ];
        let kind = match validated {
            ValidatedDispatch::ComputeIndirectDirect { .. }
            | ValidatedDispatch::ComputeIndirectSplit { .. } => DispatchKind::DispatchIndirect,
            _ => DispatchKind::Dispatch,
        };
        let sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: kind as i32,
            stages: vec![snapshot(cs, captured)],
            bindings,
            ..PipelineInputSample::default()
        };
        (
            admitted(StageCombo::Compute, kind, None, validated),
            set,
            sample,
            blobs,
        )
    }

    fn radv() -> TargetDeviceProfile {
        let mut p = profile(TargetId::RadvW64);
        p.format_support = support(&[
            vk::Format::R32_UINT,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R32G32B32A32_SFLOAT,
        ]);
        p
    }

    fn direct(groups: [u32; 3]) -> ValidatedDispatch {
        ValidatedDispatch::ComputeDirect { groups }
    }

    fn split(x: u32, dword: u32, uses_bda: bool) -> ValidatedDispatch {
        ValidatedDispatch::ComputeSplit {
            groups: [x, 2, 1],
            parts: x.div_ceil(65_535),
            part_size: 65_535,
            dword,
            uses_bda,
        }
    }

    /// The §4.0 reader: `None` is a typed null, `Some(Err)` a violated obligation, `Some(Ok)` the entry.
    fn read_table(words: &[u32], root: u32, k: u32) -> Option<Result<u32, ()>> {
        if root == 0 {
            return None;
        }
        if root & 31 != 0 || root >> 5 == 0 || (root >> 5) - 1 >= words.len() as u32 {
            return Some(Err(()));
        }
        let header = words[((root >> 5) - 1) as usize];
        if header & TABLE_HEADER_TAG_MASK != TABLE_HEADER_TAG {
            return Some(Err(()));
        }
        (k < header & TABLE_HEADER_LEN_MASK).then(|| Ok(words[((root >> 5) + k) as usize]))
    }

    #[test]
    fn views_begin_where_the_capture_the_title_or_the_run_says() {
        let view = |source: BindingSourceKind, dxgi_format: u32| BoundResourceInput { source: source as i32, dxgi_format, ..Default::default() };
        let (raw, short, word) = (view(BindingSourceKind::TableSrv, 0), view(BindingSourceKind::TableSrv, 57), view(BindingSourceKind::ResourceHeap, 42));
        let constants = view(BindingSourceKind::TableCbv, 0);
        let at = 0x1_2000_0008;
        let front = |starts: ViewStarts, group: &[&BoundResourceInput]| starts.front(at, &group.iter().map(|&b| (at, b)).collect::<Vec<_>>());
        assert_eq!(front(ViewStarts::OfTheCapture, &[&raw]), 0);
        assert_eq!(front(ViewStarts::OfTheTitle, &[&raw]), 8);
        assert_eq!(front(ViewStarts::OfTheTitle, &[&raw, &constants]), 0, "constants keep their place");
        let moved = |by, typed| [&raw, &short, &word].map(|b| front(ViewStarts::Moved { by, typed }, &[b]));
        assert_eq!((moved(2, true), moved(4, true)), ([0, 2, 0], [0, 4, 4]), "a view begins on its element");
        assert_eq!((moved(2, false), moved(8, false)), ([0; 3], [8, 0, 0]));
        assert_eq!(front(ViewStarts::Moved { by: 4, typed: true }, &[&word, &raw]), 0, "one buffer seen both ways");
        assert_eq!(ViewStarts::OfTheTitle.during(ViewStarts::now), ViewStarts::OfTheTitle);
        assert_eq!(ViewStarts::now(), ViewStarts::OfTheCapture);
    }

    #[test]
    fn replay_tables_follow_the_table_abi() {
        let (adm, set, sample, blobs) = cs_case(direct([4, 2, 1]), None);
        let plan = build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        let words = &plan.table_words;
        assert_eq!(check_table_words(words), Ok(()));
        assert_eq!(words[0], TABLE_HEADER_TAG, "word 0 is the reserved empty table");
        let root = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4);
        let len = words[(root >> 5) as usize - 1] & TABLE_HEADER_LEN_MASK;
        assert_eq!(len, 5);
        for k in 0..len {
            assert_eq!(read_table(words, root, k), Some(Ok(words[((root >> 5) + k) as usize])), "entry {k}");
        }
        assert_eq!(read_table(words, root, len), None, "k = len is out of range");
        assert_eq!(read_table(words, vesuvite_shader::TABLE_EMPTY_ROOT, 0), None, "the empty root has no entries");
        assert_eq!(read_table(words, 0, 0), None, "absent");
        assert_eq!(read_table(words, root | 1, 0), Some(Err(())), "misaligned");
        assert_eq!(read_table(words, (words.len() as u32 + 1) << 5, 0), Some(Err(())), "past the buffer");
        assert_eq!(read_table(words, ((root >> 5) + 1) << 5, 0), Some(Err(())), "a root that lands on an entry, not a header");
    }

    #[test]
    fn table_word_check_rejects_every_producer_break() {
        let t = TABLE_HEADER_TAG;
        assert_eq!(check_table_words(&[t, t | 2, 7, 8, t, t | 1, 9]), Ok(()));
        for (what, words) in [
            ("empty buffer", vec![]),
            ("no empty table", vec![t | 1, 7]),
            ("untagged header", vec![t, 2, 7, 8]),
            ("short table", vec![t, t | 3, 7, 8]),
            ("entry where a header belongs", vec![t, t | 1, 7, 8]),
        ] {
            assert!(check_table_words(&words).is_err(), "{what}");
        }
    }

    fn image_case(
        sampled_read: bool,
        sampleable: bool,
    ) -> Result<ReplayPlan, String> {
        let (adm, mut set, sample, blobs) = cs_case(direct([1, 1, 1]), None);
        if sampled_read {
            set.stages[0]
                .requirements
                .table_image_usages
                .insert((3, 4), ImageBindingUsage { sampled: true, storage: true });
        }
        let mut p = radv();
        p.format_support
            .get_mut(&vk::Format::R8G8B8A8_UNORM.as_raw())
            .unwrap()
            .sampled = sampleable;
        build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &p)
    }

    #[test]
    fn storage_image_read_through_binding_0_requires_a_sampleable_format() {
        let err = image_case(true, false).unwrap_err();
        assert!(err.contains("cannot be sampled"), "{err}");
        for (sampled_read, sampleable) in [(true, true), (false, true), (false, false)] {
            let plan = image_case(sampled_read, sampleable).unwrap();
            let tex = plan.textures.iter().find(|t| t.writable_uav).unwrap();
            assert_eq!(tex.sampled_twin, sampleable, "read {sampled_read} sampleable {sampleable}");
        }
    }

    #[test]
    fn compute_push_constants_tables_and_typed_dual_triple_bindings() {
        let (adm, set, sample, blobs) = cs_case(direct([4, 2, 1]), None);
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        let pc = &plan.base_push_constants;
        assert_eq!(pc.len(), 128);
        assert!(
            pc[..16].iter().all(|&b| b == 0),
            "globals and root BDA placeholders stay zero"
        );
        assert_eq!(read_u32(pc, PC_OFF_CS_UD), 0xCAFE_F00D);
        let base = read_u32(pc, PC_OFF_CS_UD + 4) >> 5;
        assert_eq!(read_u32(pc, PC_OFF_CS_UD + 4) & 31, 0);
        assert_eq!(
            plan.dispatch,
            ReplayDispatch::ComputeDirect { groups: [4, 2, 1] }
        );
        assert!(plan.root_tables.is_empty());

        assert_eq!(plan.shifts.len(), 257);
        assert_eq!(plan.strides.len(), 257);
        for i in [0, 1, 2, 3, 256] {
            assert_eq!(
                [plan.shifts[i], plan.strides[i]],
                [0, 0],
                "reserved slot {i}"
            );
        }
        let slot_of = |off: usize| plan.table_words[base as usize + off];
        assert_eq!(base, 2, "the empty table and this table's header precede it");
        assert_eq!(plan.table_words.len(), 7);
        assert_eq!(plan.table_words[..2], [TABLE_HEADER_TAG, TABLE_HEADER_TAG | 5]);
        let binding = |off: usize| {
            *plan
                .set0_slots
                .iter()
                .find(|s| s.slot == slot_of(off))
                .unwrap()
        };

        let srv = binding(0);
        assert!(srv.slot >= REPLAY_FIRST_LIVE_SLOT && srv.slot < REPLAY_VIEW_NULL);
        assert!(srv.storage_buf_idx.is_some() && srv.uniform_texel_view.is_some());
        assert!(srv.storage_texel_view.is_none() && srv.sampled_tex_idx.is_none());
        let texel = srv.uniform_texel_view.unwrap();
        assert_eq!(
            (texel.vk_format_raw, texel.byte_offset, texel.byte_len),
            (vk::Format::R32_UINT.as_raw(), 0, 64)
        );
        assert_eq!(
            [
                plan.shifts[srv.slot as usize],
                plan.strides[srv.slot as usize]
            ],
            [0, 4]
        );

        let uav = binding(1);
        assert!(
            uav.storage_buf_idx.is_some()
                && uav.uniform_texel_view.is_some()
                && uav.storage_texel_view.is_some()
        );
        let usage = plan.buffers[uav.storage_buf_idx.unwrap()].usage_flags;
        assert_eq!(
            usage & (BUF_USAGE_STORAGE | BUF_USAGE_UNIFORM_TEXEL | BUF_USAGE_STORAGE_TEXEL),
            BUF_USAGE_STORAGE | BUF_USAGE_UNIFORM_TEXEL | BUF_USAGE_STORAGE_TEXEL
        );

        let structured = binding(2);
        assert_eq!(
            [
                plan.shifts[structured.slot as usize],
                plan.strides[structured.slot as usize]
            ],
            [0, 32]
        );
        assert!(structured.uniform_texel_view.is_none());
        let raw = binding(3);
        assert_eq!(
            [
                plan.shifts[raw.slot as usize],
                plan.strides[raw.slot as usize]
            ],
            [0, 1]
        );

        let image = binding(4);
        let tex = image.storage_tex_idx.unwrap();
        assert_eq!(
            image.sampled_tex_idx,
            Some(tex),
            "a sampleable storage image gets its binding-0 twin"
        );
        let words = HeapImageDims::pack_raw(8, 4, 1, 0, 0, HeapImageDims::HW_TYPE_2D).unwrap();
        assert_eq!(
            [
                plan.shifts[image.slot as usize],
                plan.strides[image.slot as usize]
            ],
            words
        );
        assert!(plan.textures[tex].sampled_twin && plan.textures[tex].writable_uav);

        let keys: Vec<&str> = plan
            .observable_outputs
            .iter()
            .map(|o| o.key.as_str())
            .collect();
        assert_eq!(keys, ["buffer/cs/table_uav/3/1", "image/cs/table_uav/3/4"]);
    }

    fn structured_case(stride: u32, byte_offset: u64, uses_shifts_table: bool) -> (
        AdmittedSample,
        TranslatedStageSet,
        PipelineInputSample,
        Blobs,
        BoundResourceInput,
    ) {
        let (adm, mut set, mut sample, mut blobs) = cs_case(direct([4, 2, 1]), None);
        let req = &mut set.stages[0].requirements;
        req.structured_strides.insert((3, 2), stride);
        req.uses_shifts_table = uses_shifts_table;
        let mut structured = buffer(&mut blobs, ShaderStageKind::Compute, BindingSourceKind::TableSrv, 3, 2, 0, 36);
        structured.byte_offset = byte_offset;
        structured.title_gpu_va += byte_offset;
        let at = sample.bindings.iter().position(|b| b.table_slot_offset == 2).unwrap();
        sample.bindings[at] = structured.clone();
        (adm, set, sample, blobs, structured)
    }

    #[test]
    fn buffer_shift_words_come_from_the_shared_admission_proof() {
        for (stride, byte_offset, uses_shifts_table) in [
            (16, 0, true),
            (16, 0, false),
            (32, 16, true),
            (12, 0, false),
            (16, 4, true),
            (12, 0, true),
        ] {
            let (adm, set, sample, blobs, b) = structured_case(stride, byte_offset, uses_shifts_table);
            let proof = prove_buffer_shift(
                BindingSourceKind::TableSrv,
                b.dxgi_format,
                b.byte_offset,
                b.byte_len,
                b.title_gpu_va,
                Some(stride),
                uses_shifts_table,
                set.stages[0].requirements.uses_strides_table,
                None,
            );
            let plan = build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv());
            let case = format!("stride {stride} offset {byte_offset} shifts {uses_shifts_table}");
            match (proof, plan) {
                (Ok((shift, stride_word)), Ok(plan)) => {
                    let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
                    let slot = plan.table_words[base as usize + 2] as usize;
                    assert_eq!([plan.shifts[slot], plan.strides[slot]], [shift, stride_word], "{case}");
                }
                (Err(_), Err(err)) => assert!(err.contains("no proven buffer shift"), "{case}: {err}"),
                (proof, plan) => panic!("{case}: admission {proof:?} but planning {:?}", plan.map(|p| p.case_id)),
            }
        }
    }

    #[test]
    fn raw_buffer_read_through_the_shifts_table_fails_closed() {
        let (adm, mut set, sample, blobs) = cs_case(direct([4, 2, 1]), None);
        assert!(build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).is_ok());
        set.stages[0].requirements.uses_shifts_table = true;
        let raw = sample.bindings.iter().find(|b| b.dxgi_format == DXGI_R32_TYPELESS).unwrap();
        assert!(
            prove_buffer_shift(
                BindingSourceKind::TableSrv,
                raw.dxgi_format,
                raw.byte_offset,
                raw.byte_len,
                raw.title_gpu_va,
                None,
                true,
                false,
                None,
            )
            .is_err()
        );
        let err = build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap_err();
        assert!(err.contains("no proven buffer shift"), "{err}");
        let (adm2, mut set2, mut sample2, blobs2) = cs_case(direct([4, 2, 1]), None);
        let raw_slot = (raw.root_slot as u8, raw.table_slot_offset);
        sample2.bindings.retain(|b| b.dxgi_format != DXGI_R32_TYPELESS);
        set2.stages[0].requirements.required_table_slots.remove(&raw_slot);
        set2.stages[0].requirements.uses_shifts_table = true;
        let baseline = build_replay_plan_for_sample(&adm2, &set2, &sample2, |s| blobs2.get(s), &radv()).unwrap();
        let mut extra = raw.clone();
        extra.table_slot_offset = 7;
        extra.dxgi_format = 0;
        sample2.bindings.push(extra);
        let with_extra = build_replay_plan_for_sample(&adm2, &set2, &sample2, |s| blobs2.get(s), &radv()).unwrap();
        assert_eq!(with_extra.set0_slots.len(), baseline.set0_slots.len(), "unrequired table slot must not be bound");
        assert_eq!(with_extra.table_words, baseline.table_words, "unrequired table slot must not grow table_words");
    }

    #[test]
    fn split_dispatch_parts_carry_immutable_payloads() {
        let x = 65_535 * 2 + 7;
        let (adm, set, sample, blobs) = cs_case(split(x, 5, false), Some((5, false)));
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        let ReplayDispatch::ComputeSplit { parts } = &plan.dispatch else {
            panic!("{:?}", plan.dispatch)
        };
        assert_eq!(
            parts.iter().map(|p| p.groups).collect::<Vec<_>>(),
            [[65_535, 2, 1], [65_535, 2, 1], [7, 2, 1]]
        );
        for (i, part) in parts.iter().enumerate() {
            let SplitPartPayload::PushConstants(pc) = part.payload else {
                panic!("inline group base")
            };
            assert_eq!(read_u32(&pc, PC_OFF_CS_UD + 20), i as u32 * 65_535);
            assert_eq!(read_u32(&pc, PC_OFF_CS_UD), 0xCAFE_F00D);
        }
        assert_eq!(read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 20), 0);

        let (adm, set, sample, blobs) = cs_case(split(x, 30, true), Some((30, true)));
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        let ReplayDispatch::ComputeSplit { parts } = &plan.dispatch else {
            panic!("{:?}", plan.dispatch)
        };
        assert_eq!(
            plan.root_tables.len(),
            1 + parts.len(),
            "one base table plus one slice per part"
        );
        let mut seen = BTreeSet::new();
        for (i, part) in parts.iter().enumerate() {
            let SplitPartPayload::RootTableSlice(idx) = part.payload else {
                panic!("spilled group base")
            };
            assert!(
                idx >= 1 && seen.insert(idx),
                "distinct slices, never the base table"
            );
            let rt = &plan.root_tables[idx];
            assert!(rt.rtas_zero);
            assert_eq!(
                rt.spilled_user_data.as_ref().unwrap()[30],
                i as u32 * 65_535
            );
            assert_eq!(rt.spilled_user_data.as_ref().unwrap()[0], 0xCAFE_F00D);
        }
        assert_eq!(
            plan.root_tables[0].spilled_user_data.as_ref().unwrap()[30],
            0,
            "the base table stays unpatched"
        );

        let (adm, set, sample, blobs) = cs_case(split(x, 30, false), Some((30, true)));
        assert!(
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).is_err(),
            "bda flag mismatch"
        );
    }

    #[test]
    fn indirect_split_plans_the_validated_precomputed_parts() {
        let validated = ValidatedDispatch::ComputeIndirectSplit {
            stride: 12,
            parts: 2,
            part_size: 65_535,
            dword: 5,
            uses_bda: false,
            precomputed_parts: vec![[65_535, 1, 1], [4_465, 1, 1]],
        };
        let (adm, set, mut sample, mut blobs) = cs_case(validated, Some((5, false)));
        let mut args = buffer(
            &mut blobs,
            ShaderStageKind::Compute,
            BindingSourceKind::IndirectArgs,
            0,
            0,
            0,
            0,
        );
        let (sha, len) = blobs.add([70_000u32, 1, 1].iter().flat_map(|v| v.to_le_bytes()).collect());
        (args.blob_sha256, args.byte_len) = (sha, len);
        sample.bindings.push(args);
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        let ReplayDispatch::ComputeIndirectSplit {
            precomputed_args_buf_idx,
            parts,
        } = &plan.dispatch
        else {
            panic!()
        };
        let buf = &plan.buffers[*precomputed_args_buf_idx];
        assert_eq!(buf.bytes.len(), parts.len() * SPLIT_PART_BYTES);
        assert!(buf.usage_flags & BUF_USAGE_INDIRECT != 0);
        let triples: Vec<u32> = buf
            .bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(triples, [65_535, 1, 1, 4_465, 1, 1]);
        assert_eq!(parts[1].groups, [4_465, 1, 1]);

        let mut short = adm.clone();
        if let ValidatedDispatch::ComputeIndirectSplit { parts, .. } = &mut short.validated_dispatch {
            *parts = 3;
        }
        let err = build_replay_plan_for_sample(&short, &set, &sample, |s| blobs.get(s), &radv()).unwrap_err();
        assert!(err.contains("precomputed part groups"), "{err}");
    }

    #[test]
    fn dispatch_comes_from_the_validated_dispatch_not_the_raw_args() {
        let (adm, set, mut sample, blobs) = cs_case(direct([4, 2, 1]), None);
        sample.dispatch_args = vec![9, 9, 9];
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        assert_eq!(plan.dispatch, ReplayDispatch::ComputeDirect { groups: [4, 2, 1] });
        assert_eq!((plan.captured_topology, plan.primitive_restart_enable), (0, false));

        let mut mesh = adm.clone();
        mesh.validated_dispatch = ValidatedDispatch::Mesh { groups: [1, 1, 1] };
        let err = build_replay_plan_for_sample(&mesh, &set, &sample, |s| blobs.get(s), &radv()).unwrap_err();
        assert!(err.contains("is not replayable as Compute"), "{err}");
    }

    #[test]
    fn image_layout_packs_heap_dims_per_view_type() {
        let img = |dim, arrayed| ReflectedImageAccess {
            binding: BIND_SAMPLED_IMAGE,
            dim,
            arrayed,
            multisampled: false,
            sampled: 1,
        };
        let l = image_layout(
            ResourceKind::Texture2d,
            img(dim::DIM_2D, false),
            64,
            32,
            1,
            1,
            3,
        )
        .unwrap();
        assert_eq!(
            l.words,
            HeapImageDims::pack_raw(64, 32, 1, 0, 2, HeapImageDims::HW_TYPE_2D).unwrap()
        );
        assert_eq!(l.view_type, vk::ImageViewType::TYPE_2D);
        let l = image_layout(
            ResourceKind::Texture2d,
            img(dim::DIM_2D, true),
            64,
            32,
            4,
            4,
            1,
        )
        .unwrap();
        assert_eq!(
            l.words,
            HeapImageDims::pack_raw(64, 32, 4, 0, 0, HeapImageDims::HW_TYPE_2D_ARRAY).unwrap()
        );
        assert_eq!(
            (l.view_type, l.array_layers),
            (vk::ImageViewType::TYPE_2D_ARRAY, 4)
        );
        let l = image_layout(
            ResourceKind::Texture2d,
            img(dim::CUBE, false),
            16,
            16,
            6,
            6,
            5,
        )
        .unwrap();
        assert_eq!(
            l.words,
            HeapImageDims::pack_raw(16, 16, 6, 0, 4, HeapImageDims::HW_TYPE_CUBE).unwrap()
        );
        assert!(l.cube && l.view_type == vk::ImageViewType::CUBE);
        let l = image_layout(
            ResourceKind::Texture3d,
            img(dim::DIM_3D, false),
            16,
            8,
            8,
            1,
            2,
        )
        .unwrap();
        assert_eq!(
            l.words,
            HeapImageDims::pack_raw(16, 8, 8, 0, 1, HeapImageDims::HW_TYPE_3D).unwrap()
        );
        assert_eq!((l.base_depth, l.array_layers), (8, 1));
        assert!(
            image_layout(
                ResourceKind::Texture2d,
                img(dim::CUBE, false),
                16,
                8,
                6,
                6,
                1
            )
            .is_err(),
            "non-square cube"
        );
        assert!(
            image_layout(
                ResourceKind::Texture2d,
                img(dim::DIM_2D, false),
                16,
                8,
                4,
                4,
                1
            )
            .is_err(),
            "array behind a 2D access"
        );
        assert!(
            image_layout(
                ResourceKind::Texture3d,
                img(dim::DIM_2D, false),
                16,
                8,
                8,
                1,
                1
            )
            .is_err()
        );
    }

    fn vertex_attr(location: u32, input_slot: u32) -> ResolvedVertexAttribute {
        ResolvedVertexAttribute {
            location,
            input_slot,
            dxgi_format: 6,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }
    }

    fn gfx_case(
        fmt_rt0: u32,
    ) -> (
        AdmittedSample,
        TranslatedStageSet,
        PipelineInputSample,
        Blobs,
    ) {
        gfx_case_with_vertex_input(fmt_rt0, vec![vertex_attr(0, 1)], &[1])
    }

    fn gfx_case_with_vertex_input(
        fmt_rt0: u32,
        vertex_attrs: Vec<ResolvedVertexAttribute>,
        vb_slots: &[u32],
    ) -> (
        AdmittedSample,
        TranslatedStageSet,
        PipelineInputSample,
        Blobs,
    ) {
        let mut blobs = Blobs(Vec::new());
        let vs_req = requirements(
            StageRole::Vertex,
            vec![ud(0, 0, RootType::Constants), ud(1, 1, RootType::Constants)],
        );
        let mut ps_req = requirements(
            StageRole::Pixel,
            vec![
                ud(0, 2, RootType::Constants),
                ud(2, 0, RootType::Other(USER_QUAD_MASK)),
            ],
        );
        ps_req.root_bindings = vec![RootBinding {
            kind: RootDescKind::Uav,
            slot: 4,
        }];
        ps_req.uses_root_table = true;
        let set = TranslatedStageSet {
            stages: vec![
                module(StageRole::Vertex, vs_req, Vec::new()),
                module(StageRole::Pixel, ps_req, Vec::new()),
            ],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let mut gs = DecodedGraphicsState {
            num_render_targets: 3,
            ..DecodedGraphicsState::default()
        };
        gs.rt_formats[0] = fmt_rt0;
        gs.rt_formats[2] = 2;
        gs.depth_format = 40;
        gs.depth_stencil.depth_func = D3D12_COMPARISON_FUNC_GREATER;
        gs.captured_topology = 5;
        gs.primitive_restart_enable = true;
        gs.resolved_vertex_attrs = vertex_attrs;
        let target =|slot: u32, fmt: u32, source: BindingSourceKind| BoundResourceInput {
            stage: ShaderStageKind::Pixel as i32,
            source: source as i32,
            resource_kind: ResourceKind::Texture2d as i32,
            root_slot: slot,
            dxgi_format: fmt,
            width: 640,
            height: 360,
            depth_or_layers: 1,
            mip_level: 1,
            view_mip_count: 1,
            view_layer_count: 1,
            ..BoundResourceInput::default()
        };
        let vbs: Vec<BoundResourceInput> = vb_slots
            .iter()
            .map(|&slot| {
                let mut vb = buffer(
                    &mut blobs,
                    ShaderStageKind::Vertex,
                    BindingSourceKind::VertexBuffer,
                    slot,
                    0,
                    0,
                    48,
                );
                vb.writable_uav = false;
                vb
            })
            .collect();
        let ib = buffer(
            &mut blobs,
            ShaderStageKind::Vertex,
            BindingSourceKind::IndexBuffer,
            0,
            0,
            DXGI_R16_UINT,
            12,
        );
        let mut bindings = vbs;
        bindings.extend([
            ib,
            buffer(
                &mut blobs,
                ShaderStageKind::Pixel,
                BindingSourceKind::RootUav,
                4,
                0,
                0,
                32,
            ),
            target(0, fmt_rt0, BindingSourceKind::RenderTarget),
            target(2, 2, BindingSourceKind::RenderTarget),
            target(0, 40, BindingSourceKind::DepthTarget),
        ]);
        let sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: DispatchKind::DrawIndexed as i32,
            dispatch_args: vec![6, 1, 3, (-2i32) as u32, 0],
            quad_bits: 0xb,
            stages: vec![
                snapshot(ShaderStageKind::Vertex, vec![11, 22]),
                snapshot(ShaderStageKind::Pixel, vec![33, 0, 0]),
            ],
            bindings,
            ..PipelineInputSample::default()
        };
        (
            admitted(
                StageCombo::VertexPixel,
                DispatchKind::DrawIndexed,
                Some(gs),
                ValidatedDispatch::DrawIndexed {
                    index_count: 6,
                    instance_count: 1,
                    first_index: 3,
                    base_vertex: -2,
                    first_instance: 0,
                },
            ),
            set,
            sample,
            blobs,
        )
    }

    #[test]
    fn graphics_push_constants_attachments_and_signed_base_vertex() {
        let (adm, set, sample, blobs) = gfx_case(28);
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        let pc = &plan.base_push_constants;
        assert!(
            pc[..32].iter().all(|&b| b == 0),
            "globals, both root BDAs and the reserved word stay zero"
        );
        assert_eq!(
            [
                read_u32(pc, PC_OFF_STAGE0_UD),
                read_u32(pc, PC_OFF_STAGE0_UD + 4)
            ],
            [11, 22]
        );
        assert_eq!(
            [read_u32(pc, PC_OFF_PS_UD), read_u32(pc, PC_OFF_PS_UD + 8)],
            [33, 0xb],
            "quad mask comes from quad_bits"
        );
        assert_eq!(
            plan.dispatch,
            ReplayDispatch::DrawIndexed {
                index_count: 6,
                instance_count: 1,
                first_index: 3,
                base_vertex: -2,
                first_instance: 0
            }
        );
        assert_eq!(
            (plan.captured_topology, plan.primitive_restart_enable),
            (5, true),
            "the captured topology and restart flag reach the plan"
        );
        assert_eq!(plan.index_buffer.map(|(_, u32_idx)| u32_idx), Some(false));
        assert_eq!(plan.vertex_buffers.len(), 1);
        assert_eq!(plan.vertex_buffers[0].0, 1);
        assert_eq!(plan.root_tables.len(), 1);
        assert_eq!(plan.root_tables[0].stage, StageRole::Pixel);
        assert!(plan.root_tables[0].spilled_user_data.is_none());
        assert_eq!(plan.root_tables[0].root_desc_buf_indices.len(), 1);

        let colors: Vec<Option<u32>> = plan
            .color_attachments
            .iter()
            .map(|a| a.as_ref().map(|a| a.slot))
            .collect();
        assert_eq!(colors, [Some(0), None, Some(2)], "holes stay holes");
        let rt0 = plan.color_attachments[0].as_ref().unwrap();
        assert_eq!((rt0.width, rt0.height, rt0.is_integer), (320, 180, false));
        let depth = plan.depth_attachment.as_ref().unwrap();
        assert_eq!(
            (depth.vk_format_raw, depth.clear_depth),
            (vk::Format::D32_SFLOAT.as_raw(), 0.0)
        );
        let keys: Vec<&str> = plan
            .observable_outputs
            .iter()
            .map(|o| o.key.as_str())
            .collect();
        assert_eq!(
            keys,
            ["buffer/ps/root_uav/4", "color/0", "color/2", "depth"]
        );

        let (adm, set, sample, blobs) = gfx_case(0);
        assert!(
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).is_err(),
            "a bound target without a pipeline format"
        );
    }

    #[test]
    fn vertex_buffers_keep_only_slots_the_attributes_read() {
        let attrs = vec![vertex_attr(0, 0), vertex_attr(2, 2)];
        let (adm, set, sample, blobs) = gfx_case_with_vertex_input(28, attrs.clone(), &[0, 1, 2]);
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        let slots: Vec<u32> = plan.vertex_buffers.iter().map(|&(slot, _, _)| slot).collect();
        assert_eq!(slots, [0, 2], "unused bound slot 1 is not uploaded");
        let layout = super::super::executor::vertex_input_layout(&attrs, &plan.vertex_buffers, false)
            .expect("the planned vertex buffers satisfy the executor layout check");
        assert_eq!(layout.bindings.iter().map(|b| b.binding).collect::<Vec<_>>(), [0, 2]);

        let (adm, set, sample, blobs) = gfx_case_with_vertex_input(28, attrs, &[0, 1]);
        let err = build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv())
            .unwrap_err();
        assert!(err.contains("read slot 2, which the sample does not bind"), "{err}");

        let (adm, set, sample, blobs) = gfx_case_with_vertex_input(28, Vec::new(), &[0, 1]);
        let plan =
            build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv()).unwrap();
        assert!(plan.vertex_buffers.is_empty(), "procedural draws upload no vertex buffers");
    }

    #[test]
    fn live_slot_reaching_direct_indexes_are_refused() {
        let (adm, mut set, sample, blobs) = cs_case(direct([1, 1, 1]), None);
        set.stages[0].requirements.set0_accesses = vec![Set0Access {
            binding: BIND_STORAGE_BUFFER,
            slot: ProvenSlot::BoundedRange {
                min: 0,
                max: REPLAY_VIEW_NULL,
            },
            image: None,
            stored: false,
        }];
        let err = build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv())
            .unwrap_err();
        assert!(err.contains("live slots"), "{err}");

        set.stages[0].requirements.set0_accesses = vec![Set0Access {
            binding: BIND_STORAGE_BUFFER,
            slot: ProvenSlot::DynamicOrUnknown,
            image: None,
            stored: false,
        }];
        let err = build_replay_plan_for_sample(&adm, &set, &sample, |s| blobs.get(s), &radv())
            .unwrap_err();
        assert!(err.contains("live slots"), "{err}");
    }

    type Case = (AdmittedSample, TranslatedStageSet, PipelineInputSample, Blobs);

    fn plan_in(mode: ReplayMode, case: &Case) -> Result<ReplayPlan, String> {
        let (adm, set, sample, blobs) = case;
        build_replay_plan_for_sample_with_mode(
            adm,
            set,
            sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            mode,
        )
    }

    fn le(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn raw_binding(blobs: &mut Blobs, stage: ShaderStageKind, source: BindingSourceKind, data: Vec<u8>) -> BoundResourceInput {
        let (blob_sha256, byte_len) = blobs.add(data);
        BoundResourceInput {
            stage: stage as i32,
            source: source as i32,
            resource_kind: ResourceKind::Buffer as i32,
            title_gpu_va: 0x2000_0000 + (source as u64) * 0x1000,
            byte_len,
            blob_sha256,
            ..BoundResourceInput::default()
        }
    }

    fn unsupported(off: u32, reason: UnsupportedBindingReason) -> UnsupportedBinding {
        UnsupportedBinding {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::TableSrv as i32,
            root_slot: 3,
            table_slot_offset: off,
            reason: reason as i32,
            ..UnsupportedBinding::default()
        }
    }

    #[test]
    fn diff_mode_admits_only_unread_unsupported_and_truncated_slots() {
        let mut case = cs_case(direct([4, 2, 1]), None);
        case.2.unsupported_bindings = vec![
            unsupported(9, UnsupportedBindingReason::MsaaImage),
            unsupported(10, UnsupportedBindingReason::PassCapExceeded),
        ];
        case.2.truncated_by_pass_cap = true;
        assert!(plan_in(ReplayMode::Diff, &case).is_ok(), "slots 9 and 10 are unread");
        let err = plan_in(ReplayMode::Acceptance, &case).unwrap_err();
        assert!(err.contains("truncated or has unsupported bindings"), "{err}");
        let err = build_replay_plan_for_sample(&case.0, &case.1, &case.2, |s| case.3.get(s), &radv()).unwrap_err();
        assert!(err.contains("truncated or has unsupported bindings"), "the legacy entry point stays Acceptance: {err}");

        let mut unread_only = cs_case(direct([4, 2, 1]), None);
        unread_only.2.unsupported_bindings = vec![unsupported(9, UnsupportedBindingReason::MsaaImage)];
        assert!(plan_in(ReplayMode::Diff, &unread_only).is_ok());
        assert!(plan_in(ReplayMode::Acceptance, &unread_only).is_err(), "Acceptance refuses every unsupported binding");

        let mutations: [(&str, fn(&mut PipelineInputSample)); 3] = [
            ("required unsupported", |s| s.unsupported_bindings.push(unsupported(0, UnsupportedBindingReason::MsaaImage))),
            ("required pass-capped", |s| s.unsupported_bindings.push(unsupported(1, UnsupportedBindingReason::PassCapExceeded))),
            ("truncated with no pass-capped slot", |s| {
                s.unsupported_bindings.retain(|u| u.reason != UnsupportedBindingReason::PassCapExceeded as i32)
            }),
        ];
        for (what, mutate) in mutations {
            let mut bad = cs_case(direct([4, 2, 1]), None);
            bad.2.unsupported_bindings = case.2.unsupported_bindings.clone();
            bad.2.truncated_by_pass_cap = true;
            mutate(&mut bad.2);
            let err = plan_in(ReplayMode::Diff, &bad).unwrap_err();
            assert!(err.contains("required unsupported/truncated binding"), "{what}: {err}");
        }
    }

    #[test]
    fn diff_mode_skips_bound_slots_no_stage_reads() {
        let mut case = cs_case(direct([4, 2, 1]), None);
        let unread_count = raw_binding(&mut case.3, ShaderStageKind::Compute, BindingSourceKind::IndirectCount, le(&[1]));
        let unread_root = raw_binding(&mut case.3, ShaderStageKind::Compute, BindingSourceKind::RootCbv, le(&[7; 4]));
        case.2.bindings.extend([unread_count, unread_root]);
        let err = plan_in(ReplayMode::Acceptance, &case).unwrap_err();
        assert!(err.contains("unsupported binding source IndirectCount"), "{err}");
        let diff = plan_in(ReplayMode::Diff, &case).unwrap();
        case.2.bindings.truncate(case.2.bindings.len() - 2);
        let base = plan_in(ReplayMode::Acceptance, &case).unwrap();
        assert_eq!(diff.buffers.len(), base.buffers.len(), "the unread root CBV and count are not uploaded");
    }

    fn draw_indirect(indexed: bool, stride: u32, max_count: u32, has_count: bool, effective_count: u32) -> ValidatedDispatch {
        if indexed {
            ValidatedDispatch::DrawIndexedIndirect { stride, max_count, has_count, effective_count }
        } else {
            ValidatedDispatch::DrawIndirect { stride, max_count, has_count, effective_count }
        }
    }

    fn indirect_shape(v: &ValidatedDispatch) -> (u32, bool) {
        match *v {
            ValidatedDispatch::DrawIndirect { max_count, has_count, .. }
            | ValidatedDispatch::DrawIndexedIndirect { max_count, has_count, .. }
            | ValidatedDispatch::MeshIndirect { max_count, has_count, .. } => (max_count, has_count),
            _ => panic!("{v:?} is not graphics indirect"),
        }
    }

    fn gfx_indirect_case(validated: ValidatedDispatch, args: &[u32], count: Option<u32>) -> Case {
        let kind = match validated {
            ValidatedDispatch::DrawIndexedIndirect { .. } => DispatchKind::DrawIndexedIndirect,
            _ => DispatchKind::DrawIndirect,
        };
        let (max_count, has_count) = indirect_shape(&validated);
        let (mut adm, set, mut sample, mut blobs) = gfx_case(28);
        adm.validated_dispatch = validated;
        adm.candidate.dispatch_kind = kind as i32;
        sample.dispatch_kind = kind as i32;
        sample.dispatch_args = vec![0, 0, max_count, u32::from(has_count)];
        sample.bindings.push(raw_binding(&mut blobs, ShaderStageKind::Vertex, BindingSourceKind::IndirectArgs, le(args)));
        if let Some(c) = count {
            sample.bindings.push(raw_binding(&mut blobs, ShaderStageKind::Vertex, BindingSourceKind::IndirectCount, le(&[c])));
        }
        (adm, set, sample, blobs)
    }

    fn mesh_indirect_case(stride: u32, max_count: u32, effective_count: u32, args: &[u32], count: Option<u32>) -> Case {
        let mut blobs = Blobs(Vec::new());
        let set = TranslatedStageSet {
            stages: vec![module(
                StageRole::Mesh,
                requirements(StageRole::Mesh, Vec::new()),
                Vec::new(),
            )],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let mut bindings = vec![raw_binding(&mut blobs, ShaderStageKind::Mesh, BindingSourceKind::IndirectArgs, le(args))];
        if let Some(c) = count {
            bindings.push(raw_binding(&mut blobs, ShaderStageKind::Mesh, BindingSourceKind::IndirectCount, le(&[c])));
        }
        let kind = DispatchKind::DispatchMeshIndirect;
        let sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: kind as i32,
            dispatch_args: vec![0, 0, max_count, u32::from(count.is_some())],
            stages: vec![snapshot(ShaderStageKind::Mesh, Vec::new())],
            bindings,
            ..PipelineInputSample::default()
        };
        let validated =
            ValidatedDispatch::MeshIndirect { stride, max_count, has_count: count.is_some(), effective_count };
        (admitted(StageCombo::MeshOnly, kind, None, validated), set, sample, blobs)
    }

    fn indirect_buffers(plan: &ReplayPlan) -> (Vec<u8>, Option<Vec<u8>>) {
        let (ReplayDispatch::DrawIndirect { args_buf_idx, count_buf_idx, .. }
        | ReplayDispatch::DrawIndexedIndirect { args_buf_idx, count_buf_idx, .. }
        | ReplayDispatch::MeshIndirect { args_buf_idx, count_buf_idx, .. }) = plan.dispatch
        else {
            panic!("{:?} is not graphics indirect", plan.dispatch)
        };
        let buf = |i: usize| {
            assert!(plan.buffers[i].usage_flags & BUF_USAGE_INDIRECT != 0, "{}", plan.buffers[i].key);
            plan.buffers[i].bytes.clone()
        };
        (buf(args_buf_idx), count_buf_idx.map(buf))
    }

    #[test]
    fn diff_mode_plans_graphics_indirect_and_acceptance_refuses_it() {
        let args = [3, 1, 0, 0, 6, 1, 0, 0];
        let case = gfx_indirect_case(draw_indirect(false, 16, 2, false, 2), &args, None);
        let plan = plan_in(ReplayMode::Diff, &case).unwrap();
        assert!(matches!(
            plan.dispatch,
            ReplayDispatch::DrawIndirect { count_buf_idx: None, stride: 16, max_count: 2, effective_count: 2, .. }
        ));
        assert_eq!(indirect_buffers(&plan), (le(&args), None));
        assert!(plan.index_buffer.is_none(), "a non-indexed draw skips the unread index buffer");
        let err = plan_in(ReplayMode::Acceptance, &case).unwrap_err();
        assert!(err.contains("replays only in diff mode"), "{err}");

        let indexed_args = [6, 1, 0, 0, 0, 3, 1, 0, 0, 0];
        let case = gfx_indirect_case(draw_indirect(true, 20, 2, false, 2), &indexed_args, None);
        let plan = plan_in(ReplayMode::Diff, &case).unwrap();
        assert!(matches!(
            plan.dispatch,
            ReplayDispatch::DrawIndexedIndirect { count_buf_idx: None, stride: 20, max_count: 2, effective_count: 2, .. }
        ));
        assert_eq!(plan.index_buffer.map(|(_, u32_idx)| u32_idx), Some(false));
        assert!(plan_in(ReplayMode::Acceptance, &case).unwrap_err().contains("replays only in diff mode"));

        let case = gfx_indirect_case(draw_indirect(true, 20, 2, true, 1), &indexed_args, Some(1));
        let plan = plan_in(ReplayMode::Diff, &case).unwrap();
        assert!(matches!(
            plan.dispatch,
            ReplayDispatch::DrawIndexedIndirect { count_buf_idx: Some(_), max_count: 2, effective_count: 1, .. }
        ));
        assert_eq!(indirect_buffers(&plan), (le(&indexed_args), Some(le(&[1]))));
        assert!(plan.index_buffer.is_some());
        assert!(plan_in(ReplayMode::Acceptance, &case).is_err());

        let case = gfx_indirect_case(draw_indirect(false, 16, 2, true, 2), &args, Some(7));
        let plan = plan_in(ReplayMode::Diff, &case).unwrap();
        assert_eq!(indirect_buffers(&plan).1, Some(le(&[7])), "a count past max_count clamps to it");

        let mesh_args = [1, 1, 1, 2, 1, 1];
        let case = mesh_indirect_case(12, 2, 2, &mesh_args, None);
        let plan = plan_in(ReplayMode::Diff, &case).unwrap();
        assert!(matches!(
            plan.dispatch,
            ReplayDispatch::MeshIndirect { count_buf_idx: None, stride: 12, max_count: 2, effective_count: 2, .. }
        ));
        assert_eq!(indirect_buffers(&plan), (le(&mesh_args), None));
        assert!(plan_in(ReplayMode::Acceptance, &case).unwrap_err().contains("replays only in diff mode"));

        let case = mesh_indirect_case(12, 2, 0, &mesh_args, Some(0));
        let plan = plan_in(ReplayMode::Diff, &case).unwrap();
        assert!(matches!(plan.dispatch, ReplayDispatch::MeshIndirect { effective_count: 0, .. }));
        assert_eq!(indirect_buffers(&plan).1, Some(le(&[0])));
    }

    #[test]
    fn diff_mode_refuses_broken_graphics_indirect_shapes() {
        let indexed_args = [6, 1, 0, 0, 0, 3, 1, 0, 0, 0];
        let expect = |case: &Case, needle: &str| {
            let err = plan_in(ReplayMode::Diff, case).unwrap_err();
            assert!(err.contains(needle), "{needle}: {err}");
        };
        let mut no_ib = gfx_indirect_case(draw_indirect(true, 20, 2, false, 2), &indexed_args, None);
        no_ib.2.bindings.retain(|b| b.source != BindingSourceKind::IndexBuffer as i32);
        expect(&no_ib, "indexed draw and index buffer disagree");

        expect(&gfx_indirect_case(draw_indirect(true, 20, 2, true, 1), &indexed_args, Some(2)), "captured count executes 2 draws, validated 1");
        expect(&gfx_indirect_case(draw_indirect(true, 20, 2, false, 1), &indexed_args, None), "captured count executes 2 draws, validated 1");
        expect(&mesh_indirect_case(12, 2, 2, &[1, 1, 1, 2, 1, 1], Some(1)), "captured count executes 1 draws, validated 2");

        let mut no_count = gfx_indirect_case(draw_indirect(false, 16, 1, true, 1), &[3, 1, 0, 0], Some(1));
        no_count.2.bindings.retain(|b| b.source != BindingSourceKind::IndirectCount as i32);
        expect(&no_count, "without a captured count buffer");
        let mut short_count = gfx_indirect_case(draw_indirect(false, 16, 1, true, 1), &[3, 1, 0, 0], Some(1));
        let short = raw_binding(&mut short_count.3, ShaderStageKind::Vertex, BindingSourceKind::IndirectCount, vec![1, 0]);
        *short_count.2.bindings.last_mut().unwrap() = short;
        expect(&short_count, "fewer than 4 bytes");

        expect(&gfx_indirect_case(draw_indirect(false, 12, 1, false, 1), &[0; 4], None), "stride 12");
        expect(&gfx_indirect_case(draw_indirect(true, 16, 1, false, 1), &[0; 5], None), "stride 16");
        expect(&gfx_indirect_case(draw_indirect(false, 18, 1, false, 1), &[0; 5], None), "stride 18");
        expect(&mesh_indirect_case(8, 1, 1, &[1, 1, 1], None), "stride 8");
        expect(&gfx_indirect_case(draw_indirect(false, 16, 0, false, 0), &[0; 4], None), "max_count 0");
        expect(&gfx_indirect_case(draw_indirect(false, 16, 2, false, 2), &[0; 7], None), "need 32");
        let mut mesh_on_vertex = gfx_indirect_case(draw_indirect(false, 16, 1, false, 1), &[0; 4], None);
        mesh_on_vertex.0.validated_dispatch =
            ValidatedDispatch::MeshIndirect { stride: 12, max_count: 1, has_count: false, effective_count: 1 };
        expect(&mesh_on_vertex, "is not replayable as VertexPixel");
    }

    fn texture_format_of(plan: &ReplayPlan) -> vk::Format {
        vk::Format::from_raw(plan.textures.iter().find(|t| t.writable_uav).unwrap().vk_format_raw)
    }

    #[test]
    fn diff_view_format_makes_the_image_in_the_cast_format() {
        let mut case = cs_case(direct([1, 1, 1]), None);
        let tex = case.2.bindings.iter_mut().find(|b| b.resource_kind == ResourceKind::Texture2d as i32).unwrap();
        tex.view_dxgi_format = DXGI_R32_UINT;
        let err = plan_in(ReplayMode::Acceptance, &case).unwrap_err();
        assert!(err.contains("view format 42 cannot read format 28"), "Acceptance fails closed on cast views: {err}");
        assert_eq!(texture_format_of(&plan_in(ReplayMode::Diff, &case).unwrap()), vk::Format::R32_UINT, "R32_UINT bit cast");
        case.2.bindings.iter_mut().find(|b| b.resource_kind == ResourceKind::Texture2d as i32).unwrap().view_dxgi_format = 54;
        let err = plan_in(ReplayMode::Diff, &case).unwrap_err();
        assert!(err.contains("view format 54 cannot read format 28"), "{err}");
        case.2.bindings.iter_mut().find(|b| b.resource_kind == ResourceKind::Texture2d as i32).unwrap().view_dxgi_format = 28;
        let own = plan_in(ReplayMode::Diff, &case).unwrap();
        case.2.bindings.iter_mut().find(|b| b.resource_kind == ResourceKind::Texture2d as i32).unwrap().view_dxgi_format = 86;
        assert_eq!(plan_in(ReplayMode::Diff, &case).unwrap(), own, "a B5G5R5A1 view of its RGBA8 stand-in replays the stand-in's own bytes");
        case.2.bindings.iter_mut().find(|b| b.resource_kind == ResourceKind::Texture2d as i32).unwrap().view_dxgi_format = 0;
        assert_eq!(texture_format_of(&plan_in(ReplayMode::Diff, &case).unwrap()), vk::Format::R8G8B8A8_UNORM, "legacy view 0");
    }

    #[test]
    fn diff_buffer_shift_reaches_the_shifts_table_only_with_pass_state() {
        let (adm, mut set, mut sample, blobs) = cs_case(direct([1, 1, 1]), None);
        set.stages[0].requirements.uses_shifts_table = true;
        sample.bindings.iter_mut().find(|b| b.dxgi_format == DXGI_R32_TYPELESS).unwrap().buffer_shift = 12;
        let raw_shift = |plan: &ReplayPlan| {
            let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
            plan.shifts[plan.table_words[base as usize + 3] as usize]
        };
        let mut case = (adm, set, sample, blobs);
        assert!(plan_in(ReplayMode::Acceptance, &case).is_err(), "Acceptance never trusts a captured shift");
        assert!(plan_in(ReplayMode::Diff, &case).is_err(), "a legacy sample's shift stays unproven");
        case.2.pso_state_hash = 0x1234;
        assert!(plan_in(ReplayMode::Acceptance, &case).is_err());
        assert_eq!(raw_shift(&plan_in(ReplayMode::Diff, &case).unwrap()), 12);
        for bad in [16, 6] {
            case.2.bindings.iter_mut().find(|b| b.dxgi_format == DXGI_R32_TYPELESS).unwrap().buffer_shift = bad;
            let err = plan_in(ReplayMode::Diff, &case).unwrap_err();
            assert!(err.contains("no proven buffer shift"), "shift {bad}: {err}");
        }
    }

    #[test]
    fn diff_plan_carries_captured_pass_state_and_acceptance_ignores_it() {
        let mut case = gfx_case(28);
        for b in case.2.bindings.iter_mut().filter(|b| b.source == BindingSourceKind::VertexBuffer as i32) {
            b.vb_stride = 24;
        }
        case.2.stencil_ref = 0x7f;
        case.2.blend_constants = vec![0.25, 0.5, 0.75, 1.0];
        let strides = |plan: &ReplayPlan| plan.vertex_buffers.iter().map(|v| v.2).collect::<Vec<_>>();
        let legacy = plan_in(ReplayMode::Diff, &case).unwrap();
        assert_eq!(strides(&legacy), [0], "a legacy sample keeps the element-zero stride");
        assert_eq!((legacy.stencil_ref, legacy.pso_state_hash), (None, 0));
        assert_eq!(legacy.blend_constants, Some([0.25, 0.5, 0.75, 1.0]), "a captured blend factor needs no pass-state marker");
        case.2.pso_state_hash = 0xfeed;
        let acc = plan_in(ReplayMode::Acceptance, &case).unwrap();
        assert_eq!(strides(&acc), [0]);
        assert_eq!((acc.stencil_ref, acc.blend_constants, acc.pso_state_hash), (None, None, 0));
        let diff = plan_in(ReplayMode::Diff, &case).unwrap();
        assert_eq!(strides(&diff), [24]);
        assert_eq!((diff.stencil_ref, diff.blend_constants), (Some(0x7f), Some([0.25, 0.5, 0.75, 1.0])));
        assert_eq!(diff.pso_state_hash, 0xfeed);
        case.2.blend_constants.pop();
        let err = plan_in(ReplayMode::Diff, &case).unwrap_err();
        assert!(err.contains("malformed dynamic state"), "{err}");
        assert!(plan_in(ReplayMode::Acceptance, &case).is_ok(), "Acceptance never reads the blend factor");
    }

    #[test]
    fn resource_heap_entries_map_at_table_slot_offset_above_shifted_live_table_slots() {
        let (mut adm, mut set, mut sample, mut blobs) = cs_case(direct([1, 1, 1]), None);
        let cs = ShaderStageKind::Compute;
        let (buf_sha, _) = blobs.add(vec![0xabu8; 64]);
        let (tex_sha, _) = blobs.add(vec![0x5au8; 4 * 4 * 4]);
        let mut heap_buf = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::ResourceHeap as i32,
            root_slot: 0,
            table_slot_offset: 3,
            resource_kind: ResourceKind::Buffer as i32,
            writable_uav: true,
            dxgi_format: DXGI_R32_TYPELESS,
            title_gpu_va: 0x40_0000,
            byte_len: 64,
            blob_sha256: buf_sha,
            ..Default::default()
        };
        let heap_tex = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::ResourceHeap as i32,
            root_slot: 0,
            table_slot_offset: 11,
            resource_kind: ResourceKind::Texture2d as i32,
            writable_uav: false,
            dxgi_format: 28,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            row_pitch: 16,
            sample_count: 1,
            view_mip_count: 1,
            view_layer_count: 1,
            title_gpu_va: 0x50_0000,
            byte_len: 64,
            blob_sha256: tex_sha,
            ..Default::default()
        };
        let heap_sampler = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::ResourceHeap as i32,
            root_slot: 0,
            table_slot_offset: 7,
            resource_kind: ResourceKind::Sampler as i32,
            sampler_words: vec![0, 0, 0, 0],
            ..Default::default()
        };
        sample.bindings.push(heap_buf.clone());
        sample.bindings.push(heap_tex);
        sample.bindings.push(heap_sampler);
        set.stages[0].requirements.dynamic_heap_unsafe = true;
        set.stages[0].requirements.proven_set0_slots.push((BIND_STORAGE_BUFFER, ProvenSlot::DynamicOrUnknown));
        let layout = ReplayHeapLayout::for_max_heap_slot(Some(11)).unwrap();
        adm.candidate.heap_layout = layout;
        assert_eq!(layout.title_limit, 12);
        assert_eq!(layout.loop_report_slot(), 14);
        assert_eq!(layout.first_live_slot(), 15);

        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |sha| Ok(blobs.get(sha).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Acceptance,
        )
        .expect("clean ResourceHeap admits and builds in Acceptance mode");
        assert_eq!(plan.heap_layout, layout);
        assert_eq!(plan.shifts.len(), layout.view_array_len() as usize);
        assert_eq!(plan.strides.len(), layout.view_array_len() as usize);
        assert!(plan.set0_slots.iter().any(|s| s.slot == 3 && s.storage_buf_idx.is_some()));
        assert!(plan.set0_slots.iter().any(|s| s.slot == 11 && s.sampled_tex_idx.is_some()));
        assert!(
            plan.set0_slots
                .iter()
                .filter(|s| s.slot != 3 && s.slot != 11)
                .all(|s| s.slot >= layout.first_live_slot() && s.slot < layout.view_null),
            "table-allocated slots must sit above the title heap and sentinels: {:?}",
            plan.set0_slots
        );
        assert_eq!(plan.heap_samplers.len(), 1);
        assert_eq!(plan.heap_samplers[0].slot, 7);
        assert_eq!(plan.heap_samplers[0].words, vec![0, 0, 0, 0]);
        let heap = |offset| TablePlace { role: StageRole::Compute, source: BindingSourceKind::ResourceHeap, root_slot: 0, offset };
        assert_eq!((plan.guest.views[&heap(3)], plan.guest.views[&heap(11)]), (3, 11));
        assert_eq!(plan.guest.samplers, BTreeMap::from([(heap(7), 7)]));
        let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4 * UD_TABLE) >> 5;
        let tables: Vec<_> = plan.guest.views.iter().filter(|(p, _)| p.source != BindingSourceKind::ResourceHeap).collect();
        assert_eq!(tables.len(), 5);
        assert!(tables.iter().all(|(p, slot)| plan.table_words[(base + p.offset) as usize] == **slot), "{tables:?}");
        assert!(super::super::executor::validate_set0_slots_for_layout(&plan.set0_slots, layout).is_ok());
        assert!(super::super::executor::validate_set0_slots_for_layout(&[Set0SlotBinding { slot: 0, ..Set0SlotBinding::default() }], layout).is_ok());
        assert!(super::super::executor::validate_set0_slots(&[Set0SlotBinding { slot: 0, ..Set0SlotBinding::default() }]).is_err());
        assert!(
            super::super::executor::validate_set0_slots_for_layout(
                &[Set0SlotBinding { slot: layout.title_limit, ..Set0SlotBinding::default() }],
                layout,
            )
            .is_err(),
            "title_limit sentinel slot must never be overwritten"
        );
        assert!(
            super::super::executor::validate_set0_slots_for_layout(
                &[Set0SlotBinding { slot: layout.loop_report_slot(), ..Set0SlotBinding::default() }],
                layout,
            )
            .is_err(),
            "loop_report sentinel slot must never be overwritten"
        );

        // Conflicting duplicate descriptor at the same ResourceHeap slot must fail closed.
        heap_buf.byte_len = 128;
        sample.bindings.push(heap_buf);
        let err = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |sha| Ok(blobs.get(sha).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Acceptance,
        )
        .unwrap_err();
        assert!(err.contains("conflicting"), "{err}");
    }

    #[test]
    fn shared_backing_buffer_cluster_merges_overlapping_vas_and_rejects_mismatch() {
        let mut blobs = Blobs(Vec::new());
        let cs = ShaderStageKind::Compute;
        let backing: Vec<u8> = (0u8..128).collect();
        let (sha0, len0) = blobs.add(backing[0..64].to_vec());
        let (sha1, len1) = blobs.add(backing[32..128].to_vec());
        let (sha_root, len_root) = blobs.add(backing[64..128].to_vec());
        let uds = vec![
            ud(0, 0, RootType::Constants),
            ud(1, 3, RootType::Table),
            UserData {
                index: 2,
                slot: 3,
                root: RootType::Other(USER_VIEW_ADDRESS),
                dword: 8,
            },
            UserData {
                index: 3,
                slot: 3,
                root: RootType::Other(USER_VIEW_ADDRESS + 1),
                dword: 8,
            },
        ];
        let mut req = requirements(StageRole::Compute, uds);
        req.uses_root_table = true;
        req.root_bindings = vec![RootBinding {
            kind: RootDescKind::Srv,
            slot: 2,
        }];
        req.required_table_slots.extend([(3, 0), (3, 1)]);
        let set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let uav0 = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::TableUav as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 3,
            table_slot_offset: 0,
            writable_uav: true,
            title_gpu_va: 0x5000_0000,
            byte_len: len0,
            blob_sha256: sha0,
            dxgi_format: 12,
            ..Default::default()
        };
        let uav1 = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::TableUav as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 3,
            table_slot_offset: 1,
            writable_uav: true,
            title_gpu_va: 0x5000_0020,
            byte_len: len1,
            blob_sha256: sha1,
            dxgi_format: DXGI_R16_UINT,
            ..Default::default()
        };
        let root_srv = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::RootSrv as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 2,
            title_gpu_va: 0x5000_0040,
            byte_len: len_root,
            blob_sha256: sha_root,
            ..Default::default()
        };
        let mut sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: DispatchKind::Dispatch as i32,
            stages: vec![snapshot(cs, vec![0x11, 0, 0, 0])],
            bindings: vec![uav0, uav1, root_srv],
            ..Default::default()
        };
        let adm = admitted(StageCombo::Compute, DispatchKind::Dispatch, None, direct([1, 1, 1]));
        let mut p = radv();
        p.format_support = support(&[
            vk::Format::R16G16B16A16_UINT,
            vk::Format::R16_UINT,
            vk::Format::R32_UINT,
        ]);

        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &p,
            ReplayMode::Diff,
        )
        .unwrap();
        assert_eq!(plan.buffers.len(), 1);
        assert_eq!(plan.buffers[0].bytes, backing);
        assert!(plan.buffers[0].writable);
        assert_eq!(
            plan.buffers[0].usage_flags
                & (BUF_USAGE_STORAGE | BUF_USAGE_UNIFORM_TEXEL | BUF_USAGE_STORAGE_TEXEL),
            BUF_USAGE_STORAGE | BUF_USAGE_UNIFORM_TEXEL | BUF_USAGE_STORAGE_TEXEL
        );
        let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
        let slot0 = plan.table_words[base as usize];
        let slot1 = plan.table_words[base as usize + 1];
        let b0 = *plan.set0_slots.iter().find(|s| s.slot == slot0).unwrap();
        let b1 = *plan.set0_slots.iter().find(|s| s.slot == slot1).unwrap();
        assert_eq!((b0.storage_buf_idx, b0.storage_buf_offset, b0.storage_buf_len), (Some(0), 0, 64));
        assert_eq!((b1.storage_buf_idx, b1.storage_buf_offset, b1.storage_buf_len), (Some(0), 32, 96));
        assert_eq!(
            b0.storage_texel_view,
            Some(TexelViewSpec {
                buf_idx: 0,
                vk_format_raw: vk::Format::R16G16B16A16_UINT.as_raw(),
                byte_offset: 0,
                byte_len: 64,
            })
        );
        assert_eq!(
            b1.storage_texel_view,
            Some(TexelViewSpec {
                buf_idx: 0,
                vk_format_raw: vk::Format::R16_UINT.as_raw(),
                byte_offset: 32,
                byte_len: 96,
            })
        );
        assert_eq!(plan.root_tables[0].root_desc_buf_indices, vec![Some(0)]);
        assert_eq!(plan.root_tables[0].root_desc_buf_offsets, vec![64]);
        assert_eq!(plan.view_address_patches.len(), 2);
        assert!(plan.view_address_patches.iter().all(|v| v.buf_idx == 0 && v.byte_offset == 32));
        assert_eq!(plan.observable_outputs.len(), 1);
        assert_eq!(plan.observable_outputs[0].key, "buffer/cs/table_uav/3/0");

        let mut bad_slice = backing[32..128].to_vec();
        bad_slice[0] ^= 0xff;
        let (bad_sha, _) = blobs.add(bad_slice);
        sample.bindings[1].blob_sha256 = bad_sha;
        let err = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &p,
            ReplayMode::Diff,
        )
        .unwrap_err();
        assert!(err.contains("conflicting initial bytes"), "{err}");

        let (g_adm, g_set, mut g_sample, mut g_blobs) = gfx_case(28);
        let shared: Vec<u8> = (0u8..64).collect();
        let (vb_sha, vb_len) = g_blobs.add(shared[0..48].to_vec());
        let (ib_sha, ib_len) = g_blobs.add(shared[32..44].to_vec());
        for b in &mut g_sample.bindings {
            if b.source == BindingSourceKind::VertexBuffer as i32 {
                b.title_gpu_va = 0x6000_0000;
                b.byte_len = vb_len;
                b.blob_sha256 = vb_sha.clone();
            } else if b.source == BindingSourceKind::IndexBuffer as i32 {
                b.title_gpu_va = 0x6000_0020;
                b.byte_len = ib_len;
                b.blob_sha256 = ib_sha.clone();
            }
        }
        let g_plan = build_replay_plan_for_sample_with_mode(
            &g_adm,
            &g_set,
            &g_sample,
            |s| Ok(g_blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        assert_eq!(g_plan.vertex_buffer_offsets, vec![0]);
        assert_eq!(g_plan.index_buffer_offset, 32);
        assert_eq!(g_plan.vertex_buffers[0].1, g_plan.index_buffer.unwrap().0);
    }

    #[test]
    fn shared_backing_buffer_subtracts_captured_buffer_shift() {
        let mut blobs = Blobs(Vec::new());
        let backing: Vec<u8> = (0..0x200usize).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        let (sha0, len0) = blobs.add(backing.clone());
        let (sha1, len1) = blobs.add(backing[0x100..0x188].to_vec());
        let (sha_root, len_root) = blobs.add(backing[0x40..0x88].to_vec());
        let cs = ShaderStageKind::Compute;
        let uds = vec![
            ud(0, 0, RootType::Constants),
            ud(1, 3, RootType::Table),
            UserData {
                index: 2,
                slot: 3,
                root: RootType::Other(USER_VIEW_ADDRESS),
                dword: 8,
            },
            UserData {
                index: 3,
                slot: 3,
                root: RootType::Other(USER_VIEW_ADDRESS + 1),
                dword: 8,
            },
        ];
        let mut req = requirements(StageRole::Compute, uds);
        req.uses_root_table = true;
        req.uses_shifts_table = true;
        req.root_bindings = vec![RootBinding {
            kind: RootDescKind::Srv,
            slot: 2,
        }];
        req.required_table_slots.extend([(3, 0), (3, 1)]);
        let set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let uav0 = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::TableUav as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 3,
            table_slot_offset: 0,
            writable_uav: true,
            title_gpu_va: 0x5000_0000,
            byte_len: len0,
            blob_sha256: sha0,
            dxgi_format: DXGI_R32_TYPELESS,
            ..Default::default()
        };
        let srv1 = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::TableSrv as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 3,
            table_slot_offset: 1,
            title_gpu_va: 0x5000_0108,
            byte_offset: 0x100,
            byte_len: len1,
            buffer_shift: 8,
            blob_sha256: sha1,
            dxgi_format: DXGI_R32_TYPELESS,
            ..Default::default()
        };
        let root_srv = BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::RootSrv as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 2,
            title_gpu_va: 0x5000_0048,
            byte_offset: 0x40,
            byte_len: len_root,
            buffer_shift: 8,
            blob_sha256: sha_root,
            ..Default::default()
        };
        let mut sample = PipelineInputSample {
            pipeline_id: 7,
            pso_state_hash: 0x1234,
            dispatch_kind: DispatchKind::Dispatch as i32,
            stages: vec![snapshot(cs, vec![0x11, 0, 0, 0])],
            bindings: vec![uav0, srv1, root_srv],
            ..Default::default()
        };
        let adm = admitted(StageCombo::Compute, DispatchKind::Dispatch, None, direct([1, 1, 1]));
        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        assert_eq!(plan.buffers.len(), 1);
        assert_eq!(plan.buffers[0].bytes, backing);
        let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
        let slot0 = plan.table_words[base as usize];
        let slot1 = plan.table_words[base as usize + 1];
        let b0 = *plan.set0_slots.iter().find(|s| s.slot == slot0).unwrap();
        let b1 = *plan.set0_slots.iter().find(|s| s.slot == slot1).unwrap();
        assert_eq!((b0.storage_buf_idx, b0.storage_buf_offset, b0.storage_buf_len), (Some(0), 0, 0x200));
        assert_eq!((b1.storage_buf_idx, b1.storage_buf_offset, b1.storage_buf_len), (Some(0), 0x100, 0x88));
        assert_eq!(plan.shifts[slot0 as usize], 0);
        assert_eq!(plan.shifts[slot1 as usize], 8);
        assert_eq!(plan.root_tables[0].root_desc_buf_indices, vec![Some(0)]);
        assert_eq!(plan.root_tables[0].root_desc_buf_offsets, vec![0x40]);
        let root = plan.guest.root_descs[&(StageRole::Compute, BindingSourceKind::RootSrv, 2)];
        assert_eq!(root, (BufferSlice { buf_idx: 0, byte_offset: 0x40, byte_len: 0x48 }, 8), "the guest's address is 0x5000_0048");
        assert_eq!(plan.view_address_patches.len(), 2);
        assert!(plan.view_address_patches.iter().all(|v| v.buf_idx == 0 && v.byte_offset == 0x100));

        let mut bad_slice = backing[0x100..0x188].to_vec();
        bad_slice[8] ^= 0xff;
        let (bad_sha, _) = blobs.add(bad_slice);
        sample.bindings[1].blob_sha256 = bad_sha;
        let err = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap_err();
        assert!(err.contains("conflicting initial bytes"), "{err}");

        // With nothing that writes there, each view keeps the bytes it had in the game.
        (sample.bindings[0].source, sample.bindings[0].writable_uav) = (BindingSourceKind::TableSrv as i32, false);
        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        let bytes_of = |b: &BoundResourceInput| blobs.get(&b.blob_sha256).unwrap().to_vec();
        assert_eq!(plan.buffers.len(), 3);
        let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
        for entry in 0..2 {
            let slot = plan.table_words[base as usize + entry];
            let bound = plan.set0_slots.iter().find(|s| s.slot == slot).unwrap();
            let slice = bound.storage_buf_slice().unwrap();
            assert_eq!((slice.byte_offset, &plan.buffers[slice.buf_idx].bytes), (0, &bytes_of(&sample.bindings[entry])));
        }
        let root = plan.root_tables[0].root_desc_buf_indices[0].unwrap();
        assert_eq!(plan.buffers[root].bytes, bytes_of(&sample.bindings[2]));
    }

    #[test]
    fn shared_backing_image_supports_mutable_views_and_multimip_hzb() {
        let mut blobs = Blobs(Vec::new());
        let cs = ShaderStageKind::Compute;
        let tex_bytes = vec![0x3cu8; 4 * 4 * 4];
        let (sha, byte_len) = blobs.add(tex_bytes.clone());
        let mut req = requirements(StageRole::Compute, vec![ud(0, 3, RootType::Table)]);
        req.required_table_slots.extend([(3, 0), (3, 1)]);
        req.set0_accesses = (0..2)
            .map(|k| Set0Access {
                binding: BIND_STORAGE_IMAGE,
                slot: ProvenSlot::Table {
                    root_slot: 3,
                    table_slot: k,
                },
                image: Some(ReflectedImageAccess {
                    binding: BIND_STORAGE_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                }),
                stored: true,
            })
            .collect();
        let set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let make_tex = |off: u32, view_fmt: u32, sha: Vec<u8>| BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::TableUav as i32,
            resource_kind: ResourceKind::Texture2d as i32,
            root_slot: 3,
            table_slot_offset: off,
            writable_uav: true,
            title_gpu_va: 0x7000_0000,
            byte_len,
            blob_sha256: sha,
            dxgi_format: 28,
            view_dxgi_format: view_fmt,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            row_pitch: 16,
            sample_count: 1,
            view_mip_count: 1,
            view_layer_count: 1,
            ..Default::default()
        };
        let mut sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: DispatchKind::Dispatch as i32,
            stages: vec![snapshot(cs, vec![0])],
            bindings: vec![
                make_tex(0, 0, sha.clone()),
                make_tex(1, DXGI_R32_UINT, sha),
            ],
            ..Default::default()
        };
        let adm = admitted(StageCombo::Compute, DispatchKind::Dispatch, None, direct([1, 1, 1]));
        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        assert_eq!(plan.textures.len(), 1);
        assert_eq!(
            plan.textures[0].mutable_view_formats,
            vec![vk::Format::R8G8B8A8_UNORM.as_raw(), vk::Format::R32_UINT.as_raw()]
        );
        assert_eq!(plan.image_views.len(), 2);
        assert_eq!(plan.image_views[0].tex_idx, 0);
        assert_eq!(plan.image_views[1].tex_idx, 0);
        assert_eq!(plan.image_views[0].vk_format_raw, vk::Format::R8G8B8A8_UNORM.as_raw());
        assert_eq!(plan.image_views[1].vk_format_raw, vk::Format::R32_UINT.as_raw());
        assert_eq!(plan.observable_outputs.len(), 1);
        assert_eq!(plan.observable_outputs[0].key, "image/cs/table_uav/3/0");

        let mut bad_bytes = tex_bytes;
        bad_bytes[0] ^= 1;
        let (bad_sha, _) = blobs.add(bad_bytes);
        sample.bindings[1].blob_sha256 = bad_sha;
        let err = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap_err();
        assert!(err.contains("conflicting initial bytes"), "{err}");

        let mut hzb_blobs = Blobs(Vec::new());
        let mut hzb_req = requirements(StageRole::Compute, vec![ud(0, 3, RootType::Table)]);
        hzb_req.required_table_slots.extend([(3, 0), (3, 1), (3, 2), (3, 3)]);
        hzb_req.set0_accesses = vec![
            Set0Access {
                binding: BIND_SAMPLED_IMAGE,
                slot: ProvenSlot::Table { root_slot: 3, table_slot: 0 },
                image: Some(ReflectedImageAccess {
                    binding: BIND_SAMPLED_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 1,
                }),
                stored: false,
            },
            Set0Access {
                binding: BIND_STORAGE_IMAGE,
                slot: ProvenSlot::Table { root_slot: 3, table_slot: 1 },
                image: Some(ReflectedImageAccess {
                    binding: BIND_STORAGE_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                }),
                stored: true,
            },
            Set0Access {
                binding: BIND_STORAGE_IMAGE,
                slot: ProvenSlot::Table { root_slot: 3, table_slot: 2 },
                image: Some(ReflectedImageAccess {
                    binding: BIND_STORAGE_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                }),
                stored: true,
            },
            Set0Access {
                binding: BIND_STORAGE_IMAGE,
                slot: ProvenSlot::Table { root_slot: 3, table_slot: 3 },
                image: Some(ReflectedImageAccess {
                    binding: BIND_STORAGE_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                }),
                stored: true,
            },
        ];
        let hzb_set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, hzb_req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let mut hzb_bindings = Vec::new();
        for (off, mip, w, h, src) in [
            (0u32, 3u32, 16u32, 8u32, BindingSourceKind::TableSrv),
            (1, 4, 8, 4, BindingSourceKind::TableUav),
            (2, 5, 4, 2, BindingSourceKind::TableUav),
            (3, 6, 2, 1, BindingSourceKind::TableUav),
        ] {
            let (m_sha, m_len) = hzb_blobs.add(vec![(mip as u8) + 1; (w * h * 4) as usize]);
            hzb_bindings.push(BoundResourceInput {
                stage: cs as i32,
                source: src as i32,
                resource_kind: ResourceKind::Texture2d as i32,
                root_slot: 3,
                table_slot_offset: off,
                writable_uav: src == BindingSourceKind::TableUav,
                title_gpu_va: 0x7100_0000,
                byte_len: m_len,
                blob_sha256: m_sha,
                dxgi_format: 28,
                width: w,
                height: h,
                depth_or_layers: 1,
                mip_level: mip,
                row_pitch: w * 4,
                sample_count: 1,
                view_mip_count: 1,
                view_layer_count: 1,
                ..Default::default()
            });
        }
        let hzb_sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: DispatchKind::Dispatch as i32,
            stages: vec![snapshot(cs, vec![0])],
            bindings: hzb_bindings,
            ..Default::default()
        };
        let hzb_plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &hzb_set,
            &hzb_sample,
            |s| Ok(hzb_blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        assert_eq!(hzb_plan.textures.len(), 1);
        assert_eq!(
            (
                hzb_plan.textures[0].base_width,
                hzb_plan.textures[0].base_height,
                hzb_plan.textures[0].mip_levels,
                hzb_plan.textures[0].writable_uav,
                hzb_plan.textures[0].sampled_twin,
            ),
            (16, 8, 4, true, true)
        );
        assert!(hzb_plan.textures[0].mutable_view_formats.is_empty());
        assert_eq!(hzb_plan.image_views.len(), 4);
        for (i, v) in hzb_plan.image_views.iter().enumerate() {
            assert_eq!((v.tex_idx, v.base_mip_level, v.level_count), (0, i as u32, 1));
        }
        let base = read_u32(&hzb_plan.base_push_constants, PC_OFF_CS_UD) >> 5;
        let mip5_slot = hzb_plan.table_words[base as usize + 2] as usize;
        assert_eq!(
            [hzb_plan.shifts[mip5_slot], hzb_plan.strides[mip5_slot]],
            HeapImageDims::pack_raw(4, 2, 1, 0, 0, HeapImageDims::HW_TYPE_2D).unwrap()
        );
        assert_eq!(hzb_plan.observable_outputs.len(), 1);
        assert_eq!(hzb_plan.observable_outputs[0].kind, ObservableOutputKind::StorageImage { tex_idx: 0 });
    }

    #[test]
    fn d24_unorm_x8_depth_plane_maps_to_d32_sfloat_in_diff_mode() {
        let mut p = radv();
        p.format_support = support(&[vk::Format::D32_SFLOAT, vk::Format::R32_UINT]);
        for res_fmt in [44u32, 45u32] {
            let mut blobs = Blobs(Vec::new());
            let cs = ShaderStageKind::Compute;
            let (sha, byte_len) = blobs.add(vec![0x12u8; 4 * 4 * 4]);
            let mut req = requirements(StageRole::Compute, vec![ud(0, 3, RootType::Table)]);
            req.required_table_slots.insert((3, 0));
            req.set0_accesses = vec![Set0Access {
                binding: BIND_SAMPLED_IMAGE,
                slot: ProvenSlot::Table {
                    root_slot: 3,
                    table_slot: 0,
                },
                image: Some(ReflectedImageAccess {
                    binding: BIND_SAMPLED_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 1,
                }),
                stored: false,
            }];
            let set = TranslatedStageSet {
                stages: vec![module(StageRole::Compute, req, Vec::new())],
                rect_list_gs_words: None,
                stage_waves: BTreeMap::new(),
            };
            let sample = PipelineInputSample {
                pipeline_id: 7,
                dispatch_kind: DispatchKind::Dispatch as i32,
                stages: vec![snapshot(cs, vec![0])],
                bindings: vec![BoundResourceInput {
                    stage: cs as i32,
                    source: BindingSourceKind::TableSrv as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 3,
                    table_slot_offset: 0,
                    title_gpu_va: 0x7200_0000,
                    byte_len,
                    blob_sha256: sha,
                    dxgi_format: res_fmt,
                    view_dxgi_format: 46,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    row_pitch: 16,
                    sample_count: 1,
                    view_mip_count: 1,
                    view_layer_count: 1,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let adm = admitted(StageCombo::Compute, DispatchKind::Dispatch, None, direct([1, 1, 1]));
            let diff = build_replay_plan_for_sample_with_mode(
                &adm,
                &set,
                &sample,
                |s| Ok(blobs.get(s).map(Cow::Borrowed)),
                &p,
                ReplayMode::Diff,
            )
            .unwrap();
            assert_eq!(diff.textures.len(), 1);
            assert_eq!(diff.textures[0].vk_format_raw, vk::Format::D32_SFLOAT.as_raw());
            assert!(diff.textures[0].d24_unorm_to_f32);
            assert_eq!(diff.image_views.len(), 1);
            assert_eq!(diff.image_views[0].vk_format_raw, vk::Format::D32_SFLOAT.as_raw());
            assert_eq!(diff.image_views[0].aspect_mask, vk::ImageAspectFlags::DEPTH.as_raw());
            assert!(
                build_replay_plan_for_sample_with_mode(
                    &adm,
                    &set,
                    &sample,
                    |s| Ok(blobs.get(s).map(Cow::Borrowed)),
                    &p,
                    ReplayMode::Acceptance,
                )
                .is_err(),
                "Acceptance must reject ({res_fmt}, 46)"
            );
        }
    }

    #[test]
    fn sampler_heap_and_table_sampler_allocate_slots_and_encode_shift4() {
        let (mut adm, mut set, mut sample, mut blobs) = cs_case(direct([1, 1, 1]), None);
        let cs = ShaderStageKind::Compute;
        let req = &mut set.stages[0].requirements;
        req.user_data.push(ud(2, 4, RootType::Table));
        req.user_data.push(ud(3, 0, RootType::SamplerHeap));
        req.user_data_dwords = 4;
        req.uses_dynamic_sampler_heap = true;
        req.sampler_table_root_slots.insert(4);
        req.required_sampler_table_slots.extend([(4, 0), (4, 1)]);
        req.sampler_heap_const_slots.extend([1, 2, 5]);
        sample.stages[0].user_data = vec![0xCAFE_F00D, 0, 0, 0];
        sample.stages[0].inline_dwords = 4;
        let make_sampler = |source: BindingSourceKind, root: u32, off: u32, tag: u32| BoundResourceInput {
            stage: cs as i32,
            source: source as i32,
            resource_kind: ResourceKind::Sampler as i32,
            root_slot: root,
            table_slot_offset: off,
            sampler_words: vec![tag, 0, 0, 0],
            ..Default::default()
        };
        sample.bindings.extend([
            make_sampler(BindingSourceKind::SamplerHeap, 0, 1, 1),
            make_sampler(BindingSourceKind::SamplerHeap, 0, 2, 2),
            make_sampler(BindingSourceKind::SamplerHeap, 0, 5, 5),
            make_sampler(BindingSourceKind::TableSampler, 4, 0, 10),
            make_sampler(BindingSourceKind::TableSampler, 4, 1, 11),
        ]);
        let (buf_sha, buf_len) = blobs.add(vec![0xaa; 64]);
        sample.bindings.push(BoundResourceInput {
            stage: cs as i32,
            source: BindingSourceKind::ResourceHeap as i32,
            resource_kind: ResourceKind::Buffer as i32,
            root_slot: 0,
            table_slot_offset: 2,
            dxgi_format: DXGI_R32_TYPELESS,
            title_gpu_va: 0x4500_0000,
            byte_len: buf_len,
            blob_sha256: buf_sha,
            ..Default::default()
        });
        sample.bindings.push(make_sampler(BindingSourceKind::ResourceHeap, 0, 2, 2));
        let layout = ReplayHeapLayout::for_max_heap_slot(Some(2)).unwrap();
        adm.candidate.heap_layout = layout;

        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        let by_slot: BTreeMap<u32, &[u32]> = plan
            .heap_samplers
            .iter()
            .map(|hs| (hs.slot, hs.words.as_slice()))
            .collect();
        assert_eq!(by_slot[&0], default_fallback_sampler_words().as_slice());
        assert_eq!(by_slot[&1], &[1, 0, 0, 0][..]);
        assert_eq!(by_slot[&2], &[2, 0, 0, 0][..]);
        assert_eq!(by_slot[&3], &[10, 0, 0, 0][..]);
        assert_eq!(by_slot[&4], &[11, 0, 0, 0][..]);
        assert_eq!(by_slot[&5], &[5, 0, 0, 0][..]);
        assert_eq!(read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 8), 3 << 4);
        let table = |offset| TablePlace { role: StageRole::Compute, source: BindingSourceKind::TableSampler, root_slot: 4, offset };
        assert_eq!((plan.guest.samplers[&table(0)], plan.guest.samplers[&table(1)]), (3, 4));
        assert_eq!(read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 12), 0);
        let view_root = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4);
        assert_eq!(view_root & 31, 0);

        set.stages[0].requirements.sampler_heap_dynamic = true;
        sample
            .bindings
            .push(make_sampler(BindingSourceKind::SamplerHeap, 0, REPLAY_SAMPLER_HEAP_LEN, 9));
        let err = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap_err();
        assert!(err.contains("REPLAY_SAMPLER_HEAP_LEN"), "{err}");
    }

    #[test]
    fn diff_depth_bounds_buffer_stride_raw_slots_and_null_uav_table_slots() {
        let mut g_case = gfx_case(28);
        g_case.2.pso_state_hash = 0xfeed;
        assert_eq!(plan_in(ReplayMode::Diff, &g_case).unwrap().depth_bounds, None);
        g_case.2.depth_bounds = vec![0.1, 0.9];
        assert_eq!(plan_in(ReplayMode::Diff, &g_case).unwrap().depth_bounds, Some((0.1, 0.9)));
        assert_eq!(plan_in(ReplayMode::Acceptance, &g_case).unwrap().depth_bounds, Some((0.1, 0.9)));

        let (adm, mut set, mut sample, blobs) = cs_case(direct([1, 1, 1]), None);
        sample
            .bindings
            .iter_mut()
            .find(|b| b.table_slot_offset == 2)
            .unwrap()
            .buffer_stride = 48;
        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
        let s2 = plan.table_words[base as usize + 2] as usize;
        assert_eq!(plan.strides[s2], 48, "captured buffer_stride takes precedence over structured_strides");

        set.stages[0].requirements.structured_strides.remove(&(3, 2));
        set.stages[0].requirements.raw_buffer_table_slots.insert((3, 2));
        sample
            .bindings
            .iter_mut()
            .find(|b| b.table_slot_offset == 2)
            .unwrap()
            .buffer_stride = 0;
        let plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
        let s2 = plan.table_words[base as usize + 2] as usize;
        assert_eq!(plan.strides[s2], 1, "raw_buffer_table_slots falls back to stride 1");

        sample.bindings.retain(|b| b.table_slot_offset != 1);
        let clean_null = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
        )
        .unwrap();
        let base = read_u32(&clean_null.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
        assert_eq!(clean_null.table_words[base as usize + 1], REPLAY_TITLE_NULL);

        let strings = StringTable::from_entries(&[StringEntry {
            id: 1,
            value: "table_slot_bound_null".into(),
        }]);
        sample.unsupported_bindings.push(UnsupportedBinding {
            stage: ShaderStageKind::Compute as i32,
            source: BindingSourceKind::TableUav as i32,
            root_slot: 3,
            table_slot_offset: 1,
            reason: UnsupportedBindingReason::UnresolvedBacking as i32,
            detail_id: 1,
            ..Default::default()
        });
        let known_null = build_replay_plan_for_sample_with_mode_and_strings(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
            Some(&strings),
        )
        .unwrap();
        let base = read_u32(&known_null.base_push_constants, PC_OFF_CS_UD + 4) >> 5;
        assert_eq!(known_null.table_words[base as usize + 1], REPLAY_TITLE_NULL);
        let evidence = |p: &ReplayPlan| p.guest.null_views.get(&(StageRole::Compute, 3, 1)).copied();
        assert_eq!(evidence(&clean_null), Some(NullViewEvidence::Unrecorded));
        assert_eq!(evidence(&known_null), Some(NullViewEvidence::GuestViewNotNull));

        assert!(
            build_replay_plan_for_sample_with_mode_and_strings(
                &adm,
                &set,
                &sample,
                |s| Ok(blobs.get(s).map(Cow::Borrowed)),
                &radv(),
                ReplayMode::Diff,
                None,
            )
            .is_err(),
            "without strings, table_slot_bound_null cannot be proven"
        );

        sample.truncated_by_pass_cap = true;
        sample.unsupported_bindings = vec![unsupported(9, UnsupportedBindingReason::PassCapExceeded)];
        let err = build_replay_plan_for_sample_with_mode_and_strings(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
            Some(&strings),
        )
        .unwrap_err();
        assert!(err.contains("has no captured binding"), "{err}");
    }

    #[test]
    fn diff_readonly_same_va_incompatible_textures_split_while_writable_shares() {
        let mut p = radv();
        p.format_support = support(&[
            vk::Format::D32_SFLOAT,
            vk::Format::R8_UINT,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R32_UINT,
        ]);
        let cs = ShaderStageKind::Compute;
        let mut blobs = Blobs(Vec::new());
        let (depth_sha, depth_len) = blobs.add(vec![0x34u8; 4 * 4 * 4]);
        let (stencil_sha, stencil_len) = blobs.add(vec![0x56u8; 4 * 4]);
        let mut req = requirements(StageRole::Compute, vec![ud(0, 1, RootType::Table)]);
        req.required_table_slots.extend([(1, 2), (1, 3)]);
        req.set0_accesses = [2u32, 3]
            .into_iter()
            .map(|off| Set0Access {
                binding: BIND_SAMPLED_IMAGE,
                slot: ProvenSlot::Table { root_slot: 1, table_slot: off },
                image: Some(ReflectedImageAccess {
                    binding: BIND_SAMPLED_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 1,
                }),
                stored: false,
            })
            .collect();
        let set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let shared_va = 0x1c_235e_0000;
        let sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: DispatchKind::Dispatch as i32,
            stages: vec![snapshot(cs, vec![0])],
            bindings: vec![
                BoundResourceInput {
                    stage: cs as i32,
                    source: BindingSourceKind::TableSrv as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 1,
                    table_slot_offset: 2,
                    title_gpu_va: shared_va,
                    byte_len: depth_len,
                    blob_sha256: depth_sha,
                    dxgi_format: 44,
                    view_dxgi_format: 46,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    row_pitch: 16,
                    sample_count: 1,
                    view_mip_count: 1,
                    view_layer_count: 1,
                    ..Default::default()
                },
                BoundResourceInput {
                    stage: cs as i32,
                    source: BindingSourceKind::TableSrv as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 1,
                    table_slot_offset: 3,
                    title_gpu_va: shared_va,
                    byte_len: stencil_len,
                    blob_sha256: stencil_sha,
                    dxgi_format: 44,
                    view_dxgi_format: 47,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    row_pitch: 4,
                    sample_count: 1,
                    view_mip_count: 1,
                    view_layer_count: 1,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let adm = admitted(StageCombo::Compute, DispatchKind::Dispatch, None, direct([1, 1, 1]));
        let ro_plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &p,
            ReplayMode::Diff,
        )
        .unwrap();
        assert_eq!(ro_plan.textures.len(), 2);
        assert_eq!(ro_plan.image_views.len(), 2);
        assert_eq!(ro_plan.image_views[0].tex_idx, 0);
        assert_eq!(ro_plan.image_views[1].tex_idx, 1);
        assert_eq!(ro_plan.textures[0].vk_format_raw, vk::Format::D32_SFLOAT.as_raw());
        assert!(ro_plan.textures[0].d24_unorm_to_f32);
        assert_eq!(ro_plan.image_views[0].aspect_mask, vk::ImageAspectFlags::DEPTH.as_raw());
        assert_eq!(ro_plan.textures[1].vk_format_raw, vk::Format::R8_UINT.as_raw());
        assert!(!ro_plan.textures[1].d24_unorm_to_f32);
        assert_eq!(ro_plan.image_views[1].aspect_mask, vk::ImageAspectFlags::COLOR.as_raw());
        assert_eq!(ro_plan.image_views[0].swizzle, [S::R, S::G, S::B, S::A].map(S::as_raw));
        assert_eq!(ro_plan.image_views[1].swizzle, [S::ZERO, S::R, S::ZERO, S::ONE].map(S::as_raw), "D3D returns stencil in green");

        let (rw_sha, rw_len) = blobs.add(vec![0x77u8; 4 * 4 * 4]);
        let mut rw_req = requirements(StageRole::Compute, vec![ud(0, 1, RootType::Table)]);
        rw_req.required_table_slots.extend([(1, 0), (1, 1)]);
        rw_req.set0_accesses = vec![
            Set0Access {
                binding: BIND_SAMPLED_IMAGE,
                slot: ProvenSlot::Table { root_slot: 1, table_slot: 0 },
                image: Some(ReflectedImageAccess {
                    binding: BIND_SAMPLED_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 1,
                }),
                stored: false,
            },
            Set0Access {
                binding: BIND_STORAGE_IMAGE,
                slot: ProvenSlot::Table { root_slot: 1, table_slot: 1 },
                image: Some(ReflectedImageAccess {
                    binding: BIND_STORAGE_IMAGE,
                    dim: dim::DIM_2D,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                }),
                stored: true,
            },
        ];
        let rw_set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, rw_req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let rw_sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: DispatchKind::Dispatch as i32,
            stages: vec![snapshot(cs, vec![0])],
            bindings: vec![
                BoundResourceInput {
                    stage: cs as i32,
                    source: BindingSourceKind::TableSrv as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 1,
                    table_slot_offset: 0,
                    title_gpu_va: shared_va,
                    byte_len: rw_len,
                    blob_sha256: rw_sha.clone(),
                    dxgi_format: 28,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    row_pitch: 16,
                    sample_count: 1,
                    view_mip_count: 1,
                    view_layer_count: 1,
                    ..Default::default()
                },
                BoundResourceInput {
                    stage: cs as i32,
                    source: BindingSourceKind::TableUav as i32,
                    resource_kind: ResourceKind::Texture2d as i32,
                    root_slot: 1,
                    table_slot_offset: 1,
                    writable_uav: true,
                    title_gpu_va: shared_va,
                    byte_len: rw_len,
                    blob_sha256: rw_sha,
                    dxgi_format: 28,
                    view_dxgi_format: DXGI_R32_UINT,
                    width: 4,
                    height: 4,
                    depth_or_layers: 1,
                    row_pitch: 16,
                    sample_count: 1,
                    view_mip_count: 1,
                    view_layer_count: 1,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let rw_plan = build_replay_plan_for_sample_with_mode(
            &adm,
            &rw_set,
            &rw_sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &p,
            ReplayMode::Diff,
        )
        .unwrap();
        assert_eq!(rw_plan.textures.len(), 1);
        assert_eq!(rw_plan.image_views.len(), 2);
        assert_eq!(rw_plan.image_views[0].tex_idx, 0);
        assert_eq!(rw_plan.image_views[1].tex_idx, 0);
        assert!(rw_plan.textures[0].writable_uav);
        assert!(rw_plan.textures[0].sampled_twin);
    }

    #[test]
    fn diff_table_slot_bound_null_coexists_with_uncaptured_null_uav_and_fails_closed_on_blocking_unsupported() {
        let cs = ShaderStageKind::Compute;
        let mut blobs = Blobs(Vec::new());
        let (buf_sha, buf_len) = blobs.add(vec![0xaa; 64]);
        let mut req = requirements(StageRole::Compute, vec![ud(0, 1, RootType::Table)]);
        req.required_table_slots.extend([(1, 0), (1, 2), (1, 4)]);
        req.structured_strides.insert((1, 0), 16);
        let set = TranslatedStageSet {
            stages: vec![module(StageRole::Compute, req, Vec::new())],
            rect_list_gs_words: None,
            stage_waves: BTreeMap::new(),
        };
        let strings = StringTable::from_entries(&[StringEntry {
            id: 7,
            value: "table_slot_bound_null".into(),
        }]);
        let null_1_2 = UnsupportedBinding {
            stage: cs as i32,
            source: BindingSourceKind::TableUav as i32,
            root_slot: 1,
            table_slot_offset: 2,
            reason: UnsupportedBindingReason::UnresolvedBacking as i32,
            detail_id: 7,
            ..Default::default()
        };
        let mut sample = PipelineInputSample {
            pipeline_id: 7,
            dispatch_kind: DispatchKind::Dispatch as i32,
            stages: vec![snapshot(cs, vec![0])],
            bindings: vec![BoundResourceInput {
                stage: cs as i32,
                source: BindingSourceKind::TableUav as i32,
                resource_kind: ResourceKind::Buffer as i32,
                root_slot: 1,
                table_slot_offset: 0,
                writable_uav: true,
                title_gpu_va: 0x8100_0000,
                byte_len: buf_len,
                blob_sha256: buf_sha,
                dxgi_format: DXGI_R32_TYPELESS,
                buffer_stride: 16,
                ..Default::default()
            }],
            unsupported_bindings: vec![null_1_2.clone()],
            ..Default::default()
        };
        let adm = admitted(StageCombo::Compute, DispatchKind::Dispatch, None, direct([1, 1, 1]));
        let plan = build_replay_plan_for_sample_with_mode_and_strings(
            &adm,
            &set,
            &sample,
            |s| Ok(blobs.get(s).map(Cow::Borrowed)),
            &radv(),
            ReplayMode::Diff,
            Some(&strings),
        )
        .unwrap();
        let base = read_u32(&plan.base_push_constants, PC_OFF_CS_UD) >> 5;
        assert_ne!(plan.table_words[base as usize], REPLAY_TITLE_NULL);
        assert_eq!(plan.table_words[base as usize + 2], REPLAY_TITLE_NULL);
        assert_eq!(plan.table_words[base as usize + 4], REPLAY_TITLE_NULL);

        sample.unsupported_bindings.push(UnsupportedBinding {
            stage: cs as i32,
            source: BindingSourceKind::TableUav as i32,
            root_slot: 1,
            table_slot_offset: 4,
            reason: UnsupportedBindingReason::UnsupportedImageFormat as i32,
            ..Default::default()
        });
        assert!(!table_slot_allows_null_substitution(
            &sample,
            StageRole::Compute,
            1,
            4,
            ReplayMode::Diff,
            Some(&strings),
        ));
        assert!(
            build_replay_plan_for_sample_with_mode_and_strings(
                &adm,
                &set,
                &sample,
                |s| Ok(blobs.get(s).map(Cow::Borrowed)),
                &radv(),
                ReplayMode::Diff,
                Some(&strings),
            )
            .is_err(),
            "blocking unsupported entry on (1, 4) must fail closed"
        );

        sample.unsupported_bindings = vec![
            null_1_2,
            UnsupportedBinding {
                stage: cs as i32,
                source: BindingSourceKind::Unspecified as i32,
                reason: UnsupportedBindingReason::UnresolvedBacking as i32,
                ..Default::default()
            },
        ];
        assert!(!table_slot_allows_null_substitution(
            &sample,
            StageRole::Compute,
            1,
            4,
            ReplayMode::Diff,
            Some(&strings),
        ));
        assert!(
            build_replay_plan_for_sample_with_mode_and_strings(
                &adm,
                &set,
                &sample,
                |s| Ok(blobs.get(s).map(Cow::Borrowed)),
                &radv(),
                ReplayMode::Diff,
                Some(&strings),
            )
            .is_err(),
            "whole-stage/sample Unspecified unsupported entry must fail closed"
        );
    }
}
