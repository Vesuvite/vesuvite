use std::collections::{BTreeMap, BTreeSet, HashMap};

use ash::vk;
use vesuvite_gpu_abi::DxgiFormat;
use vesuvite_gpu_vk::resource::dxgi_to_vk_format;
use vesuvite_shader::RootType;
use vesuvite_shader::emit::{EVERY_ENTRY, USER_GROUP_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
use vesuvite_shader::emit_spirv::{BIND_SAMPLER_HEAP, INLINE_USER_DATA_CS, INLINE_USER_DATA_GFX, RootDescKind};
use vesuvite_perf_format::ValidatedPipelineInputs;
use vesuvite_perf_format::v1::{
    self, BindingSourceKind as Bsk, DispatchKind, ResourceKind as Rk, ShaderStageKind as Ssk,
    UnsupportedBindingReason as Ubr,
};

use super::admit::*;
use super::capture::{LoadedCapture, dispatch_kind_label, parse_shader_hash};
use super::catalog::{InputLayoutElement, PipelineCatalog};
use super::pipeline_state::*;
use super::types::*;

struct SampleRef<'a> {
    cap: &'a LoadedCapture,
    blobs: &'a ValidatedPipelineInputs<'a>,
    sample: &'a v1::PipelineInputSample,
    stage_hashes: Vec<(StageRole, u64)>,
    stage_combo: Option<StageCombo>,
}

fn index_samples<'a>(captures: &'a [(&str, &'a LoadedCapture)], validated: &'a [ValidatedPipelineInputs<'a>]) -> BTreeMap<CaseId, SampleRef<'a>> {
    let mut map = BTreeMap::new();
    for (ci, &(tag, cap)) in captures.iter().enumerate() {
        let mut ordinals: HashMap<Vec<(i32, u64)>, usize> = HashMap::new();
        for sample in &cap.read.capture.pipeline_inputs {
            let resolved: Vec<_> = sample.stages.iter().map(|st| (Ssk::try_from(st.stage).unwrap_or(Ssk::Unspecified), cap.read.strings.resolve(st.shader_hash_id).and_then(parse_shader_hash))).collect();
            let id_stages: Vec<_> = resolved.iter().map(|&(k, h)| (k, h.unwrap_or(0))).collect();
            let ctr = ordinals.entry(id_stages.iter().map(|&(k, h)| (k as i32, h)).collect()).or_insert(0);
            let case_id = CaseId::new(tag, &id_stages, *ctr);
            *ctr += 1;
            let roles: Option<Vec<StageRole>> = resolved.iter().map(|&(k, _)| StageRole::from_proto(k)).collect();
            let stage_combo = roles.as_deref().and_then(StageCombo::from_roles);
            let stage_hashes = roles.map(|rs| rs.into_iter().zip(&resolved).filter_map(|(r, &(_, h))| h.map(|h| (r, h))).collect()).unwrap_or_default();
            map.insert(case_id, SampleRef { cap, blobs: &validated[ci], sample, stage_hashes, stage_combo });
        }
    }
    map
}

fn src_of(b: &v1::BoundResourceInput) -> Bsk { Bsk::try_from(b.source).unwrap_or(Bsk::Unspecified) }
fn is_tex(b: &v1::BoundResourceInput) -> bool { matches!(Rk::try_from(b.resource_kind), Ok(Rk::Texture1d | Rk::Texture2d | Rk::Texture3d)) }
fn is_buf(b: &v1::BoundResourceInput) -> bool { b.resource_kind == Rk::Buffer as i32 }
fn nonempty_blob(b: &v1::BoundResourceInput, blobs: &ValidatedPipelineInputs<'_>) -> bool { b.byte_len > 0 && !b.blob_sha256.is_empty() && blobs.blob_len(&b.blob_sha256) == Some(b.byte_len) }
fn is_wtex(b: &v1::BoundResourceInput) -> bool { is_tex(b) && matches!((src_of(b), b.writable_uav), (Bsk::RenderTarget | Bsk::DepthTarget | Bsk::TableUav, _) | (Bsk::ResourceHeap, true)) }
fn is_wbuf(b: &v1::BoundResourceInput) -> bool { is_buf(b) && b.writable_uav && matches!(src_of(b), Bsk::RootUav | Bsk::TableUav | Bsk::ResourceHeap) }
fn stage_req<'a>(sets: &[&'a TranslatedStageSet], role: StageRole) -> Option<&'a TranslatedStageRequirements> { sets.first()?.stages.iter().find(|m| m.role == role).map(|m| &m.requirements) }
fn fmt_b(b: &v1::BoundResourceInput) -> String {
    format!("(st={:?} src={:?} kind={:?} root={} tbl={} va={:#x} off={} len={} mip={}/{} slice={}/{} fmt={}/{} uav={})", Ssk::try_from(b.stage).unwrap_or(Ssk::Unspecified), src_of(b), Rk::try_from(b.resource_kind).unwrap_or(Rk::Unspecified), b.root_slot, b.table_slot_offset, b.title_gpu_va, b.byte_offset, b.byte_len, b.mip_level, b.view_mip_count, b.array_slice, b.view_layer_count, b.dxgi_format, b.view_dxgi_format, b.writable_uav)
}

fn resolve_gs(sr: &SampleRef<'_>, sets: &[&TranslatedStageSet], pipelines: &PipelineCatalog) -> Option<DecodedGraphicsState> {
    let vs = stage_req(sets, StageRole::Vertex).map(|r| r.input_semantics.as_slice());
    let ps = stage_req(sets, StageRole::Pixel).map(|r| r.output_semantics.as_slice());
    let wd = ps.is_some_and(ps_writes_depth);
    if let Some(snap) = sr.sample.graphics_state.as_ref() {
        return decode_embedded_graphics_state_for_mode(snap, sr.sample, vs, ps, wd, ReplayMode::Diff).ok().map(|(g, _)| g);
    }
    let key: Vec<_> = sr.stage_hashes.iter().map(|&(r, h)| (role_catalog_idx(r), h)).collect();
    disambiguate_graphics_state_for_mode(pipelines.lookup(&key), sr.sample, vs, ps, wd, ReplayMode::Diff).ok().map(|(g, _)| g)
}

pub fn print_exclusions_report(
    plan: &FrozenCoveragePlan,
    translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>,
    captures: &[(&str, &LoadedCapture)],
    validated: &[ValidatedPipelineInputs<'_>],
    pipelines: &PipelineCatalog,
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
) {
    let samples = index_samples(captures, validated);
    let mut by_reason: BTreeMap<ExclusionReason, Vec<&CaseId>> = BTreeMap::new();
    for (id, disp) in &plan.dispositions {
        if let SampleDisposition::Excluded { reason } = disp { by_reason.entry(*reason).or_default().push(id); }
    }
    let profs: Vec<&TargetDeviceProfile> = REQUIRED_TARGETS.iter().filter_map(|t| profiles.get(t)).collect();
    let total_excl: usize = by_reason.values().map(Vec::len).sum();
    println!("\n========== VEPROF EXCLUSIONS REPORT ({total_excl} excluded / {} total) ==========", plan.total_samples);
    for (reason, ids) in &by_reason {
        println!("\n=== EXCLUDED: {} ({}) ===", reason.key(), ids.len());
        for &id in ids {
            let Some(sr) = samples.get(id) else { println!("--- case={id} (missing)"); continue };
            let s = sr.sample;
            let combo = sr.stage_combo.map_or("unsupported", StageCombo::as_str);
            let dk = DispatchKind::try_from(s.dispatch_kind).map_or("Unspecified", dispatch_kind_label);
            println!("--- case={id} combo={combo} dispatch={dk} pso_hash={:#x} gfx_snap={} truncated={} unsup={}", s.pso_state_hash, s.graphics_state.is_some(), s.truncated_by_pass_cap, s.unsupported_bindings.len());
            let sets: Vec<_> = REQUIRED_TARGETS.iter().filter_map(|&t| match translated.get(&(id.clone(), t)) { Some(TranslationOutcome::Ok(set)) => Some(set), _ => None }).collect();
            let gs = resolve_gs(sr, &sets, pipelines);
            let mut view = s.clone();
            if !sets.is_empty() { view.bindings.retain(|b| binding_is_required_for_diff(b, s, &sets, gs.as_ref())); }
            match reason {
                ExclusionReason::WritableResourceAliasing => diag_aliasing(sr, &view, gs.as_ref()),
                ExclusionReason::IncompatibleImageView => diag_image_view(sr, &view, &sets, gs.as_ref(), &profs),
                ExclusionReason::UnsupportedDynamicSampler => diag_dynamic_sampler(s, &sets),
                ExclusionReason::MissingRequiredBinding => diag_missing_binding(sr, &view, &sets),
                ExclusionReason::HasUnsupportedBindings => diag_unsupported(sr, &sets, gs.as_ref()),
                ExclusionReason::NoMatchingPipelineState => diag_no_pso(sr, &sets, pipelines),
                ExclusionReason::MissingDynamicState(k) => diag_dyn_state(sr, *k, gs.as_ref()),
                ExclusionReason::UserDataProvenanceMismatch => diag_user_data(s, &sets),
                ExclusionReason::MissingBufferStride => diag_missing_stride(s, &view, &sets),
                other => diag_other(*other, id, sr, &view, &sets, translated, gs.as_ref()),
            }
        }
    }
    println!("\n========== END VEPROF EXCLUSIONS REPORT ==========");
}

fn analyze_footprint(bindings: &[v1::BoundResourceInput], fix_heap: bool, depth_written: bool) -> Vec<String> {
    let is_wtex = |b: &v1::BoundResourceInput| is_wtex(b) && (depth_written || src_of(b) != Bsk::DepthTarget);
    let mut hits = Vec::new();
    if !bindings.iter().any(|b| is_wtex(b) || is_wbuf(b)) { return hits; }
    for b in bindings.iter().filter(|b| (is_tex(b) || is_buf(b)) && b.title_gpu_va == 0) { hits.push(format!("title_gpu_va==0: {}", fmt_b(b))); }
    let mut groups: BTreeMap<(i32, i32, u32, u32), Vec<&v1::BoundResourceInput>> = BTreeMap::new();
    for b in bindings.iter().filter(|b| is_tex(b)) { groups.entry((b.stage, b.source, b.root_slot, b.table_slot_offset)).or_default().push(b); }
    let mut texes: Vec<(u64, u64, bool, Vec<SubresourceRect>, &v1::BoundResourceInput)> = Vec::new();
    for subs in groups.values() {
        let va = subs[0].title_gpu_va;
        if subs.iter().any(|b| b.title_gpu_va != va) { hits.push(format!("inconsistent_group_va: {}", fmt_b(subs[0]))); }
        let (span, rects) = if fix_heap {
            let p: Vec<_> = subs.iter().map(|b| { let mut c = (*b).clone(); if src_of(b) == Bsk::ResourceHeap { c.source = if b.writable_uav { Bsk::TableUav as i32 } else { Bsk::TableSrv as i32 }; } c }).collect();
            let refs: Vec<_> = p.iter().collect();
            (texture_group_span(&refs), p.iter().map(texture_subresource_rect).collect())
        } else { (texture_group_span(subs), subs.iter().map(|b| texture_subresource_rect(b)).collect()) };
        texes.push((va, span, subs.iter().any(|b| is_wtex(b)), rects, subs[0]));
    }
    let ov64 = |a: (u64, u64), b: (u64, u64)| a.0 < b.1 && b.0 < a.1;
    let ov32 = |a: &std::ops::Range<u32>, b: &std::ops::Range<u32>| a.start < b.end && b.start < a.end;
    for (i, a) in texes.iter().enumerate() {
        for b in &texes[i + 1..] {
            if !(a.2 || b.2) { continue; }
            if a.0 == b.0 && a.3.iter().any(|(ma, sa, pa)| b.3.iter().any(|(mb, sb, pb)| ov32(ma, mb) && ov32(sa, sb) && pa & pb != 0)) {
                hits.push(format!("same_va_tex_overlap: {} rects={:?} vs {} rects={:?}", fmt_b(a.4), a.3, fmt_b(b.4), b.3));
            } else if a.0 != b.0 && ov64((a.0, a.0.saturating_add(a.1)), (b.0, b.0.saturating_add(b.1))) {
                hits.push(format!("diff_va_tex_span_overlap: {} span={} vs {} span={}", fmt_b(a.4), a.1, fmt_b(b.4), b.1));
            }
        }
    }
    let bufs: Vec<_> = bindings.iter().filter(|b| is_buf(b)).collect();
    for (i, a) in bufs.iter().enumerate() {
        let ae = a.title_gpu_va.saturating_add(a.byte_len.max(1));
        for b in &bufs[i + 1..] {
            if (is_wbuf(a) || is_wbuf(b)) && ov64((a.title_gpu_va, ae), (b.title_gpu_va, b.title_gpu_va.saturating_add(b.byte_len.max(1)))) { hits.push(format!("buf_buf_overlap: {} vs {}", fmt_b(a), fmt_b(b))); }
        }
    }
    for t in &texes {
        let te = t.0.saturating_add(t.1);
        for b in &bufs {
            if (t.2 || is_wbuf(b)) && ov64((t.0, te), (b.title_gpu_va, b.title_gpu_va.saturating_add(b.byte_len.max(1)))) { hits.push(format!("tex_buf_overlap: {} span={} vs {}", fmt_b(t.4), t.1, fmt_b(b))); }
        }
    }
    hits
}

fn diag_aliasing(sr: &SampleRef<'_>, view: &v1::PipelineInputSample, gs: Option<&DecodedGraphicsState>) {
    let depth_written = gs.is_none_or(|gs| gs.depth_stencil.writes_target());
    let dup = check_replay_buffer_blobs(view, sr.blobs) == Err(ExclusionReason::WritableResourceAliasing);
    if dup {
        let mut seen: BTreeMap<(i32, i32, u32, u32), &v1::BoundResourceInput> = BTreeMap::new();
        for b in view.bindings.iter().filter(|b| is_buf(b)) {
            if let Some(prev) = seen.insert((b.stage, b.source, b.root_slot, b.table_slot_offset), b) && (prev.writable_uav || b.writable_uav) { println!("  check=duplicate_buffer_key prev={} cur={}", fmt_b(prev), fmt_b(b)); }
        }
    }
    if !sample_carries_pass_state(sr.sample, ReplayMode::Diff) {
        println!("  mode=strict(pso_state_hash==0) writable={:?}", view.bindings.iter().filter(|b| is_wtex(b) || is_wbuf(b)).map(fmt_b).collect::<Vec<_>>());
        return;
    }
    for h in analyze_footprint(&view.bindings, false, depth_written) { println!("  check={h}"); }
    let fixed = analyze_footprint(&view.bindings, true, depth_written);
    println!("  resource_heap_rect_fix_clears={} remaining={}", !dup && fixed.is_empty(), fixed.len());
    for h in fixed.iter().take(4) { println!("    remaining={h}"); }
}

fn diag_image_view(sr: &SampleRef<'_>, view: &v1::PipelineInputSample, sets: &[&TranslatedStageSet], gs: Option<&DecodedGraphicsState>, profiles: &[&TargetDeviceProfile]) {
    if let Err(e) = bound_attachments(sr.sample) {
        println!("  check=bound_attachments({e:?}) atts={:?}", sr.sample.bindings.iter().filter(|b| matches!(src_of(b), Bsk::RenderTarget | Bsk::DepthTarget)).map(|b| format!("{} {}x{} m={}", fmt_b(b), b.width, b.height, b.mip_level)).collect::<Vec<_>>());
    }
    if let (Ok(att), Some(state)) = (bound_attachments(sr.sample), gs) {
        for (&slot, b) in &att.render_targets {
            let pso = state.rt_formats[slot as usize];
            if !dxgi_direct_view_compatible(b.dxgi_format, pso) { println!("  check=standin slot={slot} captured={} pso={pso} is_standin={}", b.dxgi_format, is_standin_for(pso, b.dxgi_format)); }
        }
        for p in profiles {
            for slot in (0..(state.num_render_targets as usize).min(8)).filter(|&i| state.rt_formats[i] != 0) {
                let vk_f = dxgi_to_vk_format(DxgiFormat(pc_format(state.rt_formats[slot])), false);
                if vk_f == vk::Format::UNDEFINED || !p.format(vk_f).is_some_and(|s| s.color_attachment && s.transfer_src) { println!("  check=att_color_fmt target={} slot={slot} dxgi={} vk={vk_f:?} sup={:?}", p.target, state.rt_formats[slot], p.format(vk_f)); }
            }
            if state.depth_format != 0 {
                let vk_f = if depth_family(state.depth_format) == Some(DepthFamily::D24S8) { if p.d24_s8_depth_attachment_supported { vk::Format::D24_UNORM_S8_UINT } else { vk::Format::D32_SFLOAT_S8_UINT } } else { dxgi_to_vk_format(DxgiFormat(pc_format(state.depth_format)), true) };
                if vk_f == vk::Format::UNDEFINED || !(vk_f == vk::Format::D24_UNORM_S8_UINT && p.d24_s8_depth_attachment_supported || p.format(vk_f).is_some_and(|s| s.depth_stencil_attachment && s.transfer_src)) { println!("  check=att_depth_fmt target={} dxgi={} vk={vk_f:?} sup={:?}", p.target, state.depth_format, p.format(vk_f)); }
            }
        }
    }
    let Some(&set) = sets.first() else { return };
    for m in &set.stages {
        let (r, st_i32) = (&m.requirements, role_proto(m.role) as i32);
        for b in view.bindings.iter().filter(|b| b.stage == st_i32 && is_buf(b) && b.dxgi_format != 0 && b.dxgi_format != DXGI_R32_TYPELESS) {
            let storage = match src_of(b) { Bsk::TableSrv => false, Bsk::TableUav => true, Bsk::ResourceHeap => b.writable_uav, _ => continue };
            match typed_buffer_vk_format(b.dxgi_format) {
                None => println!("  check=typed_buffer_no_vk_fmt {}", fmt_b(b)),
                Some(vk_f) => for p in profiles { if !p.format(vk_f).is_some_and(|s| s.uniform_texel && (!storage || s.storage_texel)) { println!("  check=typed_buffer_fmt_support target={} vk={vk_f:?} storage={storage} sup={:?} {}", p.target, p.format(vk_f), fmt_b(b)); } },
            }
        }
        let mut groups: BTreeMap<(i32, i32, u32, u32), Vec<&v1::BoundResourceInput>> = BTreeMap::new();
        for b in view.bindings.iter().filter(|b| b.stage == st_i32 && is_tex(b) && matches!(src_of(b), Bsk::TableSrv | Bsk::TableUav | Bsk::ResourceHeap)) {
            groups.entry((b.stage, b.source, b.root_slot, b.table_slot_offset)).or_default().push(b);
        }
        for subs in groups.values().filter(|subs| check_image_group(r, subs, sr.blobs, profiles, ReplayMode::Diff).is_err()) {
            let (first, is_heap) = (subs[0], src_of(subs[0]) == Bsk::ResourceHeap);
            let storage = if is_heap { first.writable_uav } else { src_of(first) == Bsk::TableUav };
            let (min_m, max_m) = (subs.iter().map(|b| b.mip_level).min().unwrap_or(0), subs.iter().map(|b| b.mip_level).max().unwrap_or(0));
            let fmt = replay_texture_format(first, storage, ReplayMode::Diff);
            let mut rs = Vec::new();
            if fmt.is_none() { rs.push(format!("replay_fmt=None(dxgi={},view={},storage={storage},blk={:?},vblk={:?},dfam={:?})", first.dxgi_format, first.view_dxgi_format, image_block(first.dxgi_format, storage, ReplayMode::Diff), image_block(first.view_dxgi_format, storage, ReplayMode::Diff), depth_family(first.dxgi_format))); }
            if subs.iter().any(|b| b.sample_count > 1) { rs.push(format!("sample_count={}", subs.iter().map(|b| b.sample_count).max().unwrap_or(0))); }
            if min_m != 0 { rs.push(format!("mip_level>0(min={min_m},max={max_m},view_mips={})", first.view_mip_count)); }
            let grid = first.view_mip_count.checked_mul(first.view_layer_count);
            if first.view_mip_count == 0 || first.view_layer_count == 0 || grid.is_none_or(|g| g > MAX_VIEW_SUBRESOURCES) || Some(subs.len() as u32) != grid { rs.push(format!("sub_count(len={},mips={},layers={})", subs.len(), first.view_mip_count, first.view_layer_count)); }
            if !is_heap {
                let (cls, kind, layers, sq) = (if storage { 2 } else { 1 }, Rk::try_from(first.resource_kind).ok(), first.view_layer_count, first.width == first.height);
                let ok_vt = r.reflected_images.iter().filter(|i| i.sampled == cls && !i.multisampled).any(|i| match kind {
                    Some(Rk::Texture1d) => i.dim == 0 && (i.arrayed || layers == 1),
                    Some(Rk::Texture2d) => (i.dim == 1 && (i.arrayed || layers == 1)) || (i.dim == 3 && sq && layers.is_multiple_of(6) && (i.arrayed || layers == 6)),
                    Some(Rk::Texture3d) => i.dim == 2 && !i.arrayed,
                    _ => false,
                });
                if !ok_vt { rs.push(format!("view_type_matches=false(kind={kind:?},layers={layers},sq={sq},cls={cls},reflected={:?})", r.reflected_images)); }
            }
            if let Some(f) = fmt {
                match image_block(f.layout, storage, ReplayMode::Diff) {
                    None => rs.push(format!("image_block=None(layout={},storage={storage})", f.layout)),
                    Some(blk) => {
                        for b in subs {
                            let row = u64::from(b.width.div_ceil(blk.dim)) * u64::from(blk.bytes);
                            let d = if b.resource_kind == Rk::Texture3d as i32 { b.depth_or_layers } else { 1 };
                            let packed = row.checked_mul(u64::from(b.height.div_ceil(blk.dim))).and_then(|v| v.checked_mul(u64::from(d)));
                            if u64::from(b.row_pitch) != row || Some(b.byte_len) != packed || !nonempty_blob(b, sr.blobs) { rs.push(format!("pitch_or_blob(mip={},pitch={}vs{},len={}vs{:?},blob={})", b.mip_level, b.row_pitch, row, b.byte_len, packed, nonempty_blob(b, sr.blobs))); break; }
                        }
                        let vk_f = dxgi_to_vk_format(DxgiFormat(pc_format(f.dxgi)), false);
                        let sampled = !storage || (!is_heap && u8::try_from(first.root_slot).ok().is_some_and(|sl| r.table_image_usages.get(&(sl, first.table_slot_offset)).is_some_and(|u| u.sampled)));
                        for p in profiles { if vk_f == vk::Format::UNDEFINED || !p.format(vk_f).is_some_and(|s| s.transfer_dst && (!storage || (s.storage && s.transfer_src)) && (!sampled || s.sampled)) { rs.push(format!("format_usage_support(target={},vk={vk_f:?},storage={storage},sampled={sampled},sup={:?})", p.target, p.format(vk_f))); } }
                    }
                }
            }
            println!("  check=image_group {} subs={} reasons=[{}]", fmt_b(first), subs.len(), rs.join("; "));
        }
    }
}

fn diag_dynamic_sampler(s: &v1::PipelineInputSample, sets: &[&TranslatedStageSet]) {
    if let Some(&set) = sets.first() {
        for m in &set.stages {
            let r = &m.requirements;
            let ud: Vec<_> = r.user_data.iter().filter(|u| matches!(u.root, RootType::SamplerHeap | RootType::Table)).map(|u| format!("{:?}@{},s={},dw={}", u.root, u.index, u.slot, u.dword)).collect();
            let s0: Vec<_> = r.set0_accesses.iter().filter(|a| a.binding == BIND_SAMPLER_HEAP).map(|a| format!("{:?}", a.slot)).collect();
            println!("  stage={:?} hash={:016x} uses_dyn_sampler={} ud={ud:?} set0_sampler={s0:?}", m.role, m.shader_hash, r.uses_dynamic_sampler_heap);
        }
    }
    for b in s.bindings.iter().filter(|b| src_of(b) == Bsk::TableSampler || b.resource_kind == Rk::Sampler as i32) {
        println!("  sampler_binding st={:?} src={:?} root={} tbl={} words={}", Ssk::try_from(b.stage).unwrap_or(Ssk::Unspecified), src_of(b), b.root_slot, b.table_slot_offset, b.sampler_words.len());
    }
}

fn diag_missing_binding(sr: &SampleRef<'_>, view: &v1::PipelineInputSample, sets: &[&TranslatedStageSet]) {
    let (s, clean) = (sr.sample, sr.sample.unsupported_bindings.is_empty() && !sr.sample.truncated_by_pass_cap);
    for b in view.bindings.iter().filter(|b| is_buf(b) && !nonempty_blob(b, sr.blobs)) { println!("  empty_buf_blob {} blob_len={:?}", fmt_b(b), sr.blobs.blob_len(&b.blob_sha256)); }
    if let Some(&set) = sets.first() {
        for m in &set.stages {
            let (r, st_i32) = (&m.requirements, role_proto(m.role) as i32);
            for rb in &r.root_bindings {
                let src = match rb.kind { RootDescKind::Cbv => Bsk::RootCbv, RootDescKind::Srv => Bsk::RootSrv, RootDescKind::Uav => Bsk::RootUav };
                let ms: Vec<_> = s.bindings.iter().filter(|b| b.stage == st_i32 && src_of(b) == src && b.root_slot == u32::from(rb.slot)).collect();
                if ms.is_empty() || !ms.iter().all(|b| nonempty_blob(b, sr.blobs)) { println!("  missing_root role={:?} src={src:?} root={} found={}", m.role, rb.slot, ms.len()); }
            }
            for (slot, k) in r.required_table_slots.union(&r.diff_heap_compat.multi_table_slots).copied() {
                let ms: Vec<_> = s.bindings.iter().filter(|b| b.stage == st_i32 && matches!(src_of(b), Bsk::TableCbv | Bsk::TableSrv | Bsk::TableUav) && b.root_slot == u32::from(slot) && b.table_slot_offset == k).collect();
                if ms.is_empty() {
                    let ro = r.diff_heap_compat.readonly_table_slots.contains(&(slot, k));
                    println!("  missing_table role={:?} root={slot} tbl={k} readonly={ro} clean_capture={clean} clean_capture_blocked_null={}", m.role, ro && !clean);
                } else if !ms.iter().all(|b| nonempty_blob(b, sr.blobs)) { println!("  empty_table_blob role={:?} root={slot} tbl={k} matches={}", m.role, ms.len()); }
            }
            println!("  stage={:?} req_tbl={:?} ro_tbl={:?} root_b={:?}", m.role, r.required_table_slots, r.diff_heap_compat.readonly_table_slots, r.root_bindings);
        }
    }
    for u in &s.unsupported_bindings { println!("  unsup st={:?} src={:?} root={} tbl={} reason={:?} detail={:?}", Ssk::try_from(u.stage).unwrap_or(Ssk::Unspecified), Bsk::try_from(u.source).unwrap_or(Bsk::Unspecified), u.root_slot, u.table_slot_offset, Ubr::try_from(u.reason).unwrap_or(Ubr::Unspecified), sr.cap.read.strings.resolve(u.detail_id).unwrap_or("")); }
}

fn diag_unsupported(sr: &SampleRef<'_>, sets: &[&TranslatedStageSet], gs: Option<&DecodedGraphicsState>) {
    for u in &sr.sample.unsupported_bindings {
        let (req, kind) = (unsupported_is_required_for_diff(u, sr.sample, sets, gs), Bsk::try_from(u.source).unwrap_or(Bsk::Unspecified));
        let reqs: Vec<_> = Ssk::try_from(u.stage).ok().and_then(StageRole::from_proto).map(|rl| sets.iter().filter_map(|s| s.stages.iter().find(|m| m.role == rl)).map(|m| &m.requirements).collect()).unwrap_or_default();
        let why = if !req { "not_required".into() } else {
            match kind {
                Bsk::TableCbv | Bsk::TableSrv | Bsk::TableUav | Bsk::TableUavCounter => if reqs.is_empty() { "no_stage_reqs".into() } else if let Ok(sl) = u8::try_from(u.root_slot) { format!("dyn_unsafe={},table_req={},every_entry={}", reqs.iter().any(|r| r.dynamic_heap_unsafe && !r.diff_heap_compat.diff_only_allowed), reqs.iter().any(|r| table_binding_is_required_for_mode(r, sl, u.table_slot_offset, ReplayMode::Diff)), reqs.iter().any(|r| r.required_table_slots.contains(&(sl, EVERY_ENTRY)))) } else { "root_slot_u8_overflow".into() },
                Bsk::ResourceHeap => format!("resource_heap(dyn={},sampler={},null_clamped={})", reqs.iter().any(|r| r.dynamic_heap_unsafe), reqs.iter().any(|r| r.uses_dynamic_sampler_heap), reqs.iter().any(|r| r.diff_heap_compat.null_clamped_heap_reads > 0)),
                other => format!("{other:?}_required"),
            }
        };
        println!("  unsup st={:?} src={kind:?} root={} tbl={} reason={:?} req={req} why={why} detail={:?}", Ssk::try_from(u.stage).unwrap_or(Ssk::Unspecified), u.root_slot, u.table_slot_offset, Ubr::try_from(u.reason).unwrap_or(Ubr::Unspecified), sr.cap.read.strings.resolve(u.detail_id).unwrap_or(""));
    }
}

fn pso_reject_reasons(state: &DecodedGraphicsState, s: &v1::PipelineInputSample, sets: &[&TranslatedStageSet]) -> Vec<String> {
    let mut out = Vec::new();
    if captured_input_assembly(state, s).is_none() { out.push(format!("topology(sample={},pso={})", s.topology, state.topology_type)); }
    if state.sample_count.max(1) != 1 { out.push(format!("pso_sample_count={}", state.sample_count)); }
    let Ok(att) = bound_attachments(s) else { out.push("bound_attachments_err".into()); return out; };
    for (&slot, b) in &att.render_targets {
        let pso = state.rt_formats[slot as usize];
        let ok = (dxgi_direct_view_compatible(b.dxgi_format, pso) || is_standin_for(pso, b.dxgi_format)) && attachment_view_format(b, ReplayMode::Diff).is_none_or(|v| v == pc_format(pso) || is_standin_for(pso, b.dxgi_format));
        if slot >= state.num_render_targets || pso == 0 || !ok { out.push(format!("rt{slot}(bound={}/{},pso={pso},nrt={})", b.dxgi_format, b.view_dxgi_format, state.num_render_targets)); }
    }
    let ps = stage_req(sets, StageRole::Pixel).map(|r| r.output_semantics.as_slice());
    for slot in 0..state.num_render_targets.min(8) {
        if !att.render_targets.contains_key(&slot) && (state.rt_formats[slot as usize] != 0 || ps.is_some_and(|p| p.iter().any(|o| o.kind == IO_KIND_TARGET && o.index == slot))) { out.push(format!("pso_rt{slot}_unbound(fmt={})", state.rt_formats[slot as usize])); }
    }
    match att.depth {
        Some(b) if !(is_dsv_format(state.depth_format) && depth_family(state.depth_format).is_some() && depth_family(state.depth_format) == depth_family(b.dxgi_format) && attachment_view_format(b, ReplayMode::Diff).is_none_or(|v| v == pc_format(state.depth_format))) => out.push(format!("dsv(bound={}/{},pso={})", b.dxgi_format, b.view_dxgi_format, state.depth_format)),
        None if state.depth_format != 0 || state.depth_stencil.depth_enable || state.depth_stencil.stencil_enable || ps.is_some_and(ps_writes_depth) => out.push(format!("dsv_unbound(dfmt={},de={},se={},ps_wd={})", state.depth_format, state.depth_stencil.depth_enable, state.depth_stencil.stencil_enable, ps.is_some_and(ps_writes_depth))),
        _ => {}
    }
    if let Some(vs) = stage_req(sets, StageRole::Vertex).map(|r| r.input_semantics.as_slice()) {
        for a in consumed_vertex_attributes(&state.input_layout, vs) { if !s.bindings.iter().any(|b| src_of(b) == Bsk::VertexBuffer && b.root_slot == a.input_slot) { out.push(format!("missing_vb={}", a.input_slot)); } }
    }
    out
}

fn diag_no_pso(sr: &SampleRef<'_>, sets: &[&TranslatedStageSet], pipelines: &PipelineCatalog) {
    let s = sr.sample;
    let vbs: Vec<_> = s.bindings.iter().filter(|b| src_of(b) == Bsk::VertexBuffer).map(|b| b.root_slot).collect();
    println!("  topology={} pso_hash={:#x} gfx_snap={} bound_vbs={vbs:?} vs_sem_len={:?}", s.topology, s.pso_state_hash, s.graphics_state.is_some(), stage_req(sets, StageRole::Vertex).map(|r| r.input_semantics.len()));
    for b in s.bindings.iter().filter(|b| matches!(src_of(b), Bsk::RenderTarget | Bsk::DepthTarget)) { println!("  bound_{:?} slot={} fmt={}/{} sc={} {}x{} mip={}", src_of(b), b.root_slot, b.dxgi_format, b.view_dxgi_format, b.sample_count, b.width, b.height, b.mip_level); }
    if let Some(snap) = s.graphics_state.as_ref() {
        let fsc = snap.rasterizer.as_ref().map(|r| r.forced_sample_count);
        let (de, se) = snap.depth_stencil.as_ref().map_or((false, false), |d| (d.depth_enable, d.stencil_enable));
        println!("  snap nrt={} rt_fmts={:?} dfmt={} sc={} forced_sc={fsc:?} de={de} se={se} topo={}", snap.num_render_targets, snap.rt_formats, snap.depth_format, snap.sample_count, snap.topology_type);
        if fsc.is_some_and(|v| v != 0) || snap.blend.is_none() || snap.rasterizer.is_none() || snap.depth_stencil.is_none() {
            println!("  reject=[decode_snapshot_failed(forced_sc={fsc:?})]");
        } else {
            let mut st = default_graphics_state();
            (st.topology_type, st.num_render_targets, st.depth_format, st.sample_count) = (snap.topology_type, snap.num_render_targets, pc_format(snap.depth_format), snap.sample_count.max(1));
            for (d, &f) in st.rt_formats.iter_mut().zip(&snap.rt_formats) { *d = pc_format(f); }
            (st.depth_stencil.depth_enable, st.depth_stencil.stencil_enable) = (de, se);
            st.input_layout = snap.input_layout.iter().map(|e| InputLayoutElement { semantic_name: e.semantic_name.clone(), semantic_index: e.semantic_index, dxgi_format: pc_format(e.dxgi_format), input_slot: e.input_slot, aligned_byte_offset: e.aligned_byte_offset, input_slot_class: e.input_slot_class, instance_data_step_rate: e.instance_data_step_rate }).collect();
            println!("  reject={:?}", pso_reject_reasons(&st, s, sets));
        }
    } else {
        let key: Vec<_> = sr.stage_hashes.iter().map(|&(r, h)| (role_catalog_idx(r), h)).collect();
        let recs = pipelines.lookup(&key);
        println!("  catalog_records={}", recs.len());
        for (i, rec) in recs.iter().take(6).enumerate() {
            match decode_pipeline_record(rec) {
                Err(e) => println!("  rec[{i}] decode_err={e}"),
                Ok(st) => println!("  rec[{i}] nrt={} rt={:?} dfmt={} sc={} de={} se={} topo={} reject={:?}", st.num_render_targets, &st.rt_formats[..(st.num_render_targets as usize).min(8)], st.depth_format, st.sample_count, st.depth_stencil.depth_enable, st.depth_stencil.stencil_enable, st.topology_type, pso_reject_reasons(&st, s, sets)),
            }
        }
    }
}

fn diag_dyn_state(sr: &SampleRef<'_>, kind: MissingDynamicStateKind, gs: Option<&DecodedGraphicsState>) {
    let s = sr.sample;
    let (dbt, de, dfmt) = if let Some(snap) = s.graphics_state.as_ref() {
        let (dbt, de) = snap.depth_stencil.as_ref().map_or((false, false), |d| (d.depth_bounds_test_enable, d.depth_enable));
        (dbt, de, snap.depth_format)
    } else if let Some(g) = gs { (g.depth_stencil.depth_bounds_test_enable, g.depth_stencil.depth_enable, g.depth_format) } else { (false, false, 0) };
    println!("  kind={kind:?} depth_bounds_test_enable={dbt} depth_enable={de} depth_format={dfmt} blend_constants={:?} stencil_ref={}", s.blend_constants, s.stencil_ref);
}

fn diag_user_data(s: &v1::PipelineInputSample, sets: &[&TranslatedStageSet]) {
    let Some(&set) = sets.first() else { return };
    for m in &set.stages {
        let r = &m.requirements;
        if check_user_data_for_mode(m.role, r, s, ReplayMode::Diff).is_err() {
            let snaps: Vec<_> = s.stages.iter().filter(|st| st.stage == role_proto(m.role) as i32).collect();
            if snaps.len() != 1 { println!("  stage={:?} snapshot_count={}", m.role, snaps.len()); continue; }
            let snap = snaps[0];
            let cap = (if m.role == StageRole::Compute { INLINE_USER_DATA_CS } else { INLINE_USER_DATA_GFX }) as usize;
            println!("  stage={:?} snap_len={} req_dwords={} inline_dwords={} expected_inline={}", m.role, snap.user_data.len(), r.user_data_dwords, snap.inline_dwords, snap.user_data.len().min(cap));
            let mut listed = BTreeSet::new();
            for u in &r.user_data {
                listed.insert(u.index as usize);
                let tag = match u.root {
                    RootType::Constants => Some(NATIVE_LAYOUT_CONSTANTS),
                    RootType::Table => Some(NATIVE_LAYOUT_TABLE),
                    RootType::Other(USER_VIEW_BIAS) => { println!("    bad_ud root=USER_VIEW_BIAS idx={} slot={} dw={}", u.index, u.slot, u.dword); None }
                    RootType::Other(USER_QUAD_MASK) if !(m.role == StageRole::Pixel && s.quad_bits <= 0xf) => { println!("    bad_ud root=USER_QUAD_MASK idx={} quad_bits={:#x}", u.index, s.quad_bits); None }
                    RootType::Other(USER_GROUP_BASE) if m.role != StageRole::Compute => { println!("    bad_ud root=USER_GROUP_BASE idx={} role={:?}", u.index, m.role); None }
                    RootType::Other(k) if (k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1) && !u.dword.is_multiple_of(8) => { println!("    bad_ud root=USER_VIEW_ADDRESS({k:#x}) idx={} slot={} dw={}", u.index, u.slot, u.dword); None }
                    _ => None,
                };
                if u.index as usize >= snap.user_data.len() { println!("    oob_ud root={:?} idx={} slot={} dw={}", u.root, u.index, u.slot, u.dword); }
                else if let Some(t) = tag && r.native_layout_indices.get(&(t, u.slot, u.dword)) != Some(&u.index) { println!("    layout_mismatch root={:?} idx={} slot={} dw={} native={:?}", u.root, u.index, u.slot, u.dword, r.native_layout_indices.get(&(t, u.slot, u.dword))); }
            }
            let nz: Vec<_> = snap.user_data.iter().copied().enumerate().filter(|(i, v)| !listed.contains(i) && *v != 0).collect();
            if !nz.is_empty() { println!("    nonzero_unlisted={nz:?}"); }
        }
        if m.role == StageRole::Compute && matches!(s.dispatch_args.len(), 7 | 9) {
            let (dw, bda) = if s.dispatch_args.len() == 7 { (s.dispatch_args[5], s.dispatch_args[6]) } else { (s.dispatch_args[7], s.dispatch_args[8]) };
            let decl = r.user_data.iter().any(|u| u.root == RootType::Other(USER_GROUP_BASE) && u.index == dw);
            println!("  group_base dw={dw} sample_bda={bda} translator_bda={} declared={decl}", r.uses_bda_user_data);
        }
    }
}

fn diag_missing_stride(s: &v1::PipelineInputSample, view: &v1::PipelineInputSample, sets: &[&TranslatedStageSet]) {
    let Some(&set) = sets.first() else { return };
    for m in &set.stages {
        let (r, st_i32) = (&m.requirements, role_proto(m.role) as i32);
        let mut raw_or_struct = Vec::new();
        for b in view.bindings.iter().filter(|b| b.stage == st_i32 && is_buf(b) && matches!(src_of(b), Bsk::TableCbv | Bsk::TableSrv | Bsk::TableUav | Bsk::ResourceHeap)) {
            let (src, is_heap) = (src_of(b), src_of(b) == Bsk::ResourceHeap);
            if b.dxgi_format == 0 || b.dxgi_format == DXGI_R32_TYPELESS { raw_or_struct.push(format!("{src:?}({},{}) fmt={} len={}", b.root_slot, b.table_slot_offset, b.dxgi_format, b.byte_len)); }
            let declared = if is_heap { None } else {
                let Ok(sl) = u8::try_from(b.root_slot) else { continue };
                if !table_binding_is_required_for_mode(r, sl, b.table_slot_offset, ReplayMode::Diff) { continue; }
                r.structured_strides.get(&(sl, b.table_slot_offset)).copied()
            };
            if prove_buffer_shift(src, b.dxgi_format, b.byte_offset, b.byte_len, b.title_gpu_va, declared, r.uses_shifts_table, r.uses_strides_table && !is_heap, captured_buffer_shift(b, s, ReplayMode::Diff)) == Err(ExclusionReason::MissingBufferStride) {
                println!("  failing_buf role={:?} src={src:?} root={} tbl={} dxgi={} len={} shift={} uav={} declared={declared:?} uses_strides={} uses_shifts={} uses_globals={}", m.role, b.root_slot, b.table_slot_offset, b.dxgi_format, b.byte_len, b.buffer_shift, b.writable_uav, r.uses_strides_table, r.uses_shifts_table, r.uses_globals_table);
            }
        }
        println!("  stage={:?} structured_strides={:?} raw_or_struct_bufs={raw_or_struct:?}", m.role, r.structured_strides);
    }
}

fn diag_other(reason: ExclusionReason, id: &CaseId, sr: &SampleRef<'_>, view: &v1::PipelineInputSample, sets: &[&TranslatedStageSet], translated: &BTreeMap<(CaseId, TargetId), TranslationOutcome>, gs: Option<&DecodedGraphicsState>) {
    match reason {
        ExclusionReason::ShaderTranslationUnsupported => for t in REQUIRED_TARGETS {
            if let Some(o @ (TranslationOutcome::Unsupported(_) | TranslationOutcome::HardFailure(_))) = translated.get(&(id.clone(), t)) { println!("  {t}: {o:?}"); }
        },
        ExclusionReason::DynamicOrDirectHeapAccess => {
            let (clean, layout) = (sample_has_clean_resource_heap(sr.sample, ReplayMode::Diff), sample_heap_layout(sr.sample, ReplayMode::Diff));
            println!("  clean_heap={clean} layout={layout:?}");
            if let (Some(&set), Ok(l)) = (sets.first(), layout) {
                for m in &set.stages {
                    let r = &m.requirements;
                    let bad: Vec<_> = r.proven_set0_slots.iter().copied().filter(|&(b, sl)| slot_allowed_for_heap(b, sl, r, ReplayMode::Diff, l, clean).is_err()).collect();
                    println!("  stage={:?} dyn_unsafe={} diff_ok={} bad_slots={bad:?}", m.role, r.dynamic_heap_unsafe, r.diff_heap_compat.diff_only_allowed);
                }
            }
        }
        ExclusionReason::TruncatedByPassCap => diag_unsupported(sr, sets, gs),
        _ => println!("  view_bindings={} dispatch_args={:?}", view.bindings.len(), sr.sample.dispatch_args),
    }
}

#[cfg(test)]
#[path = "diagnose_tests.rs"]
mod tests;
