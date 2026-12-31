use crate::gpu::records_host::memory::OPEN_END_BYTES;

use super::super::records::ground::OnGround;
use super::final_set::{OnSet, Views, refuse_windows};
use super::game_set::{Binding, GameSet, Shown, TexelRange};
use super::*;

/// The descriptors of a case, as its pipeline wants them.
enum Bound<'d> {
    Sets(Vec<vk::DescriptorSet>),
    Game(GameSet),
    Engine(OnSet<'d>),
}

/// A plan's uploaded inputs, descriptors and attachments, ready to record its work any number of times.
pub(super) struct PlanRun<'r, 'd> {
    pub(super) dev: &'d TargetDevice,
    pub(super) plan: &'r ReplayPlan,
    pub(super) bundle: &'r PipelineBundle<'d>,
    pub(super) graphics: bool,
    pub(super) globals_va: u64,
    pub(super) slice_vas: Vec<u64>,
    pub(super) stage0_root: u64,
    pub(super) buffer_ranges: Vec<(u64, u64)>,
    pub(super) base_push: [u8; 128],
    pub(super) bufs: Vec<HostBuf>,
    pub(super) textures: Vec<DevImage>,
    pub(super) staging_regions: Vec<(HostBuf, TextureLayout)>,
    pub(super) colors: Vec<Option<AttachmentRun>>,
    pub(super) depth: Option<AttachmentRun>,
    pub(super) render_extent: Option<(u32, u32, u32)>,
    pub(super) outputs: Vec<OutputCopy>,
    pub(super) baselines: Vec<(usize, HostBuf, usize, bool, usize)>,
    pub(super) storage_copies: Vec<(HostBuf, usize)>,
    bound: Bound<'d>,
    pub(super) loop_report: HostBuf,
    /// How often a draw is issued inside its render pass.
    pub(super) times: u32,
    pub(super) faults: HostBuf,
    /// Set for a case under the records interface: its push data, in place of `base_push`.
    pub(super) records: Option<OnGround<'d>>,
}

fn patch_inline_view_addrs(plan: &ReplayPlan, buffer_ranges: &[(u64, u64)], pc: &mut [u8; 128]) -> Result<(), String> {
    for p in &plan.view_address_patches {
        let cap = super::super::abi::inline_cap(p.role);
        if p.dword_index >= cap {
            continue;
        }
        let va = resolve_view_patch_va(p, buffer_ranges)?;
        let word = if p.hi { (va >> 32) as u32 } else { va as u32 };
        let at = (super::super::abi::inline_ud_offset(p.role) + 4 * p.dword_index) as usize;
        pc[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    Ok(())
}

impl<'r, 'd> PlanRun<'r, 'd> {
    pub(super) fn prepare(scope: &mut Scope<'d>, plan: &'r ReplayPlan, bundle: &'r PipelineBundle<'d>) -> Result<Self, String> {
        let dev = scope.dev;
        dev.usable()?;
        let d = scope.d();
        let graphics = bundle.bind_point == vk::PipelineBindPoint::GRAPHICS;
        let view_array_len = plan.heap_layout.view_array_len();
        let n = view_array_len as usize;
        if plan.shifts.len() != n || plan.strides.len() != n {
            return Err(format!("shifts/strides have {}/{} entries, expected {n}", plan.shifts.len(), plan.strides.len()));
        }
        validate_set0_slots_for_layout(&plan.set0_slots, plan.heap_layout)?;
        super::super::abi::check_table_words(&plan.table_words)?;
        let core_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let globals = scope.buffer(u64::from(GLOBAL_BUFFERS_SIZE), core_usage)?;
        let table_bytes = words(&plan.table_words);
        let tables = scope.buffer(table_bytes.len() as u64, core_usage)?;
        tables.write(0, &table_bytes)?;
        let shifts = scope.buffer(4 * n as u64, core_usage)?;
        shifts.write(0, &words(&plan.shifts))?;
        let strides = scope.buffer(4 * n as u64, core_usage)?;
        strides.write(0, &words(&plan.strides))?;
        let faults = scope.buffer(REPLAY_FAULTS_BYTES, core_usage)?;
        let zero = scope.buffer(REPLAY_ZERO_BYTES, core_usage)?;
        let sink = scope.buffer(REPLAY_SINK_BYTES, core_usage)?;
        let loop_report = scope.report_buffer(core_usage)?;

        let mut bufs = Vec::with_capacity(plan.buffers.len());
        for (i, b) in plan.buffers.iter().enumerate() {
            if b.bytes.is_empty() {
                return Err(format!("buffer {} is empty", b.key));
            }
            let open_end = plan.records.as_ref().is_some_and(|r| r.open_ended.contains(&i));
            let hb = scope.buffer(b.bytes.len() as u64 + if open_end { OPEN_END_BYTES } else { 0 }, buffer_usage(b.usage_flags)?)?;
            hb.write(0, &b.bytes)?;
            bufs.push(hb);
        }
        let buffer_ranges: Vec<(u64, u64)> = bufs.iter().zip(&plan.buffers).map(|(h, p)| (h.va, p.bytes.len() as u64)).collect();

        let records = plan.records.as_ref().map(|form| OnGround::new(dev, form, &buffer_ranges, sink.va, (faults.va, REPLAY_FAULTS_BYTES as u32))).transpose()?;

        let (root_offsets, root_len) = root_table_layout(&plan.root_tables);
        let roots = scope.buffer(root_len, core_usage)?;
        for (rt, &off) in plan.root_tables.iter().zip(&root_offsets) {
            let mut rt_patched;
            let rt_ref = if plan.view_address_patches.iter().any(|p| p.role == rt.stage) && rt.spilled_user_data.is_some() {
                rt_patched = rt.clone();
                if let Some(words) = rt_patched.spilled_user_data.as_mut() {
                    for p in plan.view_address_patches.iter().filter(|p| p.role == rt.stage) {
                        let va = resolve_view_patch_va(p, &buffer_ranges)?;
                        let word = if p.hi { (va >> 32) as u32 } else { va as u32 };
                        if let Some(slot) = words.get_mut(p.dword_index as usize) {
                            *slot = word;
                        }
                    }
                }
                &rt_patched
            } else {
                rt
            };
            roots.write(off, &encode_root_table(rt_ref, roots.va + off, &buffer_ranges, zero.va)?)?;
        }
        let slice_vas: Vec<u64> = root_offsets.iter().map(|off| roots.va + off).collect();
        let mut g = vec![0u8; GLOBAL_BUFFERS_SIZE as usize];
        let len32 = |x: u64| u32::try_from(x).map_err(|_| format!("{x}-byte global buffer exceeds u32"));
        put_bda(&mut g, u64::from(GLOBAL_OFF_TABLES), tables.va, len32(table_bytes.len() as u64)?);
        put_bda(&mut g, u64::from(GLOBAL_OFF_SHIFTS), shifts.va, len32(4 * n as u64)?);
        put_bda(&mut g, u64::from(GLOBAL_OFF_MEMORY), zero.va, 0);
        put_bda(&mut g, u64::from(GLOBAL_OFF_STRIDES), strides.va, len32(4 * n as u64)?);
        put_bda(&mut g, u64::from(GLOBAL_OFF_RT_COUNTS), zero.va, 0);
        put_bda(&mut g, u64::from(GLOBAL_OFF_FAULTS), faults.va, len32(REPLAY_FAULTS_BYTES)?);
        put_bda(&mut g, u64::from(GLOBAL_OFF_POOL), zero.va, 0);
        g[GLOBAL_OFF_ZERO_VA as usize..GLOBAL_OFF_ZERO_VA as usize + 8].copy_from_slice(&zero.va.to_le_bytes());
        g[GLOBAL_OFF_SINK_VA as usize..GLOBAL_OFF_SINK_VA as usize + 8].copy_from_slice(&sink.va.to_le_bytes());
        globals.write(0, &g)?;

        let base_roots = base_root_tables(plan)?;
        for s in &plan.stages {
            let needs = s.requirements.uses_root_table || s.requirements.uses_bda_user_data;
            if needs && !base_roots.contains_key(&s.role) && !(s.role == StageRole::Compute && !split_slice_indices(&plan.dispatch).is_empty()) {
                return Err(format!("{:?} reads its root table but the plan builds none", s.role));
            }
        }
        let root_of = |role: StageRole| base_roots.get(&role).map_or(zero.va, |&i| slice_vas[i]);
        let stage0_root = if graphics {
            root_of(if plan.stage_combo.roles().contains(&StageRole::Mesh) { StageRole::Mesh } else { StageRole::Vertex })
        } else {
            root_of(StageRole::Compute)
        };
        let ps_root = root_of(StageRole::Pixel);
        let mut base_push = patch_push_constants(&plan.base_push_constants, graphics, globals.va, stage0_root, ps_root)?;
        patch_inline_view_addrs(plan, &buffer_ranges, &mut base_push)?;

        let mut sampled_tex = BTreeSet::new();
        let mut storage_tex = BTreeSet::new();
        let mut sampled_views = BTreeSet::new();
        let mut storage_views = BTreeSet::new();
        for s in &plan.set0_slots {
            sampled_tex.extend(s.sampled_tex_idx);
            storage_tex.extend(s.storage_tex_idx);
            if let Some(vi) = s.sampled_view_idx {
                let v = plan
                    .image_views
                    .get(vi)
                    .ok_or_else(|| format!("slot {} names missing sampled image view {vi}", s.slot))?;
                sampled_tex.insert(v.tex_idx);
                sampled_views.insert(vi);
            }
            if let Some(vi) = s.storage_view_idx {
                let v = plan
                    .image_views
                    .get(vi)
                    .ok_or_else(|| format!("slot {} names missing storage image view {vi}", s.slot))?;
                storage_tex.insert(v.tex_idx);
                storage_views.insert(vi);
            }
        }
        let mut textures = Vec::new();
        let mut staging_regions = Vec::new();
        for (i, t) in plan.textures.iter().enumerate() {
            let format = vk::Format::from_raw(t.vk_format_raw);
            let (view_type, image_type, mut flags) = texture_view_type(t)?;
            let layout = texture_layout(t)?;
            let storage = t.writable_uav || storage_tex.contains(&i);
            let sampled = sampled_tex.contains(&i) || !storage;
            let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
            let mut want = vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC;
            if sampled {
                usage |= vk::ImageUsageFlags::SAMPLED;
                want |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
            }
            if storage {
                usage |= vk::ImageUsageFlags::STORAGE;
                want |= vk::FormatFeatureFlags::STORAGE_IMAGE;
            }
            let mut vk_view_formats = Vec::new();
            if !t.mutable_view_formats.is_empty() {
                flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
                vk_view_formats.push(format);
                for &raw in &t.mutable_view_formats {
                    let vf = vk::Format::from_raw(raw);
                    if !vk_view_formats.contains(&vf) {
                        vk_view_formats.push(vf);
                    }
                }
                format_has(dev, format, vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC, false)
                    .map_err(|e| format!("texture {}: {e}", t.key))?;
                let any_has = |feat: vk::FormatFeatureFlags| {
                    vk_view_formats.iter().any(|&vf| dev.format_properties(vf).optimal_tiling_features.contains(feat))
                };
                if sampled && !any_has(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                    return Err(format!("texture {}: no view format in {vk_view_formats:?} supports SAMPLED_IMAGE", t.key));
                }
                if storage && !any_has(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                    return Err(format!("texture {}: no view format in {vk_view_formats:?} supports STORAGE_IMAGE", t.key));
                }
            } else {
                format_has(dev, format, want, false).map_err(|e| format!("texture {}: {e}", t.key))?;
            }
            let image = scope.image(&ImageSpec {
                flags,
                image_type,
                view_type,
                format,
                view_formats: &vk_view_formats,
                extent: vk::Extent3D { width: t.base_width, height: t.base_height, depth: t.base_depth.max(1) },
                mips: t.mip_levels,
                layers: t.array_layers,
                usage,
            })?;
            let staging = scope.buffer(layout.total, vk::BufferUsageFlags::TRANSFER_SRC)?;
            for (s, &(at, _)) in t.subresources.iter().zip(&layout.ranges) {
                if t.d24_unorm_to_f32 {
                    let unpacked = unpack_x8_d24_unorm_to_f32(&s.bytes)
                        .map_err(|e| format!("texture {} mip {} slice {}: {e}", t.key, s.mip_level, s.array_slice))?;
                    staging.write(at, &unpacked)?;
                } else {
                    staging.write(at, &s.bytes)?;
                }
            }
            staging_regions.push((staging, layout));
            textures.push(image);
        }
        let mut extra_views = Vec::with_capacity(plan.image_views.len());
        for (vi, v) in plan.image_views.iter().enumerate() {
            let parent = textures
                .get(v.tex_idx)
                .ok_or_else(|| format!("image view {vi} names missing texture {}", v.tex_idx))?;
            let view_type = vk::ImageViewType::from_raw(v.view_type_raw);
            let format = vk::Format::from_raw(v.vk_format_raw);
            let aspect_mask = vk::ImageAspectFlags::from_raw(v.aspect_mask);
            if aspect_mask.is_empty() {
                return Err(format!("image view {vi} has empty aspect mask"));
            }
            if v.level_count == 0
                || v.base_mip_level.checked_add(v.level_count).is_none_or(|end| end > parent.mips)
            {
                return Err(format!(
                    "image view {vi} mip range {}..+{} outside texture {} ({} mips)",
                    v.base_mip_level, v.level_count, v.tex_idx, parent.mips
                ));
            }
            if v.layer_count == 0
                || v.base_array_layer.checked_add(v.layer_count).is_none_or(|end| end > parent.layers)
            {
                return Err(format!(
                    "image view {vi} layer range {}..+{} outside texture {} ({} layers)",
                    v.base_array_layer, v.layer_count, v.tex_idx, parent.layers
                ));
            }
            let features = dev.format_properties(format).optimal_tiling_features;
            if sampled_views.contains(&vi) && !features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                return Err(format!("{}: sampled image view {vi} format {format:?} lacks SAMPLED_IMAGE", dev.label()));
            }
            if storage_views.contains(&vi) && !features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                return Err(format!("{}: storage image view {vi} format {format:?} lacks STORAGE_IMAGE", dev.label()));
            }
            let view_usage = restrict_image_view_usage(parent.usage, features);
            if view_usage.is_empty() {
                return Err(format!(
                    "{}: image view {vi} format {format:?} supports none of parent usage {:?}",
                    dev.label(),
                    parent.usage
                ));
            }
            let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(view_usage);
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspect_mask)
                .base_mip_level(v.base_mip_level)
                .level_count(v.level_count)
                .base_array_layer(v.base_array_layer)
                .layer_count(v.layer_count);
            let mut view_info = vk::ImageViewCreateInfo::default()
                .image(parent.image)
                .view_type(view_type)
                .format(format)
                .components(v.components())
                .subresource_range(range);
            if view_usage != parent.usage {
                view_info = view_info.push_next(&mut usage_info);
            }
            let view = unsafe { d.create_image_view(&view_info, None) }
                .map_err(|e| format!("create image view {vi} ({v:?}): {e:?}"))?;
            scope.owned.image_views.push(view);
            extra_views.push(view);
        }

        let mut colors: Vec<Option<AttachmentRun>> = Vec::new();
        let mut depth: Option<AttachmentRun> = None;
        let mut attachment_extent: Option<(u32, u32, u32)> = None;
        let mut make_att = |scope: &mut Scope<'_>, a: &AttachmentPlan| -> Result<AttachmentRun, String> {
            let format = attachment_format(a);
            if a.width == 0 || a.height == 0 || a.layers == 0 {
                return Err(format!("attachment {} is {}x{}x{}", a.key, a.width, a.height, a.layers));
            }
            match attachment_extent {
                None => attachment_extent = Some((a.width, a.height, a.layers)),
                Some(e) if e != (a.width, a.height, a.layers) => {
                    return Err(format!("attachment {} extent {}x{}x{} differs from {e:?}", a.key, a.width, a.height, a.layers));
                }
                Some(_) => {}
            }
            let (usage, feature) = if a.is_depth {
                (vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            } else {
                (vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            };
            format_has(dev, format, feature | vk::FormatFeatureFlags::TRANSFER_SRC, false).map_err(|e| format!("attachment {}: {e}", a.key))?;
            let image = scope.image(&ImageSpec {
                flags: vk::ImageCreateFlags::empty(),
                image_type: vk::ImageType::TYPE_2D,
                view_type: if a.layers == 1 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY },
                format,
                view_formats: &[],
                extent: vk::Extent3D { width: a.width, height: a.height, depth: 1 },
                mips: 1,
                layers: a.layers,
                usage: usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            })?;
            Ok(AttachmentRun { plan: a.clone(), image, aspects: attachment_copy_aspects(format)? })
        };
        if graphics {
            for a in &plan.color_attachments {
                colors.push(match a {
                    Some(a) => Some(make_att(scope, a)?),
                    None => None,
                });
            }
            if let Some(a) = &plan.depth_attachment {
                depth = Some(make_att(scope, a)?);
            }
        } else if plan.color_attachments.iter().any(Option::is_some) || plan.depth_attachment.is_some() {
            return Err("compute plan carries attachments".into());
        }
        let render_extent = match (graphics, attachment_extent) {
            (false, _) => None,
            (true, Some((w, h, layers))) => {
                let [vw, vh] = plan.viewport_extent.ok_or("graphics plan has no viewport extent")?;
                if vw > w || vh > h {
                    return Err(format!("viewport {vw}x{vh} exceeds attachments {w}x{h}"));
                }
                Some((w, h, layers))
            }
            (true, None) => {
                let [vw, vh] = plan.viewport_extent.ok_or("graphics plan has no viewport extent")?;
                Some((vw, vh, 1))
            }
        };

        let mut outputs = Vec::new();
        let mut baselines = Vec::new();
        let mut storage_copies = Vec::new();
        for spec in &plan.observable_outputs {
            match spec.kind {
                ObservableOutputKind::Buffer { buf_idx } => {
                    let b = plan.buffers.get(buf_idx).ok_or_else(|| format!("output {} names missing buffer {buf_idx}", spec.key))?;
                    outputs.push(OutputCopy {
                        key: spec.key.clone(),
                        class: OutputClass::Buffer,
                        format: vk::Format::UNDEFINED,
                        aspect: vk::ImageAspectFlags::empty(),
                        buf: bufs[buf_idx],
                        ranges: vec![(0, b.bytes.len() as u64)],
                        baseline: Some(b.bytes.clone()),
                        d24: false,
                    });
                }
                ObservableOutputKind::StorageImage { tex_idx } => {
                    let t = plan.textures.get(tex_idx).ok_or_else(|| format!("output {} names missing texture {tex_idx}", spec.key))?;
                    if !t.writable_uav {
                        return Err(format!("output {} reads back read-only texture {}", spec.key, t.key));
                    }
                    let layout = &staging_regions[tex_idx].1;
                    let rb = scope.buffer(layout.total, vk::BufferUsageFlags::TRANSFER_DST)?;
                    storage_copies.push((rb, tex_idx));
                    outputs.push(OutputCopy {
                        key: spec.key.clone(),
                        class: OutputClass::StorageImage,
                        format: vk::Format::from_raw(t.vk_format_raw),
                        aspect: vk::ImageAspectFlags::COLOR,
                        buf: rb,
                        ranges: layout.ranges.clone(),
                        baseline: Some(t.subresources.iter().flat_map(|s| s.bytes.iter().copied()).collect()),
                        d24: false,
                    });
                }
                ObservableOutputKind::ColorAttachment { att_idx } | ObservableOutputKind::DepthAttachment { att_idx } => {
                    let is_depth = matches!(spec.kind, ObservableOutputKind::DepthAttachment { .. });
                    let att = if is_depth {
                        depth.as_ref()
                    } else {
                        colors.get(att_idx).and_then(Option::as_ref)
                    }
                    .ok_or_else(|| format!("output {} names a missing attachment {att_idx}", spec.key))?;
                    let regions = attachment_regions(att);
                    let total = regions.last().map_or(16, |(r, len)| r.buffer_offset + len);
                    for (j, ((r, len), c)) in regions.iter().zip(&att.aspects).enumerate() {
                        let key = if c.aspect == vk::ImageAspectFlags::STENCIL { format!("{}.stencil", spec.key) } else { spec.key.clone() };
                        let final_rb = scope.buffer(total, vk::BufferUsageFlags::TRANSFER_DST)?;
                        let base_rb = scope.buffer(total, vk::BufferUsageFlags::TRANSFER_DST)?;
                        let d24 = c.aspect == vk::ImageAspectFlags::DEPTH && att.image.format == vk::Format::D24_UNORM_S8_UINT;
                        let class = if is_depth { OutputClass::DepthAttachment } else { OutputClass::ColorAttachment };
                        outputs.push(OutputCopy {
                            key,
                            class,
                            format: att.image.format,
                            aspect: c.aspect,
                            buf: final_rb,
                            ranges: vec![(r.buffer_offset, *len)],
                            baseline: None,
                            d24,
                        });
                        baselines.push((outputs.len() - 1, base_rb, j, is_depth, att_idx));
                    }
                }
            }
        }
        if outputs.is_empty() {
            return Err("plan has no observable outputs".into());
        }

        let null_image = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::GENERAL };
        let mut sampled = vec![null_image; n];
        let mut storage_img = vec![null_image; n];
        let mut storage_buf = vec![vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE }; n];
        let mut uniform_texel = vec![vk::BufferView::null(); n];
        let mut storage_texel = vec![vk::BufferView::null(); n];
        let (mut uniform_ranges, mut storage_ranges) = (vec![None; n], vec![None; n]);
        storage_buf[plan.heap_layout.loop_report_slot() as usize] =
            set0_ssbo_descriptor_info(loop_report.buffer, 0, REPLAY_REPORT_BYTES, dev.limits.max_storage_buffer_range);
        let texel_view = |scope: &mut Scope<'_>, v: &TexelViewSpec, bit: u32, feature: vk::FormatFeatureFlags| -> Result<(vk::BufferView, TexelRange), String> {
            let b = plan.buffers.get(v.buf_idx).ok_or_else(|| format!("texel view names missing buffer {}", v.buf_idx))?;
            if b.usage_flags & bit == 0 {
                return Err(format!("texel view over buffer {} without usage bit {bit:#x}", b.key));
            }
            let end = v.byte_offset.checked_add(v.byte_len).ok_or("texel view range overflow")?;
            if v.byte_len == 0 || end > b.bytes.len() as u64 {
                return Err(format!("texel view [{}, {end}) outside buffer {} ({} bytes)", v.byte_offset, b.key, b.bytes.len()));
            }
            let format = vk::Format::from_raw(v.vk_format_raw);
            format_has(dev, format, feature, true)?;
            check_texel_elements(v.byte_len, vesuvite_gpu_vk::resource::vk_format_texel_block_size(format), dev.limits.max_texel_buffer_elements)?;
            // Where and how much the engine's own function says; a start the card cannot keep is refused, as there.
            let block = vesuvite_gpu_vk::resource::vk_format_texel_block_size(format);
            let at = vesuvite_gpu_vk::resource::texel_view_range(v.byte_offset, v.byte_len, b.bytes.len() as u64, dev.texel_starts.step(block), block, 0).map_err(|e| format!("{format:?} view of buffer {}: {e}", b.key))?;
            let (offset, range) = (at.offset, at.range);
            let info = vk::BufferViewCreateInfo::default().buffer(bufs[v.buf_idx].buffer).format(format).offset(offset).range(range);
            let view = unsafe { scope.d().create_buffer_view(&info, None) }.map_err(|e| format!("buffer view {v:?}: {e:?}"))?;
            scope.owned.buffer_views.push(view);
            Ok((view, TexelRange { at: bufs[v.buf_idx].va + offset, len: range, format }))
        };
        for s in &plan.set0_slots {
            let slot = s.slot as usize;
            if let Some(slice) = s.storage_buf_slice() {
                let b = plan
                    .buffers
                    .get(slice.buf_idx)
                    .ok_or_else(|| format!("slot {slot} names missing buffer {}", slice.buf_idx))?;
                let buf_len = b.bytes.len() as u64;
                let byte_len = if slice.byte_len == 0 && slice.byte_offset == 0 {
                    buf_len
                } else {
                    slice.byte_len
                };
                let end = slice
                    .byte_offset
                    .checked_add(byte_len)
                    .ok_or_else(|| format!("slot {slot} storage slice offset overflow"))?;
                if end > buf_len {
                    return Err(format!(
                        "slot {slot} storage slice [{}, {end}) outside buffer {} ({buf_len} bytes)",
                        slice.byte_offset, b.key
                    ));
                }
                check_storage_range(byte_len, dev.limits.max_storage_buffer_range)?;
                storage_buf[slot] = set0_ssbo_descriptor_info(
                    bufs[slice.buf_idx].buffer,
                    slice.byte_offset,
                    byte_len,
                    dev.limits.max_storage_buffer_range,
                );
            }
            if let Some(v) = &s.uniform_texel_view {
                let (view, range) = texel_view(scope, v, BUF_USAGE_UNIFORM_TEXEL, vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER)?;
                (uniform_texel[slot], uniform_ranges[slot]) = (view, Some(range));
            }
            if let Some(v) = &s.storage_texel_view {
                let (view, range) = texel_view(scope, v, BUF_USAGE_STORAGE_TEXEL, vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER)?;
                (storage_texel[slot], storage_ranges[slot]) = (view, Some(range));
            }
            if let Some(vi) = s.sampled_view_idx {
                let view = *extra_views
                    .get(vi)
                    .ok_or_else(|| format!("slot {slot} names missing sampled image view {vi}"))?;
                sampled[slot] = vk::DescriptorImageInfo { image_view: view, ..null_image };
            } else if let Some(i) = s.sampled_tex_idx {
                let t = textures.get(i).ok_or_else(|| format!("slot {slot} names missing texture {i}"))?;
                format_has(dev, t.format, vk::FormatFeatureFlags::SAMPLED_IMAGE, false)
                    .map_err(|e| format!("slot {slot} texture {i}: {e}"))?;
                sampled[slot] = vk::DescriptorImageInfo { image_view: t.view, ..null_image };
            }
            if let Some(vi) = s.storage_view_idx {
                let view = *extra_views
                    .get(vi)
                    .ok_or_else(|| format!("slot {slot} names missing storage image view {vi}"))?;
                storage_img[slot] = vk::DescriptorImageInfo { image_view: view, ..null_image };
            } else if let Some(i) = s.storage_tex_idx {
                let t = textures.get(i).ok_or_else(|| format!("slot {slot} names missing texture {i}"))?;
                format_has(dev, t.format, vk::FormatFeatureFlags::STORAGE_IMAGE, false)
                    .map_err(|e| format!("slot {slot} texture {i}: {e}"))?;
                storage_img[slot] = vk::DescriptorImageInfo { image_view: t.view, ..null_image };
            }
        }
        let mut heap_samplers = Vec::with_capacity(plan.heap_samplers.len());
        for hs in &plan.heap_samplers {
            if hs.slot >= REPLAY_SAMPLER_HEAP_LEN {
                return Err(format!("ResourceHeap sampler slot {} exceeds REPLAY_SAMPLER_HEAP_LEN={REPLAY_SAMPLER_HEAP_LEN}", hs.slot));
            }
            let p = heap_sampler_params(&hs.words, dev.limits.max_sampler_lod_bias, dev.limits.max_sampler_anisotropy)?;
            heap_samplers.push((hs.slot, create_sampler(scope, &p)?));
        }
        let in_buffer = match bundle.binding {
            Binding::Engine => {
                let game = dev.game.as_ref().ok_or("the engine's binding belongs to its device")?;
                if game.form().plain_set { None } else { Some(game.set_in_buffer(dev)?) }
            }
            Binding::Game | Binding::Sets => None,
        };
        let bound = match bundle.binding {
            Binding::Engine if in_buffer.is_none() => {
                let views = Views { sampled: &sampled, storage: &storage_img, buffers: &storage_buf, uniform_texels: &uniform_texel, storage_texels: &storage_texel, samplers: &heap_samplers };
                Bound::Engine(OnSet::new(dev, plan, &views)?)
            }
            Binding::Engine | Binding::Game => {
                let known: Vec<(vk::Buffer, u64)> = bufs.iter().chain([&loop_report]).map(|b| (b.buffer, b.va)).collect();
                let buffers = storage_buf.iter().map(|info| match known.iter().find(|k| k.0 == info.buffer && k.0 != vk::Buffer::null()) {
                    Some(&(_, va)) => Ok((va + info.offset, info.range)),
                    None if info.buffer == vk::Buffer::null() => Ok((0, 0)),
                    None => Err("a storage view of a buffer without an address".to_owned()),
                });
                let shown = Shown {
                    sampled: &sampled,
                    storage: &storage_img,
                    buffers: buffers.collect::<Result<_, _>>()?,
                    uniform_texels: uniform_ranges,
                    storage_texels: storage_ranges,
                    samplers: heap_samplers,
                };
                Bound::Game(match in_buffer {
                    Some(set) => {
                        refuse_windows(plan)?;
                        let info = &bundle.made.as_ref().ok_or("the engine's binding goes with its programs")?.info;
                        GameSet::new(scope, set.layout, &set.arrays, [info.set1, info.set2].map(|s| s.is_some()), &shown)?
                    }
                    None => {
                        let samplers = [&bundle.stage0_samplers, &bundle.ps_samplers].map(|s| !s.is_empty());
                        GameSet::new(scope, bundle.set_layouts[0], &game_set::bindings(plan.records.is_some()), samplers, &shown)?
                    }
                })
            }
            Binding::Sets => {
                let mut pool_sizes: Vec<vk::DescriptorPoolSize> = SET0_ARRAY_BINDINGS
                    .iter()
                    .map(|&(_, ty)| vk::DescriptorPoolSize { ty, descriptor_count: view_array_len })
                    .collect();
                pool_sizes.push(vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: REPLAY_SAMPLER_HEAP_LEN + (bundle.stage0_samplers.len() + bundle.ps_samplers.len()) as u32,
                });
                let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(3).pool_sizes(&pool_sizes), None) }
                    .map_err(|e| format!("descriptor pool: {e:?}"))?;
                scope.owned.desc_pools.push(pool);
                let sets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&bundle.set_layouts)) }
                    .map_err(|e| format!("allocate descriptor sets: {e:?}"))?;
                let set0 = sets[0];
                let w = |binding: u32, ty: vk::DescriptorType| vk::WriteDescriptorSet::default().dst_set(set0).dst_binding(binding).descriptor_type(ty);
                let writes = [
                    w(BIND_SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE).image_info(&sampled),
                    w(BIND_STORAGE_IMAGE, vk::DescriptorType::STORAGE_IMAGE).image_info(&storage_img),
                    w(BIND_STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&storage_buf),
                    w(BIND_UNIFORM_TEXEL, vk::DescriptorType::UNIFORM_TEXEL_BUFFER).texel_buffer_view(&uniform_texel),
                    w(BIND_STORAGE_TEXEL, vk::DescriptorType::STORAGE_TEXEL_BUFFER).texel_buffer_view(&storage_texel),
                ];
                unsafe { d.update_descriptor_sets(&writes, &[]) };
                if !plan.heap_samplers.is_empty() {
                    let infos: Vec<_> = heap_samplers
                        .iter()
                        .map(|&(slot, sampler)| (slot, vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }))
                        .collect();
                    let sampler_writes: Vec<_> = infos
                        .iter()
                        .map(|(slot, info)| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(set0)
                                .dst_binding(BIND_SAMPLER_HEAP)
                                .dst_array_element(*slot)
                                .descriptor_type(vk::DescriptorType::SAMPLER)
                                .image_info(std::slice::from_ref(info))
                        })
                        .collect();
                    unsafe { d.update_descriptor_sets(&sampler_writes, &[]) };
                }
                for (set, samplers) in [(sets[1], &bundle.stage0_samplers), (sets[2], &bundle.ps_samplers)] {
                    let infos: Vec<_> = samplers
                        .iter()
                        .map(|&sampler| vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED })
                        .collect();
                    let writes: Vec<_> = infos
                        .iter()
                        .enumerate()
                        .map(|(i, info)| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(i as u32)
                                .descriptor_type(vk::DescriptorType::SAMPLER)
                                .image_info(std::slice::from_ref(info))
                        })
                        .collect();
                    unsafe { d.update_descriptor_sets(&writes, &[]) };
                }
                Bound::Sets(sets)
            }
        };
        validate_graphics_indirect_dispatch(plan, &dev.profile_for(plan.target))?;
        Ok(Self {
            dev,
            plan,
            bundle,
            graphics,
            globals_va: globals.va,
            slice_vas,
            stage0_root,
            buffer_ranges,
            base_push,
            bufs,
            textures,
            staging_regions,
            colors,
            depth,
            render_extent,
            outputs,
            baselines,
            storage_copies,
            bound,
            loop_report,
            times: 1,
            faults,
            records,
        })
    }

    pub(super) fn attachments(&self) -> impl Iterator<Item = &AttachmentRun> {
        self.colors.iter().flatten().chain(&self.depth)
    }

    fn indirect_buf(&self, idx: usize, need: u64) -> Result<HostBuf, String> {
        let b = self.plan.buffers.get(idx).ok_or_else(|| format!("indirect args name missing buffer {idx}"))?;
        if b.usage_flags & BUF_USAGE_INDIRECT == 0 {
            return Err(format!("indirect args buffer {} lacks BUF_USAGE_INDIRECT", b.key));
        }
        if (b.bytes.len() as u64) < need {
            return Err(format!("indirect args buffer {} holds {} bytes, needs {need}", b.key, b.bytes.len()));
        }
        Ok(self.bufs[idx])
    }

    fn part_push(&self, payload: SplitPartPayload) -> Result<[u8; 128], String> {
        let (words, root) = match payload {
            SplitPartPayload::PushConstants(pc) => (pc, self.stage0_root),
            SplitPartPayload::RootTableSlice(i) => (self.plan.base_push_constants, self.slice_vas[i]),
        };
        let mut pc = patch_push_constants(&words, false, self.globals_va, root, 0)?;
        patch_inline_view_addrs(self.plan, &self.buffer_ranges, &mut pc)?;
        Ok(pc)
    }

    /// Fills every texture from its staging buffer and readies the attachments.
    pub(super) fn record_upload(&self, cmd: vk::CommandBuffer) {
        let d = &self.dev.device;
        let host_to_all = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::HOST)
            .src_access_mask(vk::AccessFlags2::HOST_WRITE)
            .dst_stage_mask(ALL)
            .dst_access_mask(SHADER_RW)];
        let undefined = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        unsafe {
            let mut first: Vec<_> = self.textures
                .iter()
                .map(|t| image_barrier(t, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, undefined, TRANSFER_W))
                .collect();
            first.extend(self.attachments().map(|a| image_barrier(&a.image, vk::ImageLayout::UNDEFINED, attachment_layout(a), undefined, ATTACH)));
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host_to_all).image_memory_barriers(&first));
            for (t, (staging, layout)) in self.textures.iter().zip(&self.staging_regions) {
                d.cmd_copy_buffer_to_image(cmd, staging.buffer, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &layout.regions);
            }
            let to_general: Vec<_> = self.textures
                .iter()
                .map(|t| image_barrier(t, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL, TRANSFER_W, (ALL, SHADER_RW)))
                .collect();
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_general));
        }
    }

    /// Clears the attachments to the plan's clear values.
    pub(super) fn record_clear(&self, cmd: vk::CommandBuffer) {
        let d = &self.dev.device;
        unsafe {
            let (c, dz, sz) = rendering_attachments(&self.colors, self.depth.as_ref(), vk::AttachmentLoadOp::CLEAR);
            let mut ri = render_info(self.render_extent, &c);
            if let Some(dz) = &dz {
                ri = ri.depth_attachment(dz);
            }
            if let Some(sz) = &sz {
                ri = ri.stencil_attachment(sz);
            }
            d.cmd_begin_rendering(cmd, &ri);
            d.cmd_end_rendering(cmd);
        }
    }

    pub(super) fn record_bind(&self, cmd: vk::CommandBuffer) {
        let (d, bundle) = (&self.dev.device, self.bundle);
        unsafe {
            if bundle.made.is_none() {
                d.cmd_bind_pipeline(cmd, bundle.bind_point, bundle.pipeline);
            }
            if let Some(state) = &bundle.dynamic {
                state.record(self.dev, cmd);
            }
            match &self.bound {
                Bound::Engine(set) => engine_draw::record_bind(self.dev, cmd, bundle.made.as_ref().expect("the engine's binding goes with its programs"), Some(set.set())),
                Bound::Sets(sets) => d.cmd_bind_descriptor_sets(cmd, bundle.bind_point, bundle.layout, 0, sets, &[]),
                Bound::Game(set) => {
                    if let Some(made) = &bundle.made {
                        engine_draw::record_bind(self.dev, cmd, made, None);
                    }
                    set.record_bind(self.dev, cmd, bundle);
                }
            }
            match &self.records {
                Some(records) => records.push(d, cmd, bundle.layout),
                None => d.cmd_push_constants(cmd, bundle.layout, vk::ShaderStageFlags::ALL, 0, &self.base_push),
            }
        }
    }

    /// Every workgroup of a dispatch as one of its own, each finished before the next: whatever two of them write to one place then has one order.
    pub(super) fn record_groups_alone(&self, cmd: vk::CommandBuffer) -> Result<(), String> {
        for part in alone::whole_dispatches(self.plan)? {
            for group in alone::groups(part) {
                unsafe { self.dev.device.cmd_dispatch_base(cmd, group[0], group[1], group[2], 1, 1, 1) };
                bench_run::full_barrier(&self.dev.device, cmd);
            }
        }
        Ok(())
    }

    /// The plan's dispatches, or its render pass, with nothing around them.
    pub(super) fn record_work(&self, cmd: vk::CommandBuffer) -> Result<(), String> {
        let (dev, plan, bundle) = (self.dev, self.plan, self.bundle);
        let d = &dev.device;
        let profile = dev.profile_for(plan.target);
        let (profile_max_cs, profile_max_ms) = (profile.max_compute_work_group_count, profile.max_mesh_work_group_count);
        unsafe {
            match &plan.dispatch {
                ReplayDispatch::ComputeDirect { groups } => {
                    check_groups(*groups, profile_max_cs, "dispatch")?;
                    d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                }
                ReplayDispatch::ComputeSplit { parts } => {
                    if parts.is_empty() {
                        return Err("split dispatch has no parts".into());
                    }
                    for p in parts {
                        check_groups(p.groups, profile_max_cs, "split part")?;
                        d.cmd_push_constants(cmd, bundle.layout, vk::ShaderStageFlags::ALL, 0, &self.part_push(p.payload)?);
                        d.cmd_dispatch(cmd, p.groups[0], p.groups[1], p.groups[2]);
                    }
                }
                ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride, count } => {
                    if *count == 0 || (*count > 1 && *stride < 12) {
                        return Err(format!("indirect dispatch count {count} stride {stride}"));
                    }
                    let need = u64::from(count - 1) * u64::from(*stride) + 12;
                    let args = self.indirect_buf(*args_buf_idx, need)?;
                    for i in 0..*count {
                        d.cmd_dispatch_indirect(cmd, args.buffer, u64::from(i) * u64::from(*stride));
                    }
                }
                ReplayDispatch::ComputeIndirectSplit { precomputed_args_buf_idx, parts } => {
                    if parts.is_empty() {
                        return Err("indirect split has no parts".into());
                    }
                    let args = self.indirect_buf(*precomputed_args_buf_idx, 12 * parts.len() as u64)?;
                    for (i, p) in parts.iter().enumerate() {
                        d.cmd_push_constants(cmd, bundle.layout, vk::ShaderStageFlags::ALL, 0, &self.part_push(p.payload)?);
                        d.cmd_dispatch_indirect(cmd, args.buffer, 12 * i as u64);
                    }
                }
                ReplayDispatch::Draw { .. }
                | ReplayDispatch::DrawIndexed { .. }
                | ReplayDispatch::Mesh { .. }
                | ReplayDispatch::DrawIndirect { .. }
                | ReplayDispatch::DrawIndexedIndirect { .. }
                | ReplayDispatch::MeshIndirect { .. } => {
                    let (c, dz, sz) = rendering_attachments(&self.colors, self.depth.as_ref(), vk::AttachmentLoadOp::LOAD);
                    let mut ri = render_info(self.render_extent, &c);
                    if let Some(dz) = &dz {
                        ri = ri.depth_attachment(dz);
                    }
                    if let Some(sz) = &sz {
                        ri = ri.stencil_attachment(sz);
                    }
                    // Where the stride is left to the command buffer, as in every linked draw, it is said here.
                    let strides_here = bundle.made.is_some() || bundle.dynamic.is_some();
                    for (i, &(slot, idx, stride)) in plan.vertex_buffers.iter().enumerate() {
                        let b = plan.buffers.get(idx).ok_or_else(|| format!("vertex slot {slot} names missing buffer {idx}"))?;
                        if b.usage_flags & BUF_USAGE_VERTEX == 0 {
                            return Err(format!("vertex buffer {} lacks BUF_USAGE_VERTEX", b.key));
                        }
                        let off = plan.vertex_buffer_offsets.get(i).copied().unwrap_or(0);
                        if off > b.bytes.len() as u64 {
                            return Err(format!("vertex slot {slot} offset {off} exceeds {}-byte buffer {}", b.bytes.len(), b.key));
                        }
                        if strides_here {
                            d.cmd_bind_vertex_buffers2(cmd, slot, &[self.bufs[idx].buffer], &[off], None, Some(&[u64::from(stride)]));
                        } else {
                            d.cmd_bind_vertex_buffers(cmd, slot, &[self.bufs[idx].buffer], &[off]);
                        }
                    }
                    if let Some((idx, is_u32)) = plan.index_buffer {
                        let b = plan.buffers.get(idx).ok_or_else(|| format!("index buffer names missing buffer {idx}"))?;
                        if b.usage_flags & BUF_USAGE_INDEX == 0 {
                            return Err(format!("index buffer {} lacks BUF_USAGE_INDEX", b.key));
                        }
                        let off = plan.index_buffer_offset;
                        if off > b.bytes.len() as u64 {
                            return Err(format!("index buffer offset {off} exceeds {}-byte buffer {}", b.bytes.len(), b.key));
                        }
                        d.cmd_bind_index_buffer(cmd, self.bufs[idx].buffer, off, if is_u32 { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 });
                    }
                    d.cmd_begin_rendering(cmd, &ri);
                    for _ in 0..self.times {
                        match &plan.dispatch {
                            ReplayDispatch::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
                                d.cmd_draw(cmd, *vertex_count, *instance_count, *first_vertex, *first_instance);
                            }
                            ReplayDispatch::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
                                if plan.index_buffer.is_none() {
                                    d.cmd_end_rendering(cmd);
                                    return Err("indexed draw without an index buffer".into());
                                }
                                d.cmd_draw_indexed(cmd, *index_count, *instance_count, *first_index, *base_vertex, *first_instance);
                            }
                            ReplayDispatch::Mesh { groups } => {
                                if let Err(e) = check_groups(*groups, profile_max_ms, "mesh dispatch") {
                                    d.cmd_end_rendering(cmd);
                                    return Err(e);
                                }
                                dev.ext_mesh_shader.cmd_draw_mesh_tasks(cmd, groups[0], groups[1], groups[2]);
                            }
                            ReplayDispatch::DrawIndirect { args_buf_idx, stride, effective_count, .. } => {
                                for i in 0..*effective_count {
                                    d.cmd_draw_indirect(cmd, self.bufs[*args_buf_idx].buffer, u64::from(i) * u64::from(*stride), 1, *stride);
                                }
                            }
                            ReplayDispatch::DrawIndexedIndirect { args_buf_idx, stride, effective_count, .. } => {
                                for i in 0..*effective_count {
                                    let at = u64::from(i) * u64::from(*stride);
                                    d.cmd_draw_indexed_indirect(cmd, self.bufs[*args_buf_idx].buffer, at, 1, *stride);
                                }
                            }
                            ReplayDispatch::MeshIndirect { args_buf_idx, stride, effective_count, .. } => {
                                for i in 0..*effective_count {
                                    let at = u64::from(i) * u64::from(*stride);
                                    dev.ext_mesh_shader.cmd_draw_mesh_tasks_indirect(cmd, self.bufs[*args_buf_idx].buffer, at, 1, *stride);
                                }
                            }
                            _ => unreachable!("graphics dispatch matched above"),
                        }
                    }
                    d.cmd_end_rendering(cmd);
                }
            }
        }
        Ok(())
    }
}
