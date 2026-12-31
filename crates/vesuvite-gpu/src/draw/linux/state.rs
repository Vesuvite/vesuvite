#[allow(unused_imports)]
use super::*;
use crate::descriptor::TargetRef;
use crate::descriptor::cardrec::TableNote;
use crate::host::RecordFault;
use super::records::Changed;

impl State {
    pub(crate) fn tables_done(&mut self) {
        self.seen_refresh.clear();
        self.seen_refresh_list_id = 0;
        self.seen_refresh_seq = 0;
        self.bda_local.clear();
        self.memo.clear();
        self.vb_bound = None;
        self.ib_bound = None;
        self.vb_shadows.clear();
        self.ib_shadow = None;
        self.resolved_inputs.invalidate();
        self.emitted_inputs.clear();
        self.pending.clear();
        self.records.list_done();
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        self.clear();
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn clear(&mut self) {
        self.tables_done();
        self.records.clear();
        self.pipeline = 0;
        self.heaps = [0; 2];
        self.graphics_roots.clear();
        self.compute_roots.clear();
        self.table_described[0].clear();
        self.table_described[1].clear();
        self.vertex_buffers.clear();
        self.index_buffer = None;
        self.targets.clear();
        self.depth = TargetRef::default();
        self.target_views.clear();
        self.depth_view = None;
        self.target_resources.clear();
        self.depth_resource = 0;
        self.depth_state = 0;
        self.depth_twin = None;
        self.stencil_ready = None;
        self.stencil_target_of = None;
        self.targets_noted = false;
        self.topology = 0;
        self.quad_mask = None;
        self.viewports.clear();
        self.scissors.clear();
        self.blend_factor = None;
        self.stencil_ref = None;
        self.depth_bounds = None;
        self.forget_emitted_dynamic();
        self.bound_pipeline = [None; 2];
    }

    pub(super) fn quad_bits(&self, samples: u32) -> u32 {
        let Some(mask) = self.quad_mask else { return 0xf };
        let lane = if samples >= 16 { 0xffffu64 } else { (1u64 << samples.max(1)) - 1 };
        u32::from(mask & lane != 0)
            | (u32::from((mask >> 16) & lane != 0) << 1)
            | (u32::from((mask >> 32) & lane != 0) << 2)
            | (u32::from((mask >> 48) & lane != 0) << 3)
    }

    pub(super) fn masked_out(&self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return false };
        if self.quad_bits(p.samples) != 0 {
            return false;
        }
        !p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images)
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        if let Some(backend) = crate::backend::backend() {
            let host_topo = match topology {
                RECTANGLES | QUADS | TRIANGLE_FAN | LINE_LOOP | QUAD_STRIP | 32 => 4,
                other => other,
            };
            backend.cmd_set_primitive_topology(list.unnamed(), host_topo);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        self.quad_mask = None;
    }

    /// The title's `object` ends: what was set of it counts as not set. Whether anything was.
    pub(crate) fn let_go_of(&mut self, object: usize) -> bool {
        let is = |target: &TargetRef| target.resource().is_some_and(|resource| resource as usize == object);
        let mut had = false;
        if self.pipeline == object {
            self.set_pipeline(std::ptr::null());
            had = true;
        }
        if self.heaps.contains(&object) {
            let left = self.heaps.map(|heap| if heap == object { 0 } else { heap });
            self.heaps = left;
            had = true;
        }
        for target in self.targets.iter_mut().chain([&mut self.depth]).filter(|target| is(target)) {
            *target = TargetRef::default();
            had = true;
        }
        if self.target_resources.contains(&object) {
            self.target_resources.retain(|&resource| resource != object);
            had = true;
        }
        if self.depth_resource == object {
            (self.depth_resource, self.depth_twin) = (0, None);
            had = true;
        }
        had
    }

    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        for (i, &h) in heaps.iter().take(2).enumerate() {
            next[i] = h as usize;
        }
        if self.heaps != next {
            self.heaps = next;
            // A walk without the heap read its tables as null.
            for compute in [false, true] {
                self.records.note(compute, Changed::Places);
            }
        }
    }

    pub(super) fn roots_mut(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute { &mut self.compute_roots } else { &mut self.graphics_roots }
    }

    /// `note` is taken in the title's bind of this table (`crate::descriptor::cardrec::note`).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64, note: TableNote) {
        let idx = slot as usize;
        let bind_idx = usize::from(compute);
        let desc_slots = &mut self.table_described[bind_idx];
        if desc_slots.len() <= idx {
            desc_slots.resize(idx + 1, (0, crate::tablefill::Described::None, 0));
        }
        let at = &mut desc_slots[idx];
        let mut changed = false;
        match note {
            TableNote::Fill(filled) => {
                *at = (handle, crate::tablefill::Described::Transient(filled.layout), filled.says);
                changed = true;
            }
            // Today's bind reads the title's own table.
            note @ (TableNote::Version(_) | TableNote::Nothing) => {
                if let TableNote::Version(version) = note {
                    self.records.set_version(compute, idx, handle, version);
                }
                if at.0 != handle || at.1 == crate::tablefill::Described::None {
                    *at = (handle, crate::tablefill::unfilled(handle), 0);
                    changed = true;
                }
            }
        }
        let roots = self.roots_mut(compute);
        if roots.len() <= idx {
            roots.resize_with(idx + 1, Root::default);
        }
        if !matches!(roots[idx], Root::Table(prev) if prev == handle) {
            roots[idx] = Root::Table(handle);
            changed = true;
        }
        if changed {
            self.records.note(compute, Changed::Places);
        }
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        let roots = self.roots_mut(compute);
        let idx = slot as usize;
        if roots.len() <= idx {
            roots.resize_with(idx + 1, Root::default);
        }
        if !matches!(roots[idx], Root::View(a, s) if a == address && s == size) {
            roots[idx] = Root::View(address, size);
            self.records.note(compute, Changed::Places);
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots_mut(compute);
        let idx = slot as usize;
        if roots.len() <= idx {
            roots.resize_with(idx + 1, Root::default);
        }
        let (mut changed, mut replaced) = (false, false);
        let buf = match &mut roots[idx] {
            Root::Constants(v) => v,
            other => {
                (changed, replaced) = (true, true);
                *other = Root::Constants(Vec::new());
                let Root::Constants(v) = other else { unreachable!() };
                v
            }
        };
        let start = offset as usize;
        let end = start + values.len();
        if buf.len() < end {
            buf.resize(end, 0);
            changed = true;
        }
        if &buf[start..end] != values {
            buf[start..end].copy_from_slice(values);
            changed = true;
        }
        if changed {
            self.records.note(compute, if replaced { Changed::Places } else { Changed::Constants });
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let end = start as usize + views.len();
        let mut changed = false;
        if self.vertex_buffers.len() < end {
            self.vertex_buffers.resize(end, None);
            changed = true;
        }
        for (i, &v) in views.iter().enumerate() {
            let next = if v.address != 0 && v.size != 0 { Some(v) } else { None };
            let slot = &mut self.vertex_buffers[start as usize + i];
            if *slot != next {
                *slot = next;
                changed = true;
            }
        }
        if changed {
            self.vb_bound = None;
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let s = (start as usize).min(self.vertex_buffers.len());
        let end = (start as usize + count as usize).min(self.vertex_buffers.len());
        let mut changed = false;
        for slot in &mut self.vertex_buffers[s..end] {
            if slot.is_some() {
                *slot = None;
                changed = true;
            }
        }
        if changed {
            self.vb_bound = None;
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().filter(|v| v.address != 0 && v.size != 0);
        if self.index_buffer != next {
            self.index_buffer = next;
            self.ib_bound = None;
        }
    }

    pub(crate) fn set_targets(&mut self, list: &HostList, targets: &[TargetRef], depth: TargetRef) {
        self.targets.clear();
        self.targets.extend_from_slice(targets);
        self.depth = depth;
        self.apply_targets(list);
    }

    pub(super) fn apply_targets(&mut self, list: &HostList) {
        self.targets_noted = false;
        self.target_resources.clear();
        self.depth_resource = 0;
        self.depth_state = DEPTH_WRITE;
        self.depth_twin = None;
        self.stencil_ready = None;
        self.stencil_target_of = None;
        if !self.targets.is_empty() || self.depth.handle != 0 {
            let _ = list.recording();
        }
        let Some(backend) = crate::backend::backend() else { return };
        self.apply_targets_with(backend, list);
    }

    pub(super) fn apply_targets_with(&mut self, backend: &dyn HostBackend, list: &HostList) {
        self.target_views.clear();
        let mut active = 0usize;
        for (i, target) in self.targets.iter().enumerate() {
            if let Some((img, desc)) = target.host_rtv() {
                self.target_resources.extend(target.resource().map(|resource| resource as usize));
                self.target_views.push((img, desc));
                active = i + 1;
            } else {
                if target.handle != 0 && !target.described_null() {
                    list.fail(RecordFault::MissingColor { slot: i as u8 });
                }
                self.target_views.push((super::prepare::NULL_IMG, vesuvite_gpu_abi::RtvDesc::default()));
            }
        }
        self.target_views.truncate(active);
        self.depth_view = self.depth.host_dsv();
        if let (Some((image, dsv)), Some(resource)) = (&self.depth_view, self.depth.resource()) {
            self.depth_resource = resource as usize;
            self.depth_twin = crate::resource::tracked_stencil(resource);
            self.depth_state = linux_depth_state(backend, *image, Some(dsv));
        } else if self.depth.handle != 0 && !self.depth.described_null() {
            list.fail(RecordFault::MissingDepth);
        }
        backend.cmd_set_render_targets(list.recording().cmd(), &self.target_views, self.depth_view);
        if crate::capture::dump_frame_active() {
            for &(img, ref rtv) in &self.target_views {
                if img == super::prepare::NULL_IMG {
                    continue;
                }
                let desc = backend.image_desc(img);
                if desc.sample_desc.count <= 1 && desc.width > 0 && desc.height > 0 {
                    let fmt = if rtv.format.0 != 0 { rtv.format } else { desc.format };
                    list.note_dump_target(img, desc.width as u32, desc.height, fmt, format!("rtv-f{}", fmt.0));
                }
            }
        }
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, vps: &[Viewport]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(vps);
        viewports(list, vps);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[Rect]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend_factor = factor.copied();
        let bits = blend_bits(self.blend_factor);
        if self.emitted_blend != Some(bits) {
            self.emitted_blend = Some(bits);
            blend_factor(list, factor);
        }
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil_ref = Some(reference);
        if self.emitted_stencil != Some(reference) {
            self.emitted_stencil = Some(reference);
            stencil_ref(list, reference);
        }
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some((min, max));
        let bits = (min.to_bits(), max.to_bits());
        if self.emitted_bounds != Some(bits) {
            self.emitted_bounds = Some(bits);
            depth_bounds(list, min, max);
        }
    }

    fn forget_emitted_dynamic(&mut self) {
        self.emitted_blend = None;
        self.emitted_stencil = None;
        self.emitted_bounds = None;
    }

    fn remember_replayed_dynamic(&mut self) {
        self.emitted_blend = self.blend_factor.map(|f| blend_bits(Some(f)));
        self.emitted_stencil = self.stencil_ref;
        self.emitted_bounds = self.depth_bounds.map(|(min, max)| (min.to_bits(), max.to_bits()));
    }

    /// What the title's calls set, for tests that compare two states: targets by their resources, not by their slots.
    #[cfg(test)]
    pub(crate) fn test_set_by_title(&self) -> String {
        let targets: Vec<_> = self.targets.iter().map(TargetRef::resource).collect();
        let roots = (&self.graphics_roots, &self.compute_roots, &self.table_described);
        let inputs = (&self.vertex_buffers, self.index_buffer, self.topology);
        let dynamic = (&self.viewports, &self.scissors, self.blend_factor, self.stencil_ref, self.depth_bounds, self.quad_mask);
        format!("{:?}", ((self.pipeline, self.heaps), roots, inputs, dynamic, (targets, self.depth.resource(), &self.target_resources, self.depth_resource)))
    }

    pub(crate) fn host_compute_lost(&mut self) {
        self.bound_pipeline = [None; 2];
        self.seen_refresh.clear();
        self.records.use_again();
        self.pending.clear();
    }

    pub(crate) fn replay(&mut self, list: &HostList) {
        self.tables_done();
        self.targets_noted = false;
        self.set_again(list);
        self.remember_replayed_dynamic();
    }

    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.records.use_again();
        self.seen_refresh.clear();
        self.seen_refresh_list_id = 0;
        self.seen_refresh_seq = 0;
        self.bda_local.clear();
        self.pending.clear();
        self.emitted_inputs.clear();
        self.set_again(list);
        self.remember_replayed_dynamic();
    }
}

fn blend_bits(factor: Option<[f32; 4]>) -> [u32; 4] {
    factor.unwrap_or([0.0; 4]).map(f32::to_bits)
}

#[cfg(test)]
mod dedup_tests {
    use super::*;

    fn drive(set: impl Fn(&mut State, &HostList, bool)) {
        let list = HostList::new(CmdListHandle::from_parts(0x7e60, 1));
        let mut state = State::default();
        depth::emit_reset();
        set(&mut state, &list, false);
        set(&mut state, &list, false);
        assert_eq!(depth::emit_count(), 1);
        set(&mut state, &list, true);
        assert_eq!(depth::emit_count(), 2);
        state.clear();
        set(&mut state, &list, false);
        assert_eq!(depth::emit_count(), 3);
        state.after_foreign(&list);
        assert_eq!(depth::emit_count(), 4);
        set(&mut state, &list, false);
        assert_eq!(depth::emit_count(), 4);
        state.replay(&list);
        assert_eq!(depth::emit_count(), 5);
        set(&mut state, &list, false);
        assert_eq!(depth::emit_count(), 5);
    }

    #[test]
    fn blend_factor_setter_is_memoized_across_clear_foreign_and_replay() {
        drive(|s, l, alt| s.set_blend_factor(l, Some(if alt { &[0.5; 4] } else { &[0.25; 4] })));
    }

    #[test]
    fn stencil_ref_setter_is_memoized_across_clear_foreign_and_replay() {
        drive(|s, l, alt| s.set_stencil_ref(l, if alt { 7 } else { 5 }));
    }

    #[test]
    fn depth_bounds_setter_is_memoized_across_clear_foreign_and_replay() {
        drive(|s, l, alt| s.set_depth_bounds(l, 0.1, if alt { 0.8 } else { 0.9 }));
    }

    #[test]
    fn none_blend_factor_equals_zero_factor_and_replay_of_none_stays_unknown() {
        let list = HostList::new(CmdListHandle::from_parts(0x7e61, 1));
        let mut state = State::default();
        depth::emit_reset();
        state.set_blend_factor(&list, None);
        state.set_blend_factor(&list, Some(&[0.0; 4]));
        state.set_blend_factor(&list, None);
        assert_eq!(depth::emit_count(), 1);
        state.set_blend_factor(&list, None);
        state.clear();
        state.set_blend_factor(&list, Some(&[0.0; 4]));
        assert_eq!(depth::emit_count(), 2);
        state.blend_factor = None;
        state.replay(&list);
        assert_eq!(depth::emit_count(), 2);
        assert_eq!(state.emitted_blend, None);
        state.set_blend_factor(&list, None);
        assert_eq!(depth::emit_count(), 3);
    }

    #[test]
    fn nan_and_signed_zero_compare_by_bits() {
        let list = HostList::new(CmdListHandle::from_parts(0x7e62, 1));
        let mut state = State::default();
        let nan = f32::from_bits(0x7fc0_0001);
        let other_nan = f32::from_bits(0x7fc0_0002);
        depth::emit_reset();
        state.set_blend_factor(&list, Some(&[nan; 4]));
        state.set_blend_factor(&list, Some(&[nan; 4]));
        assert_eq!(depth::emit_count(), 1);
        state.set_blend_factor(&list, Some(&[other_nan; 4]));
        assert_eq!(depth::emit_count(), 2);
        state.set_depth_bounds(&list, nan, nan);
        state.set_depth_bounds(&list, nan, nan);
        assert_eq!(depth::emit_count(), 3);
        state.set_depth_bounds(&list, -0.0, nan);
        state.set_depth_bounds(&list, 0.0, nan);
        assert_eq!(depth::emit_count(), 5);
    }
}
