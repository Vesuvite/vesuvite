#[allow(unused_imports)]
use super::*;

impl State {
    pub(super) fn note_pipeline_once(&mut self, list: &HostList, id: PipelineId, name: impl FnOnce() -> &'static str) {
        if self.noted_pipelines.insert(id) {
            list.note_pipeline_named(name());
        }
    }

    /// Drops what was refreshed, noted and bound for the list before when another list comes, and what was refreshed when views were written since.
    pub(super) fn enter_list(&mut self, list_id: u64, seq: u64) {
        if list_id != self.seen_refresh_list_id {
            self.seen_refresh.clear();
            self.noted_pipelines.clear();
            self.bda_local.clear();
            debug_assert!(self.pending.is_empty(), "pending DrawRecord must be flushed before switching command lists");
            self.vb_bound = None;
            self.ib_bound = None;
            self.vb_shadows.clear();
            self.ib_shadow = None;
            self.seen_refresh_list_id = list_id;
            self.seen_refresh_seq = seq;
        } else if seq != self.seen_refresh_seq {
            self.seen_refresh.clear();
            self.seen_refresh_seq = seq;
        }
    }

    /// Binds `p` for the title's next draw or dispatch, on records alone; `false`: refused, or left out as it has no records form (counted, named, shown to the player).
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        crate::heapfeed::name_no_size(|| "no bind (see `by`)".into());
        let bound = self.bind_timed(list, p, compute);
        crate::heapfeed::name_no_size(|| p.name.clone());
        bound
    }

    fn bind_timed(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _t_bind = DumpTimer::start(&DUMP_BIND_TOTAL_NS);
        if list.pass_state_left() {
            self.after_foreign(list);
        }
        self.mark_zone(list, p, compute);
        self.enter_list(list.id(), crate::descriptor::stage::seq());
        self.bind_records(list, p, p.layout.plan(), compute)
    }

    /// The card's time from here on is this draw's or dispatch's (`crate::cardzones`).
    #[inline(always)]
    pub(super) fn mark_zone(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, std::ptr::from_ref(p) as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key(), || self.targets_name());
        }
    }

    /// The pipeline set has no host pipeline, or its quad mask variant none: where that is for want of a form that reads records, the draw or dispatch is counted, named and shown to the player as left out.
    #[cold]
    pub(super) fn note_left_out(&self, quad: bool) {
        if let Some((shaders, compute, why)) = crate::pipeline::left_out(self.pipeline as This, quad) {
            records::report::left_out(shaders, compute, why);
        }
    }

    /// The bound set of targets, for a zone of draws by targets (`crate::cardzones::mark`): another set, another zone.
    fn targets_key(&self) -> u64 {
        self.target_resources.iter().fold(self.depth_resource as u64, |key, &t| key.rotate_left(17) ^ t as u64) << 2 | 2
    }

    /// The bound targets for a zone's name (`crate::cardzones`): how many there are, and whether depth is.
    fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let depth = if self.depth_resource != 0 { " and depth" } else { "" };
        match self.target_resources.len() {
            0 if self.depth_resource == 0 => "draws, no target".into(),
            0 => "draws, depth only".into(),
            1 => format!("draws, 1 target{depth}").into(),
            n => format!("draws, {n} targets{depth}").into(),
        }
    }

    pub(super) fn targets_used(&mut self, list: &HostList) {
        if self.targets_noted {
            return;
        }
        for &t in &self.target_resources {
            if let Some(tex) = crate::resource::host_copy_made(t as This) {
                tex.bump_mutation_gen();
            }
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth_resource != 0 {
            if let Some(tex) = crate::resource::host_copy_made(self.depth_resource as This) {
                tex.bump_mutation_gen();
            }
            crate::list::uses(list, self.depth_resource as This, self.depth_state);
        }
        self.targets_noted = true;
    }
}

#[cfg(test)]
mod heap_buffer_needs_tests {
    use super::*;
    use vesuvite_shader::FssmDynamicHeapAccess;
    use vesuvite_shader::emit::{SLOT_SHIFTS, SLOT_STRIDES};

    const FSSM: HeapRefreshMode = HeapRefreshMode::Fssm;

    fn used_with_meta(meta: FssmDynamicHeapAccess) -> Vec<vesuvite_shader::UsedResource> {
        vec![meta.to_used_sentinel()]
    }

    #[test]
    fn absent_unparsed_fail_closed_or_replaced_metadata_never_narrows_below_translator_rule() {
        let unparsed = used_with_meta(FssmDynamicHeapAccess { known: false, ..FssmDynamicHeapAccess::NONE });
        let malformed = used_with_meta(vesuvite_shader::native_meta::parse_fssm_dynamic_heap_access(&[], 0, &[]));
        assert!(!FssmDynamicHeapAccess::from_used_slice(&malformed).unwrap().known);
        let fail_closed = used_with_meta(FssmDynamicHeapAccess::FAIL_CLOSED);
        let plain = used_with_meta(FssmDynamicHeapAccess::NONE);
        let root_sets: [&[u8]; 4] = [&[], &[SLOT_SHIFTS], &[SLOT_STRIDES], &[SLOT_SHIFTS, SLOT_STRIDES]];
        for root_srvs in root_sets {
            let rule = !root_srvs.is_empty();
            for (lists, stores) in [(false, false), (false, true), (true, false), (true, true)] {
                let want = (rule, rule && stores);
                for used in [&[][..], &unparsed, &malformed, &fail_closed] {
                    assert_eq!(stage_heap_buffer_needs(FSSM, root_srvs, used, lists, stores, false), want);
                    assert_eq!(stage_heap_buffer_needs(FSSM, root_srvs, used, lists, stores, true), want);
                }
                assert_eq!(stage_heap_buffer_needs(FSSM, root_srvs, &plain, lists, stores, true), (rule, false), "its reads are not narrowed");
            }
        }
    }

    #[test]
    fn always_override_refreshes_heap_buffers_for_every_stage() {
        for raw in ["always", "ALWAYS", " Always \n"] {
            assert_eq!(HeapRefreshMode::parse(Some(raw)), HeapRefreshMode::Always);
        }
        for raw in [None, Some(""), Some("1"), Some("fssm"), Some("never")] {
            assert_eq!(HeapRefreshMode::parse(raw), HeapRefreshMode::Fssm);
        }
        let plain = used_with_meta(FssmDynamicHeapAccess::NONE);
        let fail_closed = used_with_meta(FssmDynamicHeapAccess::FAIL_CLOSED);
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &plain, true, true, false), (false, false));
        let root_sets: [&[u8]; 2] = [&[], &[SLOT_SHIFTS]];
        for root_srvs in root_sets {
            for used in [&[][..], &plain, &fail_closed] {
                for (lists, replaced) in [(false, false), (true, false), (true, true)] {
                    let always = HeapRefreshMode::Always;
                    assert_eq!(stage_heap_buffer_needs(always, root_srvs, used, lists, false, replaced), (true, false));
                    assert_eq!(stage_heap_buffer_needs(always, root_srvs, used, lists, true, replaced), (true, true));
                }
            }
        }
    }

    #[test]
    fn plain_slot_shifts_table_shader_does_not_sweep_heap() {
        let plain = used_with_meta(FssmDynamicHeapAccess::NONE);
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &plain, true, false, false), (false, false));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &plain, true, true, false), (false, false));

        let img_only = used_with_meta(FssmDynamicHeapAccess { read_image: true, ..FssmDynamicHeapAccess::NONE });
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &img_only, true, true, false), (false, false));
    }

    #[test]
    fn genuine_dynamic_heap_and_unlisted_table_shaders_gate_reads_and_writes() {
        let dyn_buf_ro = used_with_meta(FssmDynamicHeapAccess { read_buffer: true, ..FssmDynamicHeapAccess::NONE });
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &dyn_buf_ro, true, false, false), (true, false));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &dyn_buf_ro, true, true, false), (true, false));

        let dyn_uav = used_with_meta(FssmDynamicHeapAccess {
            uav_any: true,
            read_buffer: true,
            read_image: true,
            ..FssmDynamicHeapAccess::NONE
        });
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &dyn_uav, true, false, false), (true, false));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &dyn_uav, true, true, false), (true, true));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[], &dyn_uav, true, true, false), (true, true));

        let plain = used_with_meta(FssmDynamicHeapAccess::NONE);
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_STRIDES], &plain, true, true, false), (true, false));

        let dyn_table = used_with_meta(FssmDynamicHeapAccess {
            dynamic_table_mask: 1 << 2,
            dynamic_table_read: true,
            dynamic_table_uav: true,
            ..FssmDynamicHeapAccess::NONE
        });
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &dyn_table, true, true, false), (false, false));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &dyn_table, false, false, false), (true, false));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &dyn_table, false, true, false), (true, true));
    }

    #[test]
    fn missing_malformed_or_replaced_metadata_fails_closed() {
        let fail_closed = used_with_meta(FssmDynamicHeapAccess::FAIL_CLOSED);
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &fail_closed, true, false, false), (true, false));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &fail_closed, true, true, false), (true, true));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[], &fail_closed, true, true, false), (false, false));

        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &[], true, true, false), (true, true));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_STRIDES], &[], true, false, false), (true, false));

        let plain = used_with_meta(FssmDynamicHeapAccess::NONE);
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &plain, true, true, true), (true, false));
        assert_eq!(stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &[], true, true, true), (true, true), "no word of its stores");
        let picks = |lists| {
            [
                FssmDynamicHeapAccess { uav_any: true, ..FssmDynamicHeapAccess::NONE },
                FssmDynamicHeapAccess { dynamic_table_uav: true, ..FssmDynamicHeapAccess::NONE },
            ]
            .map(|meta| stage_heap_buffer_needs(FSSM, &[SLOT_SHIFTS], &used_with_meta(meta), lists, true, true))
        };
        assert_eq!(picks(true), [(true, true), (true, false)], "a listed table declares its views itself");
        assert_eq!(picks(false), [(true, true); 2]);
        assert_eq!(stage_heap_buffer_needs(FSSM, &[], &plain, true, true, true), (false, false));
    }
}

/// The name of `p` as lists note it.
pub(super) fn kept_name(p: &HostPipeline) -> &'static str {
    p.of_binds.name.get_or_init(|| crate::host::kept_pipeline_name(&p.name))
}

#[cfg(test)]
mod note_pipeline_tests {
    use super::*;

    #[test]
    fn note_pipeline_is_noted_once_per_list_id_and_again_after_a_list_change() {
        let first = HostList::new(CmdListHandle::from_parts(0x7e70, 1));
        let second = HostList::new(CmdListHandle::from_parts(0x7e71, 1));
        let (a, b) = (PipelineId::from_parts(10, 1), PipelineId::from_parts(11, 1));
        let mut state = State::default();
        state.enter_list(first.id(), 1);
        state.note_pipeline_once(&first, a, || crate::host::kept_pipeline_name("pipe_a"));
        state.note_pipeline_once(&first, a, || crate::host::kept_pipeline_name("pipe_a"));
        state.note_pipeline_once(&first, b, || crate::host::kept_pipeline_name("pipe_b"));
        assert_eq!(first.pipeline_names(), ["pipe_a", "pipe_b"]);
        assert_eq!(state.noted_pipelines.len(), 2);
        state.enter_list(first.id(), 2);
        assert_eq!(state.noted_pipelines.len(), 2);
        state.enter_list(second.id(), 1);
        assert!(state.noted_pipelines.is_empty());
        state.note_pipeline_once(&second, a, || crate::host::kept_pipeline_name("pipe_a"));
        assert_eq!(second.pipeline_names(), ["pipe_a"]);
        state.note_pipeline_once(&second, a, || crate::host::kept_pipeline_name("pipe_a"));
        assert_eq!(state.noted_pipelines.len(), 1);
    }
}

#[cfg(test)]
#[path = "bind_capture_tests.rs"]
mod micro_capture_bind_tests;
