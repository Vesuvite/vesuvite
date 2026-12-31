pub(super) mod linkage;

use super::private_cache::{MergeMode, MergeOutcome};
use super::*;
use vesuvite_gpu_abi::{PipelineBinaryKind, PipelineCacheFlush};
use vesuvite_gpu_abi::parity::{CreationPath, spv};
use std::sync::TryLockError;

impl PipelineEntry {
    pub(super) fn binding_info(&self) -> PipelineBindingInfo {
        PipelineBindingInfo {
            pipeline: self.handle.raw(),
            layout: self.layout,
            bind_point: self.bind_point,
            set1: self.set1,
            set2: self.set2,
            is_mesh: self.is_mesh,
            dual_src_blend: self.dual_src_blend,
            color_attachment_limit: self.color_attachment_limit,
            strip_cut: self.strip_cut,
            dyn_state: self.dyn_state,
        }
    }

    pub(super) fn bound(&self) -> BoundPipeline<'_> {
        BoundPipeline { info: self.binding_info(), keep_alive: self.handle.owned(), parity: self.parity.as_ref() }
    }

    #[cfg(test)]
    pub(super) fn bound_pipeline(&self) -> KeptPipeline {
        let bound = self.bound();
        KeptPipeline { info: bound.info, keep_alive: Arc::clone(bound.keep_alive), parity: bound.parity.cloned() }
    }
}

impl PipelineManager {
    pub fn new(device: Arc<VkDevice>, descriptors: Arc<DescriptorManager>) -> BackendResult<Self> {
        let vesuvite_env = std::env::var("VSV_VK_PIPELINE_CACHE").ok();
        let gl_disk = std::env::var("__GL_SHADER_DISK_CACHE").ok();
        let mesa_cache_disable = std::env::var("MESA_SHADER_CACHE_DISABLE").ok();
        let driver_id = device.instance.driver_id;
        let pipeline_binary = device.pipeline_binary.is_some();
        let in_memory = in_memory_cache_policy(
            vesuvite_env.as_deref(),
            driver_id,
            gl_disk.as_deref(),
            mesa_cache_disable.as_deref(),
        ) && !pipeline_binary;
        tracing::info!(
            in_memory,
            pipeline_binary,
            ?driver_id,
            nvidia_proprietary = device.instance.is_nvidia_proprietary,
            radv = (driver_id == vk::DriverId::MESA_RADV),
            "Vulkan pipeline cache policy"
        );
        let vk_cache = if in_memory {
            let cache_info = vk::PipelineCacheCreateInfo::default();
            let raw = unsafe {
                device
                    .raw
                    .create_pipeline_cache(&cache_info, None)
                    .map_err(|e| vk_err("create pipeline cache", e))?
            };
            Some(Arc::new(OwnedPipelineCache {
                device: Arc::clone(&device),
                raw,
            }))
        } else {
            None
        };
        let cache = Arc::new(RwLock::new(vk_cache));
        let private = PrivateCachePool::new(VkCacheOps(Arc::clone(&device)));
        let pipelines = Arc::new(HandleTable::new());
        let stats = Arc::new(PipelineStats::default());
        let binary_store = Arc::new(OnceLock::new());
        let lto = if should_start_lto(device.gpl_lto_live, descriptors.is_compile_only()) {
            let mode = cache_mode_for(&device, in_memory);
            lto::LtoWorker::start(
                Arc::clone(&device),
                Arc::clone(&binary_store),
                Arc::clone(&pipelines),
                Arc::clone(&stats),
                mode,
            )
        } else {
            lto::LtoWorker::disabled(Arc::clone(&stats))
        };

        // Also when nothing records yet: a recording started in play names the card and driver by this.
        if !descriptors.is_compile_only() {
            let telemetry_stats = Arc::clone(&stats);
            let telemetry_device = Arc::downgrade(&device);
            crate::prof::record_lto_link_ms(lto.link_ms());
            crate::prof::register_pipeline_telemetry(Box::new(move || {
                build_telemetry_snapshot(
                    &telemetry_stats,
                    crate::prof::last_lto_link_ms(),
                    telemetry_device.upgrade().as_deref(),
                )
            }));
        }

        Ok(Self {
            device,
            descriptors,
            in_memory_cache: in_memory,
            cache,
            private,
            cache_path: Mutex::new(None),
            cache_load: Arc::new(CacheLoadLatch::new()),
            loaded_cache_bytes: Arc::new(AtomicU64::new(0)),
            cache_dirty: AtomicBool::new(false),
            flush_lock: Mutex::new(()),
            flush_seq: AtomicU64::new(1),
            pipelines,
            stats,
            lto,
            smi: smi::SmiCache::new(),
            precompile_flight: precompile_flight::PrecompileFlight::new(),
            binary_store,
            debug_names: RwLock::new(FxHashMap::default()),
            cmd_sigs: HandleTable::new(),
            compute_libs: SingleFlightCache::bounded(idle_lib_limit(pipeline_binary)),
            vi_libs: SingleFlightCache::bounded(idle_lib_limit(pipeline_binary)),
            pre_rast_libs: SingleFlightCache::bounded(idle_lib_limit(pipeline_binary)),
            frag_libs: SingleFlightCache::bounded(idle_lib_limit(pipeline_binary)),
            frag_out_libs: SingleFlightCache::bounded(idle_lib_limit(pipeline_binary)),
            born: Instant::now(),
            residency_line_ms: AtomicU64::new(0),
            shut: ShutdownCoordinator::new(),
            ops_gate: ShutdownGate::new(),
        })
    }

    pub(super) fn cache_mode(&self) -> CacheModeSet {
        cache_mode_for(&self.device, self.in_memory_cache)
    }

    pub(super) fn current_cache(&self) -> (VkCacheLease<'_>, vk::PipelineCache) {
        // Prewarm compiles use a private cache; probes always check the disk-loaded main cache.
        if current_compile_scope() == CompileScope::Prewarm && self.in_memory_cache && !probe_active() {
            let (lease, raw) = self.private.lease_private();
            return (lease, raw.unwrap_or_else(vk::PipelineCache::null));
        }
        self.main_cache()
    }

    pub(super) fn main_cache(&self) -> (VkCacheLease<'_>, vk::PipelineCache) {
        self.cache_load.wait_ready();
        let (lease, raw) = self.private.lease_main(|| {
            let guard = self.cache.read().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|c| (c.raw, Arc::clone(c)))
        });
        (lease, raw.unwrap_or_else(vk::PipelineCache::null))
    }

    fn merge_private(&self, mode: MergeMode) -> MergeOutcome {
        let outcome = self.private.merge_into(
            || {
                let guard = self.cache.read().unwrap_or_else(|e| e.into_inner());
                guard.as_ref().map(|c| (c.raw, Arc::clone(c)))
            },
            mode,
        );
        if matches!(outcome, MergeOutcome::Merged { .. }) {
            self.cache_dirty.store(true, Ordering::Release);
        }
        outcome
    }

    pub fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
    ) -> BackendResult<PipelineId> {
        set_last_pipeline_from_binary(false);
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        let is_mesh = desc.ms.is_some();
        let (layout, set1, set2, obs_s1, obs_s2) =
            self.descriptors.create_pipeline_layout_observed(
                &desc.stage0_schema,
                &desc.ps_schema,
            )?;

        let mode = self.cache_mode();
        let caps = device_identity_caps(&self.device);
        let gfx_id = GraphicsId::of(desc, &caps);
        let mono_key = binary_store::monolithic_key(&gfx_id, mode);
        let (
            vk_pipeline,
            gpl_libs,
            stored_keys,
            mono,
            lto,
            from_binary,
            creation_path,
            observed_frag_out,
        ) = if self.device.has_gpl {
            let restored = self
                .store_contains(&mono_key)
                .then(|| self.restore_monolithic_graphics_pipeline(desc, layout, is_mesh))
                .and_then(Result::ok);
            if let Some(built) = restored {
                (
                    built.pipeline,
                    Vec::new(),
                    vec![mono_key],
                    None,
                    LTO_DONE,
                    true,
                    CreationPath::MonolithicRestore,
                    built.observed_output,
                )
            } else {
                let (pipe, libs, from_binary) =
                    self.create_gpl_graphics_pipeline(desc, layout, is_mesh)?;
                let obs_out = if PipelineManager::parity_enabled() {
                    libs.iter().find_map(|l| l.observed_output.clone())
                } else {
                    None
                };
                let keys = vec![
                    binary_store::pre_rast_key(&gfx_id.pre, mode),
                    binary_store::frag_key(&gfx_id.frag, mode),
                ];
                let mono = self.lto.source_of(desc, mono_key);
                let lto = initial_lto_state(self.lto.is_enabled(), mono.is_some());
                if lto == LTO_PENDING {
                    self.stats.lto_pending_enter();
                }
                (
                    pipe,
                    libs,
                    keys,
                    mono,
                    lto,
                    from_binary,
                    CreationPath::GraphicsLibraries,
                    obs_out,
                )
            }
        } else {
            let built = self.create_monolithic_graphics_pipeline(desc, layout, is_mesh)?;
            (
                built.pipeline,
                Vec::new(),
                vec![mono_key],
                None,
                LTO_INELIGIBLE,
                built.from_binary,
                CreationPath::Monolithic,
                built.observed_output,
            )
        };

        self.device.name_new_pipeline(vk_pipeline, || naming::graphics_name(desc));
        let dyn_state = Some(DynamicGraphicsState::from_desc(
            desc,
            self.device.caps.depth_bounds,
            self.device.eds3,
        ));
        let parity = PipelineManager::parity_try_lease().map(|_lease| {
            let sink = PipelineManager::parity_sink();
            let observed_graphics = ObservedGraphicsState::from_dynamic(
                observed_frag_out,
                dyn_state.as_ref(),
                desc.topology_type,
            );
            validate_pso_state(desc, &observed_graphics, caps, sink);
            let (stages, linkage_malformed) = linkage::reflect_graphics_stages(desc, is_mesh, sink);
            if !linkage_malformed
                && let Some((prod_model, producer)) = linkage::select_last_pre_rast_stage(&stages)
                && let Some((_, consumer)) =
                    stages.iter().find(|(m, _)| *m == spv::exec_model::FRAGMENT)
            {
                linkage::validate_stage_linkage(
                    producer,
                    prod_model,
                    consumer.as_ref(),
                    creation_path,
                    self.device.link_caps(),
                    sink,
                );
            }
            let mut static_samplers = Vec::new();
            if let Some(obs) = obs_s1 {
                for &(b, info) in obs.iter() {
                    static_samplers.push((1, b, info));
                }
            }
            if let Some(obs) = obs_s2 {
                for &(b, info) in obs.iter() {
                    static_samplers.push((2, b, info));
                }
            }
            Arc::new(ObservedPipelineParity {
                creation_path,
                stages,
                observed_graphics: Some(observed_graphics),
                static_samplers,
            })
        });
        let entry = PipelineEntry {
            handle: PipelineHandle::Graphics(Arc::new(OwnedPipeline::with_gpl_libs(
                Arc::clone(&self.device),
                vk_pipeline,
                gpl_libs,
            ))),
            layout,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1,
            set2,
            is_mesh,
            dual_src_blend: gfx_id.out.blend.dual_source,
            color_attachment_limit: color_attachment_limit_for(&gfx_id.out.blend),
            strip_cut: desc.strip_cut,
            dyn_state,
            stored: Mutex::new(stored_keys),
            mono,
            lto: AtomicU8::new(lto),
            binds: AtomicU32::new(0),
            parity,
        };
        let id = self.pipelines.insert(make_pipeline_id, entry);
        set_last_pipeline_from_binary(from_binary);
        self.note_profile_name(id, || naming::graphics_name(desc));
        self.note_residency();
        Ok(id)
    }

    pub fn warm_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        self.warm_graphics_pipeline_pinned(desc, false)
    }

    pub fn warm_graphics_pipeline_pinned(
        &self,
        desc: &GraphicsPipelineDesc,
        pin: bool,
    ) -> BackendResult<()> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        if probe_missed() {
            return Err(vk_err(
                "warm graphics pipeline",
                vk::Result::PIPELINE_COMPILE_REQUIRED,
            ));
        }
        let res = (|| -> BackendResult<()> {
            if self.device.has_gpl {
                let is_mesh = desc.ms.is_some();
                let pre_rast_layout = self
                    .descriptors
                    .create_pre_rast_pipeline_layout(&desc.stage0_schema)?;
                self.get_or_create_pre_rast_lib(desc, pre_rast_layout, is_mesh, pin)?;
                let frag_layout = self
                    .descriptors
                    .create_frag_pipeline_layout(&desc.ps_schema)?;
                self.get_or_create_frag_lib(desc, frag_layout, pin)?;
                return Ok(());
            }
            let id = self.create_graphics_pipeline(desc)?;
            self.destroy_pipeline(id);
            Ok(())
        })();
        match &res {
            Ok(()) => self.note_residency(),
            Err(e) => note_probe_error(e),
        }
        res
    }

    /// Evicts every unpinned library and compute pipeline no pipeline holds; returns the graphics stage libraries evicted and remaining.
    pub fn trim_pipeline_libraries(&self) -> (usize, usize) {
        let Some(_op) = self.ops_gate.try_enter() else {
            return (0, 0);
        };
        let before = ProcMemory::sample();
        let (vi_evicted, vi_remaining) = self.vi_libs.retain_shared_or_pinned();
        let (pre_rast_evicted, pre_rast_remaining) = self.pre_rast_libs.retain_shared_or_pinned();
        let (frag_evicted, frag_remaining) = self.frag_libs.retain_shared_or_pinned();
        let (frag_out_evicted, frag_out_remaining) = self.frag_out_libs.retain_shared_or_pinned();
        let (compute_evicted, compute_remaining) = self.compute_libs.retain_shared_or_pinned();
        let evicted = vi_evicted + pre_rast_evicted + frag_evicted + frag_out_evicted;
        let remaining = vi_remaining + pre_rast_remaining + frag_remaining + frag_out_remaining;
        if after_trim(evicted + compute_evicted, trim_glibc_heap) {
            tracing::info!(
                evicted,
                remaining,
                vi_remaining,
                pre_rast_remaining,
                frag_remaining,
                frag_out_remaining,
                compute_evicted,
                compute_remaining,
                mem_before = %MemLine(before),
                mem_after = %MemLine(ProcMemory::sample()),
                "trimmed unpinned Vulkan GPL libraries"
            );
        } else {
            tracing::debug!(remaining, compute_remaining, "no unpinned Vulkan GPL libraries to trim");
        }
        (evicted, remaining)
    }

    /// Logs library residency and process memory at most once per [`RESIDENCY_LINE_MS`] while pipelines are made.
    pub(super) fn note_residency(&self) {
        if crate::prof::veprof_enabled() {
            crate::prof::record_lto_link_ms(self.lto.link_ms());
        }
        let now = self.born.elapsed().as_millis() as u64 + 1;
        let last = self.residency_line_ms.load(Ordering::Relaxed);
        if !residency_line_due(last, now)
            || self
                .residency_line_ms
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let lto_link_ms = self.lto.link_ms();
        if crate::prof::veprof_enabled() {
            crate::prof::record_lto_link_ms(lto_link_ms);
        }
        let vi = self.vi_libs.residency();
        let pre = self.pre_rast_libs.residency();
        let frag = self.frag_libs.residency();
        let out = self.frag_out_libs.residency();
        let cs = self.compute_libs.residency();
        let evicted = self.vi_libs.evicted()
            + self.pre_rast_libs.evicted()
            + self.frag_libs.evicted()
            + self.frag_out_libs.evicted();
        let rebuilt = self.vi_libs.rebuilt()
            + self.pre_rast_libs.rebuilt()
            + self.frag_libs.rebuilt()
            + self.frag_out_libs.rebuilt();
        let pbin = self
            .binary_store
            .get()
            .map(PipelineBinaryStore::stats)
            .unwrap_or_default();
        tracing::info!(
            pid = std::process::id(),
            compile_only = self.descriptors.is_compile_only(),
            vi_libs = vi.live,
            pre_rast_libs = pre.live,
            pre_rast_pinned = pre.pinned,
            pre_rast_idle = pre.idle,
            frag_libs = frag.live,
            frag_pinned = frag.pinned,
            frag_idle = frag.idle,
            frag_out_libs = out.live,
            compute_pipelines = cs.live,
            compute_idle = cs.idle,
            pipelines_live = self.pipelines.len(),
            gfx_fast_linked = self.stats.gfx_fast_linked.load(Ordering::Relaxed),
            gfx_mono_restored = self.stats.gfx_mono_restored.load(Ordering::Relaxed),
            gfx_mono_built = self.stats.gfx_mono_built.load(Ordering::Relaxed),
            pbin_restored_gpl_lib = self.stats.pbin_restored_gpl_lib.load(Ordering::Relaxed),
            pbin_restored_compute = self.stats.pbin_restored_compute.load(Ordering::Relaxed),
            gfx_fast_linked_unbound = self.stats.lto_pending.load(Ordering::Relaxed),
            lto_in_flight = self.stats.lto_in_flight(),
            lto_attached = self.stats.lto_attached.load(Ordering::Relaxed),
            lto_queued = self.stats.lto_queued.load(Ordering::Relaxed),
            lto_swapped = self.stats.lto_swapped.load(Ordering::Relaxed),
            lto_failed = self.stats.lto_failed.load(Ordering::Relaxed),
            lto_dropped_full = self.stats.lto_dropped_full.load(Ordering::Relaxed),
            lto_link_ms,
            libs_evicted = evicted,
            libs_rebuilt = rebuilt,
            compute_evicted = self.compute_libs.evicted(),
            compute_rebuilt = self.compute_libs.rebuilt(),
            pbin_hits = pbin.hits,
            pbin_misses = pbin.misses,
            pbin_fallbacks = pbin.fallbacks,
            pbin_stores = pbin.stores,
            idle_limit = idle_lib_limit(self.device.pipeline_binary.is_some()),
            mem = %MemLine(ProcMemory::sample_statm()),
            "Vulkan pipeline residency"
        );
    }

    pub fn last_pipeline_from_binary(&self) -> bool {
        get_last_pipeline_from_binary()
    }

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId> {
        set_last_pipeline_from_binary(false);
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        let (layout, set1, obs_s1) = self
            .descriptors
            .create_compute_pipeline_layout_observed(&desc.schema)?;

        let plan = resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::COMPUTE, &desc.cs)?;
        let key = ComputeId::of(desc);
        let cs_key = self.compute_store_key(&key);
        let shared = self.compute_libs.get_or_try_init(key, || {
            let (program, from_binary) =
                self.make_compute_program(desc, layout, plan, cs_key, true)?;
            if from_binary {
                self.stats.pbin_restored_compute.fetch_add(1, Ordering::Relaxed);
            }
            self.mark_dirty();
            // Titles' shaders with the same code share this pipeline, and it keeps the first one's name.
            self.device.name_new_pipeline(program, || naming::compute_name(desc));
            Ok(Arc::new(GplLib::new(
                Arc::clone(&self.device),
                program,
                false,
                from_binary,
            )))
        })?;

        let from_binary = shared.from_binary;
        let parity = PipelineManager::parity_try_lease().map(|_lease| {
            let creation_path = if from_binary {
                CreationPath::MonolithicRestore
            } else {
                CreationPath::Monolithic
            };
            let mut static_samplers = Vec::new();
            if let Some(obs) = obs_s1 {
                for &(b, info) in obs.iter() {
                    static_samplers.push((1, b, info));
                }
            }
            Arc::new(ObservedPipelineParity {
                creation_path,
                stages: linkage::reflect_compute_stage(desc),
                observed_graphics: None,
                static_samplers,
            })
        });
        let entry = PipelineEntry {
            handle: PipelineHandle::Compute(shared),
            layout,
            bind_point: vk::PipelineBindPoint::COMPUTE,
            set1,
            set2: None,
            is_mesh: false,
            dual_src_blend: false,
            color_attachment_limit: 0,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: None,
            stored: Mutex::new(vec![cs_key]),
            mono: None,
            lto: AtomicU8::new(LTO_INELIGIBLE),
            binds: AtomicU32::new(0),
            parity,
        };
        let id = self.pipelines.insert(make_pipeline_id, entry);
        set_last_pipeline_from_binary(from_binary);
        self.note_profile_name(id, || naming::compute_name(desc));
        self.note_residency();
        Ok(id)
    }

    /// The program of `desc` in the form the device chose, and whether it came from the store.
    fn make_compute_program(
        &self,
        desc: &ComputePipelineDesc,
        layout: vk::PipelineLayout,
        plan: crate::device::StageSubgroupPlan,
        cs_key: ContentKey,
        allow_restore: bool,
    ) -> BackendResult<(Program, bool)> {
        match self.device.compute_objects.as_ref().filter(|_| self.device.makes_title_objects()) {
            Some(objects) => self.make_compute_object(objects, desc, plan, cs_key, allow_restore),
            None => self
                .compile_compute_pipeline_raw(desc, layout, plan, cs_key, allow_restore)
                .map(|(pipeline, restored)| (Program::Pipeline(pipeline), restored)),
        }
    }

    fn compile_compute_pipeline_raw(
        &self,
        desc: &ComputePipelineDesc,
        layout: vk::PipelineLayout,
        plan: crate::device::StageSubgroupPlan,
        cs_key: ContentKey,
        allow_restore: bool,
    ) -> BackendResult<(vk::Pipeline, bool)> {
        if self.device.makes_title_objects() {
            self.device.allow_compute_pipeline("a game program")?;
        }
        let mut tried_restore = !allow_restore;
        if allow_restore && self.store_contains(&cs_key) {
            tried_restore = true;
            let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let stage = apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(vk::ShaderModule::null())
                    .name(c"main"),
                &mut req_sg,
                plan,
            );
            let mut robust = game_pipeline_robustness(&self.device);
            let mut create_info = vk::ComputePipelineCreateInfo::default()
                .flags(self.create_flags())
                .stage(stage)
                .layout(layout);
            if let Some(r) = robust.as_mut() {
                create_info = create_info.push_next(r);
            }
            match self.restore_compute_binary(cs_key, "create compute pipeline", &create_info) {
                Ok(vk_pipeline) => return Ok((vk_pipeline, true)),
                Err(e) if probe_active() => return Err(e),
                Err(_) => {}
            }
        }
        // Binary keys hash real shader code, so SMI identifier-only stages are skipped.
        let smi = if self.device.pipeline_binary.is_some() {
            None
        } else {
            self.smi_compute_lookup(&desc.cs)
        };
        let module = match smi {
            Some(_) => vk::ShaderModule::null(),
            None => create_shader_module(&self.device, &desc.cs).map_err(|e| {
                super::faults::module_rejected(&e);
                e
            })?,
        };
        let mut smi_info = smi.as_ref().map(|id| {
            vk::PipelineShaderStageModuleIdentifierCreateInfoEXT::default()
                .identifier(&id.bytes[..id.len as usize])
        });
        let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stage = apply_stage_subgroup(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main"),
            &mut req_sg,
            plan,
        );
        if let Some(info) = smi_info.as_mut() {
            stage = stage.push_next(info);
        }

        let mut robust = game_pipeline_robustness(&self.device);
        let mut create_info = vk::ComputePipelineCreateInfo::default()
            .flags(self.create_flags())
            .stage(stage)
            .layout(layout);
        if let Some(r) = robust.as_mut() {
            create_info = create_info.push_next(r);
        }
        let res = self.create_compute_binary_after_restore(
            cs_key,
            "create compute pipeline",
            &create_info,
            tried_restore,
        );
        if module != vk::ShaderModule::null() {
            unsafe {
                self.device.raw.destroy_shader_module(module, None);
            }
        }
        if smi.is_some() {
            match &res {
                Ok(_) => {
                    self.stats.smi_probe_hits.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) if e.is_compile_required() => {
                    self.stats.smi_probe_misses.fetch_add(1, Ordering::Relaxed);
                }
                Err(_) => {}
            }
        }
        res
    }

    pub fn precompile_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc,
        aliases: &[(&[u8; 32], &[u8])],
    ) -> BackendResult<PrecompileResult> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        let plan = resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::COMPUTE, &desc.cs)?;
        let cs_key = self.compute_store_key(&ComputeId::of(desc));
        let started = std::time::Instant::now();
        let result = self.precompile_with_flight(cs_key, aliases, || {
            let (layout, _) = self
                .descriptors
                .create_compute_pipeline_layout(&desc.schema)?;
            let (program, _) =
                self.make_compute_program(desc, layout, plan, cs_key, false)?;
            unsafe {
                self.device.destroy_program(program);
            }
            self.mark_dirty();
            self.note_residency();
            Ok(true)
        });
        let elapsed_us = started.elapsed().as_micros() as u64;
        let outcome = result.as_ref().map(|r| r.outcome);
        tracing::debug!(
            cs = format_args!("{:016x}", desc.cs.title_hash()),
            key = %crate::device::pipeline_binary::hex_lower(cs_key.as_bytes()),
            ?outcome, elapsed_us,
            "compute precompile"
        );
        result
    }

    pub(super) fn destroy_pipeline_entry(&self, entry: PipelineEntry) {
        self.stats.lto_left_state(entry.lto.load(Ordering::Acquire));
        drop(entry);
    }

    pub fn destroy_pipeline(&self, id: PipelineId) {
        let Some(_op) = self.ops_gate.try_enter() else {
            return;
        };
        let Some(entry) = self.pipelines.remove(id, pipeline_id_parts) else {
            return;
        };
        self.destroy_pipeline_entry(entry);
    }

    pub fn get_pipeline(&self, id: PipelineId) -> Option<PipelineBindingInfo> {
        if crate::prof::veprof_enabled() {
            static LAST_LTO_DONE: AtomicU64 = AtomicU64::new(0);
            let done = self.stats.lto_swapped.load(Ordering::Relaxed)
                + self.stats.lto_failed.load(Ordering::Relaxed);
            if done != LAST_LTO_DONE.load(Ordering::Relaxed) {
                LAST_LTO_DONE.store(done, Ordering::Relaxed);
                crate::prof::record_lto_link_ms(self.lto.link_ms());
            }
        }
        self.pipelines
            .with(id, pipeline_id_parts, PipelineEntry::binding_info)
    }

    pub fn lto_snapshot(&self) -> crate::prof::LtoStatsSnapshot {
        let link_ms = self.lto.link_ms();
        if crate::prof::veprof_enabled() {
            crate::prof::record_lto_link_ms(link_ms);
        }
        lto_snapshot_from_stats(&self.stats, link_ms)
    }

    pub fn gpl_lib_counts(&self) -> (usize, usize) {
        (self.pre_rast_libs.len(), self.frag_libs.len())
    }

    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    pub fn get_pipeline_debug_name(&self, id_index: u32) -> Option<String> {
        self.debug_names
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id_index)
            .cloned()
    }

    pub fn pipeline_cache_uuid_hex(&self) -> String {
        self.cache_mode()
            .key(&uuid_hex(&self.device.instance.pipeline_cache_uuid))
    }

    pub fn pipeline_cache_set_dir(&self, dir: &Path) {
        let Some(_op) = self.ops_gate.try_enter() else {
            return;
        };
        let mode = self.cache_mode();
        if let Some(pb) = self.device.pipeline_binary.as_ref()
            && pb.identity.global_key.is_some()
            && self.binary_store.get().is_none()
        {
            let fp = binary_store::fingerprint(
                &pb.identity,
                mode,
                self.device.instance.subgroup_size,
            );
            let (fp, before) = self.store_fingerprint_seeded(dir, fp);
            match PipelineBinaryStore::open(dir, fp) {
                Ok(store) => {
                    if let Some(before) = &before {
                        self.merge_unseeded(dir, &store, before);
                    }
                    if self.binary_store.set(store).is_ok()
                        && let Some(opened) = self.binary_store.get()
                    {
                        tracing::info!(
                            dir = %opened.root().display(),
                            compressed = pb.caps.compressed_data,
                            internal_cache_disabled = pb.internal_cache_disabled,
                            pipeline_cache_uuid = %uuid_hex(&pb.identity.pipeline_cache_uuid),
                            global_key = %pb.identity.global_key.as_ref().map(|k| crate::device::pipeline_binary::hex_lower(k.as_bytes())).unwrap_or_default(),
                            "opened Vulkan pipeline binary store"
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        dir = %dir.display(),
                        error = %e,
                        "failed to open Vulkan pipeline binary store; compiling without capture"
                    );
                }
            }
        }
        if !self.in_memory_cache {
            return;
        }
        let path = pipeline_cache_path(dir, &self.device.instance.pipeline_cache_uuid, mode);
        if !self.cache_load.begin_load(&path) {
            return;
        }
        let guard = LoadGuard::new(Arc::clone(&self.cache_load));
        let _ = std::fs::create_dir_all(dir);
        *self.cache_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.clone());
        self.cache_load.start(LoadJob {
            device: Arc::clone(&self.device),
            cache: Arc::clone(&self.cache),
            loaded_bytes: Arc::clone(&self.loaded_cache_bytes),
            dir: dir.to_path_buf(),
            path,
            mode,
            guard,
        });
    }

    pub fn binary_store_is_writable(&self) -> bool {
        binary_store_is_writable_slot(&self.binary_store)
    }

    pub fn stores_identity(&self, kind: PipelineBinaryKind, digest: &[u8; 32]) -> bool {
        self.binary_store_is_writable()
            && self.stored_kind(kind).is_some_and(|stored| self.store_contains(&binary_store::content_key_of_digest(stored, digest)))
    }

    pub fn binary_store_identity(&self) -> Option<PipelineBinaryStoreIdentity> {
        let pb = self.device.pipeline_binary.as_ref()?;
        let store = self.binary_store.get()?;
        let global_key = pb.identity.global_key.as_ref()?.as_bytes().to_vec();
        Some(PipelineBinaryStoreIdentity {
            vendor_id: pb.identity.vendor_id,
            device_id: pb.identity.device_id,
            driver_version: pb.identity.driver_version,
            driver_id: pb.identity.driver_id,
            pipeline_cache_uuid: pb.identity.pipeline_cache_uuid,
            driver_uuid: pb.identity.driver_uuid,
            device_uuid: pb.identity.device_uuid,
            luid: pb.identity.luid,
            global_key,
            cache_mode_bits: self.cache_mode().bits(),
            subgroup_size: self.device.instance.subgroup_size,
            fingerprint: *store.fingerprint().as_bytes(),
            store_root: store.root().to_path_buf(),
        })
    }

    pub fn merge_binary_shards(
        &self,
        shard_roots: &[PathBuf],
    ) -> io::Result<binary_store::ShardMergeStats> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(io::Error::other("device is shutting down"));
        };
        let Some(store) = self.binary_store.get() else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "pipeline binary store is not open",
            ));
        };
        store.merge_from_shards(shard_roots)
    }

    pub fn sync_binary_store(&self) -> io::Result<()> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(io::Error::other("device is shutting down"));
        };
        let Some(store) = self.binary_store.get() else {
            return Ok(());
        };
        store.sync()
    }

    pub fn pipeline_cache_flush(&self) {
        let _ = self.flush_with(MergeMode::Final);
    }

    pub fn pipeline_cache_flush_final(&self) -> PipelineCacheFlush {
        if crate::prof::veprof_enabled() {
            crate::prof::record_lto_link_ms(self.lto.link_ms());
        }
        self.log_pipeline_stats("flush_final");
        self.flush_with(MergeMode::Final)
    }

    pub fn pipeline_cache_flush_opportunistic(&self) -> PipelineCacheFlush {
        self.flush_with(MergeMode::Opportunistic)
    }

    pub fn pipeline_cache_epoch(&self) -> u64 {
        self.private.current_epoch()
    }

    fn flush_with(&self, mode: MergeMode) -> PipelineCacheFlush {
        if !self.in_memory_cache {
            return PipelineCacheFlush::Complete;
        }
        let Some(_alive) = self.device.try_live_read() else {
            return PipelineCacheFlush::Skipped;
        };
        let _flush = match mode {
            MergeMode::Final => self.flush_lock.lock().unwrap_or_else(|e| e.into_inner()),
            MergeMode::Opportunistic => match self.flush_lock.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => return PipelineCacheFlush::Skipped,
            },
        };
        self.cache_load.wait_ready();
        let outcome = self.merge_private(mode);
        match outcome {
            MergeOutcome::Busy => return PipelineCacheFlush::Skipped,
            MergeOutcome::Failed => return PipelineCacheFlush::Skipped,
            _ => {}
        }
        let ok_outcome = match outcome {
            MergeOutcome::Merged { flushed_before_epoch } if flushed_before_epoch != u64::MAX => {
                PipelineCacheFlush::Partial { flushed_before_epoch }
            }
            _ => PipelineCacheFlush::Complete,
        };
        let Some(path) = self
            .cache_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        else {
            return PipelineCacheFlush::Skipped;
        };
        let disk_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let loaded_bytes = self.loaded_cache_bytes.load(Ordering::Relaxed);
        let was_dirty = self.cache_dirty.load(Ordering::Acquire)
            && self.cache_dirty.swap(false, Ordering::AcqRel);
        if !was_dirty && (disk_bytes > 0 || loaded_bytes == 0) {
            return ok_outcome;
        }
        let (_cache_guard, cache) = self.main_cache();
        if cache == vk::PipelineCache::null() {
            self.cache_dirty.store(true, Ordering::Release);
            return PipelineCacheFlush::Skipped;
        }
        let began = Instant::now();
        match unsafe { self.device.raw.get_pipeline_cache_data(cache) } {
            Ok(data) if !data.is_empty() => {
                let get_ms = began.elapsed().as_millis() as u64;
                let floor = self.loaded_cache_bytes.load(Ordering::Relaxed);
                let new_bytes = data.len() as u64;
                if disk_bytes > 0 && floor > 0 && new_bytes == floor {
                    tracing::debug!(
                        path = %path.display(),
                        bytes = new_bytes,
                        "Vulkan pipeline cache unchanged since last flush; not rewritten"
                    );
                    return ok_outcome;
                }
                if should_skip_cache_shrink(floor, disk_bytes, new_bytes) {
                    tracing::info!(
                        path = %path.display(),
                        new_bytes,
                        loaded_bytes = floor,
                        disk_bytes,
                        "preserving larger Vulkan pipeline cache on disk (vkGetPipelineCacheData returned fewer bytes)"
                    );
                    self.cache_dirty.store(true, Ordering::Release);
                    return PipelineCacheFlush::Skipped;
                }
                let seq = self.flush_seq.fetch_add(1, Ordering::Relaxed);
                let base_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("vk-pipeline-cache.bin");
                let tmp_name = format!("{base_name}.tmp.{}.{seq}", std::process::id());
                let tmp = path.with_file_name(tmp_name);
                if let Err(e) = std::fs::write(&tmp, &data) {
                    self.cache_dirty.store(true, Ordering::Release);
                    tracing::warn!(path = %tmp.display(), error = %e, "failed to write Vulkan pipeline cache");
                    return PipelineCacheFlush::Skipped;
                }
                if let Err(e) = std::fs::rename(&tmp, &path) {
                    let _ = std::fs::remove_file(&tmp);
                    self.cache_dirty.store(true, Ordering::Release);
                    tracing::warn!(path = %path.display(), error = %e, "failed to rename Vulkan pipeline cache");
                    return PipelineCacheFlush::Skipped;
                }
                self.loaded_cache_bytes.store(new_bytes, Ordering::Relaxed);
                tracing::info!(
                    path = %path.display(),
                    bytes = data.len(),
                    get_ms,
                    ms = began.elapsed().as_millis() as u64,
                    "flushed Vulkan pipeline cache"
                );
                ok_outcome
            }
            Ok(_) => {
                self.cache_dirty.store(true, Ordering::Release);
                PipelineCacheFlush::Skipped
            }
            Err(e) => {
                self.cache_dirty.store(true, Ordering::Release);
                tracing::warn!(error = ?e, "vkGetPipelineCacheData failed");
                PipelineCacheFlush::Skipped
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineBinaryStoreIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub driver_id: i32,
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub device_uuid: [u8; 16],
    pub luid: Option<[u8; 8]>,
    pub global_key: Vec<u8>,
    pub cache_mode_bits: u16,
    pub subgroup_size: u32,
    pub fingerprint: [u8; 32],
    pub store_root: PathBuf,
}

impl PipelineBinaryStoreIdentity {
    /// Checks full VkDevice + PipelineBinaryStore compatibility (ignoring `store_root`, which differs per shard).
    pub fn matches_device_and_store(&self, other: &Self) -> bool {
        self.vendor_id == other.vendor_id
            && self.device_id == other.device_id
            && self.driver_version == other.driver_version
            && self.driver_id == other.driver_id
            && self.pipeline_cache_uuid == other.pipeline_cache_uuid
            && self.driver_uuid == other.driver_uuid
            && self.device_uuid == other.device_uuid
            && self.luid == other.luid
            && self.global_key == other.global_key
            && self.cache_mode_bits == other.cache_mode_bits
            && self.subgroup_size == other.subgroup_size
            && self.fingerprint == other.fingerprint
    }
}

pub struct VerifiedBinaryStoreReader {
    store: PipelineBinaryStore,
}

impl VerifiedBinaryStoreReader {
    pub fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        let rec = self.store.alias(&binary_store::AliasKey(*alias))?;
        if rec.content.is_empty() || !rec.content.iter().all(|k| self.store.contains(k)) {
            return None;
        }
        Some(rec.content.into_iter().map(|k| k.0).collect())
    }

    pub fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        self.store.alias(&binary_store::AliasKey(*alias)).map(|rec| rec.sidecar)
    }

    pub fn contains_key(&self, key: &[u8; 32]) -> bool {
        self.store.contains(&ContentKey(*key))
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        self.store.index_counts()
    }
}

pub fn open_verified_binary_store_reader(
    store_root: &Path,
    fingerprint: [u8; 32],
) -> io::Result<VerifiedBinaryStoreReader> {
    let store = PipelineBinaryStore::open_read_only_verified(
        store_root,
        binary_store::StoreFingerprint(fingerprint),
    )?;
    Ok(VerifiedBinaryStoreReader { store })
}

pub(super) fn binary_store_is_writable_slot(slot: &OnceLock<PipelineBinaryStore>) -> bool {
    slot.get().is_some_and(|store| !store.is_read_only())
}

// Without GPL every graphics stage job builds a monolithic pipeline, so no stage library is ever stored.
impl PipelineManager {
    /// The form a program of `kind` is stored in.
    fn stored_kind(&self, kind: PipelineBinaryKind) -> Option<StoredKind> {
        if kind == PipelineBinaryKind::Compute { Some(self.compute_store_kind()) } else { stored_kind_of(kind, self.device.has_gpl) }
    }
}

fn stored_kind_of(kind: PipelineBinaryKind, has_gpl: bool) -> Option<StoredKind> {
    match kind {
        PipelineBinaryKind::Compute => Some(StoredKind::Compute),
        PipelineBinaryKind::Monolithic => Some(StoredKind::Monolithic),
        PipelineBinaryKind::PreRast => has_gpl.then_some(StoredKind::PreRastLib),
        PipelineBinaryKind::Frag => has_gpl.then_some(StoredKind::FragLib),
    }
}

pub(super) const RESIDENCY_LINE_MS: u64 = 15_000;

fn should_start_lto(gpl_lto: bool, compile_only: bool) -> bool {
    gpl_lto && !compile_only
}

fn lto_snapshot_from_stats(stats: &PipelineStats, link_ms: u64) -> crate::prof::LtoStatsSnapshot {
    crate::prof::LtoStatsSnapshot {
        queued: stats.lto_queued.load(Ordering::Relaxed),
        swapped: stats.lto_swapped.load(Ordering::Relaxed),
        failed: stats.lto_failed.load(Ordering::Relaxed),
        dropped_full: stats.lto_dropped_full.load(Ordering::Relaxed),
        pending: stats.lto_pending.load(Ordering::Relaxed),
        attached: stats.lto_attached.load(Ordering::Relaxed),
        link_ms,
    }
}

fn build_telemetry_snapshot(
    stats: &PipelineStats,
    link_ms: u64,
    device: Option<&VkDevice>,
) -> crate::prof::VkPipelineTelemetrySnapshot {
    let (gpu_name, driver_version, vulkan_version, vendor_id, device_id, driver_name) = match device {
        Some(dev) => (
            dev.instance.device_name.clone(),
            dev.instance.driver_version.clone(),
            dev.instance.api_version.clone(),
            dev.instance.vendor_id,
            dev.instance.device_id,
            format!("{:?}", dev.instance.driver_id),
        ),
        None => (String::new(), String::new(), String::new(), 0, 0, String::new()),
    };
    crate::prof::VkPipelineTelemetrySnapshot {
        lto: lto_snapshot_from_stats(stats, link_ms),
        gpu_name,
        driver_version,
        vulkan_version,
        vendor_id,
        device_id,
        driver_name,
    }
}

fn residency_line_due(last_ms: u64, now_ms: u64) -> bool {
    last_ms == 0 || now_ms.saturating_sub(last_ms) >= RESIDENCY_LINE_MS
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProcMemory {
    rss_kib: u64,
    anon_kib: u64,
    heap: Option<(u64, u64)>,
}

impl ProcMemory {
    #[cfg(windows)]
    fn sample() -> Option<Self> {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        let ok = unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                (&mut c as *mut PROCESS_MEMORY_COUNTERS_EX).cast::<PROCESS_MEMORY_COUNTERS>(),
                c.cb,
            )
        };
        if ok == 0 {
            return None;
        }
        Some(Self {
            rss_kib: (c.WorkingSetSize as u64) >> 10,
            anon_kib: (c.PrivateUsage as u64) >> 10,
            heap: None,
        })
    }

    #[cfg(not(windows))]
    fn sample() -> Option<Self> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let (rss_kib, anon_kib) = status_rss_anon_kib(&status)?;
        Some(Self { rss_kib, anon_kib, heap: glibc_heap() })
    }

    /// Reads `/proc/self/statm` only so hot-path residency logging never locks glibc malloc arenas via `mallinfo2()`.
    #[cfg(windows)]
    fn sample_statm() -> Option<Self> {
        Self::sample()
    }

    #[cfg(not(windows))]
    fn sample_statm() -> Option<Self> {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let page_bytes = proc_page_size_bytes();
        let (rss_kib, anon_kib) = statm_rss_anon_kib(&statm, page_bytes)?;
        Some(Self { rss_kib, anon_kib, heap: None })
    }
}

#[cfg(not(windows))]
fn proc_page_size_bytes() -> u64 {
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps > 0 { ps as u64 } else { 4096 }
}

#[cfg(any(not(windows), test))]
fn statm_rss_anon_kib(statm: &str, page_bytes: u64) -> Option<(u64, u64)> {
    let mut fields = statm.split_whitespace();
    let _size = fields.next()?.parse::<u64>().ok()?;
    let resident = fields.next()?.parse::<u64>().ok()?;
    let shared = fields.next()?.parse::<u64>().ok()?;
    let rss_kib = resident.checked_mul(page_bytes)? >> 10;
    let anon_kib = resident.saturating_sub(shared).checked_mul(page_bytes)? >> 10;
    Some((rss_kib, anon_kib))
}

#[cfg(any(not(windows), test))]
fn status_rss_anon_kib(status: &str) -> Option<(u64, u64)> {
    let field = |name: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
    };
    Some((field("VmRSS:")?, field("RssAnon:")?))
}

struct MemLine(Option<ProcMemory>);

impl std::fmt::Display for MemLine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const MIB: u64 = 1 << 20;
        let Some(m) = self.0 else {
            return f.write_str("unreadable");
        };
        write!(f, "rss_mb={} anon_mb={}", m.rss_kib >> 10, m.anon_kib >> 10)?;
        match m.heap {
            Some((used, free)) => write!(f, " heap_used_mb={} heap_free_mb={}", used / MIB, free / MIB),
            None => f.write_str(" heap=unmeasured"),
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn glibc_heap() -> Option<(u64, u64)> {
    let m = unsafe { libc::mallinfo2() };
    Some(((m.uordblks + m.hblkhd) as u64, m.fordblks as u64))
}

#[cfg(all(not(windows), not(all(target_os = "linux", target_env = "gnu"))))]
fn glibc_heap() -> Option<(u64, u64)> {
    None
}

/// Temporary compiler allocations may be free even when no library was retained.
fn after_trim(evicted: usize, trim_heap: impl FnOnce()) -> bool {
    trim_heap();
    evicted != 0
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_glibc_heap() {
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn trim_glibc_heap() {}

#[cfg(test)]
mod trim_tests {
    use super::{MemLine, ProcMemory, RESIDENCY_LINE_MS, after_trim, residency_line_due, status_rss_anon_kib};
    use std::cell::Cell;

    #[test]
    fn the_residency_line_is_due_first_then_once_per_interval() {
        assert!(RESIDENCY_LINE_MS >= 15_000);
        assert!(residency_line_due(0, 1));
        assert!(!residency_line_due(10, 10 + RESIDENCY_LINE_MS - 1));
        assert!(residency_line_due(10, 10 + RESIDENCY_LINE_MS));
    }

    #[test]
    fn compile_only_mode_disables_idle_lto_worker_threads() {
        assert!(super::should_start_lto(true, false));
        assert!(!super::should_start_lto(true, true));
        assert!(!super::should_start_lto(false, false));
        assert!(!super::should_start_lto(false, true));
    }

    #[test]
    fn status_rss_and_anon_parse_and_missing_fields_are_unread() {
        let status = "Name:\tvesuvite\nVmRSS:\t  2048 kB\nRssAnon:\t  1024 kB\nRssFile:\t 10 kB\n";
        assert_eq!(status_rss_anon_kib(status), Some((2048, 1024)));
        assert_eq!(status_rss_anon_kib("VmRSS:\t 1 kB\n"), None);
    }

    #[test]
    fn the_memory_line_names_what_was_not_measured() {
        let m = ProcMemory { rss_kib: 4096, anon_kib: 2048, heap: Some((3 << 20, 1 << 20)) };
        assert_eq!(MemLine(Some(m)).to_string(), "rss_mb=4 anon_mb=2 heap_used_mb=3 heap_free_mb=1");
        let m = ProcMemory { heap: None, ..m };
        assert_eq!(MemLine(Some(m)).to_string(), "rss_mb=4 anon_mb=2 heap=unmeasured");
        assert_eq!(MemLine(None).to_string(), "unreadable");
    }

    #[test]
    fn this_process_memory_is_readable() {
        let m = ProcMemory::sample().expect("process memory sample");
        assert!(m.rss_kib > 0);
        let light = ProcMemory::sample_statm().expect("statm process memory sample");
        assert!(light.rss_kib > 0);
        assert_eq!(light.heap, None, "note_residency statm sampler must never call mallinfo2");
    }

    #[test]
    fn statm_rss_and_anon_parse_and_reject_malformed_lines() {
        assert_eq!(super::statm_rss_anon_kib("1000 512 128 10 0 200 0\n", 4096), Some((2048, 1536)));
        assert_eq!(super::statm_rss_anon_kib("1000 100 200\n", 4096), Some((400, 0)));
        assert_eq!(super::statm_rss_anon_kib("1000 512\n", 4096), None);
        assert_eq!(super::statm_rss_anon_kib("bad input", 4096), None);
    }

    #[test]
    fn no_eviction_still_trims_transient_compiler_allocations_without_logging() {
        let trims = Cell::new(0);
        assert!(!after_trim(0, || trims.set(trims.get() + 1)));
        assert_eq!(trims.get(), 1);
    }

    #[test]
    fn an_eviction_trims_the_heap_once_and_logs() {
        let trims = Cell::new(0);
        assert!(after_trim(3, || trims.set(trims.get() + 1)));
        assert_eq!(trims.get(), 1);
    }

    #[test]
    fn lto_and_pipeline_telemetry_snapshots_reflect_live_counters() {
        use super::{build_telemetry_snapshot, lto_snapshot_from_stats};
        use crate::pipeline::PipelineStats;
        use crate::prof::{LtoStatsSnapshot, record_lto_link_ms, register_pipeline_telemetry, snapshot_telemetry};
        use std::sync::Arc;
        use std::sync::atomic::Ordering;

        let stats = Arc::new(PipelineStats::default());
        stats.lto_queued.store(10, Ordering::Relaxed);
        stats.lto_swapped.store(7, Ordering::Relaxed);
        stats.lto_failed.store(1, Ordering::Relaxed);
        stats.lto_dropped_full.store(2, Ordering::Relaxed);
        stats.lto_pending.store(5, Ordering::Relaxed);
        stats.lto_attached.store(3, Ordering::Relaxed);

        let direct = lto_snapshot_from_stats(&stats, 42);
        assert_eq!(
            direct,
            LtoStatsSnapshot {
                queued: 10,
                swapped: 7,
                failed: 1,
                dropped_full: 2,
                pending: 5,
                attached: 3,
                link_ms: 42,
            }
        );

        let stats_for_cb = Arc::clone(&stats);
        record_lto_link_ms(42);
        register_pipeline_telemetry(Box::new(move || {
            build_telemetry_snapshot(&stats_for_cb, crate::prof::last_lto_link_ms(), None)
        }));

        let snap1 = snapshot_telemetry().expect("telemetry provider registered");
        assert_eq!(snap1.lto, direct);
        assert_eq!(snap1.gpu_name, "");
        assert_eq!(snap1.vendor_id, 0);
        assert_eq!(snap1.device_id, 0);
        assert_eq!(snap1.driver_name, "");

        stats.lto_swapped.store(9, Ordering::Relaxed);
        record_lto_link_ms(99);
        let snap2 = snapshot_telemetry().expect("telemetry provider still registered");
        assert_eq!(snap2.lto.swapped, 9);
        assert_eq!(snap2.lto.link_ms, 99);
    }

    #[test]
    fn mono_pipeline_notes_split_restored_from_built() {
        use crate::pipeline::PipelineStats;
        use std::sync::atomic::Ordering;

        let stats = PipelineStats::default();
        stats.note_mono_pipeline(true);
        stats.note_mono_pipeline(true);
        stats.note_mono_pipeline(false);
        stats.gfx_fast_linked.fetch_add(4, Ordering::Relaxed);
        assert_eq!(stats.gfx_mono_restored.load(Ordering::Relaxed), 2);
        assert_eq!(stats.gfx_mono_built.load(Ordering::Relaxed), 1);
        assert_eq!(stats.gfx_fast_linked.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn lto_pending_gauge_tracks_create_exit_paths_and_never_underflows() {
        use crate::pipeline::{LTO_DONE, LTO_FAILED, LTO_INELIGIBLE, LTO_PENDING, LTO_QUEUED, PipelineStats};
        use std::sync::atomic::Ordering;

        let stats = PipelineStats::default();
        for _ in 0..3 {
            stats.lto_pending_enter();
        }
        stats.lto_left_state(LTO_PENDING);
        for exited in [LTO_QUEUED, LTO_DONE, LTO_FAILED, LTO_INELIGIBLE] {
            stats.lto_left_state(exited);
        }
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 2);
        stats.lto_left_state(LTO_PENDING);
        stats.lto_left_state(LTO_PENDING);
        stats.lto_left_state(LTO_PENDING);
        assert_eq!(stats.lto_pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn stage_library_identities_are_never_stored_without_gpl() {
        use super::{PipelineBinaryKind, StoredKind, stored_kind_of};

        for has_gpl in [false, true] {
            assert_eq!(stored_kind_of(PipelineBinaryKind::Compute, has_gpl), Some(StoredKind::Compute));
            assert_eq!(stored_kind_of(PipelineBinaryKind::Monolithic, has_gpl), Some(StoredKind::Monolithic));
        }
        assert_eq!(stored_kind_of(PipelineBinaryKind::PreRast, true), Some(StoredKind::PreRastLib));
        assert_eq!(stored_kind_of(PipelineBinaryKind::Frag, true), Some(StoredKind::FragLib));
        assert_eq!(stored_kind_of(PipelineBinaryKind::PreRast, false), None);
        assert_eq!(stored_kind_of(PipelineBinaryKind::Frag, false), None);
    }

    #[test]
    fn binary_store_writable_gate_tracks_unopened_writable_and_lock_contended_read_only() {
        use super::{PipelineBinaryStore, binary_store, binary_store_is_writable_slot};
        use std::sync::OnceLock;

        let dir = std::env::temp_dir().join(format!(
            "vesuvite-api-writable-gate-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp store dir");
        let fp = binary_store::StoreFingerprint([0x5a; 32]);

        let unopened: OnceLock<PipelineBinaryStore> = OnceLock::new();
        assert!(!binary_store_is_writable_slot(&unopened));

        let writer_slot: OnceLock<PipelineBinaryStore> = OnceLock::new();
        let writer = PipelineBinaryStore::open(&dir, fp).expect("open writable store");
        let _ = writer_slot.set(writer);
        assert!(binary_store_is_writable_slot(&writer_slot));

        let contended_slot: OnceLock<PipelineBinaryStore> = OnceLock::new();
        let contended = PipelineBinaryStore::open(&dir, fp).expect("open contended read-only store");
        let _ = contended_slot.set(contended);
        assert!(!binary_store_is_writable_slot(&contended_slot));

        drop(contended_slot);
        drop(writer_slot);

        let reopened_slot: OnceLock<PipelineBinaryStore> = OnceLock::new();
        let reopened = PipelineBinaryStore::open(&dir, fp).expect("reopen writable store");
        let _ = reopened_slot.set(reopened);
        assert!(binary_store_is_writable_slot(&reopened_slot));

        drop(reopened_slot);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
