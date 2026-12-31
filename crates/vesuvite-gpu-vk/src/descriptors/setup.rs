use super::layouts::build_empty_set_layout;
use super::*;

/// Host frames in flight: the frame latency and one more.
fn asked_host_frames() -> u32 {
    let latency = std::env::var("VSV_FRAME_LATENCY").ok();
    requested_frame_set_count(latency.as_deref(), vesuvite_gpu_abi::capture_world_requested() || vesuvite_gpu_abi::sync_submit_requested())
}

impl DescriptorManager {
    pub fn new(device: Arc<VkDevice>, resources: Arc<ResourceStore>) -> BackendResult<Self> {
        let null_res = NullSources::create(&resources, device.has_robustness2)?;
        Self::create(device, resources, null_res, asked_host_frames(), false)
    }

    /// Pipeline layouts identical to those of [`Self::new`], so pipelines and their cache keys match, with no nulls and no final set.
    pub fn new_compile_only(device: Arc<VkDevice>, resources: Arc<ResourceStore>) -> BackendResult<Self> {
        Self::create(device, resources, NullSources::Descriptor, 0, true)
    }

    // Destroys `null_res` on an error.
    fn create(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        null_res: NullSources,
        host_frames: u32,
        compile_only: bool,
    ) -> BackendResult<Self> {
        let view_slots = if device.caps.view_heap_limit > 0 {
            device.caps.view_heap_limit
        } else {
            MAX_VIEW_SLOTS_PORTABLE
        };
        let sampler_slots = if device.max_sampler_descriptors > 0 {
            MAX_SAMPLER_SLOTS.min(device.max_sampler_descriptors)
        } else {
            MAX_SAMPLER_SLOTS
        };
        let tlas_slots = if device.has_ray_query {
            view_slots.min(device.max_accel_descriptors.max(1))
        } else {
            1
        };
        let descriptor_buffer = device.uses_descriptor_buffer();
        let empty_set_layout = build_empty_set_layout(&device, descriptor_buffer).inspect_err(|_| null_res.destroy(&resources))?;
        tracing::info!(
            target: "vesuvite_gpu_vk::descriptors",
            compile_only,
            host_frames,
            descriptor_buffer,
            view_slots,
            sampler_slots,
            tlas_slots,
            "initialized descriptor manager"
        );
        Ok(Self {
            device,
            resources,
            null_res,
            compile_only,
            host_frames,
            empty_set_layout,
            view_slots,
            tlas_slots,
            sampler_slots,
            samplers: RwLock::new(HashMap::new()),
            static_sampler_sets: RwLock::new(HashMap::new()),
            static_sampler_pools: Mutex::new(Vec::new()),
            next_heap_id: AtomicU32::new(1),
            tlas_by_va: RwLock::new(HashMap::new()),
            torn_down: AtomicBool::new(false),
            final_set: OnceLock::new(),
            records: Default::default(),
        })
    }

    pub fn host_frame_count(&self) -> u32 {
        self.host_frames
    }
}

#[cfg(test)]
mod compile_only_tests {
    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;
    use vesuvite_gpu_abi::HostBackend;

    #[test]
    fn compile_only_backend_keeps_descbuf_mode_and_cache_identity() {
        let Some(compile) = crate::device_gate::require_device(VulkanBackend::new_compile_only()) else { return };
        let descriptors = compile.test_descriptors();
        assert!(descriptors.is_compile_only());
        assert_eq!(compile.descriptor_frame_count(), 0, "nothing records");
        let descbuf = compile.test_device().uses_descriptor_buffer();
        assert_eq!(descriptors.uses_descriptor_buffer(), descbuf, "pipelines keep the device's descriptor-buffer mode");
        let compile_keeps_heap_tables = compile.keeps_heap_tables();
        assert_eq!(compile_keeps_heap_tables, descbuf, "compile-only keeps live descriptor-buffer heap-table policy");
        let compile_uuid = compile.pipeline_cache_uuid_hex();
        let compile_caps = format!("{:?}", compile.capabilities());
        compile.shutdown();
        drop(compile);

        let full = VulkanBackend::new(WindowSurfaceDesc::Headless).expect("a full backend on the device that made the compile-only one");
        assert!(!full.test_descriptors().is_compile_only());
        assert_eq!(full.test_device().uses_descriptor_buffer(), descbuf);
        assert_eq!(full.keeps_heap_tables(), compile_keeps_heap_tables, "compile-only and live backends must share keeps_heap_tables() for identical cache keys");
        assert_eq!(full.test_descriptors().keeps_heap_tables(), compile_keeps_heap_tables);
        assert_eq!(full.pipeline_cache_uuid_hex(), compile_uuid, "the vk_cache UUID must not depend on compile-only");
        assert_eq!(format!("{:?}", full.capabilities()), compile_caps);
        full.shutdown();
    }
}
