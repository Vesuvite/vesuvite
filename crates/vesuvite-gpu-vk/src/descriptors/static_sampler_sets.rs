use super::*;

impl DescriptorManager {
    pub(super) fn alloc_static_sampler_set(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> BackendResult<vk::DescriptorSet> {
        let mut pools = self.static_sampler_pools.lock().unwrap();
        let layouts = [layout];
        if let Some(&pool) = pools.last() {
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            if let Ok(sets) = unsafe { self.device.raw.allocate_descriptor_sets(&info) } {
                return Ok(sets[0]);
            }
        }

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(256 * 64)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(256)
            .pool_sizes(&pool_sizes);
        let new_pool = unsafe {
            self.device
                .raw
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| vk_err("create static sampler pool", e))?
        };
        pools.push(new_pool);

        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(new_pool)
            .set_layouts(&layouts);
        let sets = unsafe {
            self.device
                .raw
                .allocate_descriptor_sets(&info)
                .map_err(|e| vk_err("allocate static sampler set", e))?
        };
        Ok(sets[0])
    }
}
