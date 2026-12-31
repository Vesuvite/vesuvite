//! The set layouts and push data of a compute program that is made without a pipeline layout.

use super::*;
use vesuvite_gpu_abi::StageBindingSchema;

impl DescriptorManager {
    /// The sets and push data of the pipeline layout [`Self::create_compute_pipeline_layout`] gives for `schema`, which a shader object names itself.
    pub(crate) fn compute_object_interface(&self, schema: &StageBindingSchema) -> BackendResult<([vk::DescriptorSetLayout; 3], vk::PushConstantRange)> {
        let k_high = super::records_layout::records_only(schema.interface)?;
        let descbuf = self.device.binds_buffers();
        let empty = self.empty_set_layout_of(descbuf)?;
        let samplers = if schema.static_samplers.is_empty() {
            empty
        } else {
            let stages = layouts::pre_rast_static_sampler_stages(self.device.ext_mesh_shader.is_some());
            self.get_or_create_static_sampler_set(&schema.static_samplers, stages, descbuf)?.layout
        };
        let set0 = self.records_set0(k_high, vesuvite_gpu_abi::FINAL_VIEW_SLOTS).map_err(BackendError::Unsupported)?;
        Ok(([set0, samplers, empty], super::records_layout::push_range(vesuvite_gpu_abi::records_layout::RecordsLayout::ours(self.device.plain_final_set))))
    }
}
