//! Debug names of game pipelines, `[compute 0123456789abcdef]`, given at creation while nobody else holds the handle.

use super::*;

pub(super) fn graphics_name(desc: &GraphicsPipelineDesc) -> String {
    stages_name([&desc.vs, &desc.ms, &desc.ps].into_iter().flatten())
}

pub(super) fn compute_name(desc: &ComputePipelineDesc) -> String {
    stages_name([&desc.cs])
}

fn stages_name<'a>(stages: impl IntoIterator<Item = &'a ShaderBytecode>) -> String {
    let stages: Vec<String> = stages
        .into_iter()
        .filter_map(|s| Some(format!("{} {:016x}", format!("{:?}", s.stage()).to_lowercase(), s.source()?)))
        .collect();
    format!("[{}]", stages.join(", "))
}

/// Owns a pipeline built whole for `desc`, named before the swap makes it visible.
pub(super) fn own_monolithic(device: &Arc<VkDevice>, desc: &GraphicsPipelineDesc, pipeline: vk::Pipeline) -> Arc<OwnedPipeline> {
    device.name_new_pipeline(pipeline, || graphics_name(desc));
    Arc::new(OwnedPipeline::new(Arc::clone(device), pipeline))
}

impl PipelineManager {
    /// The GPU profile looks names up by pipeline id.
    pub(crate) fn note_profile_name(&self, id: PipelineId, name: impl FnOnce() -> String) {
        if crate::prof::gpu_profile_enabled() {
            self.debug_names.write().unwrap_or_else(|e| e.into_inner()).insert(id.index(), name());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::{ShaderStage, ShaderTarget};

    fn code(stage: ShaderStage, title_hash: u64) -> ShaderBytecode {
        ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from([0u8; 20].as_slice()), title_hash, None)
    }

    #[test]
    fn a_name_lists_the_titles_shaders_by_stage_and_hash() {
        assert_eq!(stages_name([&code(ShaderStage::Compute, 0xdf3a_ef23_e6df_0b24)]), "[compute df3aef23e6df0b24]");
        let (ms, ps) = (code(ShaderStage::Mesh, 1), code(ShaderStage::Pixel, 2));
        assert_eq!(stages_name([&ms, &ps]), "[mesh 0000000000000001, pixel 0000000000000002]");
    }

    #[test]
    fn a_variant_keeps_its_shaders_hash_and_a_made_up_stage_has_no_name() {
        let vs = code(ShaderStage::Vertex, 7);
        let quad = code(ShaderStage::Pixel, 9 ^ 0x51a4_0002).with_source(Some(9)).with_bytes(Arc::from([1u8; 20].as_slice()));
        assert_eq!(stages_name([&vs, &quad]), "[vertex 0000000000000007, pixel 0000000000000009]");
        assert_eq!(stages_name([&vs, &quad.with_source(None)]), "[vertex 0000000000000007]");
    }
}
