//! What VSV_PARITY says of the views of a submission: the final set is written in place and keeps no note of what a slot showed, so each use of a view, a heap slot or a heap sampler is counted as not checked. Static samplers lie in the pipeline and are checked.

use std::collections::HashMap;
use std::sync::Arc;

use vesuvite_gpu_abi::CmdListHandle;
use vesuvite_gpu_abi::parity::{DescriptorOrigin, ElemIndex, HostTableSlotOrigin, IncompleteReason, ParitySink, Validator};

use super::layouts::validate_sampler_and_view_parity;
use crate::cmd::{RecordedUse, RecordingParity};
use crate::pipeline::{ObservedPipelineParity, ObservedSamplerInfo};

const NOT_KEPT: &str = "the final set 0 keeps no note of what its slots showed";

fn why_open(origin: DescriptorOrigin) -> IncompleteReason {
    match origin {
        DescriptorOrigin::Direct { elem: ElemIndex::Dynamic, .. } => IncompleteReason::DynamicIndexing,
        _ => IncompleteReason::AmbiguousProvenance,
    }
}

/// What is known of static sampler `binding` of `set`, by the pipeline or else by what was bound.
fn static_sampler<'a>(used: &'a RecordedUse, pipeline: &'a ObservedPipelineParity, set: u32, binding: u32) -> Option<&'a ObservedSamplerInfo> {
    pipeline.static_sampler(set, binding).or_else(|| used.bound_static_samplers.iter().find(|&&(s, b, _)| (s, b) == (set, binding)).map(|(_, _, info)| info))
}

/// Checks the static samplers the accepted `recordings` use, and counts every image, heap sampler and heap slot as not checked.
pub(crate) fn note_unobserved_uses(
    recordings: &[(CmdListHandle, Arc<RecordingParity>)],
    origins: &HashMap<CmdListHandle, Vec<HostTableSlotOrigin>>,
    sink: &dyn ParitySink,
) {
    for (cmd, recording) in recordings {
        for _ in origins.get(cmd).into_iter().flatten() {
            sink.record_incomplete(Validator::Heap, IncompleteReason::AmbiguousProvenance, NOT_KEPT);
        }
        for (used, pipeline) in recording.uses.iter().filter_map(|used| Some((used, used.pipeline_parity.as_ref()?))) {
            for image_use in pipeline.stages.iter().flat_map(|(_, stage)| &stage.image_uses) {
                sink.record_incomplete(Validator::View, why_open(image_use.image), NOT_KEPT);
                match image_use.sampler {
                    Some(DescriptorOrigin::Direct { set, binding, .. }) if set >= 1 => {
                        validate_sampler_and_view_parity(image_use, None, static_sampler(used, pipeline, set, binding), None, sink);
                    }
                    Some(sampler) => sink.record_incomplete(Validator::Sampler, why_open(sampler), NOT_KEPT),
                    None => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::PipelineId;
    use vesuvite_gpu_abi::parity::{CreationPath, ImageOpKind, ImageUse, PrimitiveIdWriteStatus, ProgramInterface, TestSink, spv};

    fn at(set: u32, elem: ElemIndex) -> DescriptorOrigin {
        DescriptorOrigin::Direct { set, binding: 0, elem }
    }

    fn image_use(image: DescriptorOrigin, sampler: Option<DescriptorOrigin>) -> ImageUse {
        ImageUse { image, sampler, op: ImageOpKind::SampleImplicit, is_read: true, is_write: false, is_dref: false, is_sparse: false, decl: None }
    }

    /// A draw with a pixel stage of `image_uses`, by a pipeline that knows `samplers`.
    fn draw(image_uses: Vec<ImageUse>, samplers: Vec<(u32, u32, ObservedSamplerInfo)>) -> RecordedUse {
        let stage = ProgramInterface {
            version: 0x0001_0600,
            execution_model: spv::exec_model::FRAGMENT,
            entry_function_id: 1,
            entry_name: "main".into(),
            entry_interface_ids: Vec::new(),
            capabilities: Vec::new(),
            execution_modes: Vec::new(),
            reachable_functions: vec![1],
            variables: Vec::new(),
            push_constants: Vec::new(),
            image_decls: Vec::new(),
            image_uses,
            primitive_id_write: PrimitiveIdWriteStatus::NotRequired,
        };
        let pipeline = ObservedPipelineParity {
            creation_path: CreationPath::Monolithic,
            stages: vec![(spv::exec_model::FRAGMENT, Arc::new(stage))],
            observed_graphics: None,
            static_samplers: samplers,
        };
        RecordedUse {
            pipeline_id: PipelineId::from_parts(1, 1),
            pipeline_parity: Some(Arc::new(pipeline)),
            is_compute: false,
            is_indirect: false,
            bound_static_samplers: Vec::new(),
        }
    }

    fn seen(uses: Vec<RecordedUse>, origins: Vec<HostTableSlotOrigin>) -> TestSink {
        let recording = RecordingParity { epoch: 1, uses, qfot_barriers: Vec::new() };
        let cmd = CmdListHandle::from_parts(4, 1);
        let sink = TestSink::new();
        note_unobserved_uses(&[(cmd, Arc::new(recording))], &HashMap::from([(cmd, origins)]), &sink);
        sink
    }

    #[test]
    fn every_use_of_a_view_is_counted_as_not_checked_and_none_as_seen() {
        let uses = vec![image_use(at(0, ElemIndex::Dynamic), None), image_use(at(0, ElemIndex::Fixed(3)), Some(at(0, ElemIndex::Dynamic)))];
        let known = draw(uses, Vec::new());
        let unknown = RecordedUse { pipeline_parity: None, ..known.clone() };
        let origin = HostTableSlotOrigin { logical_heap_id: 42, logical_slot: 3, physical_binding: 0, physical_element: 3, is_sampler: false };
        let sink = seen(vec![unknown, known], vec![origin]);
        let reasons = |of| sink.incompletes(of).iter().map(|(reason, _)| *reason).collect::<Vec<_>>();
        assert_eq!(reasons(Validator::View), [IncompleteReason::DynamicIndexing, IncompleteReason::AmbiguousProvenance]);
        assert_eq!(reasons(Validator::Sampler), [IncompleteReason::DynamicIndexing]);
        assert_eq!(reasons(Validator::Heap), [IncompleteReason::AmbiguousProvenance]);
        assert_eq!([Validator::View, Validator::Sampler, Validator::Heap].map(|of| sink.witness(of)), [0; 3]);
    }

    #[test]
    fn a_static_sampler_is_checked_whatever_the_view_is() {
        use ash::vk;
        let info = ObservedSamplerInfo {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_u: vk::SamplerAddressMode::REPEAT,
            address_v: vk::SamplerAddressMode::REPEAT,
            address_w: vk::SamplerAddressMode::REPEAT,
            mip_lod_bias: 0.0,
            anisotropy_enable: false,
            max_anisotropy: 1.0,
            compare_enable: true,
            compare_op: vk::CompareOp::LESS_OR_EQUAL,
            min_lod: 0.0,
            max_lod: 8.0,
            border_color: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            unnormalized_coordinates: false,
        };
        let sampled = || vec![image_use(at(0, ElemIndex::Dynamic), Some(at(2, ElemIndex::Fixed(0))))];
        let counts = |used| {
            let sink = seen(vec![used], Vec::new());
            assert_eq!(sink.incompletes(Validator::View).len(), 1, "the view stays open");
            (sink.witness(Validator::Sampler), sink.fault_count(Validator::Sampler), sink.incompletes(Validator::Sampler).len())
        };
        let plain = ObservedSamplerInfo { compare_enable: false, ..info };
        assert_eq!(counts(draw(sampled(), vec![(2, 0, plain)])), (1, 0, 0), "by the pipeline");
        let bound = RecordedUse { bound_static_samplers: vec![(2, 0, plain)], ..draw(sampled(), Vec::new()) };
        assert_eq!(counts(bound), (1, 0, 0), "by what was bound");
        assert_eq!(counts(draw(sampled(), vec![(2, 0, info)])), (1, 1, 0), "one that compares, for an instruction that does not");
        assert_eq!(counts(draw(sampled(), vec![(1, 0, plain)])), (0, 0, 1), "one nobody knows");
    }
}
