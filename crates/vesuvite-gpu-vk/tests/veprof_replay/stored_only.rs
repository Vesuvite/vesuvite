//! Two title textures at one address that a shader only stores to.
//!
//! The title places textures it never needs at the same time over each other and may still bind both. Where no stage reads either, each
//! gets its own memory in the replay: every store shows in the output of its own binding, and nothing can see the other's bytes.

use std::collections::BTreeSet;

use super::types::TranslatedStageModule;

const OP_IMAGE_TEXEL_POINTER: u32 = 60;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE_SPARSE_READ: u32 = 320;
const HEADER_WORDS: usize = 5;

/// `(shader stage, root slot, table entry)` of a table UAV.
pub type Slot = (i32, u32, u32);

fn reads_a_storage_image(words: &[u32]) -> bool {
    let mut at = HEADER_WORDS;
    while let Some(&head) = words.get(at) {
        if matches!(head & 0xffff, OP_IMAGE_TEXEL_POINTER | OP_IMAGE_READ | OP_IMAGE_SPARSE_READ) {
            return true;
        }
        // A word count of 0 is no SPIR-V: nothing is proven.
        let Some(next) = (head >> 16 != 0).then(|| at + (head >> 16) as usize) else { return true };
        at = next;
    }
    false
}

/// The table UAV images of `module` that it stores to and never reads.
pub fn slots(module: &TranslatedStageModule) -> BTreeSet<Slot> {
    if reads_a_storage_image(&module.spirv_words) {
        return BTreeSet::new();
    }
    let stage = super::admit::role_proto(module.role) as i32;
    let usages = &module.requirements.table_image_usages;
    usages.iter().filter(|(_, u)| u.storage && !u.sampled).map(|(&(root, entry), _)| (stage, u32::from(root), entry)).collect()
}

#[cfg(test)]
mod tests {
    use vesuvite_perf_format::v1::{self, BindingSourceKind, ShaderStageKind};

    use super::super::abi::tests::{module, requirements};
    use super::super::admit::check_writable_aliasing_for_translated;
    use super::super::admit::tests::{at_va, header, loaded, texture_sub, with_data};
    use super::super::pipeline_state::tests::draw_sample;
    use super::super::types::{ExclusionReason, ImageBindingUsage, ReplayMode, StageRole};
    use super::*;

    const VA: u64 = 0x500_0000;

    fn module_with(body: &[u32], usages: &[(u32, ImageBindingUsage)]) -> TranslatedStageModule {
        let mut r = requirements(StageRole::Compute, Vec::new());
        r.table_image_usages.extend(usages.iter().map(|&(entry, u)| ((1, entry), u)));
        module(StageRole::Compute, r, [&[0; HEADER_WORDS], body].concat())
    }

    #[test]
    fn only_images_no_instruction_reads_count() {
        let (store, both) = (ImageBindingUsage { storage: true, sampled: false }, ImageBindingUsage { storage: true, sampled: true });
        let usages = [(2, store), (3, both), (6, store)];
        let cs = ShaderStageKind::Compute as i32;
        let write = [4 << 16 | 99, 1, 2, 3];
        assert_eq!(slots(&module_with(&write, &usages)), BTreeSet::from([(cs, 1, 2), (cs, 1, 6)]));
        for read in [OP_IMAGE_READ, OP_IMAGE_TEXEL_POINTER, OP_IMAGE_SPARSE_READ] {
            assert!(slots(&module_with(&[&write[..], &[2 << 16 | read, 0]].concat(), &usages)).is_empty());
        }
        assert!(slots(&module_with(&[0, 0], &usages)).is_empty(), "no SPIR-V proves nothing");
    }

    /// Admission of two table UAVs of one address, an R16_UNORM and an R8_UNORM image, and of a view that reads it.
    fn admit(stored: &[u32], read_too: bool) -> Result<(), ExclusionReason> {
        let image = |source, slot, format, len: usize| {
            let mut b = at_va(texture_sub(source, 1, slot, 0, 0, (4, 2), 1, 1), VA);
            (b.dxgi_format, b.view_dxgi_format, b.writable_uav) = (format, format, source == BindingSourceKind::TableUav);
            with_data(b, vec![3; len])
        };
        let mut bindings = vec![image(BindingSourceKind::TableUav, 2, 56, 16), image(BindingSourceKind::TableUav, 6, 61, 8)];
        if read_too {
            bindings.push(image(BindingSourceKind::TableSrv, 9, 56, 16));
        }
        let sample = v1::PipelineInputSample { pso_state_hash: 0x1234, ..draw_sample(Vec::new(), v1::DispatchKind::Draw, vec![3, 1, 0, 0]) };
        let cap = loaded(vec![header(&[])], vec![(sample.clone(), bindings)]);
        let bound = &cap.read.capture.pipeline_inputs[0].bindings;
        let stored = stored.iter().map(|&entry| (bound[0].stage, 1, entry)).collect();
        check_writable_aliasing_for_translated(bound, &sample, &cap.validated_inputs().unwrap(), &stored, true, ReplayMode::Diff)
    }

    #[test]
    fn two_images_at_one_address_are_admitted_only_if_nothing_reads_either() {
        assert_eq!(admit(&[2, 6], false), Ok(()));
        for (stored, read_too) in [(&[2][..], false), (&[6], false), (&[], false), (&[2, 6], true)] {
            assert_eq!(admit(stored, read_too), Err(ExclusionReason::WritableResourceAliasing), "{stored:?} {read_too}");
        }
    }
}
