//! The channel order of a recorded image view, as the running game's own view has it.

use std::sync::Once;

use vesuvite_gpu_abi::{ComponentMapping, DxgiFormat};
use vesuvite_gpu_vk::descriptors::srv_component_mapping;
use vesuvite_perf_format::v1::BoundResourceInput;

use super::pipeline_state::{depth_family, pc_format};

/// Whether the view reads the stencil plane, which D3D returns in green.
fn reads_stencil(b: &BoundResourceInput) -> bool {
    let view = pc_format(if b.view_dxgi_format != 0 { b.view_dxgi_format } else { b.dxgi_format });
    matches!(view, 22 | 47) || (b.plane_slice == 1 && depth_family(b.dxgi_format).is_some())
}

/// `VkComponentSwizzle` of r, g, b and a for binding `b`; a storage view always has the identity.
pub fn of(b: &BoundResourceInput, uav: bool) -> [i32; 4] {
    if uav {
        return [0; 4];
    }
    if b.view_component_mapping == 0 {
        static TOLD: Once = Once::new();
        TOLD.call_once(|| eprintln!("veprof_replay: this capture does not hold its views' component mappings; every view gets the D3D default"));
    }
    let mapping = if b.view_component_mapping == 0 { ComponentMapping::DEFAULT } else { ComponentMapping(b.view_component_mapping) };
    let format = if b.view_dxgi_format != 0 { b.view_dxgi_format } else { b.dxgi_format };
    let m = srv_component_mapping(DxgiFormat(pc_format(format)), mapping, reads_stencil(b));
    [m.r, m.g, m.b, m.a].map(|c| c.as_raw())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ash::vk::{self, ComponentSwizzle as S};

    use super::super::abi::tests::{module, requirements};
    use super::super::executor::tests::plan;
    use super::super::executor::bench_run::build_bench_pipeline;
    use super::super::executor::run_plan_once;
    use super::super::pm4_oracle::textures::tests::texture;
    use super::super::types::{
        BUF_USAGE_STORAGE, BufferUploadPlan, ImageViewPlan, ObservableOutputKind, ObservableOutputSpec, ReplayDispatch, Set0SlotBinding, StageCombo,
        StageRole, StageWaveEvidence, TargetId,
    };
    use super::super::vk_device::ReplayHost;
    use super::*;

    fn swizzle(dxgi_format: u32, view_dxgi_format: u32, plane_slice: u32, view_component_mapping: u32, uav: bool) -> [S; 4] {
        let b = BoundResourceInput { dxgi_format, view_dxgi_format, plane_slice, view_component_mapping, ..Default::default() };
        of(&b, uav).map(S::from_raw)
    }

    #[test]
    fn stencil_is_read_from_green_with_or_without_a_recorded_mapping() {
        let stencil = [S::ZERO, S::R, S::ZERO, S::ONE];
        for mapping in [0, ComponentMapping::DEFAULT.0] {
            assert_eq!(swizzle(19, 22, 1, mapping, false), stencil);
            assert_eq!(swizzle(44, 47, 1, mapping, false), stencil);
        }
        assert_eq!(swizzle(44, 46, 0, 0, false), [S::R, S::G, S::B, S::A]);
    }

    #[test]
    fn a_recorded_mapping_reorders_a_sampled_view_only() {
        let rrr1 = ComponentMapping::from_rgba(0, 0, 0, 5).0;
        assert_eq!(swizzle(28, 28, 0, rrr1, false), [S::R, S::R, S::R, S::ONE]);
        assert_eq!(swizzle(28, 28, 0, rrr1, true), [S::IDENTITY; 4]);
        assert_eq!(swizzle(87, 88, 0, 0, false)[3], S::ONE, "BGRX has no alpha");
    }

    /// Reads a 2x2 image through the view the replay makes for `b` and returns what each texel fetch gave.
    fn fetched(b: &BoundResourceInput, texels: [u8; 4]) -> Vec<[u32; 4]> {
        let mut p = plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1, 1, 1] }, Vec::new());
        let words = include_bytes!("shaders/read_view.comp.spv").as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        p.target = TargetId::Rtx4090W32;
        p.stages = vec![module(StageRole::Compute, requirements(StageRole::Compute, Vec::new()), words)];
        p.stages[0].required_subgroup_size = Some(32);
        p.stage_waves = BTreeMap::from([(StageRole::Compute, StageWaveEvidence::Pinned { wave: 32, full_subgroups: false })]);
        let mut image = texture(vk::ImageViewType::TYPE_2D, vk::Format::R8_UINT, [2, 2, 1], 1, 1);
        (image.writable_uav, image.subresources[0].bytes) = (false, texels.to_vec());
        p.image_views = vec![ImageViewPlan {
            tex_idx: 0,
            view_type_raw: image.view_type_raw,
            vk_format_raw: image.vk_format_raw,
            aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
            swizzle: of(b, false),
        }];
        p.textures = vec![image];
        p.buffers = vec![BufferUploadPlan { key: "read".into(), bytes: vec![0xaa; 64], writable: true, usage_flags: BUF_USAGE_STORAGE, title_gpu_va: 0 }];
        p.set0_slots = vec![
            Set0SlotBinding { slot: 4, sampled_tex_idx: Some(0), sampled_view_idx: Some(0), ..Default::default() },
            Set0SlotBinding { slot: 5, storage_buf_idx: Some(0), storage_buf_len: 64, ..Default::default() },
        ];
        p.observable_outputs = vec![ObservableOutputSpec { key: "read".into(), kind: ObservableOutputKind::Buffer { buf_idx: 0 } }];
        let dev = ReplayHost::open_rtx4090().unwrap();
        let bundle = build_bench_pipeline(&dev, &p, false).unwrap();
        let run = run_plan_once(&dev, &p, &bundle).unwrap();
        let read: Vec<u32> = run.outputs[0].bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        read.as_chunks::<4>().0.to_vec()
    }

    #[test]
    #[ignore = "reads an image on the RTX 4090"]
    fn a_stencil_view_returns_the_stencil_byte_in_green_on_the_card() {
        let texels = [0, 1, 0x4c, 0xff];
        let stencil = BoundResourceInput { dxgi_format: 19, view_dxgi_format: 22, plane_slice: 1, ..Default::default() };
        assert_eq!(fetched(&stencil, texels), texels.map(|s| [0, s.into(), 0, 1]));
        let red = BoundResourceInput { dxgi_format: 62, view_dxgi_format: 62, ..Default::default() };
        assert_eq!(fetched(&red, texels), texels.map(|r| [r.into(), 0, 0, 1]));
    }
}
