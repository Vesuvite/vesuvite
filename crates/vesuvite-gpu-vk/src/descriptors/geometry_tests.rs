use ash::vk;
use vesuvite_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL,
};

use super::geometry::{SET0_BINDINGS, SET0_SCHEMA, Set0Geometry, set0_desc_sizes, set0_descriptor_type};
use crate::device::DescSizes;

#[test]
#[should_panic(expected = "exceeds layout size")]
fn geometry_rejects_binding_past_layout_size() {
    let mut offset = [0u64; SET0_BINDINGS];
    offset[BIND_TLAS as usize] = 100;
    Set0Geometry::new(offset, [4; 7], [2; 7], 104);
}

#[test]
fn slot_range_in_and_out_of_bounds() {
    // Driver-chosen offsets, deliberately out of binding order and with gaps.
    let g = Set0Geometry::new([128, 0, 192, 320, 400, 256, 64], [4, 8, 16, 16, 4, 8, 16], [4; SET0_BINDINGS], 420);
    let b = BIND_STORAGE_BUFFER;
    assert_eq!(g.slot_range(b, 0, 1), Some(192..208));
    assert_eq!(g.slot_range(b, 1, 2), Some(208..240));
    assert_eq!(g.slot_range(b, 3, 1), Some(240..256));
    assert_eq!(g.slot_range(b, 4, 0), Some(256..256));
    assert_eq!(g.slot_range(BIND_STORAGE_IMAGE, 0, 4), Some(0..32));
    assert_eq!(g.slot_range(b, 4, 1), None);
    assert_eq!(g.slot_range(b, 2, 3), None);
    assert_eq!(g.slot_range(b, u32::MAX, 2), None);
    assert_eq!(g.slot_range(SET0_BINDINGS as u32, 0, 1), None);
}

#[test]
fn set0_types_mirror_classic_layout() {
    let classic = [
        (BIND_SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE),
        (BIND_STORAGE_IMAGE, vk::DescriptorType::STORAGE_IMAGE),
        (BIND_STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER),
        (BIND_UNIFORM_TEXEL, vk::DescriptorType::UNIFORM_TEXEL_BUFFER),
        (BIND_SAMPLER_HEAP, vk::DescriptorType::SAMPLER),
        (BIND_TLAS, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR),
        (BIND_STORAGE_TEXEL, vk::DescriptorType::STORAGE_TEXEL_BUFFER),
    ];
    assert_eq!(SET0_SCHEMA.len(), classic.len());
    for (entry, (binding, ty)) in SET0_SCHEMA.iter().zip(classic) {
        assert_eq!(entry.binding, binding);
        assert_eq!(entry.descriptor_type(true), ty);
        assert_eq!(set0_descriptor_type(entry.binding, true), Some(ty));
        let ssbo_tlas = if entry.binding == BIND_TLAS {
            vk::DescriptorType::STORAGE_BUFFER
        } else {
            ty
        };
        assert_eq!(set0_descriptor_type(entry.binding, false), Some(ssbo_tlas));
    }
    assert_eq!(set0_descriptor_type(SET0_BINDINGS as u32, true), None);
}

#[test]
fn set0_desc_sizes_follow_binding_types() {
    let sizes = DescSizes {
        sampler: 1,
        sampled_image: 2,
        storage_image: 3,
        uniform_texel: 4,
        storage_texel: 5,
        storage_buffer: 6,
        uniform_buffer: 8,
        accel: 7,
    };
    assert_eq!(set0_desc_sizes(&sizes, true), [2, 3, 6, 4, 1, 7, 5]);
    assert_eq!(set0_desc_sizes(&sizes, false), [2, 3, 6, 4, 1, 6, 5]);
}
