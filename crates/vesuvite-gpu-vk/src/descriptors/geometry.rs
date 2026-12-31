use std::ops::Range;

use ash::vk;
use vesuvite_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL,
};

use crate::device::DescSizes;

pub(super) const SET0_BINDINGS: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Set0Kind {
    Fixed(vk::DescriptorType),
    // An acceleration structure with ray query, else a storage buffer.
    Tlas,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Set0Entry {
    pub binding: u32,
    pub kind: Set0Kind,
}

impl Set0Entry {
    pub(super) const fn descriptor_type(self, tlas_is_accel: bool) -> vk::DescriptorType {
        match self.kind {
            Set0Kind::Fixed(ty) => ty,
            Set0Kind::Tlas if tlas_is_accel => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            Set0Kind::Tlas => vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}

// The one set0 binding table, in layout order and indexed by binding number.
pub(super) const SET0_SCHEMA: [Set0Entry; SET0_BINDINGS] = [
    Set0Entry { binding: BIND_SAMPLED_IMAGE, kind: Set0Kind::Fixed(vk::DescriptorType::SAMPLED_IMAGE) },
    Set0Entry { binding: BIND_STORAGE_IMAGE, kind: Set0Kind::Fixed(vk::DescriptorType::STORAGE_IMAGE) },
    Set0Entry { binding: BIND_STORAGE_BUFFER, kind: Set0Kind::Fixed(vk::DescriptorType::STORAGE_BUFFER) },
    Set0Entry { binding: BIND_UNIFORM_TEXEL, kind: Set0Kind::Fixed(vk::DescriptorType::UNIFORM_TEXEL_BUFFER) },
    Set0Entry { binding: BIND_SAMPLER_HEAP, kind: Set0Kind::Fixed(vk::DescriptorType::SAMPLER) },
    Set0Entry { binding: BIND_TLAS, kind: Set0Kind::Tlas },
    Set0Entry { binding: BIND_STORAGE_TEXEL, kind: Set0Kind::Fixed(vk::DescriptorType::STORAGE_TEXEL_BUFFER) },
];

const _: () = {
    let mut i = 0;
    while i < SET0_BINDINGS {
        assert!(SET0_SCHEMA[i].binding as usize == i, "SET0_SCHEMA is indexed by binding number");
        i += 1;
    }
};

pub(super) fn set0_descriptor_type(
    binding: u32,
    tlas_is_accel: bool,
) -> Option<vk::DescriptorType> {
    SET0_SCHEMA
        .get(binding as usize)
        .map(|entry| entry.descriptor_type(tlas_is_accel))
}

/// The descriptor-buffer geometry of a set 0: queried offsets, schema descriptor sizes, binding counts.
pub(super) fn set0_geometry(
    sizes: &DescSizes,
    tlas_is_accel: bool,
    offsets: [u64; SET0_BINDINGS],
    counts: [u32; SET0_BINDINGS],
    layout_size: u64,
) -> Set0Geometry {
    Set0Geometry::new(
        offsets,
        set0_desc_sizes(sizes, tlas_is_accel),
        counts,
        layout_size,
    )
}

pub(super) fn set0_desc_sizes(sizes: &DescSizes, tlas_is_accel: bool) -> [u64; SET0_BINDINGS] {
    let mut out = [0u64; SET0_BINDINGS];
    for (binding, slot) in out.iter_mut().enumerate() {
        let size = match set0_descriptor_type(binding as u32, tlas_is_accel) {
            Some(vk::DescriptorType::SAMPLED_IMAGE) => sizes.sampled_image,
            Some(vk::DescriptorType::STORAGE_IMAGE) => sizes.storage_image,
            Some(vk::DescriptorType::STORAGE_BUFFER) => sizes.storage_buffer,
            Some(vk::DescriptorType::UNIFORM_TEXEL_BUFFER) => sizes.uniform_texel,
            Some(vk::DescriptorType::STORAGE_TEXEL_BUFFER) => sizes.storage_texel,
            Some(vk::DescriptorType::SAMPLER) => sizes.sampler,
            Some(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => sizes.accel,
            _ => unreachable!("set0 binding {binding} has no descriptor type"),
        };
        *slot = size as u64;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Set0Geometry {
    pub binding_offset: [u64; SET0_BINDINGS],
    pub desc_size: [u64; SET0_BINDINGS],
    pub count: [u32; SET0_BINDINGS],
}

impl Set0Geometry {
    pub fn new(
        binding_offset: [u64; SET0_BINDINGS],
        desc_size: [u64; SET0_BINDINGS],
        count: [u32; SET0_BINDINGS],
        layout_size: u64,
    ) -> Self {
        for b in 0..SET0_BINDINGS {
            let end = desc_size[b]
                .checked_mul(u64::from(count[b]))
                .and_then(|bytes| bytes.checked_add(binding_offset[b]));
            assert!(
                end.is_some_and(|end| end <= layout_size),
                "set0 binding {b}: offset {} + {} x {} B exceeds layout size {layout_size}",
                binding_offset[b],
                count[b],
                desc_size[b]
            );
        }
        Self {
            binding_offset,
            desc_size,
            count,
        }
    }

    pub fn slot_range(&self, binding: u32, elem: u32, n: u32) -> Option<Range<usize>> {
        let b = binding as usize;
        if b >= SET0_BINDINGS || elem.checked_add(n)? > self.count[b] {
            return None;
        }
        let size = self.desc_size[b];
        let start = self.binding_offset[b] + u64::from(elem) * size;
        let end = start + u64::from(n) * size;
        Some(usize::try_from(start).ok()?..usize::try_from(end).ok()?)
    }
}
