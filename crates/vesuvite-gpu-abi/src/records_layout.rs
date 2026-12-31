//! What the pipeline layouts of the records interface are made of, in one place. The backend makes them of [`RecordsLayout::ours`], and every name of a driver binary holds [`RecordsLayout::digest`]: the content keys, and the aliases that find a binary without its code. So a name found is a binary that fits the layout, and a layout that changes makes every binary anew.
//!
//! No shader has any of it compiled in, so it is no part of a shader's identity.

use crate::graphics_heap::ROOM;
use crate::interface::INTERFACE_REVISION;
use crate::layout::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, FINAL_VIEW_SLOTS, MAX_SAMPLER_SLOTS,
    RECORDS_PUSH_SIZE,
};

/// Uniform windows on the title's graphics heap, so that a constant is read through a descriptor nobody has to write: one each so many bytes.
pub const WINDOW_STEP: u64 = 32 << 10;
pub const WINDOWS: u32 = (ROOM.len / WINDOW_STEP) as u32;
pub const BIND_WINDOWS: u32 = BIND_STORAGE_TEXEL + 1;

const _: () = assert!(WINDOWS == 6144 && ROOM.len.is_multiple_of(WINDOW_STEP));

/// The kind of descriptor in an array of the final set 0, by its number in Vulkan (`VkDescriptorType`), as the backend takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ArrayKind {
    Samplers = 0,
    SampledImages = 2,
    StorageImages = 3,
    UniformTexels = 4,
    StorageTexels = 5,
    UniformWindows = 6,
    StorageBuffers = 7,
    /// One [`Self::StorageBuffers`] where the device traces no rays.
    Structures = 1_000_150_000,
}

/// `VK_SHADER_STAGE_ALL`.
const ALL_STAGES: u32 = 0x7fff_ffff;
/// `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT`.
const PARTIALLY_BOUND: u32 = 4;
/// `VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT` and `VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT`.
const WRITTEN_WHILE_USED: u32 = 1 | 2;
/// `VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT`.
const INDEPENDENT_SETS: u32 = 2;
/// `VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`.
const DESCRIPTOR_BUFFER: u32 = 0x10;
/// `VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT`.
const UPDATE_AFTER_BIND_POOL: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LayoutArray {
    pub binding: u32,
    pub kind: ArrayKind,
    pub count: u32,
}

pub const ARRAYS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecordsLayout {
    /// Set 0, in order of their bindings.
    pub arrays: [LayoutArray; ARRAYS],
    /// Vulkan's flags of each binding, and of the set.
    pub binding_flags: u32,
    /// Those of the windows, where they are others.
    pub window_flags: Option<u32>,
    pub set_flags: u32,
    /// The stages that see set 0 and the push data.
    pub stages: u32,
    pub push_bytes: u32,
    /// Vulkan's flags of a graphics pipeline's layout, where the device links libraries (else none), and of a compute pipeline's.
    pub graphics_flags: u32,
    pub compute_flags: u32,
}

impl RecordsLayout {
    /// The one of this build whose sets lie in descriptor buffers.
    pub const OURS: Self = Self::of(FINAL_VIEW_SLOTS, false);
    /// The one with plain descriptor sets.
    pub const PLAIN: Self = Self::of(FINAL_VIEW_SLOTS, true);

    pub const fn ours(plain: bool) -> &'static Self {
        if plain { &Self::PLAIN } else { &Self::OURS }
    }

    /// Vulkan's flags of an array of `kind`.
    pub fn flags_of(&self, kind: ArrayKind) -> u32 {
        self.window_flags.filter(|_| kind == ArrayKind::UniformWindows).unwrap_or(self.binding_flags)
    }

    /// With `slots` views in each array of views, as plain descriptor sets or in descriptor buffers.
    pub const fn of(slots: u32, plain: bool) -> Self {
        const fn array(binding: u32, kind: ArrayKind, count: u32) -> LayoutArray {
            LayoutArray { binding, kind, count }
        }
        Self {
            arrays: [
                array(BIND_SAMPLED_IMAGE, ArrayKind::SampledImages, slots),
                array(BIND_STORAGE_IMAGE, ArrayKind::StorageImages, slots),
                array(BIND_STORAGE_BUFFER, ArrayKind::StorageBuffers, slots),
                array(BIND_UNIFORM_TEXEL, ArrayKind::UniformTexels, slots),
                array(BIND_SAMPLER_HEAP, ArrayKind::Samplers, MAX_SAMPLER_SLOTS),
                array(BIND_TLAS, ArrayKind::Structures, slots),
                array(BIND_STORAGE_TEXEL, ArrayKind::StorageTexels, slots),
                array(BIND_WINDOWS, ArrayKind::UniformWindows, WINDOWS),
            ],
            binding_flags: if plain { PARTIALLY_BOUND | WRITTEN_WHILE_USED } else { PARTIALLY_BOUND },
            // They are written once, before the first list.
            window_flags: if plain { Some(PARTIALLY_BOUND) } else { None },
            set_flags: if plain { UPDATE_AFTER_BIND_POOL } else { DESCRIPTOR_BUFFER },
            stages: ALL_STAGES,
            push_bytes: RECORDS_PUSH_SIZE,
            graphics_flags: INDEPENDENT_SETS,
            compute_flags: 0,
        }
    }

    /// Of everything a pipeline layout is made of, and of `k_high`, the upper half of the card addresses.
    pub fn digest(&self, k_high: u32) -> [u8; 32] {
        // By name: a new field does not compile until it is in here.
        let Self { arrays, binding_flags, window_flags, set_flags, stages, push_bytes, graphics_flags, compute_flags } = self;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"vesuvite-records-layout-v3");
        for number in [INTERFACE_REVISION, k_high, *binding_flags, *set_flags, *stages, *push_bytes, *graphics_flags, *compute_flags, ARRAYS as u32] {
            hasher.update(&number.to_le_bytes());
        }
        for &LayoutArray { binding, kind, count } in arrays {
            for number in [binding, kind as u32, count] {
                hasher.update(&number.to_le_bytes());
            }
        }
        if let Some(flags) = window_flags {
            hasher.update(b"windows");
            hasher.update(&flags.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_part_of_the_layout_and_k_changes_the_digest() {
        let mut all = vec![RecordsLayout::OURS.digest(0), RecordsLayout::OURS.digest(1), RecordsLayout::of(1 << 18, false).digest(0), RecordsLayout::PLAIN.digest(0)];
        let mut other = |change: fn(&mut RecordsLayout)| {
            let mut layout = RecordsLayout::OURS;
            change(&mut layout);
            all.push(layout.digest(0));
        };
        other(|layout| layout.push_bytes += 4);
        other(|layout| layout.binding_flags |= 1);
        other(|layout| layout.window_flags = Some(1));
        other(|layout| layout.window_flags = Some(4));
        other(|layout| layout.set_flags = 2);
        other(|layout| layout.stages = 0x20);
        other(|layout| layout.graphics_flags = 0);
        other(|layout| layout.compute_flags = 2);
        other(|layout| layout.arrays[7].count -= 1);
        other(|layout| layout.arrays[4].count *= 2);
        other(|layout| layout.arrays[7].binding += 1);
        other(|layout| layout.arrays[7].kind = ArrayKind::StorageBuffers);
        let distinct: std::collections::HashSet<_> = all.iter().collect();
        assert_eq!(distinct.len(), 16);
    }

    #[test]
    fn the_arrays_stand_in_order_of_their_bindings() {
        assert!(RecordsLayout::OURS.arrays.iter().enumerate().all(|(at, array)| array.binding as usize == at));
    }
}
