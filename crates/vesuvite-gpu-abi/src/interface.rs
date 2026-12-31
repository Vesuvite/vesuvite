//! What the compiler and the host agree on about how a shader finds its descriptors. Part of a shader's identity.

use crate::graphics_heap::HELD;
use crate::push_plan;
use crate::view_record::{self, NULL_TABLE, VIEW_BYTES, ZEROS};

/// Raised with any change of a record, the push plan or the host block.
pub const INTERFACE_REVISION: u32 = 1;

/// Where one is asked for as an `Option`, `None` is refused: nobody binds a shader without one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderInterface {
    /// Records in the title's own tables, and push data by a plan ([`crate::push_plan`]).
    Records {
        /// Upper word of a card address whose lower word is a title address: 0 where both are the same.
        k_high: u32,
    },
}

/// Places of the title's view heap. A pick at or above it reads [`NULL_PLACE`]: the memory behind the last place is the title's.
pub const VIEW_HEAP_PLACES: u32 = (HELD.len / VIEW_BYTES) as u32;
/// The first record of [`NULL_TABLE`], counted in records from the view heap's first.
pub const NULL_PLACE: u32 = ((NULL_TABLE.at - HELD.at) / VIEW_BYTES) as u32;

/// Where the words of the host block lie, in bytes. A new word goes to the end.
pub mod host_block {
    pub const ZEROS: u32 = 0;
    pub const SINK: u32 = 8;
    pub const VIEW_HEAP: u32 = 16;
    pub const RT_COUNTS: u32 = 32;
    pub const FAULT_RING: u32 = 40;
    /// One word; every other field is an address of two.
    pub const FAULT_RING_SIZE: u32 = 48;
    pub const POSITIONS: u32 = 56;
    pub const BYTES: u32 = 128;
}

/// Every number of the interface that a shader under [`ShaderInterface::Records`] has compiled in. What a plan says of one shader is not here: it follows from the shader.
pub const fn compiled_numbers() -> [u32; 28] {
    [
        INTERFACE_REVISION,
        VIEW_HEAP_PLACES,
        NULL_PLACE,
        ZEROS.at as u32,
        (ZEROS.at >> 32) as u32,
        VIEW_BYTES as u32,
        view_record::WORD_ADDRESS as u32,
        view_record::WORD_SIZE as u32,
        view_record::WORD_SHAPE as u32,
        view_record::WORD_SLOT as u32,
        view_record::TAG,
        view_record::SLOT_MASK,
        view_record::STRIDE_MASK,
        view_record::NUMBERED,
        view_record::START_SHIFT,
        view_record::NULL_SLOT,
        view_record::LOOP_REPORT_SLOT,
        host_block::ZEROS,
        host_block::SINK,
        host_block::VIEW_HEAP,
        host_block::RT_COUNTS,
        host_block::FAULT_RING,
        host_block::FAULT_RING_SIZE,
        host_block::POSITIONS,
        push_plan::HOST_BLOCK_AT as u32,
        push_plan::QUAD_MASK_AT as u32,
        push_plan::ROOTS_AT as u32,
        (push_plan::STAGE_SPLIT as u32) << 8 | push_plan::PUSH_WORDS as u32,
    ]
}

/// What a shader's key holds of `numbers`, which are [`compiled_numbers`].
pub fn digest(numbers: &[u32]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"vesuvite-shader-interface/1");
    for number in numbers {
        hash.update(&number.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pick_outside_the_heap_lands_on_the_first_null_record() {
        assert_eq!((VIEW_HEAP_PLACES, NULL_PLACE), (360_448, 6_064_128), "interface.md, version 1: frozen");
        let place = |place: u32| HELD.at + u64::from(place) * VIEW_BYTES;
        assert_eq!(place(VIEW_HEAP_PLACES), HELD.end());
        assert_eq!(place(NULL_PLACE), NULL_TABLE.at);
    }

    #[test]
    fn each_number_changed_alone_gives_another_digest() {
        let numbers = compiled_numbers();
        let mut seen = std::collections::HashSet::from([digest(&numbers)]);
        for at in 0..numbers.len() {
            let mut changed = numbers;
            changed[at] ^= 1;
            assert!(seen.insert(digest(&changed)), "number {at}");
        }
    }
}
