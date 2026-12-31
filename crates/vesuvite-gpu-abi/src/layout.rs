pub const SET_BINDLESS: u32 = 0;
pub const BIND_SAMPLED_IMAGE: u32 = 0;
pub const BIND_STORAGE_IMAGE: u32 = 1;
pub const BIND_STORAGE_BUFFER: u32 = 2;
pub const BIND_UNIFORM_TEXEL: u32 = 3;
pub const BIND_SAMPLER_HEAP: u32 = 4;
pub const BIND_TLAS: u32 = 5;
pub const BIND_STORAGE_TEXEL: u32 = 6;

pub const SET_SAMPLERS_STAGE0: u32 = 1;
pub const SET_SAMPLERS_PS: u32 = 2;

pub const MAX_VIEW_SLOTS_PORTABLE: u32 = 1_000_000;
pub const MAX_VIEW_SLOTS_UNCAPPED: u32 = 1 << 21;
pub const MAX_SAMPLER_SLOTS: u32 = 2048;
/// Views in every array of the final set 0: the one number for the engine's slots, the set, its layout and its card memory. Part of every name of a driver binary under the records interface ([`crate::records_layout`]): a new one remakes those binaries and keeps the shaders. An RTX 4090 has room for 524,288 and no more.
pub const FINAL_VIEW_SLOTS: u32 = 3 << 17;

pub const PUSH_CONSTANTS_SIZE: u32 = 128;
/// The push data of the records interface ([`crate::push_plan`]).
pub const RECORDS_PUSH_SIZE: u32 = crate::push_plan::PUSH_WORDS as u32 * 4;
pub const INLINE_USER_DATA_CS: u32 = 28;
pub const INLINE_USER_DATA_GFX: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BdaBuffer {
    pub addr: u64,
    pub size_bytes: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<BdaBuffer>() == 16);
