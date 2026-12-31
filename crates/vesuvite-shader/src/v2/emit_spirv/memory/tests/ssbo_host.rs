/// Host fixture of [`super::spv_eval`]: table 0 in memory, whose entries 0 and 1 are the views `SRC` and `DST`, and the view heap, which
/// shows `SRC` at the place of that number; every other record is null. A root view at root parameter 1 is `ROOT_BYTES` bytes at `ROOT`.
use vesuvite_gpu_abi::interface::host_block;
use vesuvite_gpu_abi::push_plan::ROOTS_AT;
use vesuvite_gpu_abi::view_record::{START_SHIFT, VIEW_BYTES, WORD_SHAPE, WORD_SIZE, WORD_SLOT};
pub const SRC: u64 = 8;
pub const DST: u64 = 10;
pub const NULL: u64 = vesuvite_gpu_abi::view_record::NULL_SLOT as u64;
const ROOT: u64 = 0x6_0000;
const ROOT_BYTES: u64 = 4096;
const TABLE: u64 = 0x2C00_0040;
const BLOCK: u64 = 0x1000;
const HEAP: u64 = 0x40_0000;

/// The host block's address and the root words: table 0, and the root view behind it.
pub fn push(i: u64) -> u32 {
    match i {
        0 => BLOCK as u32,
        1 => 0,
        _ if i == u64::from(ROOTS_AT) => TABLE as u32,
        _ if i == u64::from(ROOTS_AT) + 1 => ROOT as u32,
        _ if i == u64::from(ROOTS_AT) + 2 => (ROOT >> 32) as u32,
        _ => panic!("push word {i}: neither the host block nor a root word"),
    }
}

/// The records, with `shift` and `stride` as those of `SRC`.
pub fn psb(address: u64, shift: u32, stride: u32) -> Option<u32> {
    if let Some(at) = address.checked_sub(BLOCK).filter(|&at| at < u64::from(host_block::BYTES)) {
        return Some(if at == u64::from(host_block::VIEW_HEAP) { HEAP as u32 } else { 0 });
    }
    if let Some(at) = address.checked_sub(ROOT).filter(|&at| at < ROOT_BYTES) {
        return Some(root_word(at / 4));
    }
    let of = |base: u64| address.checked_sub(base).filter(|&at| at < 128 * VIEW_BYTES);
    let (at, heap) = of(TABLE).map(|at| (at, false)).or_else(|| of(HEAP).map(|at| (at, true)))?;
    let (entry, word) = (at / VIEW_BYTES, (at % VIEW_BYTES / 4) as usize);
    let (slot, shift, stride) = match (heap, entry) {
        (false, 0) | (true, SRC) => (SRC as u32, shift, stride),
        (false, 1) => (DST as u32, 0, 0),
        _ => return Some(0),
    };
    Some(match word {
        WORD_SLOT => slot | shift << START_SHIFT,
        WORD_SHAPE => stride,
        WORD_SIZE => 1 << 22,
        _ => 0,
    })
}

/// Word `i` of slot `s`: distinct per slot and dword.
pub fn word(s: u64, i: u64) -> u32 {
    (s * 1000 + i + 1) as u32
}

/// Dword `i` of the root view, none of which is a word of a slot.
pub fn root_word(i: u64) -> u32 {
    0x50_0000 + i as u32
}
