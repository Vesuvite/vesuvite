//! The records shaders read views from: 32 bytes for a view, 16 for a sampler. Every encoding is here, for the layer that writes them, the compiler and the replay.
//!
//! | Word | Buffer, constants | Image, ray structure | Null | Sampler |
//! |---|---|---|---|---|
//! | 0-1 | card address | [`ZEROS`] | [`ZEROS`] | slot, key low |
//! | 2 | bytes | number | 0 | key high |
//! | 3 | stride, tag byte | [`NUMBERED`], tag byte | tag byte | tag |
//! | 4 | slot, start | slot of the moment | 0 | |
//! | 5 | tag | tag | tag | |
//! | 6-7 | key | key | key | |

use crate::graphics_heap::{CARD, FED, TitleRange};

pub const VIEW_WORDS: usize = 8;
pub const VIEW_BYTES: u64 = VIEW_WORDS as u64 * 4;
pub const SAMPLER_WORDS: usize = 4;

pub const WORD_ADDRESS: usize = 0;
/// Bytes of memory, or the number of an image or ray structure: [`constants`] tells them apart.
pub const WORD_SIZE: usize = 2;
/// Stride, [`NUMBERED`], tag byte. Bits 20-23 stay 0.
pub const WORD_SHAPE: usize = 3;
/// Slot and start inside the storage descriptor: all a shader needs of a view it reads through a descriptor.
pub const WORD_SLOT: usize = 4;
pub const WORD_TAG: usize = 5;
pub const WORD_KEY: usize = 6;

pub const SAMPLER_WORD_SLOT: usize = 0;
pub const SAMPLER_WORD_KEY: usize = 1;
pub const SAMPLER_WORD_TAG: usize = 3;

/// The first word of the half that is loaded and stored whole: slot, tag and key.
pub const LAST_HALF: usize = WORD_SLOT;

pub const TAG: u32 = u32::from_le_bytes(*b"vVIE");
/// [`TAG`]'s top byte, in bits 24-31 of [`WORD_SHAPE`]: the first half says by itself that it is a record.
pub const TAG_BYTE: u32 = TAG & 0xff << 24;

/// Strides are below this; the bit itself is [`NUMBERED`].
pub const STRIDE_END: u32 = 1 << 19;
pub const STRIDE_MASK: u32 = STRIDE_END - 1;
/// In [`WORD_SHAPE`]: the slot can move, and [`WORD_SIZE`] is the number it is found by.
pub const NUMBERED: u32 = STRIDE_END;
/// Where in [`WORD_SLOT`] the bytes from the storage descriptor's start to the view's lie.
pub const START_SHIFT: u32 = 20;
/// Storage descriptors start on this many bytes.
pub const DESCRIPTOR_ALIGN: u64 = 16;
/// Stride of memory read by bytes: raw views.
pub const RAW_STRIDE: u32 = 1;
/// The stride of a constant view, as the console's descriptor has it: a row. It only shows where a program reads such a view by an element's number and does not say itself how far apart they lie, as with one it picks from the view heap.
pub const CONSTANT_STRIDE: u32 = 16;
/// Card addresses shaders reach raw end here (128 GiB).
pub const ADDRESS_END: u64 = 1 << 37;
/// Slots are below this; above them lies the start, and bits 24-31 stay 0.
pub const SLOT_END: u32 = 1 << 20;
pub const SLOT_MASK: u32 = SLOT_END - 1;
/// Null in every array of set 0, for ever, and so is the next one, its twin.
pub const NULL_SLOT: u32 = 0;
/// In the slot bits of a record of constants with bytes: nobody made a descriptor for them, and a bind whose shader needs one makes it. Address and size hold good. [`NULL_SLOT`]'s twin, null for ever, so a shader that reads the record itself finds nothing and never another view.
pub const UNMADE_SLOT: u32 = NULL_SLOT + 1;
/// The shaders' loop reports: a storage buffer its owner writes at start. No view gets it.
pub const LOOP_REPORT_SLOT: u32 = 2;
/// The first slot a view may get.
pub const FIRST_VIEW_SLOT: u32 = 3;

/// The block of zeros that records of nothing, images and ray structures name, so a shader that reads one as constants finds zeros. In the graphics heap's spare room.
pub const ZEROS: TitleRange = TitleRange { at: FED.end() + 0x2_0000, len: 128 << 10 };
/// 1,024 null records, for tables the title has not set and picks outside its view heap: push data name it by 32 bits. In the graphics heap's spare room.
pub const NULL_TABLE: TitleRange = TitleRange { at: FED.end() + 0x1_0000, len: 1024 * VIEW_BYTES };

const _: () = assert!(LAST_HALF * 4 == 16 && VIEW_WORDS * 4 == 32 && WORD_TAG >= LAST_HALF && WORD_KEY + 2 == VIEW_WORDS);
const _: () = assert!(CARD.holds(ZEROS.at, ZEROS.len) && ZEROS.end() <= ADDRESS_END && DESCRIPTOR_ALIGN <= 16);
const _: () = assert!(CARD.holds(NULL_TABLE.at, NULL_TABLE.len) && NULL_TABLE.end() <= ZEROS.at && NULL_TABLE.end() <= 1 << 32);
const _: () = assert!(SLOT_END == 1 << START_SHIFT);
const _: () = assert!(UNMADE_SLOT < LOOP_REPORT_SLOT && LOOP_REPORT_SLOT < FIRST_VIEW_SLOT);

/// What a view's record says beside its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    /// A buffer or constants: `size` bytes at card address `address`. Slot 0 where it has no descriptor.
    Memory { address: u64, size: u64, stride: u32, slot: u32 },
    /// An image or a ray structure: its slot follows its number.
    Numbered { number: u32, slot: u32 },
    Null,
}

/// Why a record cannot say something.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unfit {
    /// Memory at address 0, or of 0 bytes.
    NoMemory,
    /// Its last byte lies at or above [`ADDRESS_END`].
    PastAddresses,
    WideStride,
    /// 4 GiB or more.
    WideSize,
    WideSlot,
}

/// Why words are not a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Misread {
    /// The tag is missing in one half or both: an empty place, or another's words.
    NoTag,
    /// Tagged, but nothing [`pack`] writes.
    Damaged,
}

/// Bytes from the start of the storage descriptor that shows `address` to `address`.
pub const fn start_in_descriptor(address: u64) -> u32 {
    (address % DESCRIPTOR_ALIGN) as u32
}

const fn join(low: u32, high: u32) -> u64 {
    (high as u64) << 32 | low as u64
}

/// The record of `content` for the view `key`.
pub const fn pack(content: Content, key: u64) -> Result<[u32; VIEW_WORDS], Unfit> {
    pack_with_zeros(content, key, ZEROS.at)
}

/// [`pack`] naming `zeros` as the card address of the zero block (for relocated `< 4 GiB` graphics heaps).
pub const fn pack_with_zeros(content: Content, key: u64, zeros: u64) -> Result<[u32; VIEW_WORDS], Unfit> {
    let (address, size, shape, slot, start) = match content {
        Content::Memory { address, size, stride, slot } => {
            if address == 0 || size == 0 {
                return Err(Unfit::NoMemory);
            }
            if address >= ADDRESS_END || size > ADDRESS_END - address {
                return Err(Unfit::PastAddresses);
            }
            if size > u32::MAX as u64 {
                return Err(Unfit::WideSize);
            }
            if stride >= STRIDE_END {
                return Err(Unfit::WideStride);
            }
            (address, size as u32, stride, slot, start_in_descriptor(address))
        }
        Content::Numbered { number, slot } => (zeros, number, NUMBERED, slot, 0),
        Content::Null => return Ok(null_with_zeros(key, zeros)),
    };
    if slot >= SLOT_END {
        return Err(Unfit::WideSlot);
    }
    Ok(words(address, size, shape, slot | start << START_SHIFT, key))
}

/// The null record of the view `key`: reads find zeros, and no slot shows anything.
pub const fn null(key: u64) -> [u32; VIEW_WORDS] {
    null_with_zeros(key, ZEROS.at)
}

/// [`null`] naming `zeros` as the card address of the zero block.
pub const fn null_with_zeros(key: u64, zeros: u64) -> [u32; VIEW_WORDS] {
    words(zeros, 0, 0, 0, key)
}

const fn words(address: u64, size: u32, shape: u32, slot_and_start: u32, key: u64) -> [u32; VIEW_WORDS] {
    [address as u32, (address >> 32) as u32, size, shape | TAG_BYTE, slot_and_start, TAG, key as u32, (key >> 32) as u32]
}

/// The view and its key a record says.
pub fn unpack(record: [u32; VIEW_WORDS]) -> Result<(Content, u64), Misread> {
    let [low, high, size, shape, slot_and_start, tag, key_low, key_high] = record;
    if tag != TAG || shape & 0xff << 24 != TAG_BYTE {
        return Err(Misread::NoTag);
    }
    let slot = slot_and_start & SLOT_MASK;
    let content = if shape & NUMBERED != 0 {
        Content::Numbered { number: size, slot }
    } else if size == 0 {
        Content::Null
    } else {
        Content::Memory { address: join(low, high), size: u64::from(size), stride: shape & STRIDE_MASK, slot }
    };
    let key = join(key_low, key_high);
    if pack(content, key) == Ok(record) { Ok((content, key)) } else { Err(Misread::Damaged) }
}

/// The card address and bytes a reader of constants finds in a record's first half; `None` for an empty place. An image or ray structure is a null view to it: its [`WORD_SIZE`] is a number, not bytes.
pub const fn constants(first_half: [u32; LAST_HALF]) -> Option<(u64, u32)> {
    let [low, high, size, shape] = first_half;
    if shape & 0xff << 24 != TAG_BYTE {
        None
    } else if shape & NUMBERED != 0 {
        Some((ZEROS.at, 0))
    } else {
        Some((join(low, high), size))
    }
}

/// The key in a view record's last half, read whole; `None` for an empty place.
pub const fn key_of(last_half: [u32; VIEW_WORDS - LAST_HALF]) -> Option<u64> {
    let [_slot, tag, low, high] = last_half;
    if tag == TAG { Some(join(low, high)) } else { None }
}

/// The record of a sampler: its slot and key.
pub const fn pack_sampler(slot: u32, key: u64) -> [u32; SAMPLER_WORDS] {
    [slot, key as u32, (key >> 32) as u32, TAG]
}

/// The slot and key of a sampler's record; `None` for an empty place.
pub const fn unpack_sampler(record: [u32; SAMPLER_WORDS]) -> Option<(u32, u64)> {
    let [slot, low, high, tag] = record;
    if tag == TAG { Some((slot, join(low, high))) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: u64 = 0xC123_4567_89AB_CDEF;

    fn memory(address: u64, size: u64, stride: u32) -> Content {
        Content::Memory { address, size, stride, slot: 7 }
    }

    #[test]
    fn what_goes_in_comes_out() {
        for content in [
            memory(0x2134_5678, 0x1230, 48),
            memory(0x2134_567d, 1, RAW_STRIDE),
            memory(ADDRESS_END - 4096, 4096, STRIDE_END - 1),
            memory(1 << 32, u64::from(u32::MAX), 0),
            Content::Memory { address: 16, size: 4, stride: 4, slot: 0 },
            Content::Numbered { number: 0, slot: 0 },
            Content::Numbered { number: u32::MAX, slot: SLOT_END - 1 },
            Content::Null,
        ] {
            for key in [KEY, 0, u64::MAX] {
                assert_eq!(unpack(pack(content, key).unwrap()), Ok((content, key)));
            }
        }
        assert_eq!(unpack_sampler(pack_sampler(2047, KEY)), Some((2047, KEY)));
    }

    #[test]
    fn what_does_not_fit_is_refused_at_its_exact_limit() {
        let refused = |content| pack(content, KEY).unwrap_err();
        assert_eq!(refused(memory(ADDRESS_END, 4, 4)), Unfit::PastAddresses);
        assert_eq!(refused(memory(ADDRESS_END - 4, 5, 4)), Unfit::PastAddresses, "its last byte");
        assert_eq!(refused(memory(u64::MAX, u64::MAX, 4)), Unfit::PastAddresses);
        assert_eq!(refused(memory(4096, 4, STRIDE_END)), Unfit::WideStride);
        assert_eq!(refused(memory(4096, 1 << 32, 4)), Unfit::WideSize);
        assert_eq!((refused(memory(0, 4, 4)), refused(memory(4096, 0, 4))), (Unfit::NoMemory, Unfit::NoMemory));
        assert_eq!(refused(Content::Numbered { number: 1, slot: SLOT_END }), Unfit::WideSlot);
        assert_eq!(refused(Content::Memory { address: 4096, size: 4, stride: 4, slot: 1 << 31 }), Unfit::WideSlot);
    }

    #[test]
    fn a_descriptor_starts_on_its_grid_and_the_record_says_how_far_the_view_is_in() {
        for off in 0..16 {
            let record = pack(memory(0x2100_0000 + off, 64, 4), KEY).unwrap();
            assert_eq!(u64::from(record[WORD_SLOT]), off << START_SHIFT | 7);
            assert_eq!(record[WORD_SHAPE], TAG_BYTE | 4, "nothing between stride and tag");
        }
    }

    #[test]
    fn constants_read_from_an_image_or_nothing_are_zeros_of_no_bytes() {
        let read = |record: [u32; VIEW_WORDS]| {
            let [first @ .., _, _, _, _] = record;
            constants(first)
        };
        for number in [0, 1, 4096, u32::MAX] {
            for slot in [0, SLOT_END - 1] {
                let record = pack(Content::Numbered { number, slot }, KEY).unwrap();
                assert_eq!(join(record[0], record[1]), ZEROS.at, "loaded without a look at the kind");
                assert_eq!(read(record), Some((ZEROS.at, 0)));
            }
        }
        assert_eq!(read(null(KEY)), Some((ZEROS.at, 0)));
        assert_eq!(read(pack(memory(0x1_2100_0100, 256, RAW_STRIDE), KEY).unwrap()), Some((0x1_2100_0100, 256)));
        assert_eq!(read([0; VIEW_WORDS]), None);
        let mut at_nothing = pack(Content::Numbered { number: 3, slot: 7 }, KEY).unwrap();
        at_nothing[..2].fill(0);
        assert_eq!(unpack(at_nothing), Err(Misread::Damaged), "an image that names address 0");
    }

    #[test]
    fn words_that_are_no_record_are_not_read_as_one() {
        let good = pack(memory(0x2100_0008, 64, 4), KEY).unwrap();
        let with = |word: usize, value: u32| {
            let mut words = good;
            words[word] = value;
            unpack(words)
        };
        assert_eq!(unpack([0; VIEW_WORDS]), Err(Misread::NoTag));
        assert_eq!(with(WORD_TAG, 0), Err(Misread::NoTag));
        assert_eq!(with(WORD_SHAPE, 0), Err(Misread::NoTag));
        assert_eq!(with(WORD_ADDRESS, 0x2100_0000), Err(Misread::Damaged), "the start is of another address");
        for not_its_start in [0, 1, 15] {
            assert_eq!(with(WORD_SLOT, not_its_start << START_SHIFT | 7), Err(Misread::Damaged));
        }
        assert_eq!(with(WORD_SLOT, good[WORD_SLOT] | 1 << 24), Err(Misread::Damaged));
        assert_eq!(with(WORD_SHAPE, good[WORD_SHAPE] | 1 << 20), Err(Misread::Damaged));
        let mut image = pack(Content::Numbered { number: 3, slot: 7 }, KEY).unwrap();
        image[WORD_SLOT] |= 1 << START_SHIFT;
        assert_eq!(unpack(image), Err(Misread::Damaged), "an image has no start");
        let mut null = null(KEY);
        null[WORD_ADDRESS] = 0;
        assert_eq!(unpack(null), Err(Misread::Damaged), "a null record names the zeros");
        assert_eq!(unpack_sampler([5, 1, 1, 0]), None);
    }
}
