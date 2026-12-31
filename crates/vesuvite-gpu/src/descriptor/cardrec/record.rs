//! From a title view to the record the card reads.

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{self, Content, SAMPLER_WORDS, STRIDE_END, Unfit, VIEW_WORDS, WORD_SHAPE, WORD_TAG};

use crate::descriptor::host::{buffer_range, constant_bytes, view_stride};
use crate::descriptor::stripes::read_words;
use crate::descriptor::{View, structure_address};
use crate::object::This;

pub(super) mod links;

#[cfg(test)]
#[path = "record_tests.rs"]
mod record_tests;
#[cfg(test)]
#[path = "record_vsharp_tests.rs"]
mod record_vsharp_tests;

/// Title memory a buffer or constant view shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shown {
    /// Title address of the view's first byte.
    pub(crate) at: u64,
    /// Bytes: of a buffer view cut at the end of the title's buffer, of constants as their host view has them.
    pub(crate) size: u64,
    pub(crate) stride: u32,
}

/// The kind of record a title view gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shows {
    Memory(Shown),
    /// An image, whether it is made yet or not.
    Image,
    /// The ray structure at this title address.
    Structure(u64),
    Sampler,
    Null,
}

/// What `view` shows. A stride no record holds is refused here (said, counted), before today's judgement calls such a view null.
pub(crate) fn shows(view: &View) -> Shows {
    if let Some(at) = structure_address(view) {
        return if at == 0 { Shows::Null } else { Shows::Structure(at) };
    }
    match view {
        View::Sampler(_) | View::ConsoleSampler(_) => Shows::Sampler,
        View::Constant(at, size) => memory(*at, u64::from(constant_bytes(*size)), vesuvite_gpu_abi::CONSTANT_STRIDE),
        View::Shader(0, _) | View::Unordered(0, ..) => Shows::Null,
        View::Shader(r, _) | View::Unordered(r, ..) if crate::resource::buffer_bytes(*r as This).is_none() => Shows::Image,
        View::Placed(_, resource, _) if resource[0] != 1 => Shows::Image,
        View::Shader(..) | View::Unordered(..) | View::Placed(..) => {
            // 0 for a buffer viewed as something else, as in today's slots.
            let stride = view_stride(view).unwrap_or(0);
            if stride >= STRIDE_END {
                refuse(Unfit::WideStride, view);
                return Shows::Null;
            }
            buffer_range(view).map_or(Shows::Null, |(at, size)| memory(at, size, stride))
        }
    }
}

fn memory(at: u64, size: u64, stride: u32) -> Shows {
    if size == 0 || crate::shadow::in_null_page(at) { Shows::Null } else { Shows::Memory(Shown { at, size, stride }) }
}

/// The number of an image or ray structure and its slot of the moment, given by the one link of a view to what it names (`link`, a child module of this one). No other way to an image's record.
#[must_use]
#[derive(Debug)]
pub(crate) struct Linked {
    number: u32,
    slot: u32,
}

impl Linked {
    /// The number that shows slot 0 for ever: of a view at a place nobody counts, and of one past the last number.
    pub(crate) const NULL: Self = Self { number: 0, slot: view_record::NULL_SLOT };

    /// Private: only this module and its children link.
    fn new(number: u32, slot: u32) -> Self {
        Self { number, slot }
    }
}

/// A view's 32 bytes. Its last 16 hold slot, tag and key, and are stored whole.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Record([u32; VIEW_WORDS]);

impl Record {
    /// `shown`, whose first byte the card has at `card`; `slot` 0 where it has no descriptor. What does not fit is said, counted and null.
    pub(crate) fn memory(shown: Shown, card: u64, slot: u32, key: u64) -> Self {
        Self::fitted(Content::Memory { address: card, size: shown.size, stride: shown.stride, slot }, key)
    }

    /// An image or ray structure.
    pub(crate) fn image(linked: Linked, key: u64) -> Self {
        let Linked { number, slot } = linked;
        Self::fitted(Content::Numbered { number, slot }, key)
    }

    pub(crate) fn null(key: u64) -> Self {
        Self(view_record::null_with_zeros(key, crate::fixed::zeros_card()))
    }

    pub(super) const fn of(words: [u32; VIEW_WORDS]) -> Self {
        Self(words)
    }

    /// The record that lies at title address `handle` now.
    pub(super) fn at(handle: u64) -> Self {
        Self(read_words(handle))
    }

    /// Whether it is a view's.
    pub(super) const fn tagged(&self) -> bool {
        self.0[WORD_TAG] == view_record::TAG && self.0[WORD_SHAPE] & 0xff << 24 == view_record::TAG_BYTE
    }

    /// The words of `records`.
    pub(super) const fn all_words(records: &[Self]) -> &[[u32; VIEW_WORDS]] {
        // SAFETY: a record is its words, and lies on a wider boundary.
        unsafe { std::slice::from_raw_parts(records.as_ptr().cast(), records.len()) }
    }

    fn fitted(content: Content, key: u64) -> Self {
        match view_record::pack_with_zeros(content, key, crate::fixed::zeros_card()) {
            Ok(words) => Self(words),
            Err(why) => {
                refuse(why, &(content, key));
                Self::null(key)
            }
        }
    }

    pub(crate) const fn words(self) -> [u32; VIEW_WORDS] {
        self.0
    }
}

/// A sampler's 16 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SamplerRecord([u32; SAMPLER_WORDS]);

impl SamplerRecord {
    pub(crate) const fn new(slot: u32, key: u64) -> Self {
        Self(view_record::pack_sampler(slot, key))
    }

    pub(crate) const fn words(self) -> [u32; SAMPLER_WORDS] {
        self.0
    }
}

/// The count of records made null because of `why`.
pub(crate) fn refused(why: Unfit) -> &'static FaultCounter {
    const fn counter(name: &'static str, what: &'static str) -> FaultCounter {
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", name).what(what)
    }
    static NO_MEMORY: FaultCounter = counter("no_memory", "view records made null: card address 0 or no bytes");
    static PAST_128_GIB: FaultCounter = counter("past_128_gib", "view records made null: memory at or above 128 GiB on the card");
    static WIDE_STRIDE: FaultCounter = counter("wide_stride", "view records made null: stride of 512 KiB or more");
    static WIDE_SIZE: FaultCounter = counter("wide_size", "view records made null: 4 GiB or more");
    static WIDE_SLOT: FaultCounter = counter("wide_slot", "view records made null: slot past the bits a record has for it");
    match why {
        Unfit::NoMemory => &NO_MEMORY,
        Unfit::PastAddresses => &PAST_128_GIB,
        Unfit::WideStride => &WIDE_STRIDE,
        Unfit::WideSize => &WIDE_SIZE,
        Unfit::WideSlot => &WIDE_SLOT,
    }
}

fn refuse(why: Unfit, what: &dyn std::fmt::Debug) {
    let count = refused(why).hit();
    if should_warn_pow2(count) {
        tracing::error!(?why, ?what, count, "view record: does not fit, made null (counted; said at each count that doubles)");
    }
}
