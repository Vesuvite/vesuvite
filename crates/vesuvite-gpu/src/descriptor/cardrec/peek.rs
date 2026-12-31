//! What a shader finds behind a record, for the check of late packets: looked up only. Nothing is made, counted or marked.
//!
//! A slot is asked what it shows, and memory where the card has it: at the title's own address by that address, in a copy by the copy and the place in it. So a slot given to another view and an address of a copy that title memory has no more are both another answer than before.

use std::sync::Arc;

use vesuvite_gpu_abi::view_record::{LAST_HALF, NULL_SLOT, NUMBERED, SLOT_MASK, TAG, TAG_BYTE, WORD_ADDRESS, WORD_SHAPE, WORD_SIZE, WORD_SLOT, WORD_TAG, key_of};

use super::at_bind::shown_in;
use super::now::ShownId;
use super::places::Words;
use super::record::{Shown, Shows, shows};
use crate::descriptor::host::{buffer_extent, constant_place, constants_read};
use crate::descriptor::View;
use crate::descriptor::held::view_held;
use crate::packets::check::Skipped;
use crate::packets::check::slots::{Backing, Would};
use crate::shadow::{Peeked, Shadow, peek};

/// What a record says, as far as a shader reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Says {
    Nothing,
    /// An image or ray structure in this slot.
    Slot(u32),
    /// Memory of the view under this key, at a card address.
    Memory { key: u64, card: u64 },
    /// Memory of the view under this key, which the record names no place of: the bind finds it.
    Homeless { key: u64 },
}

impl Says {
    pub(crate) fn of(record: &Words) -> Self {
        let [.., a, b, c, d] = *record;
        let tagged = record[WORD_TAG] == TAG && record[WORD_SHAPE] & 0xff << 24 == TAG_BYTE;
        const { assert!(LAST_HALF + 4 == vesuvite_gpu_abi::view_record::VIEW_WORDS) };
        let Some(key) = key_of([a, b, c, d]).filter(|_| tagged) else { return Self::Nothing };
        let slot = record[WORD_SLOT] & SLOT_MASK;
        match (record[WORD_SHAPE] & NUMBERED != 0, slot) {
            (true, NULL_SLOT) => Self::Nothing,
            (true, slot) => Self::Slot(slot),
            (false, _) if record[WORD_SIZE] == 0 => Self::Nothing,
            (false, NULL_SLOT) => Self::Homeless { key },
            (false, _) => Self::Memory { key, card: u64::from(record[WORD_ADDRESS + 1]) << 32 | u64::from(record[WORD_ADDRESS]) },
        }
    }
}

/// What a bind that read `record` now would have its shaders find.
pub(crate) fn would(record: &Words) -> Would {
    let is = |shown: Option<Backing>, why| shown.map_or(Would::Not(why), Would::Is);
    match Says::of(record) {
        Says::Nothing => Would::Is(Backing::Null("the record of no view, or of one that shows nothing")),
        Says::Slot(slot) => is(slot_shows(slot), Skipped::SlotUntold),
        Says::Memory { key, card } => is(memory_shows(key, card), Skipped::ViewGone),
        Says::Homeless { key } => memory_of(key).map_or(Would::Not(Skipped::ViewGone), |(view, shown)| homeless(&view, &shown)),
    }
}

/// The image or ray structure in `slot`; none if it shows neither. Takes lock C.
pub(crate) fn slot_shows(slot: u32) -> Option<Backing> {
    let (image, _) = shown_in(slot)?;
    Some(match image.id() {
        ShownId::Image(image) => Backing::Image(image),
        ShownId::Structure(top) => Backing::Structure(top.raw()),
    })
}

/// The view under `key` with no object of the title's in it, and the memory it shows, as a bind reads it: also once its object has ended, as long as a list of then lives. None if it ended before that or shows no memory.
fn memory_of(key: u64) -> Option<(View, Shown)> {
    let view = view_held(key)?.view();
    match shows(&view) {
        Shows::Memory(shown) => Some((view, shown)),
        _ => None,
    }
}

/// The memory of the view under `key`, which a shader reads at `card`; none if the view has ended or shows no memory.
pub(crate) fn memory_shows(key: u64, card: u64) -> Option<Backing> {
    let (view, shown) = memory_of(key)?;
    let copy = if card == shown.at { None } else { today(&view, &shown).ok() };
    Some(place(&shown, card, copy.as_deref()))
}

/// Memory `shown` at `card`: `copy` is the one that title memory has now.
fn place(shown: &Shown, card: u64, copy: Option<&Shadow>) -> Backing {
    match copy.filter(|copy| card != shown.at && copy.gpu(shown.at) == card) {
        Some(copy) => Backing::buffer(copy, shown.at, shown.size),
        None => Backing::Card(card),
    }
}

/// What a bind asks for the copy of `view`, which shows `len` bytes at `at`, in the order of `buffer_copy`: the whole resource, then the bytes shown. Each looked up only: the first copy, or one that would be made, is the bind's answer, and one refused leads to the next.
pub(crate) fn looks(view: &View, at: u64, len: u64) -> impl Iterator<Item = Peeked> {
    let extent = match *view {
        View::Constant(at, size) => Some((at, u64::from(size))),
        _ => buffer_extent(view).filter(|&(base, width)| at >= base && at - base < width.max(1)),
    };
    let shown = Some((at, len)).filter(|_| !matches!(view, View::Constant(..)));
    [extent, shown].into_iter().flatten().map(|(at, len)| peek(at, len))
}

/// The copy that a bind which looks for `view` now gets; else whether it would make one.
fn today(view: &View, shown: &Shown) -> Result<Arc<Shadow>, bool> {
    let mut makes = false;
    for peeked in looks(view, shown.at, shown.size) {
        match peeked {
            Peeked::Copy(copy) => return Ok(copy),
            Peeked::Unmade => makes = true,
            Peeked::Refused => {}
        }
    }
    Err(makes)
}

/// By `State::place_now`: constants off the card's grid, or that no copy has, are copied.
fn homeless(view: &View, shown: &Shown) -> Would {
    let copy = match today(view, shown) {
        Ok(copy) => Some(copy),
        Err(true) => return Would::Something(Skipped::BufferUnmade),
        Err(false) => None,
    };
    let View::Constant(at, size) = *view else {
        return Would::Is(copy.map_or(Backing::Null("no copy of its memory"), |copy| place(shown, copy.gpu(shown.at), Some(&copy))));
    };
    Would::Is(match copy.and_then(|copy| Some((constant_place(&copy, at, size)?, copy))) {
        Some((card, copy)) => place(shown, card, Some(&copy)),
        None if crate::host::read_into(at as *const u8, &mut vec![0; constants_read(size)]) => Backing::Copied,
        None => Backing::Null("its memory cannot be read"),
    })
}
