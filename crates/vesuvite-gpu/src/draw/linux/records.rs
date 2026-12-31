//! Draws and dispatches of pipelines that read records (`vesuvite_gpu_abi::push_plan`): from what the title set to 256 bytes of push data.
//!
//! | Part | What it does |
//! |---|---|
//! | [`live`] | the bind of a pipeline whose layout has a plan: when to walk, what to push, and nothing if nothing changed |
//! | [`walk`] | from plan, roots and tables to push words; no lock, any thread |
//! | [`facts`] | what a pipeline's program says beyond its plan, worked out once |
//! | [`of_pipeline`] | where a pipeline keeps that, for all threads |
//! | [`late`] | entries whose record names no place on the card, short constants, and tables of a bind's own |
//! | [`on_card`] | short constants the CPU may not have, copied by the card directly ahead of the draw |
//! | [`uses`] | what today's bind does for the rest of the layer, for the entries marked for it |
//! | [`differs`] | one walk in 1,024 against today's resolver |
//! | [`capture`] | what a recording for replay keeps of a bind |
//! | [`capture_parts`] | what such a recording is made with, for binds on slot lists as well |
//! | [`probe`] | with `VSV_RECORDS_PROBE`: what the card has at those places directly before the draw |
//! | [`told`] | for the check of late packets: what a bind gave its shaders for each entry |
//! | [`report`] | the counts, and the line of them |
//!
//! A pipeline has one path for the run, chosen when it is made (`pipeline::interface`); both kinds may stand in one list.

use std::ops::{Deref, Range};
use std::sync::atomic::AtomicU64;

use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, What};
use vesuvite_gpu_abi::records_limits::MOST_ENDS;
use vesuvite_gpu_abi::view_record::{NULL_TABLE, VIEW_BYTES, VIEW_WORDS};

mod capture;
pub(super) mod capture_parts;
mod differs;
mod facts;
mod host_block;
mod late;
mod light_counts;
mod live;
mod of_pipeline;
mod on_card;
mod probe;
pub(crate) mod report;
mod told;
pub(super) use capture::picks;
pub(crate) use of_pipeline::OfPipeline;
pub(super) use probe::cpu_words;
pub(crate) use differs::compare_picked;
mod uses;
mod walk;
#[cfg(test)]
#[path = "records/live_tests.rs"]
pub(super) mod live_tests;
#[cfg(test)]
#[path = "records/program_tests.rs"]
pub(super) mod program_tests;
#[cfg(test)]
#[path = "records/closed_elsewhere_tests.rs"]
mod closed_elsewhere_tests;
#[cfg(test)]
#[path = "records/worker_tests.rs"]
mod worker_tests;

pub(super) use live::{Changed, Records};

/// A record as [`walk`] loads it: two halves of 16 bytes, each on its boundary.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Record([u32; VIEW_WORDS]);

const _: () = assert!(size_of::<Record>() as u64 == VIEW_BYTES);

/// The records of a root slot's table, and where the card reads them.
#[derive(Clone, Copy)]
pub(crate) struct Table<'a> {
    records: &'a [Record],
    /// The low half of the table's card address.
    pub(in crate::draw::linux) card: u32,
}

impl<'a> Table<'a> {
    /// No table: every entry is the null record, on the card too (const default for tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const ABSENT: Self = Self { records: &[], card: NULL_TABLE.at as u32 };

    /// No table: every entry is the null record at the live card address of [`NULL_TABLE`].
    pub(crate) fn absent() -> Self {
        Self { records: &[], card: crate::fixed::null_table_card() }
    }

    /// A table of the title that is filled once: the card reads it at its live card address (shifted if the graphics heap is relocated below 4 GiB).
    ///
    /// # Safety
    /// `records` records are readable at `address`, and nothing writes them, for `'a`.
    pub(crate) unsafe fn of_title(address: u64, records: u16) -> Result<Self, WalkFault> {
        let card_addr = if vesuvite_gpu_abi::graphics_heap::ROOM.holds(address, 1) { crate::fixed::room_card_of(address) } else { address };
        let card = u32::try_from(card_addr).ok().filter(|&low| low != 0 && low.is_multiple_of(align_of::<Record>() as u32));
        let card = card.ok_or(WalkFault::TablePlace { address })?;
        // SAFETY: by the contract, not null and aligned.
        Ok(Self { records: unsafe { std::slice::from_raw_parts(address as *const Record, usize::from(records)) }, card })
    }

    /// The words of `entry`, whole halves as the title stored them; `None` past the table's end.
    fn record(&self, entry: u16) -> Option<[u32; VIEW_WORDS]> {
        self.records.get(usize::from(entry)).map(walk::words)
    }

    /// A version of a persistent table: `records` are its bytes, `card` is the low half of its card address.
    pub(crate) fn of_version(records: &'a [[u32; VIEW_WORDS]], card: u32) -> Result<Self, WalkFault> {
        let at = records.as_ptr().cast::<Record>();
        if !at.is_aligned() {
            return Err(WalkFault::TablePlace { address: at as u64 });
        }
        // SAFETY: the same bytes for the same time, aligned.
        Ok(Self { records: unsafe { std::slice::from_raw_parts(at, records.len()) }, card })
    }
}

/// Everything outside the plan and the roots that the walk reads.
#[derive(Clone, Copy)]
pub(crate) struct TableBytes<'a> {
    /// By root slot. Past the end: [`Table::ABSENT`].
    pub(crate) tables: &'a [Table<'a>],
    /// By root slot, where the card has what a root view names; 0 or past the end: at the title's address.
    pub(crate) views: &'a [u64],
    /// The title's address of each ray structure, by its number; 0 for images and free numbers.
    pub(crate) structures: &'a [AtomicU64],
    /// `k_high` of `vesuvite_gpu_abi::interface::ShaderInterface::Records`.
    pub(crate) k_high: u32,
}

/// Constants the shader reads past the end of their view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Short {
    /// The first of the two push words that take the address of the padded copy; they hold the zeros' until then. `None`: the shader reads the table in memory, so the bind needs a table of its own.
    pub(crate) at: Option<u8>,
    pub(crate) slot: u8,
    pub(crate) entry: u16,
    /// The view on the card. `size` 0: it reads as zeros, but its record in memory does not say so.
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) end: u32,
}

/// An entry whose record does not say all the shader asks: memory with no final place on the card, or constants nobody made a slot for. Its push words are 0, or the zeros'.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Late {
    /// Whether the pixel stage asks.
    pub(crate) pixel: bool,
    pub(crate) slot: u8,
    pub(crate) entry: u16,
    pub(crate) what: What,
    pub(crate) at: u8,
    /// The card has no place for the memory that the record could name; else only a slot is missing.
    pub(crate) not_final: bool,
}

/// The [`Short`]s of one walk, in place.
#[derive(Clone, Debug)]
pub(crate) struct Shorts {
    list: [Short; Self::MOST],
    len: usize,
}

impl Shorts {
    pub(crate) const MOST: usize = MOST_ENDS;
    const NONE: Self = Self { list: [Short { at: None, slot: 0, entry: 0, address: 0, size: 0, end: 0 }; Self::MOST], len: 0 };

    fn add(&mut self, short: Short) -> Result<(), WalkFault> {
        *self.list.get_mut(self.len).ok_or(WalkFault::TooManyShort)? = short;
        self.len += 1;
        Ok(())
    }
}

impl Deref for Shorts {
    type Target = [Short];

    fn deref(&self) -> &[Short] {
        &self.list[..self.len]
    }
}

/// What a walk found. Made once and used again: each walk starts it anew.
///
/// The counts are per entry and stage. All but `unset` are faults the caller reports.
#[derive(Clone, Debug)]
pub(crate) struct Walked {
    /// Only the words in `first` and `pixel` mean something; the host's own, below `ROOTS_AT`, are the caller's.
    pub(crate) push: [u32; PUSH_WORDS as usize],
    /// Words to push: the host's, the roots', and those of the first stage or compute. Empty after a fault.
    pub(crate) first: Range<u8>,
    /// Words of the pixel stage to push.
    pub(crate) pixel: Range<u8>,
    pub(crate) short: Shorts,
    pub(crate) late: Vec<Late>,
    /// Records without their tag.
    pub(crate) bad_tags: u16,
    /// Views that are not at their final card address yet, and ray structures of which only one address is known.
    pub(crate) not_final: u16,
    /// Tables that are not there, and entries past a table's end.
    pub(crate) absent: u16,
    /// Images and ray structures where the shader reads memory.
    pub(crate) not_memory: u16,
    /// Root parameters the title did not set, or set as another kind. No fault if no stage reads them.
    pub(crate) unset: u16,
}

impl Walked {
    pub(crate) const fn new() -> Self {
        Self {
            push: [0; PUSH_WORDS as usize],
            first: 0..0,
            pixel: PUSH_WORDS..PUSH_WORDS,
            short: Shorts::NONE,
            late: Vec::new(),
            bad_tags: 0,
            not_final: 0,
            absent: 0,
            not_memory: 0,
            unset: 0,
        }
    }

    /// Forgets the walk before this one, but for its push words.
    fn restart(&mut self) {
        (self.first, self.pixel, self.short.len) = (0..0, PUSH_WORDS..PUSH_WORDS, 0);
        self.late.clear();
        (self.bad_tags, self.not_final, self.absent, self.not_memory, self.unset) = (0, 0, 0, 0, 0);
    }
}

/// Why nothing can be pushed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalkFault {
    NoStage,
    /// More than [`Shorts::MOST`].
    TooManyShort,
    /// A table off the 16-byte grid, or one of the title's at 0 or above 4 GiB.
    TablePlace { address: u64 },
}
