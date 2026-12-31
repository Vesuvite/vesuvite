//! The slot of the moment, put into every image entry of a table in the title's own call.
//!
//! The title fills a table by copying records past every device call. What it copied names a buffer's slot, which never changes, or an image's number with the slot that number had at some moment. [`slots_in`] runs behind the fill, on its thread, before the table is bound, and stores the slot the number has now.
//!
//! **Why a slot in a filled table stays what it is.** The table counts as no use of the slot, and needs none: the place the record was copied from has the slot, or the number that shows it, and it still did after the title's `Reset` of the list. The next upload over that place lets the slot go, a move of the image lets the old one go: both only note it, and the free queue gives it a ticket at a later submission (`slots`). A ticket waits for every list that was live when it was stamped, and a title's list is live from its making or `Reset` on (`HostList::open_live`), with one serial for all its parts, until its flight lands. So the list that is recorded now holds back every slot that was in use at any time since its `Reset`, whatever becomes of the place meanwhile. [`super::bound`] counts lists for which that does not hold.

use std::sync::atomic::Ordering::Acquire;

use vesuvite_core::faults::{FaultCounter, should_warn_pow2};
use vesuvite_gpu_abi::graphics_heap::ROOM;
use vesuvite_gpu_abi::view_record::{self, NULL_SLOT, NUMBERED, SLOT_MASK, TAG, TAG_BYTE, VIEW_WORDS, WORD_SHAPE, WORD_SIZE, WORD_SLOT, WORD_TAG};

use super::numbers::{NOT_MADE, Number, moment};
use super::places::{PLACE_BYTES, Words};
use super::record::links::{kept, unshown};
use super::report::{self, N};
use super::shared::{self, CardRecords};
use crate::tablefill::{Described, Layout, SRV, UAV};

static NO_RECORD: FaultCounter = report::fault("no_record", "table entries with no view's record: null");
static OUTSIDE: FaultCounter = report::fault("table_outside_heap", "tables the title filled outside its graphics heap: no shader can read them there");

pub(super) static BEFORE_LIVE: FaultCounter =
    report::fault("fill_before_live", "tables bound in a list that holds nothing back: a slot in them may be given to another view");

/// Their zeros show in the fault table's snapshot.
pub(super) fn register() {
    [&NO_RECORD, &OUTSIDE, &BEFORE_LIVE, &super::fill_check::LEFT_OUT].into_iter().for_each(FaultCounter::register);
    unshown::register();
}

/// What a look at entries of a table met.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Met {
    pub(super) entries: u32,
    pub(super) images: u32,
    /// Images whose record had another slot.
    pub(super) moved: u32,
    /// Entries without a record, and the first of them.
    pub(super) bare: u32,
    pub(super) first_bare: u32,
    /// Images that show nothing, each told to [`unshown::met`].
    pub(super) unshown: u32,
}

impl Met {
    /// Says what is wrong with the table at `table`, and what stays black by it.
    pub(super) fn said(&self, table: u64) {
        if self.unshown != 0 {
            unshown::named(table);
        }
        if self.bare == 0 {
            return;
        }
        NO_RECORD.add(self.bare.into());
        let count = NO_RECORD.get();
        if should_warn_pow2(count) || count == u64::from(self.bare) {
            tracing::error!(table = format_args!("{table:#x}"), entry = self.first_bare, of_it = self.bare, count, "view records: a table names a view with no record, null (counted; said at the first and at counts that are a power of two)");
        }
    }
}

/// Behind the title's own fill of the table at `table`, as `layout` lays it out: each shader and unordered access view in it names the slot of the moment. Works off first what was noted. Constants, and entries the layout does not name, are left alone.
///
/// # Safety
/// The calling thread has just filled the table, nobody else has it yet, and `layout` is the one the fill was given.
pub(crate) unsafe fn slots_in(table: u64, layout: u64) {
    let Some(all) = shared::all() else { return };
    let Some(layout) = Layout::of(Described::Transient(layout)) else { return };
    let started = report::fill_due();
    if layout.count != 0 && !ROOM.holds(table, PLACE_BYTES * u64::from(layout.count)) {
        outside(table);
    }
    all.catch_up();
    // SAFETY: by the contract; a run names no entry at or past the table's count.
    let met = unsafe { all.slots_of_now(table as *mut u32, layout.run(SRV).chain(layout.run(UAV))) };
    met.said(table);
    if kept::any() {
        // SAFETY: as above.
        kept::filled(layout.run(SRV).chain(layout.run(UAV)).filter_map(|entry| unsafe { image_in(table, entry) }));
    }
    if met.unshown == 0 {
        unshown::refilled(table);
    }
    report::add(N::Fills, 1);
    report::add(N::FillEntries, met.entries.into());
    report::add(N::FillImages, met.images.into());
    report::add(N::FillMoved, met.moved.into());
    report::filled(started, met.images);
}

/// The number in entry `entry` of `table`, if that is an image's.
///
/// # Safety
/// As [`slots_in`], for a table the calling thread has just filled, and an entry of it.
unsafe fn image_in(table: u64, entry: u32) -> Option<u32> {
    // SAFETY: by the contract.
    let record = unsafe { (table as *const Words).add(entry as usize).read_unaligned() };
    (record[WORD_TAG] == TAG && record[WORD_SHAPE] & NUMBERED != 0).then_some(record[WORD_SIZE])
}

#[cold]
fn outside(table: u64) {
    let count = OUTSIDE.hit();
    if should_warn_pow2(count) {
        tracing::error!(table = format_args!("{table:#x}"), count, "view records: a table filled outside the graphics heap (counted; said at each count that doubles)");
    }
}

/// Record `entry` of those for one bind is none.
#[cold]
pub(super) fn bare_for_a_bind(entry: usize) {
    let count = NO_RECORD.hit();
    if should_warn_pow2(count) {
        tracing::error!(entry, count, "view records: a table for one bind has an entry with no record, and is refused (counted; said at each count that doubles)");
    }
}

/// The title binds `table` in `list`, which is not live.
#[cold]
pub(super) fn before_live(table: u64) {
    let count = BEFORE_LIVE.hit();
    if should_warn_pow2(count) {
        tracing::error!(table = format_args!("{table:#x}"), count, "view records: a table bound in a list that is not live (counted; said at each count that doubles)");
    }
}

impl CardRecords {
    /// Works off what was noted, if anything was: two loads. Expects: as [`CardRecords::work_off`].
    #[inline]
    pub(super) fn catch_up(&self) {
        if self.notes.waiting() != 0 {
            self.work_off();
        }
    }

    /// Puts the slot of the moment into each of `entries` of the table at `table` that is an image's, and the null record into each that is none. No lock and no search, but for an image that is not made yet.
    ///
    /// # Safety
    /// The records that `entries` name are there, and the calling thread alone has them. Called where [`CardRecords::ask`] may be.
    #[inline]
    pub(super) unsafe fn slots_of_now(&self, table: *mut u32, entries: impl Iterator<Item = u32>) -> Met {
        let mut met = Met::default();
        for entry in entries {
            // SAFETY: by the contract.
            let record = unsafe { table.add(VIEW_WORDS * entry as usize) };
            // SAFETY: as above. Words 2 to 5 lie in the 32 bytes the title stores at once.
            let [number, shape, slot, tag] = unsafe { record.add(WORD_SIZE).cast::<[u32; 4]>().read_unaligned() };
            met.entries += 1;
            if tag != TAG || shape & 0xff << 24 != TAG_BYTE {
                if met.bare == 0 {
                    met.first_bare = entry;
                }
                met.bare += 1;
                // SAFETY: as above.
                unsafe { record.cast::<Words>().write_unaligned(view_record::null_with_zeros(0, crate::fixed::zeros_card())) };
                continue;
            }
            if shape & NUMBERED == 0 {
                continue;
            }
            met.images += 1;
            let mut now = moment(self.words, number);
            if now & NOT_MADE != 0 {
                now = self.ask(Number(number));
            }
            if now != slot {
                met.moved += 1;
                // SAFETY: as above.
                unsafe { record.add(WORD_SLOT).write(now) };
            }
            if now & SLOT_MASK == NULL_SLOT {
                // SAFETY: as above.
                unshown::met(met.unshown, entry, number, &unsafe { record.cast::<Words>().read_unaligned() });
                met.unshown += 1;
            }
        }
        met
    }

    /// How often the slot of a number that a place has moved, or whether a fill must ask for it. Two equal answers with a look at slots between them: none of these moved.
    pub(super) fn moves(&self) -> u64 {
        self.moves.load(Acquire)
    }
}
