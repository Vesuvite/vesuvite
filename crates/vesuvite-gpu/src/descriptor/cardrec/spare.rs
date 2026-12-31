//! The card memory behind the title's graphics heap, 7 MiB at `0x2b910000`, as one table: who has which part.
//!
//! The view heap's copy lies in front of the heap, at the title's own address. Both get their first bytes from the first submission ([`super::patch`]), and never from the CPU: the backend may zero either buffer ahead of the first submission, and would wipe them.

use vesuvite_gpu_abi::graphics_heap::{CARD, FED, HELD, TitleRange};
use vesuvite_gpu_abi::view_record::{self, VIEW_WORDS};
use vesuvite_gpu_abi::interface::VIEW_HEAP_PLACES;

const RECORD: u64 = 4 * VIEW_WORDS as u64;

const SPARE: TitleRange = TitleRange { at: FED.end(), len: CARD.end() - FED.end() };

/// Bytes `[from, to)` of [`SPARE`].
const fn part(from: u64, to: u64) -> TitleRange {
    TitleRange { at: SPARE.at + from, len: to - from }
}

/// Zeros, for reads past the title's last byte.
pub(crate) const TAIL: TitleRange = part(0, 0x1_0000);
/// 1,024 null records: the table of who has none, and what an index outside the view heap reads.
pub(crate) const NULL_TABLE: TitleRange = view_record::NULL_TABLE;
/// Nobody's.
const FREE: TitleRange = part(0x1_8000, 0x2_0000);
/// The block every null record names.
pub(crate) const ZEROS: TitleRange = view_record::ZEROS;
/// Where writes through a null root view go.
pub(crate) const SINK: TitleRange = part(0x4_0000, 0x5_0000);
/// Copies of constants shorter than a shader reads, with zeros behind.
pub(crate) const PADDED: TitleRange = part(0x5_0000, 0xd_0000);
/// The versions of persistent tables.
pub(crate) const VERSIONS: TitleRange = part(0xd_0000, 0x6f_0000);
/// Nobody's.
const END: TitleRange = part(0x6f_0000, 0x70_0000);

/// Places the card gets, all of [`HELD`]: the title's view pool, and from 327,680 on its persistent tables. A shader may pick any of them by index, and finds what each shows; binds of a persistent table read a version instead.
pub(crate) const VIEW_PLACES: u32 = VIEW_HEAP_PLACES;

/// What starts as null records.
pub(super) const START_NULL: [TitleRange; 2] = [HELD, NULL_TABLE];
/// What starts as zeros.
pub(super) const START_ZERO: [TitleRange; 3] = [TAIL, ZEROS, SINK];

const _: () = {
    let parts = [TAIL, NULL_TABLE, FREE, ZEROS, SINK, PADDED, VERSIONS, END];
    let (mut at, mut i) = (SPARE.at, 0);
    while i < parts.len() {
        assert!(parts[i].at == at && parts[i].len > 0, "the parts lie one behind the other");
        at = parts[i].end();
        i += 1;
    }
    assert!(at == SPARE.end());
    // A constant view shows at most 64 KiB, from anywhere in the block's first half.
    assert!(ZEROS.len >= 2 * (64 << 10));
    assert!(VIEW_PLACES as u64 * RECORD == HELD.len && VIEW_PLACES == 360_448 && NULL_TABLE.at == 0x2b92_0000);
    assert!(NULL_TABLE.len / RECORD == 1024 && VERSIONS.at.is_multiple_of(RECORD));
};
