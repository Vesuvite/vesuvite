//! Where the title's graphics heap lies, on the CPU and on the card.
//!
//! The title asks once for 185 MiB below 4 GiB (its table binds pass 32 bits) and cuts them into five parts. The first, [`HELD`], is a view pool, with card memory of its own ([`GraphicsHeap::front`]) that today's shaders do not read; the rest, [`FED`], is what the feed keeps on the card.

use std::num::NonZeroUsize;

use crate::handles::{BufferId, HeapId};

/// A range of title addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleRange {
    pub at: u64,
    pub len: u64,
}

impl TitleRange {
    pub const fn end(self) -> u64 {
        self.at + self.len
    }

    pub const fn holds(self, at: u64, len: u64) -> bool {
        self.at <= at && at <= self.end() && len <= self.end() - at
    }
}

/// Addresses kept for the heap: what the title asks for, and 7 MiB to spare.
pub const ROOM: TitleRange = TitleRange { at: 0x2001_0000, len: 192 << 20 };
/// The view pool.
pub const HELD: TitleRange = TitleRange { at: ROOM.at, len: 11 << 20 };
/// The heap's title buffer.
pub const FED: TitleRange = TitleRange { at: HELD.end(), len: 174 << 20 };
/// The card's buffer: [`FED`], and memory to the end of [`ROOM`], so that a read past the title's last byte finds the heap's own memory.
pub const CARD: TitleRange = TitleRange { at: FED.at, len: ROOM.end() - FED.at };
/// Bytes of the card's buffer from [`CARD`]'s first on: behind the heap lie zeros nobody writes, in the same buffer, so that whoever has the heap has them. A shader reads a table bound by address with no size, and wrong data of the title's may carry it that far.
pub const CARD_BYTES: u64 = CARD.len + crate::push_plan::ROOT_VIEW_TAIL;
/// What the title must ask for at least.
pub const ASKED: u64 = HELD.len + FED.len;
/// Bytes of the card memory below the buffer of [`CARD`], for typed views off its element grid: two 64 KiB lines.
pub const LEAD: u64 = 2 << 16;

const _: () = assert!(FED.end() + (64 << 10) <= ROOM.end() && CARD.at + CARD_BYTES <= 1 << 32);

/// The heap on the card, made before any other card memory.
#[derive(Clone, Copy, Debug)]
pub struct GraphicsHeap {
    /// The memory: [`LEAD`] bytes, then the buffer.
    pub memory: HeapId,
    /// Over [`CARD`] and the zeros behind it ([`CARD_BYTES`]), [`LEAD`] bytes into `memory`.
    pub buffer: BufferId,
    /// The buffer's card address: the title's, unless the driver refused it.
    pub card: u64,
    /// The card addresses of [`HELD`] are taken, by `front` or by a buffer with no memory.
    pub held: bool,
    /// Over [`HELD`] at the title's address, in card-only memory the card has zeroed; `None` if the driver refused.
    pub front: Option<BufferId>,
    /// Where the CPU has the buffer's byte 0, zeroed at start, for writes alone, from before the first submission on (a read of it takes a trip to the card for each few bytes); `None` where the CPU cannot reach the memory.
    pub cpu: Option<NonZeroUsize>,
}

impl GraphicsHeap {
    /// Whether the card has the heap at the title's address. Shaders that take a title address for a card address may run only then.
    pub const fn at_title_address(&self) -> bool {
        self.card == FED.at
    }

    /// Card address of the view heap ([`HELD`]), contiguous immediately below [`Self::card`] when valid.
    pub const fn front_card(&self) -> Option<u64> {
        if !self.held || self.front.is_none() || self.card < HELD.len {
            return None;
        }
        let front = self.card - HELD.len;
        if front == 0 || !front.is_multiple_of(64 << 10) {
            return None;
        }
        Some(front)
    }

    /// Whether the heap and view heap lie contiguously below 4 GiB so records, 32-bit table binds, and `NULL_PLACE` offsets hold with `k_high == 0`.
    pub const fn usable_for_records(&self) -> bool {
        self.front_card().is_some() && matches!(self.card.checked_add(CARD_BYTES), Some(end) if end <= 1u64 << 32)
    }

    /// Card address corresponding to title address `title_at` inside [`ROOM`] (returns `None` outside [`ROOM`] or if unusable).
    pub const fn card_of_room(&self, title_at: u64) -> Option<u64> {
        let Some(front) = self.front_card() else { return None };
        if !self.usable_for_records() || !ROOM.holds(title_at, 1) {
            return None;
        }
        Some(front + (title_at - ROOM.at))
    }

    /// Whether the title buffer `[start, start + len)` is the one this memory was made for: byte 0 of `buffer` is its byte 0.
    pub const fn is_of(&self, start: u64, len: u64) -> bool {
        start == FED.at && len <= FED.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_heap_stands_for_the_titles_buffer_at_its_start_and_no_other() {
        let heap = GraphicsHeap { memory: HeapId::from_parts(1, 1), buffer: BufferId::from_parts(1, 1), card: 0xde_0000_0000, held: true, front: None, cpu: None };
        assert!(!heap.at_title_address());
        assert!(!heap.usable_for_records());
        assert!(heap.is_of(0x20b1_0000, 0xae0_0000), "as every logged run has it");
        assert!(heap.is_of(FED.at, FED.len - 4096));
        assert!(!heap.is_of(FED.at, FED.len + 1), "longer than the memory");
        assert!(!heap.is_of(ROOM.at, FED.len) && !heap.is_of(FED.at + 65536, 4096), "another first byte");
        assert_eq!((HELD.at, HELD.end(), FED.end(), CARD.end()), (0x2001_0000, 0x20b1_0000, 0x2b91_0000, 0x2c01_0000));
        assert!(ROOM.holds(ROOM.at, ROOM.len) && !ROOM.holds(ROOM.at + 1, ROOM.len) && !ROOM.holds(0x2cb1_0000, 4096), "where a run without the range put the heap");
        assert_eq!((ASKED, CARD.len), (185 << 20, 181 << 20));
    }

    #[test]
    fn relocated_heap_below_4gib_is_usable_for_records_and_fails_closed_on_violations() {
        let make = |card, held, front: bool| GraphicsHeap {
            memory: HeapId::from_parts(1, 1),
            buffer: BufferId::from_parts(1, 1),
            card,
            held,
            front: front.then_some(BufferId::from_parts(2, 1)),
            cpu: None,
        };
        let exact = make(FED.at, true, true);
        assert!(exact.at_title_address() && exact.usable_for_records());
        assert_eq!((exact.front_card(), exact.card_of_room(HELD.at), exact.card_of_room(CARD.at)), (Some(HELD.at), Some(HELD.at), Some(CARD.at)));

        let front_base = 0x06fd_0000u64;
        let relocated = make(front_base + HELD.len, true, true);
        assert!(!relocated.at_title_address() && relocated.usable_for_records());
        assert_eq!(relocated.front_card(), Some(front_base));
        assert_eq!(relocated.card_of_room(HELD.at), Some(front_base));
        assert_eq!(relocated.card_of_room(CARD.at), Some(front_base + HELD.len));
        assert_eq!(relocated.card_of_room(ROOM.end()), None);

        assert!(!make(front_base + HELD.len, true, false).usable_for_records(), "missing view heap buffer");
        assert!(!make(front_base + HELD.len, false, true).usable_for_records(), "front not held");
        assert!(!make(HELD.len, true, true).usable_for_records(), "front_card == 0");
        assert!(!make(0x06fd_1000 + HELD.len, true, true).usable_for_records(), "misaligned front");
        assert!(!make((1u64 << 32) - CARD_BYTES + 0x1_0000, true, true).usable_for_records(), "crosses 4 GiB");
        assert!(make((1u64 << 32) - CARD_BYTES, true, true).usable_for_records(), "exact 4 GiB upper boundary");
    }
}
