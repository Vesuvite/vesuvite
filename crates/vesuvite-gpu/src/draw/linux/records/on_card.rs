//! Constants shorter than their shader reads, whose bytes the CPU may not have, as a shader writes them: a copy with zeros behind like the others (`super::late`), but made by the card, directly ahead of the draw or dispatch. So it has what the console would read there: the bytes of that moment, whoever wrote them.
//!
//! All that one bind copies stands between two barriers, which hold up the work around them; that is why only constants the CPU may lack go this way. Nothing of it is kept for the next bind: the shaders of this one may write them.

use super::super::{ArenaSite, BdaArena, State, arena_oom, note_destination_missing};
use super::report::{self, F, N};
use crate::host::{CardFill, HostList};

/// A copy that the bind under way needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Copied {
    fill: CardFill,
    /// Bytes of its memory, zeros behind the copy.
    room: u32,
    card: u64,
}

impl State {
    /// Whether `card` is a copy that the bind under way has the card make. For the check of late packets, which asks behind the bind: the bytes are those of the card's own moment, so none of the CPU's can be held against them.
    pub(super) fn is_copied_on_card(&self, card: u64) -> bool {
        self.records.list.on_card.iter().any(|copied| copied.card == card)
    }

    /// Where the bind under way has the card copy `size` bytes of title memory at `at`, with zeros up to `room`.
    pub(super) fn card_copies(&self, at: u64, size: u32, room: u32) -> Option<u64> {
        self.records.list.on_card.iter().find(|there| (there.fill.from, there.fill.len, there.room) == (at, size.into(), room)).map(|there| there.card)
    }

    /// The card address of `size` bytes of title memory at `at` with zeros behind, `room` in all, which [`Self::copy_on_card`] fills. `None`: no buffer of the card's has them, or there is no memory for a copy (said, the list is poisoned).
    pub(super) fn copied_on_card(&mut self, list: &HostList, at: u64, size: u32, room: u32) -> Option<u64> {
        let (from, len) = (at, u64::from(size));
        if let Some(there) = self.card_copies(at, size, room) {
            return Some(there);
        }
        self.memo.find(from, len).filter(|copy| copy.left(from) >= len)?;
        let Ok(arena) = BdaArena::get() else {
            arena_oom(list, ArenaSite::CbvStaging);
            return None;
        };
        let Ok((zeros, card)) = self.bda_local.alloc_bytes(arena, list, room as usize) else {
            arena_oom(list, ArenaSite::CbvStaging);
            return None;
        };
        // SAFETY: `room` bytes of the arena, held by the list, that nobody else has; the card has them after the list is sent.
        unsafe { std::ptr::write_bytes(zeros, 0, room as usize) };
        let Some(into) = list.bda_destination(card) else {
            note_destination_missing();
            return None;
        };
        self.records.list.on_card.push(Copied { fill: CardFill { into, from, len }, room, card });
        Some(card)
    }

    /// Records what the bind of `pipeline` under way needs copied, behind all that ran before. `false`: it could not be, and the bind is refused (said, counted).
    pub(super) fn copy_on_card(&mut self, list: &HostList, pipeline: &str) -> bool {
        let copied = &self.records.list.on_card;
        if copied.is_empty() {
            return true;
        }
        let fills: Vec<CardFill> = copied.iter().map(|copied| copied.fill).collect();
        if let Err(why) = list.fills_on_card(&fills) {
            report::fault(F::OnCard, &pipeline, &why);
            return false;
        }
        report::add(N::CopiedOnCard, fills.len() as u64);
        report::add(N::CopyBatches, 1);
        true
    }
}
