//! Card memory for tables: blocks of 1 to 32 KiB, each twice the next smaller one, that split and grow together again. Any of them is given back at any time, so a table that never changes holds up nobody.

use std::collections::BTreeSet;

use vesuvite_core::invariant_failed;

use super::super::spare::VERSIONS;

/// The smallest block; blocks are counted in it.
const UNIT: u32 = 1 << 10;
/// Block sizes, the last [`MOST_BYTES`].
const ORDERS: usize = 6;
pub(super) const MOST_BYTES: u32 = UNIT << (ORDERS - 1);
/// No block that is out begins here.
const NONE: u8 = u8::MAX;

const _: () = assert!(VERSIONS.len.is_multiple_of(MOST_BYTES as u64) && VERSIONS.at.is_multiple_of(MOST_BYTES as u64) && VERSIONS.end() <= 1 << 32);

/// How much is out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::descriptor::cardrec) struct Used {
    pub(in crate::descriptor::cardrec) rooms: u32,
    pub(in crate::descriptor::cardrec) bytes: u32,
    pub(in crate::descriptor::cardrec) most_bytes: u32,
}

pub(super) struct Rooms {
    /// Live 32-bit card address of [`VERSIONS`].
    base: u32,
    /// By size, the free blocks' first units.
    free: [BTreeSet<u32>; ORDERS],
    /// By unit, the size of the block that is out from there on.
    out: Box<[u8]>,
    used: Used,
}

impl Rooms {
    pub(super) fn new() -> Self {
        let units = VERSIONS.len as u32 / UNIT;
        let mut free: [BTreeSet<u32>; ORDERS] = Default::default();
        free[ORDERS - 1] = (0..units).step_by((MOST_BYTES / UNIT) as usize).collect();
        Self { base: crate::fixed::versions_card(), free, out: vec![NONE; units as usize].into_boxed_slice(), used: Used::default() }
    }

    pub(super) fn used(&self) -> Used {
        self.used
    }

    /// The card address of a free block of at least `bytes`; `None` if there is none.
    pub(super) fn take(&mut self, bytes: u32) -> Option<u32> {
        let order = bytes.div_ceil(UNIT).max(1).next_power_of_two().trailing_zeros() as usize;
        let from = (order..ORDERS).find(|&order| !self.free[order].is_empty())?;
        let unit = self.free[from].pop_first()?;
        for half in order..from {
            self.free[half].insert(unit + (1 << half));
        }
        self.out[unit as usize] = order as u8;
        self.used.rooms += 1;
        self.used.bytes += UNIT << order;
        self.used.most_bytes = self.used.most_bytes.max(self.used.bytes);
        Some(self.base + unit * UNIT)
    }

    /// The block at card address `at`, which [`Self::take`] gave, is free.
    pub(super) fn give(&mut self, at: u32) {
        let mut unit = at.wrapping_sub(self.base) / UNIT;
        let order = self.out.get_mut(unit as usize).map_or(NONE, |out| std::mem::replace(out, NONE));
        if order == NONE {
            invariant_failed!("gpu.cardrec", "room_not_out", "no table has the room at {at:#x} that was given back");
            return;
        }
        self.used.rooms -= 1;
        self.used.bytes -= UNIT << order;
        let mut order = usize::from(order);
        while order < ORDERS - 1 && self.free[order].remove(&(unit ^ 1 << order)) {
            unit &= !(1 << order);
            order += 1;
        }
        self.free[order].insert(unit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_never_meet_and_all_of_it_is_one_again_at_the_end() {
        let mut rooms = Rooms::new();
        let mut out: Vec<(u32, u32)> = Vec::new();
        let (mut seed, mut refused) = (0x9e37_79b9u32, 0);
        for step in 0..20_000 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            // Filled to the end twice, and emptied.
            let fills = step / 5000 % 2 == 0;
            if seed % 8 < if fills { 6 } else { 2 } {
                let bytes = 32 * (1 + (seed >> 8) % 1024);
                match rooms.take(bytes) {
                    Some(at) => out.push((at, bytes)),
                    None => refused += 1,
                }
            } else if !out.is_empty() {
                let (at, _) = out.swap_remove((seed >> 8) as usize % out.len());
                rooms.give(at);
            }
        }
        assert!(refused > 0, "it was full");
        out.sort_unstable();
        assert!(out.windows(2).all(|two| two[0].0 + two[0].1 <= two[1].0), "{out:x?}");
        assert!(out.iter().all(|&(at, bytes)| VERSIONS.holds(at.into(), bytes.into())));
        assert_eq!(rooms.used().rooms as usize, out.len());
        out.drain(..).for_each(|(at, _)| rooms.give(at));
        assert_eq!((rooms.used().rooms, rooms.used().bytes), (0, 0));
        let whole = VERSIONS.len / u64::from(MOST_BYTES);
        assert_eq!((0..=whole).filter(|_| rooms.take(MOST_BYTES).is_some()).count() as u64, whole, "no block stayed cut");
        assert_eq!(rooms.used().most_bytes, VERSIONS.len as u32);
    }
}
