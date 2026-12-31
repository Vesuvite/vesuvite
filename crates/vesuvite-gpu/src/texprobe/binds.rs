//! Which view slots a material's texture-index table named at a draw's bind, and when.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::host::FastMap;

/// Bytes between two view slots' records.
const STEP: u64 = 32;
const SHARDS: usize = 16;

/// The last bind that named a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Named {
    pub(super) frame: u64,
    pub(super) times: u32,
    pub(super) material: usize,
    pub(super) shader: usize,
    pub(super) table: usize,
    pub(super) entry: u16,
}

pub(super) struct Binds([Mutex<FastMap<u64, Named>>; SHARDS]);

impl Default for Binds {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Mutex::default()))
    }
}

impl Binds {
    /// A draw's bind in `frame` named the table at `table` of `material`, whose entries are `slots`, numbered from the record at `base`.
    pub(super) fn bound(&self, frame: u64, [material, shader, table]: [usize; 3], base: u64, slots: &[u32]) {
        for (entry, &slot) in slots.iter().enumerate() {
            let handle = base.wrapping_add(u64::from(slot) * STEP);
            let mut shard = self.0[slot as usize % SHARDS].lock().unwrap_or_else(|e| e.into_inner());
            let named = shard.entry(handle).or_insert(Named { frame, times: 0, material, shader, table, entry: entry as u16 });
            let times = if named.frame == frame { named.times + 1 } else { 1 };
            *named = Named { frame, times, material, shader, table, entry: entry as u16 };
        }
    }

    /// The slots named in the last `within` frames before `frame`, by handle; older ones are forgotten.
    pub(super) fn recent(&self, frame: u64, within: u64) -> BTreeMap<u64, Named> {
        let mut out = BTreeMap::new();
        for shard in &self.0 {
            let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            shard.retain(|_, n| n.frame + within >= frame);
            out.extend(shard.iter().map(|(&h, &n)| (h, n)));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_is_kept_with_its_last_bind_and_old_ones_go() {
        let binds = Binds::default();
        binds.bound(10, [1, 2, 3], 0x1000, &[0, 5]);
        binds.bound(12, [4, 5, 6], 0x1000, &[7, 5]);
        binds.bound(12, [4, 5, 6], 0x1000, &[7, 5]);
        let recent = binds.recent(13, 2);
        assert_eq!(recent.keys().copied().collect::<Vec<_>>(), [0x1000 + 5 * 32, 0x1000 + 7 * 32], "frame 10's own slot is too old");
        assert_eq!(recent[&(0x1000 + 5 * 32)], Named { frame: 12, times: 2, material: 4, shader: 5, table: 6, entry: 1 });
        assert_eq!(binds.recent(100, 200).len(), 2, "what was too old is gone for good");
    }
}
