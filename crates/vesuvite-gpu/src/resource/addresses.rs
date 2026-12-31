//! Sets of title addresses that only grow, read and written with no lock.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// Bits of a user address.
pub(super) const ADDRESS: u32 = 47;

/// A set of addresses, by the `1 << STEP` bytes each lies in: a bit for each, in leaves of `WORDS` words made when first needed and kept for the run.
pub(super) struct Addresses<const STEP: u32, const WORDS: usize, const LEAVES: usize>([AtomicPtr<[AtomicU64; WORDS]>; LEAVES]);

impl<const STEP: u32, const WORDS: usize, const LEAVES: usize> Addresses<STEP, WORDS, LEAVES> {
    /// Bits of an address below those of one leaf.
    pub(super) const LEAF: u32 = STEP + (WORDS * 64).ilog2();

    pub(super) const fn new() -> Self {
        assert!(LEAVES == 1 << (ADDRESS - Self::LEAF));
        Self([const { AtomicPtr::new(std::ptr::null_mut()) }; LEAVES])
    }

    /// Where the bit of `address` is: the leaf, its word, the bit; none above the user addresses.
    #[inline]
    fn bit_of(address: u64) -> Option<(usize, usize, u64)> {
        let step = address >> STEP;
        (address >> ADDRESS == 0).then(|| ((address >> Self::LEAF) as usize, (step / 64) as usize % WORDS, 1 << (step % 64)))
    }

    /// Puts `address` in; whether it is the first of its step, which one call alone hears.
    #[inline]
    pub(super) fn insert(&self, address: u64) -> bool {
        let Some((leaf, word, bit)) = Self::bit_of(address) else { return false };
        let word = &self.leaf_made(leaf)[word];
        word.load(Ordering::Acquire) & bit == 0 && word.fetch_or(bit, Ordering::AcqRel) & bit == 0
    }

    /// Whether an address within the same step was put in; an address the set has no bit for counts as in it.
    pub(super) fn contains(&self, address: u64) -> bool {
        let Some((leaf, word, bit)) = Self::bit_of(address) else { return true };
        // SAFETY: a leaf put in is never freed.
        unsafe { self.0[leaf].load(Ordering::Acquire).as_ref() }.is_some_and(|words| words[word].load(Ordering::Acquire) & bit != 0)
    }

    /// Whether an address within a step that `[start, start + len)` meets was put in.
    pub(super) fn meets(&self, start: u64, len: u64) -> bool {
        let last = start.saturating_add(len.max(1) - 1);
        (start >> STEP..=last >> STEP).any(|step| self.contains(step << STEP))
    }

    fn leaf_made(&self, leaf: usize) -> &[AtomicU64; WORDS] {
        let slot = &self.0[leaf];
        let standing = slot.load(Ordering::Acquire);
        let words = if standing.is_null() {
            let made = Box::into_raw(Box::new([const { AtomicU64::new(0) }; WORDS]));
            match slot.compare_exchange(std::ptr::null_mut(), made, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => made,
                Err(first) => {
                    // SAFETY: made above and never shared.
                    drop(unsafe { Box::from_raw(made) });
                    first
                }
            }
        } else {
            standing
        };
        // SAFETY: a leaf put in is never freed.
        unsafe { &*words }
    }
}
