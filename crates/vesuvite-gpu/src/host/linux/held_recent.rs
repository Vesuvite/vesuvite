//! The copies a recording last named that it is known to hold, asked without its lock.

use std::sync::atomic::{AtomicUsize, Ordering};

const SLOTS: usize = 256;

/// By address, one place each; a miss only means "ask the list". An address stays its copy's while the list holds it, and [`Self::clear`] goes with what lets go of them.
pub(super) struct HeldRecent([AtomicUsize; SLOTS]);

impl HeldRecent {
    pub(super) const fn new() -> Self {
        Self([const { AtomicUsize::new(0) }; SLOTS])
    }

    fn place(&self, copy: usize) -> &AtomicUsize {
        // Copies lie at least a cache line apart: the low bits say nothing.
        let mixed = ((copy >> 6) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        &self.0[(mixed >> 56) as usize]
    }

    #[inline]
    pub(super) fn has(&self, copy: usize) -> bool {
        self.place(copy).load(Ordering::Acquire) == copy
    }

    /// `copy` is in the list's table: call it behind the insert.
    #[inline]
    pub(super) fn note(&self, copy: usize) {
        self.place(copy).store(copy, Ordering::Release);
    }

    pub(super) fn clear(&self) {
        for place in &self.0 {
            place.store(0, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_is_known_until_another_takes_its_place_or_all_go() {
        let recent = HeldRecent::new();
        let copy = 0x7000_0040;
        assert!(!recent.has(copy));
        recent.note(copy);
        assert!(recent.has(copy));
        let other = (1..).map(|i| copy + i * 64).find(|&c| std::ptr::eq(recent.place(c), recent.place(copy))).expect("a copy of the same place");
        assert!(!recent.has(other), "the same place, another copy");
        recent.note(other);
        assert!(recent.has(other) && !recent.has(copy));
        recent.clear();
        assert!(!recent.has(other));
    }
}
