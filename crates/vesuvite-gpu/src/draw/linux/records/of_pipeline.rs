//! What binds need of a pipeline and work out at its first one: once for all threads, kept in the pipeline itself, and gone with it.
//!
//! A list worker meets most programs of a frame's long lists once in several frames, so what it kept for itself was out of its caches each time, behind a lookup that was too. One copy, which the workers beside it have just read, is not.
//!
//! No bind waits here but for a first one of the same pipeline that is under way on another thread. After it nothing is written: the answers are read by all workers at once, and a line somebody writes would travel between them.

use std::ops::Deref;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::facts::Facts;
use crate::indirect::Bound;
use crate::tablefill::{Described, persistent_number};

/// See the module.
#[derive(Default)]
#[repr(C, align(64))]
pub(crate) struct OfPipeline {
    pub(super) facts: OnceLock<Facts>,
    /// Its name as lists note it ([`crate::host::kept_pipeline_name`]).
    pub(in crate::draw::linux) name: OnceLock<&'static str>,
    /// Whether an indirect dispatch of it runs as the title made it, and why.
    pub(in crate::draw::linux) bounded: OnceLock<Option<Bound>>,
    /// Whether it lays the title's interface over the frame ([`crate::hudless::is_interface`]).
    pub(in crate::draw::linux) interface: OnceLock<bool>,
    pub(super) whole: Whole,
    /// What a recording says of its modules, or that it cannot.
    pub(super) modules: super::capture::Modules,
}

/// Table layouts in which the pipeline finds every entry it reads, by root slot and what the layout says: never by its address alone, where the title may put another one. Only a "yes" is remembered: a "no" is worked out again at each bind, which counts it and masks the entries.
#[derive(Default)]
#[repr(align(64))]
pub(super) struct Whole([AtomicU64; MOST_WHOLE]);

/// A pipeline has a layout or two for each of its few tables. One past these is worked out at each bind, and counted.
const MOST_WHOLE: usize = 8;

/// A layout at a root slot in one word, which is never 0: that is a free place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct At(u64);

impl At {
    /// None for a table nothing describes. Reads no word of the title's: `says` is what a filled table's layout said at the fill.
    pub(super) fn of(slot: u8, described: Described, says: u32) -> Option<Self> {
        let mix = |number: u64, next: u64| (number ^ next).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
        let number = match described {
            Described::None => return None,
            // Under one address, two that differ say the same once in 2^32.
            Described::Transient(layout) => mix(layout, u64::from(says) << 1 | 1),
            Described::Persistent(index) => mix(persistent_number(index)?, 0),
        };
        Some(Self(mix(number, u64::from(slot)).max(1)))
    }
}

impl Whole {
    /// Whether [`Self::note`] was told of it.
    #[inline]
    pub(super) fn has(&self, at: At) -> bool {
        // The word is the whole answer, so nothing else has to be seen with it.
        self.0.iter().map(|known| known.load(Relaxed)).take_while(|&known| known != 0).any(|known| known == at.0)
    }

    /// `false`: there is no room to remember it, and nothing was written.
    pub(super) fn note(&self, at: At) -> bool {
        self.0.iter().any(|place| match place.load(Relaxed) {
            0 => place.compare_exchange(0, at.0, Relaxed, Relaxed).map_or_else(|there| there == at.0, |_| true),
            there => there == at.0,
        })
    }
}

/// A few values that lie where they are asked for, or behind a pointer if there are more than `N`.
#[derive(Clone)]
pub(super) enum Few<T, const N: usize> {
    Here(u8, [T; N]),
    There(Box<[T]>),
}

impl<T: Copy + Default, const N: usize> From<Vec<T>> for Few<T, N> {
    fn from(values: Vec<T>) -> Self {
        const { assert!(N <= u8::MAX as usize) };
        if values.len() > N {
            return Self::There(values.into_boxed_slice());
        }
        let mut here = [T::default(); N];
        here[..values.len()].copy_from_slice(&values);
        Self::Here(values.len() as u8, here)
    }
}

impl<T, const N: usize> Deref for Few<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Here(len, here) => &here[..usize::from(*len)],
            Self::There(values) => values,
        }
    }
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Self::Here(0, [T::default(); N])
    }
}

impl<T: std::fmt::Debug, const N: usize> std::fmt::Debug for Few<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq, const N: usize> Eq for Few<T, N> {}

#[cfg(test)]
#[path = "of_pipeline_tests.rs"]
mod tests;
