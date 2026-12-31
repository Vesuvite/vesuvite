//! What a host texture of the registry was given: whose it is, what was copied into it, and what the title's bytes held.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::losses::brief;

/// Whose texture it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Label {
    /// A mip handle's: the title's texinfo, its mip file's path hash and its index there (0 and 0: no name).
    Mip { texinfo: usize, path: u32, index: u32 },
    /// A loaded handle's: the title's texture object.
    Loaded { texture: usize },
    /// A placed view's: the address it names.
    Placed { address: u64 },
}

impl std::fmt::Display for Label {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Label::Mip { texinfo, path: 0, index: 0 } => write!(f, "streamed {texinfo:#x} (no name)"),
            Label::Mip { texinfo, path, index } => write!(f, "streamed {path:08x}:{index} ({texinfo:#x})"),
            Label::Loaded { texture } => write!(f, "loaded {texture:#x}"),
            Label::Placed { address } => write!(f, "placed {address:#x}"),
        }
    }
}

/// The books of one host texture.
#[derive(Default)]
pub(crate) struct Book {
    label: OnceLock<Label>,
    copies: AtomicU64,
    bytes: AtomicU64,
    frame: AtomicU64,
    /// Bytes came from the title that were not all zero, and bytes that were.
    source: [AtomicBool; 2],
    sample: Mutex<Option<Sample>>,
}

/// The smallest level the title's bytes held, detiled by the CPU when they came (only with the probe on).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Sample {
    /// The title's level; its slice is 0.
    pub(crate) level: u32,
    /// Its rows without padding.
    pub(crate) rows: Vec<u8>,
}

impl Book {
    pub(crate) fn name(&self, label: Label) {
        let _ = self.label.set(label);
    }

    pub(crate) fn label(&self) -> Option<Label> {
        self.label.get().copied()
    }

    /// Its name and description, for a line.
    pub(crate) fn said(&self, desc: &[u32; 14]) -> String {
        match self.label() {
            Some(label) => format!("{label}, {}", brief(desc)),
            None => format!("a texture with no name, {}", brief(desc)),
        }
    }

    /// Bytes of the title's for it: whether they were all zero.
    pub(crate) fn source(&self, zero: bool) {
        self.source[usize::from(zero)].store(true, Relaxed);
    }

    /// Whether everything the title gave for it was zero; none: nothing came.
    pub(crate) fn source_zero(&self) -> Option<bool> {
        match self.source.each_ref().map(|s| s.load(Relaxed)) {
            [true, _] => Some(false),
            [false, true] => Some(true),
            [false, false] => None,
        }
    }

    /// A list copies `bytes` into it.
    pub(crate) fn copied(&self, bytes: u64) {
        self.copies.fetch_add(1, Relaxed);
        self.bytes.store(bytes, Relaxed);
        self.frame.store(crate::frame::current(), Relaxed);
    }

    /// The copies recorded into it so far, and the frame and bytes of the last.
    pub(crate) fn copies(&self) -> (u64, u64, u64) {
        (self.copies.load(Relaxed), self.frame.load(Relaxed), self.bytes.load(Relaxed))
    }

    /// Keeps `sample` unless one of a smaller level is there.
    pub(crate) fn sampled(&self, sample: Sample) {
        let mut kept = self.sample.lock().unwrap_or_else(|e| e.into_inner());
        if kept.as_ref().is_none_or(|k| k.level <= sample.level) {
            *kept = Some(sample);
        }
    }

    /// Levels were copied on the card from `from`'s texture: what the title gave for those holds here too.
    pub(crate) fn inherit(&self, from: &Book) {
        for (mine, theirs) in self.source.iter().zip(&from.source) {
            if theirs.load(Relaxed) {
                mine.store(true, Relaxed);
            }
        }
        if let Some(sample) = from.sample() {
            self.sampled(sample);
        }
    }

    pub(crate) fn sample(&self) -> Option<Sample> {
        self.sample.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_is_zero_only_while_nothing_else_came() {
        let b = Book::default();
        assert_eq!(b.source_zero(), None, "an empty texture");
        b.source(true);
        assert_eq!(b.source_zero(), Some(true));
        b.source(false);
        assert_eq!(b.source_zero(), Some(false));
        let grown = Book::default();
        grown.source(true);
        grown.inherit(&b);
        assert_eq!(grown.source_zero(), Some(false), "a level kept from the old texture held something");
    }

    #[test]
    fn the_smallest_level_is_kept_and_carried_over() {
        let b = Book::default();
        b.sampled(Sample { level: 3, rows: vec![3] });
        b.sampled(Sample { level: 9, rows: vec![9] });
        b.sampled(Sample { level: 1, rows: vec![1] });
        assert_eq!(b.sample().map(|s| s.level), Some(9));
        let grown = Book::default();
        grown.sampled(Sample { level: 0, rows: vec![0] });
        grown.inherit(&b);
        assert_eq!(grown.sample(), Some(Sample { level: 9, rows: vec![9] }));
    }

    #[test]
    fn a_name_is_given_once_and_said_with_the_size() {
        let mut desc = [0u32; 14];
        (desc[4], desc[6], desc[7], desc[8]) = (64, 32, 5 << 16 | 1, 71);
        let b = Book::default();
        assert_eq!(b.said(&desc), "a texture with no name, 64x32x1 levels 5 format 71");
        b.name(Label::Mip { texinfo: 0x10, path: 0xabcd, index: 7 });
        b.name(Label::Loaded { texture: 1 });
        assert_eq!(b.said(&desc), "streamed 0000abcd:7 (0x10), 64x32x1 levels 5 format 71");
        assert_eq!(b.copies(), (0, 0, 0));
        b.copied(4096);
        assert_eq!((b.copies().0, b.copies().2), (1, 4096));
    }
}
