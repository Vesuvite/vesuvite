//! Which buffer has a card address. Buffers over one memory share its addresses: where the title lets resources share pages and the card has no room for each to have
//! its own, several begin at one (`vesuvite-gpu/src/poolheap.rs`). So whoever wants a range asks for a buffer that holds all of it, not for one that holds its first byte.
//!
//! Where several hold it, the one found may be another than the title's, over the same bytes. That is right for the card. If it is destroyed before the title's own,
//! a descriptor names a buffer that is gone, over memory that is still there: wrong by the text of Vulkan, and only the caller knows better.

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::*;

static PASSED: FaultCounter = FaultCounter::new(FaultKind::Count, "vk.address", "shorter_passed_over")
    .what("ranges whose first byte lies in a buffer that ends before them, and which another buffer at the same addresses holds whole");
static CUT: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.address", "view_cut")
    .what("vertex, index and constant views longer than every buffer at their address; the view ends with the longest one there");

/// Their zeros show too.
pub(super) fn register() {
    PASSED.register();
    CUT.register();
}

/// Ranges found behind a shorter buffer, and views cut, since the start.
#[cfg(test)]
pub(crate) fn counts() -> [u64; 2] {
    [PASSED.get(), CUT.get()]
}

fn passed_over(va: u64, len: u64) {
    let count = PASSED.hit();
    if should_warn_pow2(count) {
        tracing::info!(target: "vesuvite_gpu_vk::resource", count, "{len} bytes at {va:#x}: a shorter buffer there was passed over");
    }
}

/// The buffer of `(base, entry)`, the byte in it that lies at `va`, and how many it has from there.
#[inline]
fn part(va: u64, base: u64, entry: &BdaEntry) -> (vk::Buffer, u64, u64) {
    (entry.buffer, va - base, entry.size - (va - base))
}

/// [`BdaIndex::holding`], counted.
#[inline]
fn whole(index: &BdaIndex, va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
    let (base, entry, passed) = index.holding(va, len)?;
    if passed {
        passed_over(va, len);
    }
    Some(part(va, base, entry))
}

/// [`ResourceStore::resolve_buffer_range`].
pub(super) fn range_in(index: &BdaIndex, va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
    if va == 0 {
        return None;
    }
    if let Some(found) = whole(index, va, len) {
        return Some(found);
    }
    let (base, entry) = index.longest(va)?;
    let longest = part(va, base, &entry);
    let count = CUT.hit();
    if should_warn_pow2(count) {
        tracing::error!(target: "vesuvite_gpu_vk::resource", count, fault = CUT.name(), "a view of {len} bytes at {va:#x} is cut: the longest buffer there has {}", longest.2);
    }
    Some(longest)
}

/// [`ResourceStore::naming`].
pub(crate) struct Naming<'a> {
    title: Option<&'a title_buffers::TitleBuffers>,
    all: std::sync::RwLockReadGuard<'a, BdaIndex>,
}

impl Naming<'_> {
    /// The buffer that holds `len` bytes from card address `va` on, the byte in it, and how many it has from there.
    pub(crate) fn at(&self, va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        // One of the title's that ends before is in the index as well, which counts it.
        self.title.and_then(|title| title.at(va)).filter(|&(_, _, left)| len <= left).or_else(|| whole(&self.all, va, len))
    }

    /// The buffers that have the byte at `va`, nearest first, for a line of the log.
    pub(crate) fn there(&self, va: u64) -> impl std::fmt::Display + '_ {
        std::fmt::from_fn(move |f| {
            let mut none = true;
            for (&(base, _), entry) in self.all.by_base.range(..=(va, u64::MAX)).rev() {
                let offset = va - base;
                if offset >= self.all.widest() {
                    break;
                }
                if offset < entry.size {
                    let comma = if std::mem::take(&mut none) { "" } else { ", " };
                    write!(f, "{comma}{} bytes from {base:#x} ({})", entry.size, store::pool_label(entry.pool))?;
                }
            }
            if none { f.write_str("no buffer") } else { Ok(()) }
        })
    }
}

impl ResourceStore {
    /// `entry` lies at `base` from now on.
    pub(super) fn now_at(&self, base: u64, entry: BdaEntry) {
        let mut index = self.bda_index.write().unwrap();
        index.insert(base, entry);
        if self.watched.load(Ordering::Relaxed) {
            index.fresh.push((base, entry));
        }
    }

    /// Whether to keep the ranges of buffers made from now on for [`Self::take_new`]. To begin, under [`Self::naming`]: then no buffer made since the caller's look
    /// is missed.
    pub(crate) fn watch_new(&self, watch: bool) {
        self.watched.store(watch, Ordering::Relaxed);
    }

    /// First byte, bytes and maker of each buffer made while [`Self::watch_new`] was asked for, since the last call. Not under [`Self::naming`].
    pub(crate) fn take_new(&self) -> Vec<(u64, u64, &'static str)> {
        if self.bda_index.read().unwrap_or_else(|e| e.into_inner()).fresh.is_empty() {
            return Vec::new();
        }
        let new = std::mem::take(&mut self.bda_index.write().unwrap_or_else(|e| e.into_inner()).fresh);
        new.into_iter().map(|(base, entry)| (base, entry.size, store::pool_label(entry.pool))).collect()
    }

    /// Whether a ray structure may lie on memory at `card` on this device, or why not.
    pub(crate) fn may_back_rays(&self, card: u64) -> Result<(), String> {
        self.memory.way().may_back_rays(card)
    }

    pub fn resolve_buffer_va(&self, va: u64) -> Option<(vk::Buffer, u64, u64)> {
        if va == 0 {
            return None;
        }
        let (base, entry) = self.bda_index.read().unwrap().find(va)?;
        Some(part(va, base, &entry))
    }

    /// The buffer that holds `len` bytes from card address `va` on, the byte in it, and how many it has from there. If none holds them all, the longest from there:
    /// it cuts the view, which is said and counted.
    pub(crate) fn resolve_buffer_range(&self, va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
        range_in(&self.bda_index.read().unwrap(), va, len)
    }

    /// For whoever names buffers by their addresses: none of them goes until this is dropped. Not twice on one thread.
    pub(crate) fn naming(&self) -> Naming<'_> {
        Naming { title: self.title_buffers.as_ref(), all: self.bda_index.read().unwrap_or_else(|e| e.into_inner()) }
    }
}

/// An index of buffers that were never made, for the tests of those who ask it: address, number and bytes of each.
#[cfg(test)]
pub(crate) fn range_among(buffers: &[(u64, u64, u64)], va: u64, len: u64) -> Option<(vk::Buffer, u64, u64)> {
    range_in(&tests::index(buffers), va, len)
}

#[cfg(test)]
#[path = "addresses_tests.rs"]
mod tests;
