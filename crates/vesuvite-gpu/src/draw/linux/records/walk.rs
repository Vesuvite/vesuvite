//! The walk: from a pipeline's plan, the root values and the tables' records to push data.
//!
//! It takes no lock, asks no table of the layer, waits for nothing, allocates only for a [`Late`] entry and says nothing: what it finds goes out in [`Walked`]. The bytes it reads do not change while it runs, so it gives the same on any thread.
//!
//! | Record | `Slot` | `Constant`, `Check` | `Records`, `TitleAddress`, `CardAddress` |
//! |---|---|---|---|
//! | none, no tag | 0 | the zeros | 0 |
//! | bytes with no slot | 0, and [`Late`] | the zeros, and [`Late`] | 0, and [`Late`] |
//! | constants nobody made a slot for | 0, and [`Late`] | as the rest | from the record |
//! | image, ray structure | slot word | the zeros | 0; of a structure `TitleAddress` is its own |
//! | null | 0 | the zeros | 0 |
//! | fewer bytes than `end` | slot word | [`Short`] | from the record |
//! | else | slot word | its address | from the record |

use std::arch::asm;
use std::arch::x86_64::__m128i;
use std::sync::atomic::Ordering::Acquire;

use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, PlanWord, PushPlan, ROOTS_AT, RootKind, RootWord, Side, StagePlan, What};
use vesuvite_gpu_abi::view_record::{
    LAST_HALF, NULL_SLOT, NUMBERED, SLOT_MASK, STRIDE_MASK, TAG, TAG_BYTE, UNMADE_SLOT, VIEW_WORDS, WORD_ADDRESS, WORD_SHAPE, WORD_SIZE, WORD_SLOT, WORD_TAG, ZEROS,
};

use super::super::Root;
use super::{Late, Record, Short, Table, TableBytes, WalkFault, Walked};

#[cfg(test)]
#[path = "walk_tests.rs"]
mod tests;

const _: () = assert!(WORD_ADDRESS == 0 && WORD_SIZE == 2 && WORD_SHAPE == 3 && LAST_HALF == 4 && WORD_SLOT == 4 && WORD_TAG == 5);

/// Fills `out` with what `plan` takes from `roots` and `tables`. After a fault nothing may be pushed.
///
/// `checked`: the `Check` entries of this plan's persistent table were found good with these very bytes, so they are left out.
pub(super) fn gather(plan: &PushPlan, roots: &[Root], tables: &TableBytes<'_>, checked: bool, out: &mut Walked) -> Result<(), WalkFault> {
    out.restart();
    let stage = plan.first.as_ref().or(plan.pixel.as_ref()).ok_or(WalkFault::NoStage)?;
    let walk = Walk { roots, tables, k: u64::from(tables.k_high) << 32, checked };
    let mut end = walk.root_words(&stage.roots, out);
    if let Some(first) = &plan.first {
        walk.stage(first, out)?;
        end = first.words.iter().rev().find(|word| has_words(word)).map_or(end, |last| last.at + last.what.kind().words());
    }
    let mut pixel = PUSH_WORDS;
    if let Some(stage) = &plan.pixel {
        walk.stage(stage, out)?;
        pixel = stage.words.iter().find(|word| has_words(word)).map_or(pixel, |first| first.at);
    }
    (out.first, out.pixel) = (0..end, pixel..PUSH_WORDS);
    Ok(())
}

/// Writes the root constants of `plan` anew into words an earlier [`gather`] left: for a bind where nothing else changed.
pub(super) fn root_constants(plan: &PushPlan, roots: &[Root], push: &mut [u32; PUSH_WORDS as usize]) {
    let stage = plan.first.as_ref().or(plan.pixel.as_ref());
    for &RootWord { slot, kind, at } in stage.iter().flat_map(|stage| &stage.roots) {
        if let (RootKind::Constants(count), Some(Root::Constants(set))) = (kind, roots.get(usize::from(slot))) {
            constants_into(&mut push[usize::from(at)..usize::from(at + count)], set);
        }
    }
}

fn constants_into(words: &mut [u32], set: &[u32]) {
    for (k, word) in words.iter_mut().enumerate() {
        *word = set.get(k).copied().unwrap_or(0);
    }
}

fn has_words(word: &PlanWord) -> bool {
    !matches!(word.what, What::Check { .. })
}

struct Walk<'a> {
    roots: &'a [Root],
    tables: &'a TableBytes<'a>,
    /// What a card address has over the title's.
    k: u64,
    checked: bool,
}

/// What a table entry says: a record's words, set right by [`Walk::entry`] where they do not hold good.
#[derive(Clone, Copy)]
struct Entry {
    /// The address in the record, whatever it means.
    named: u64,
    /// Bytes at `named`, or the number of an image or ray structure.
    size: u32,
    shape: u32,
    slot: u32,
}

impl Entry {
    /// In place of a record that cannot be used. It does not even name the zeros.
    const NOTHING: Self = Self { named: 0, size: 0, shape: 0, slot: NULL_SLOT };

    #[inline(always)]
    fn number(&self) -> Option<u32> {
        (self.shape & NUMBERED != 0).then_some(self.size)
    }

    /// Bytes of memory it shows.
    #[inline(always)]
    fn bytes(&self) -> u32 {
        if self.shape & NUMBERED == 0 { self.size } else { 0 }
    }
}

/// The words of a record and whether both its halves have their tag. One load of each half, which a volatile read of 16 bytes does not promise.
#[inline(always)]
fn load(record: &Record) -> (Entry, bool) {
    let half = |at: *const __m128i| -> [u64; 2] {
        let words: __m128i;
        // SAFETY: 16 readable bytes on their boundary: a record is two such halves.
        unsafe { asm!("movdqa {}, [{}]", out(xmm_reg) words, in(reg) at, options(pure, readonly, nostack, preserves_flags)) };
        // SAFETY: any bytes are words.
        unsafe { std::mem::transmute(words) }
    };
    let first = (&raw const *record).cast::<__m128i>();
    let ([named, sized], [tagged, _key]) = (half(first), half(first.wrapping_add(1)));
    let entry = Entry { named, size: sized as u32, shape: (sized >> 32) as u32, slot: tagged as u32 };
    (entry, (tagged >> 32 ^ u64::from(TAG)) | (sized >> 56 ^ u64::from(TAG_BYTE >> 24)) == 0)
}

/// All words of a record.
pub(super) fn words(record: &Record) -> [u32; VIEW_WORDS] {
    let half = |at: usize| -> [u32; 4] {
        let words: __m128i;
        // SAFETY: as in [`load`].
        unsafe { asm!("movdqa {}, [{}]", out(xmm_reg) words, in(reg) (&raw const *record).cast::<__m128i>().wrapping_add(at), options(pure, readonly, nostack, preserves_flags)) };
        // SAFETY: any bytes are words.
        unsafe { std::mem::transmute(words) }
    };
    let ([a, b, c, d], [e, f, g, h]) = (half(0), half(1));
    [a, b, c, d, e, f, g, h]
}

#[inline(always)]
pub(super) fn put(push: &mut [u32; PUSH_WORDS as usize], at: u8, address: u64) {
    push[usize::from(at) + 1] = (address >> 32) as u32;
    push[usize::from(at)] = address as u32;
}

impl Walk<'_> {
    /// The card address of the zeros.
    fn zeros(&self) -> u64 {
        crate::fixed::zeros_card() + self.k
    }

    fn table(&self, slot: u8) -> Table<'_> {
        self.tables.tables.get(usize::from(slot)).copied().unwrap_or_else(Table::absent)
    }

    /// The table the title set at `slot`; every entry of one it did not set reads null, as in the slot lists.
    fn table_set(&self, slot: u8) -> Table<'_> {
        match self.roots.get(usize::from(slot)) {
            Some(Root::Table(_)) => self.table(slot),
            _ => Table::absent(),
        }
    }

    /// Writes the root words and returns the word after them.
    fn root_words(&self, words: &[RootWord], out: &mut Walked) -> u8 {
        for &RootWord { slot, kind, at } in words {
            let first = usize::from(at);
            match (kind, self.roots.get(usize::from(slot))) {
                // One without records counts where an entry of it is read.
                (RootKind::Table, Some(Root::Table(_))) => out.push[first] = self.table(slot).card,
                (RootKind::View, Some(&Root::View(address, _))) => {
                    let card = self.tables.views.get(usize::from(slot)).copied().filter(|&card| card != 0);
                    let null = crate::shadow::in_null_page(address);
                    put(&mut out.push, at, if null { self.zeros() } else { card.unwrap_or(address.wrapping_add(self.k)) });
                }
                (RootKind::Constants(count), Some(Root::Constants(set))) => {
                    constants_into(&mut out.push[first..first + usize::from(count)], set);
                }
                (kind, _) => {
                    out.unset += 1;
                    match kind {
                        RootKind::Table => out.push[first] = Table::absent().card,
                        RootKind::View => put(&mut out.push, at, self.zeros()),
                        RootKind::Constants(count) => out.push[first..first + usize::from(count)].fill(0),
                    }
                }
            }
        }
        words.last().map_or(ROOTS_AT, |last| last.at + last.kind.words())
    }

    /// Writes the plan words of a stage.
    fn stage(&self, plan: &StagePlan, out: &mut Walked) -> Result<(), WalkFault> {
        const NONE: u32 = u32::MAX;
        let mut good = NONE;
        if let Some(slot) = plan.persistent
            && self.checked
        {
            // Read in memory, so all its words are checks.
            good = u32::from(slot);
        }
        let (mut table_slot, mut records): (u32, &[Record]) = (NONE, &[]);
        for (i, word) in plan.words.iter().enumerate() {
            let slot = u32::from(word.slot);
            if slot == good {
                continue;
            }
            if slot != table_slot {
                (table_slot, records) = (slot, self.table_set(word.slot).records);
            }
            let record = records.get(usize::from(word.entry));
            // Nearly every word ends here; the rest is out of line, or the compiler keeps this loop's values in memory.
            if let Some((entry, true)) = record.map(load)
                && entry.size != 0
                && entry.slot & SLOT_MASK != NULL_SLOT
            {
                match word.what {
                    What::Slot if entry.slot & SLOT_MASK != UNMADE_SLOT => {
                        out.push[usize::from(word.at)] = entry.slot;
                        continue;
                    }
                    What::Constant { end } if entry.bytes() >= end => {
                        put(&mut out.push, word.at, entry.named);
                        continue;
                    }
                    What::Check { end } if entry.bytes() >= end => continue,
                    _ => {}
                }
            }
            let again = i.checked_sub(1).is_some_and(|before| (plan.words[before].slot, plan.words[before].entry) == (word.slot, word.entry));
            self.any_word(word, plan.side == Side::Pixel, record, again, out)?;
        }
        Ok(())
    }

    /// Writes a plan word from any record or none. `again`: the word before it was of the same entry, so what is wrong with it is counted already.
    #[inline(never)]
    fn any_word(&self, word: &PlanWord, pixel: bool, record: Option<&Record>, again: bool, out: &mut Walked) -> Result<(), WalkFault> {
        let (entry, not_final) = Self::entry(record, again, out);
        let at = word.at;
        let unmade = word.what == What::Slot && entry.bytes() != 0 && entry.slot & SLOT_MASK == UNMADE_SLOT;
        if not_final || unmade {
            out.late.push(Late { pixel, slot: word.slot, entry: word.entry, what: word.what, at, not_final });
        }
        match word.what {
            What::Slot => out.push[usize::from(at)] = if unmade { NULL_SLOT } else { entry.slot },
            What::Constant { end } => {
                let passes = self.constants(&entry, Some(at), word, end, out)?;
                put(&mut out.push, at, if passes { entry.named } else { self.zeros() });
            }
            What::Check { end } => {
                self.constants(&entry, None, word, end, out)?;
            }
            What::Records => {
                out.not_memory += u16::from(entry.number().is_some());
                out.push[usize::from(at)] = entry.bytes() / (entry.shape & STRIDE_MASK).max(1);
            }
            What::TitleAddress => {
                let address = match entry.number() {
                    Some(number) => self.structure(number),
                    None if entry.size == 0 => 0,
                    None => entry.named.checked_sub(self.k).unwrap_or_else(|| {
                        out.bad_tags += 1;
                        0
                    }),
                };
                put(&mut out.push, at, address);
            }
            What::CardAddress => {
                let address = match entry.number() {
                    // A structure's instance table: no record says it, and the loader refuses a program that asks.
                    Some(number) => {
                        out.not_final += u16::from(self.structure(number) != 0);
                        0
                    }
                    None if entry.size == 0 => 0,
                    None => entry.named,
                };
                put(&mut out.push, at, address);
            }
        }
        Ok(())
    }

    /// What a record says, set right where it does not hold good and counted, but not `again`; and whether it shows memory that is not final.
    fn entry(record: Option<&Record>, again: bool, out: &mut Walked) -> (Entry, bool) {
        let once = u16::from(!again);
        let Some((entry, tagged)) = record.map(load) else {
            out.absent += once;
            return (Entry::NOTHING, false);
        };
        if !tagged {
            out.bad_tags += once;
            (Entry::NOTHING, false)
        } else if entry.number().is_some() {
            (entry, false)
        } else if entry.size == 0 {
            (Entry { slot: NULL_SLOT, ..entry }, false)
        } else if entry.slot & SLOT_MASK == NULL_SLOT {
            out.not_final += once;
            (Entry::NOTHING, true)
        } else {
            (entry, false)
        }
    }

    /// Whether the shader may read constants up to `end` in the view itself. Else a null view and an image read as zeros, and a short one is noted. A shader that follows the record (no `at`) finds zeros only if it names them.
    fn constants(&self, entry: &Entry, at: Option<u8>, word: &PlanWord, end: u32, out: &mut Walked) -> Result<bool, WalkFault> {
        out.not_memory += u16::from(entry.number().is_some());
        let size = entry.bytes();
        if size >= end {
            return Ok(true);
        }
        if size != 0 || at.is_none() && entry.named != self.zeros() {
            let address = if size == 0 { self.zeros() } else { entry.named };
            out.short.add(Short { at, slot: word.slot, entry: word.entry, address, size, end })?;
        }
        Ok(false)
    }

    /// The title's address of the ray structure whose view has `number`; 0 of an image.
    fn structure(&self, number: u32) -> u64 {
        self.tables.structures.get(number as usize).map_or(0, |own| own.load(Acquire))
    }
}
