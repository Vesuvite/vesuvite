//! Whether the push data of a compared walk is what its plan asks for: each value is worked out a second time, from the title's roots, the tables' records and the views they name, and not by the functions that made it. [`super::compare`] holds the records themselves against the title's state, so both together reach from there to the shaders' words.
//!
//! What a record leaves open is found anew: memory by its view, a slot the bind made by what the final set shows there, a copy of constants by the list's own note of it. A table of the bind's own is looked at as far as whether one is due and named; its bytes are not read here.
//!
//! A difference is a fault only if a second look finds it too and no memory moved since the walk; else nobody can tell.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, PlanWord, PushPlan, QUAD_MASK_AT, RootKind, RootWord, What};
use vesuvite_gpu_abi::view_record::{DESCRIPTOR_ALIGN, NULL_SLOT, NULL_TABLE, NUMBERED, SLOT_MASK, START_SHIFT, STRIDE_MASK, UNMADE_SLOT, WORD_SHAPE, WORD_SIZE, WORD_SLOT, ZEROS};

use super::super::super::{Root, State};
use super::super::facts::Facts;
use super::super::host_block;
use super::super::late::{Words, address, key, memory_of, shows_memory};
use super::super::live::Bound;
use super::super::report::{self, F};
use super::{Resolved, copy_of, memory_today};
use super::tally::{Told, Untold, Untolds};
use crate::descriptor::cardrec::at_bind;
use crate::descriptor::held::{Held, view_held};
use crate::descriptor::{View, stage, structure_address, view_behind};

static ASKED: AtomicU64 = AtomicU64::new(0);
static CANNOT_TELL: Untolds = Untolds::new();

/// Why a value was not asked about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Why {
    Structure,
    Copied,
    Ended,
    Null,
    Unnamed,
}

const WHYS: [(Why, &str); 5] = [
    (Why::Structure, "slots of ray structures, which are compared by themselves"),
    (Why::Copied, "of constants in a copy that the card makes or that the list has no note of"),
    (Why::Ended, "of views that ended"),
    (Why::Null, "left null for a fault that has its own count"),
    (Why::Unnamed, "of tables with entries that their layout does not name"),
];
static NOT_ASKED: [AtomicU64; WHYS.len()] = [const { AtomicU64::new(0) }; WHYS.len()];

/// Since the start.
pub(super) fn told() -> Told {
    let not_asked = WHYS.map(|(why, says)| (says, NOT_ASKED[why as usize].load(Relaxed))).to_vec();
    Told { what: "values pushed to shaders against the title's state", asked: ASKED.load(Relaxed), wrong: report::faulted(F::PushWordDiffers), untold: CANNOT_TELL.by_why(), not_asked }
}

/// One value of the push data. An address of two words is one, and so are all constants of a root parameter.
#[derive(Clone, Copy, Debug)]
enum Value<'a> {
    HostBlock,
    QuadMask,
    /// The word between the host's and the roots'.
    Zero,
    Root(&'a RootWord),
    Plan(&'a PlanWord),
}

/// What a value must be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Says {
    Word(u8, u32),
    Address(u8, u64),
    Right(bool),
    Untold(Untold),
    NotAsked(Why),
}

impl State {
    /// Behind all that a bind does to its push data, ahead of its push. `sent`: the outboxes of the final set were sent for this walk already; else they are ahead of the first question to the set, and never twice.
    pub(in crate::draw::linux::records) fn compare_words(&self, pipeline: &str, samples: u32, plan: &PushPlan, facts: &Facts, compute: bool, bound: &Bound, sent: bool) {
        let look = Look { state: self, plan, facts, compute, samples, bound, sent: Cell::new(sent) };
        // Both stages list the same roots.
        let roots = plan.first.as_ref().or(plan.pixel.as_ref()).into_iter().flat_map(|stage| &stage.roots);
        let words = plan.first.iter().chain(&plan.pixel).flat_map(|stage| &stage.words).filter(|word| !matches!(word.what, What::Check { .. }));
        let values = [Value::HostBlock, Value::QuadMask, Value::Zero].into_iter().chain(roots.map(Value::Root)).chain(words.map(Value::Plan));
        for value in values {
            let says = look.says(value);
            if let Says::NotAsked(why) = says {
                NOT_ASKED[why as usize].fetch_add(1, Relaxed);
                continue;
            }
            ASKED.fetch_add(1, Relaxed);
            match look.right(says) {
                Some(true) => {}
                Some(false) if look.says(value) == says && look.nothing_moved() => {
                    report::fault(F::PushWordDiffers, &pipeline, &format_args!("{value:?}: must be {says:x?}, the shaders get {:x?} (words {:?} and {:?})", bound.walked.push, bound.walked.first, bound.walked.pixel));
                }
                _ => CANNOT_TELL.add(if let Says::Untold(why) = says { why } else { Untold::Unsure }),
            }
        }
    }
}

struct Look<'a> {
    state: &'a State,
    plan: &'a PushPlan,
    facts: &'a Facts,
    compute: bool,
    samples: u32,
    bound: &'a Bound,
    sent: Cell<bool>,
}

impl Look<'_> {
    fn k(&self) -> u64 {
        u64::from(self.facts.k_high) << 32
    }

    fn zeros(&self) -> u64 {
        crate::fixed::zeros_card() + self.k()
    }

    /// The word at `at`; `None` if it is not among those pushed.
    fn word(&self, at: u8) -> Option<u32> {
        let walked = &self.bound.walked;
        (walked.first.contains(&at) || walked.pixel.contains(&at)).then(|| walked.push[usize::from(at)])
    }

    fn address(&self, at: u8) -> Option<u64> {
        Some(u64::from(self.word(at + 1)?) << 32 | u64::from(self.word(at)?))
    }

    fn right(&self, says: Says) -> Option<bool> {
        match says {
            Says::Word(at, wanted) => Some(self.word(at) == Some(wanted)),
            Says::Address(at, wanted) => Some(self.address(at) == Some(wanted)),
            Says::Right(right) => Some(right),
            Says::Untold(_) | Says::NotAsked(_) => None,
        }
    }

    fn nothing_moved(&self) -> bool {
        (stage::seq(), crate::bufobj::opened()) == (self.bound.seen.0, self.bound.seen.1)
    }

    fn says(&self, value: Value<'_>) -> Says {
        match value {
            Value::HostBlock => host_block::address(self.facts.k_high).map_or(Says::Right(false), |block| Says::Address(HOST_BLOCK_AT, block)),
            Value::QuadMask => Says::Word(QUAD_MASK_AT, self.quads()),
            Value::Zero => Says::Word(QUAD_MASK_AT + 1, 0),
            Value::Root(root) => self.root(root),
            Value::Plan(word) => self.plan_word(word),
        }
    }

    /// A bit for each pixel of a quad that has a sample in the title's mask, 16 bits a pixel; all four without one.
    fn quads(&self) -> u32 {
        if self.compute {
            return 0;
        }
        let Some(mask) = self.state.quad_mask else { return 15 };
        let samples = self.samples.clamp(1, 16);
        (0..4).filter(|pixel| (0..samples).any(|sample| mask & 1 << (16 * pixel + sample) != 0)).map(|pixel| 1 << pixel).sum()
    }

    fn root_of(&self, slot: u8) -> &Root {
        self.state.roots_ref(self.compute).get(usize::from(slot)).unwrap_or(&Root::None)
    }

    fn root(&self, &RootWord { slot, kind, at }: &RootWord) -> Says {
        match (kind, self.root_of(slot)) {
            (RootKind::Constants(count), root) => {
                let set: &[u32] = if let Root::Constants(set) = root { set } else { &[] };
                Says::Right((0..count).all(|n| self.word(at + n) == Some(set.get(usize::from(n)).copied().unwrap_or(0))))
            }
            (RootKind::Table, &Root::Table(address)) => self.table_word(slot, at, address),
            (RootKind::Table, _) => Says::Word(at, crate::fixed::null_table_card()),
            (RootKind::View, &Root::View(address, _)) if !crate::shadow::in_null_page(address) => {
                copy_of(address, 1).map_or_else(Says::Untold, |copy| Says::Address(at, copy.gpu(address)))
            }
            (RootKind::View, _) => Says::Address(at, self.zeros()),
        }
    }

    /// The word of the table the title set at `address`: its place, its version's, or that of the bind's own where one is due.
    fn table_word(&self, slot: u8, at: u8, address: u64) -> Says {
        let card = match self.state.records.version(self.compute, slot, address) {
            Some(version) => version.card(),
            None if address == 0 => crate::fixed::null_table_card(),
            None if self.state.table_of_title(address, 0).is_err() => return Says::NotAsked(Why::Null),
            None => if vesuvite_gpu_abi::graphics_heap::ROOM.holds(address, 1) { crate::fixed::room_card_of(address) as u32 } else { address as u32 },
        };
        if !self.own_is_due(slot) {
            return Says::Word(at, card);
        }
        self.state.records.list.tables.get(&(card, slot, self.bound.pipeline)).map_or(Says::NotAsked(Why::Copied), |&own| Says::Word(at, own))
    }

    /// Whether shaders that read the table at `slot` in memory would find something there that is not right for them.
    fn own_is_due(&self, slot: u8) -> bool {
        let mut read = self.facts.in_memory.iter().filter(|at| at.slot == slot).peekable();
        if read.peek().is_none() {
            return false;
        }
        let slotless = |record: Words| shows_memory(&record) && matches!(record[WORD_SLOT] & SLOT_MASK, NULL_SLOT | UNMADE_SLOT);
        let short = |entry: u16, end: u32| match self.record(slot, entry) {
            None => true,
            Some(record) if shows_memory(&record) => record[WORD_SIZE] < end,
            Some(record) => address(&record) != self.zeros(),
        };
        let mut checks = self.plan.first.iter().chain(&self.plan.pixel).flat_map(|stage| &stage.words).filter(|word| word.slot == slot);
        self.bound.masked.contains(&slot)
            || read.any(|at| self.record(slot, at.entry).is_some_and(slotless))
            || checks.any(|word| matches!(word.what, What::Check { end } if short(word.entry, end)))
    }

    /// The record of a table entry, if it is one.
    fn record(&self, slot: u8, entry: u16) -> Option<Words> {
        let len = self.facts.lens.get(usize::from(slot)).copied().unwrap_or(0);
        self.state.bound_table(self.compute, slot, len)?.record(entry).filter(|record| key(record).is_some())
    }

    fn plan_word(&self, word: &PlanWord) -> Says {
        if self.bound.masked.contains(&word.slot) {
            return Says::NotAsked(Why::Unnamed);
        }
        let null = match word.what {
            What::Slot | What::Records => Says::Word(word.at, 0),
            What::Constant { .. } => Says::Address(word.at, self.zeros()),
            _ => Says::Address(word.at, 0),
        };
        match self.record(word.slot, word.entry) {
            Some(record) if record[WORD_SHAPE] & NUMBERED != 0 => self.numbered(word, &record, null),
            Some(record) if shows_memory(&record) => self.memory(word, &record, null),
            _ => null,
        }
    }

    /// A value from the record of an image or a ray structure.
    fn numbered(&self, word: &PlanWord, record: &Words, null: Says) -> Says {
        match word.what {
            What::Slot => {
                let structure = at_bind::structures().get(record[WORD_SIZE] as usize).is_some_and(|title| title.load(Relaxed) != 0);
                let (slot, named) = (record[WORD_SLOT] & SLOT_MASK, record[WORD_SLOT]);
                match self.word(word.at) {
                    _ if structure => Says::NotAsked(Why::Structure),
                    // An image the list could not use, which `use_asked` counts.
                    Some(NULL_SLOT) if slot != NULL_SLOT && !self.state.records.list.images_used.contains(&slot) => Says::NotAsked(Why::Null),
                    _ => Says::Word(word.at, named),
                }
            }
            What::TitleAddress => match key(record).and_then(view_behind) {
                Some(behind) => Says::Address(word.at, structure_address(&behind.view).unwrap_or(0)),
                None => Says::NotAsked(Why::Ended),
            },
            _ => null,
        }
    }

    /// A value from the record of memory: from the record as far as it says it, else from the view.
    fn memory(&self, word: &PlanWord, record: &Words, null: Says) -> Says {
        let held = key(record).and_then(view_held);
        let title = || held.clone().map(Held::view).as_ref().and_then(memory_of).map(|memory| memory.0);
        let slot = record[WORD_SLOT] & SLOT_MASK;
        let (card, size) = if slot != NULL_SLOT {
            (address(record), record[WORD_SIZE])
        } else {
            let Some(Held::Stands(view)) = &held else { return Says::NotAsked(Why::Ended) };
            match self.place(view) {
                Ok(place) => place,
                // The bind found nothing either, and said so.
                Err(_) if self.right(null) == Some(true) => return Says::NotAsked(Why::Null),
                Err(says) => return says,
            }
        };
        match word.what {
            What::Slot if matches!(slot, NULL_SLOT | UNMADE_SLOT) => self.slot_of_the_bind(word.at, held.map(Held::view).as_ref(), card, size),
            What::Slot => Says::Word(word.at, record[WORD_SLOT]),
            What::Constant { end } if size >= end => Says::Address(word.at, card),
            What::Constant { end } => match title() {
                None => Says::NotAsked(Why::Ended),
                Some(_) if !self.state.records.list.on_card.is_empty() => Says::NotAsked(Why::Copied),
                Some(title) => self.copied(title, size, end.next_multiple_of(16)).map_or(Says::NotAsked(Why::Copied), |copy| Says::Address(word.at, copy)),
            },
            What::Records => Says::Word(word.at, size / (record[WORD_SHAPE] & STRIDE_MASK).max(1)),
            What::TitleAddress => match held.map(Held::view) {
                None => Says::NotAsked(Why::Ended),
                Some(View::Constant(at, _)) => Says::Address(word.at, at),
                Some(view) => self.title_of(word.at, &view, card, size),
            },
            What::CardAddress => Says::Address(word.at, card),
            What::Check { .. } => unreachable!("it has no word"),
        }
    }

    /// Where the card has the memory of `view` now, and its bytes; else what to say of the value.
    fn place(&self, view: &View) -> Result<(u64, u32), Says> {
        let View::Constant(at, size) = *view else {
            let unsure = Says::Untold(Untold::Unsure);
            let (at, len) = memory_of(view).ok_or(unsure)?;
            let card = copy_of(at, len).map_err(Says::Untold)?.gpu(at);
            // Buffers may lie in one another: only where both ways to the copy agree is it sure which one is meant.
            return match memory_today(view) {
                Resolved::Untold(why) => Err(Says::Untold(why)),
                Resolved::At(other, _) if other == card => u32::try_from(len).map(|len| (card + self.k(), len)).map_err(|_| unsure),
                _ => Err(unsure),
            };
        };
        // A shader reads whole vectors of 16 bytes, and 64 KiB at most.
        let bytes = size.min(64 << 10).next_multiple_of(16);
        let copy = copy_of(at, size.into()).map_err(Says::Untold)?;
        let there = u64::from(bytes).min(copy.left(at)) as u32;
        if [copy.gpu(at), size.into(), there.into()].iter().all(|n| n % 16 == 0) {
            return Ok((copy.gpu(at) + self.k(), there));
        }
        self.copied(at, size, bytes).map(|card| (card, bytes)).ok_or(Says::NotAsked(Why::Copied))
    }

    /// The title's address of a buffer whose `size` bytes the card has at `card`. Right only if the copy of that memory is there too, as the bind takes the address from the view by the same function.
    fn title_of(&self, at: u8, view: &View, card: u64, size: u32) -> Says {
        let Some((title, _)) = memory_of(view) else { return Says::Untold(Untold::Unsure) };
        if self.address(at) != Some(title) {
            return Says::Address(at, title);
        }
        // The memory may have another copy by now, or one inside the other.
        match copy_of(title, size.into()) {
            Ok(copy) if copy.gpu(title) + self.k() == card => Says::Right(true),
            Ok(_) => Says::Untold(Untold::Unsure),
            Err(why) => Says::Untold(why),
        }
    }

    /// Where the list has `size` bytes of constants at title address `at` with zeros up to `room`.
    fn copied(&self, at: u64, size: u32, room: u32) -> Option<u64> {
        self.state.records.list.copied.get(&(at, size, room)).copied()
    }

    /// A slot the bind made for memory whose record has none: the set says what it shows.
    fn slot_of_the_bind(&self, at: u8, view: Option<&View>, card: u64, size: u32) -> Says {
        let Some(word) = self.word(at) else { return Says::Right(false) };
        let slot = word & SLOT_MASK;
        if word == NULL_SLOT {
            return Says::NotAsked(Why::Null);
        }
        if u64::from(word >> START_SHIFT) != card % DESCRIPTOR_ALIGN {
            return Says::Right(false);
        }
        if !self.sent.replace(true) {
            at_bind::send_told();
        }
        let shows = match view.filter(|view| at_bind::is_typed(view)) {
            Some(view) => [false, true].map(|twin| at_bind::set_shows_typed(slot, card, size.into(), view, twin)),
            None => [at_bind::set_shows(slot, card, size.into()); 2],
        };
        match shows {
            [Some(true), Some(true)] => Says::Right(true),
            [Some(false), _] | [_, Some(false)] => Says::Right(false),
            _ => Says::Untold(Untold::Unsure),
        }
    }
}

#[cfg(test)]
#[path = "words_tests.rs"]
mod tests;
