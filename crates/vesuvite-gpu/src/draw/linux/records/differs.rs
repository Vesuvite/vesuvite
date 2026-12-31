//! One walk in 1,024, or in 64 with `VSV_RECORD_COMPARE=64`, also asks today's resolver, which every bind of the slot lists goes by, what each entry shows, and compares: the image, its format, levels and layers, or the memory's card address, its bytes, its stride and where in its descriptor it begins. Pass: `differs` 0 of `compared`.
//!
//! Behind such a walk of a program that picks views of the view heap by index, [`TOGETHER`] views there are compared too, as its list goes ([`compare_picked`]). Pass: `picked_differs` 0 of `picked_compared`, which is a count of its own: 0 of 0 says nothing.
//!
//! Behind both, the final set is asked whether each compared slot shows what its record says ([`in_set`]).
//!
//! Every table of a bind's own is compared as it is made, as few are ([`own_table`]).
//!
//! And the push data of such a walk is worked out a second time ([`words`]). What came of all of it is said at the end of a run, kind by kind ([`tally`]).
//!
//! A ray structure is compared once the bind has asked for it: the title builds it on a list behind its fill of the table, so before that the table may name the one that stood there before.
//!
//! No difference is told from: a view whose upload is not queued yet, which keeps its picture on both paths (`waited`), and one whose slot moved since the title filled the table (`moved_since`): there the table's slot is the older one, and lists filled later see the newer.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use vesuvite_gpu_abi::graphics_heap::HELD;
use vesuvite_gpu_abi::interface::VIEW_HEAP_PLACES;
use vesuvite_gpu_abi::push_plan::{PlanWord, PushPlan, What};
use vesuvite_gpu_abi::view_record::{DESCRIPTOR_ALIGN, NUMBERED, SLOT_MASK, START_SHIFT, STRIDE_MASK, UNMADE_SLOT, VIEW_BYTES, WORD_SHAPE, WORD_SIZE, WORD_SLOT};

use super::super::State;
use super::Table;
use super::facts::Facts;
use super::live::Bound;
use super::late::{Words, address, key, memory_of, shows_memory};
use super::report::{self, F, N};
use super::uses::Ask;
use crate::descriptor::cardrec::at_bind::{self, Today};
use crate::descriptor::cardrec::peek::{Says, looks};
use crate::descriptor::host::{constant_bytes, constant_place, stride_today};
use crate::descriptor::held::{Held, view_held};
use crate::descriptor::{Behind, View, view_behind};
use crate::host::HostList;
use crate::shadow::{Peeked, Shadow, peek};

pub(super) mod in_set;
pub(super) mod own_table;
pub(super) mod tally;
mod words;

use tally::{Untold, Untolds};

static UNTOLD: Untolds = Untolds::new();
static PICKED_UNTOLD: Untolds = Untolds::new();

/// What an entry shows against what today's resolver finds for its view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Compared {
    Same,
    /// Its upload is not queued.
    Waits,
    /// Its slot is not the one of the moment.
    Moved,
    /// Not comparable: the view ended, or the bind finds it itself.
    Not,
    /// Where the card has its memory is not known without a copy being made.
    Untold(Untold),
    Differs(String),
}

impl State {
    /// Whether it had to send the outboxes of the final set: a walk does so once at most.
    pub(super) fn compare_with_today(&mut self, pipeline: &str, plan: &PushPlan, facts: &Facts, tables: &[Table<'_>], asks: &[Ask]) -> bool {
        let words = plan.first.iter().chain(&plan.pixel).flat_map(|stage| &stage.words);
        let pushed = words.filter(|word| !matches!(word.what, What::Check { .. })).map(|&PlanWord { slot, entry, .. }| (slot, entry));
        let mut entries: Vec<(u8, u16)> = pushed.chain(facts.in_memory.iter().map(|at| (at.slot, at.entry))).collect();
        entries.sort_unstable();
        entries.dedup();
        entries.retain(|at| !asks.iter().any(|ask| matches!(ask, Ask::Structure(traced) if traced.entry().0 == *at)));
        let k = u64::from(facts.k_high) << 32;
        let mut looked_at = Vec::with_capacity(entries.len());
        for (slot, entry) in entries {
            let Some(record) = tables.get(usize::from(slot)).and_then(|table| table.record(entry)) else { continue };
            let found = compare(&record, k);
            tell(pipeline, (slot, entry), &found);
            looked_at.push(((slot, entry), record, found));
        }
        in_set::ask(pipeline, k, &looked_at)
    }
}

fn tell(pipeline: &str, (slot, entry): (u8, u16), found: &Compared) {
    match found {
        Compared::Same | Compared::Differs(_) => report::add_now(N::Compared, 1),
        Compared::Waits => report::add_now(N::Waited, 1),
        Compared::Moved => report::add_now(N::MovedSince, 1),
        Compared::Not => report::add_now(N::NotCompared, 1),
        Compared::Untold(why) => UNTOLD.add(*why),
    }
    if let Compared::Differs(how) = found {
        report::fault(F::Differs, &pipeline, &(slot, entry, how));
    }
}

/// The ray structures of `bound`, asked for by now, against the one that stands at the title's address of each: whatever slot shows it, the number's or one the bind made.
pub(super) fn compare_structures(pipeline: &str, bound: &Bound) {
    for ask in &bound.asks {
        let Ask::Structure(traced) = ask else { continue };
        let (at, key) = traced.entry();
        let found = match view_behind(key) {
            Some(Behind { view, cell, .. }) => of_today(traced.word(&bound.walked.push) & SLOT_MASK, &view, cell.as_ref()),
            None => Compared::Not,
        };
        tell(pipeline, at, &found);
    }
}

fn of_today(slot: u32, view: &View, cell: Option<&std::sync::Arc<crate::resource::ObjectCell>>) -> Compared {
    match at_bind::against_today(slot, view, cell) {
        Today::Same => Compared::Same,
        Today::Waits => Compared::Waits,
        Today::Other(how) => Compared::Differs(how),
    }
}

pub(super) fn compare(record: &Words, k: u64) -> Compared {
    if record[WORD_SHAPE] & NUMBERED != 0 {
        let Some(Behind { view, cell, .. }) = key(record).and_then(view_behind) else { return Compared::Not };
        let slot = record[WORD_SLOT] & SLOT_MASK;
        if at_bind::slot_now(record[WORD_SIZE]) != slot {
            return Compared::Moved;
        }
        return of_today(slot, &view, cell.as_ref());
    }
    // One that ended names what is there now, and the record what was.
    let Some(Held::Stands(view)) = key(record).and_then(view_held) else { return Compared::Not };
    if shows_memory(record) && record[WORD_SLOT] & SLOT_MASK == vesuvite_gpu_abi::view_record::NULL_SLOT {
        return Compared::Not;
    }
    let shown = shows_memory(record).then(|| (address(record).wrapping_sub(k), u64::from(record[WORD_SIZE])));
    let (slot, start) = (record[WORD_SLOT] & SLOT_MASK, record[WORD_SLOT] >> START_SHIFT);
    if shows_memory(record) && slot != UNMADE_SLOT && u64::from(start) != address(record) % DESCRIPTOR_ALIGN {
        return Compared::Differs(format!("{view:?}: at {:#x} the record says it begins {start} bytes into its descriptor", address(record)));
    }
    let today = match memory_today(&view) {
        Resolved::At(card, len) => Some((card, len)),
        Resolved::Null => None,
        Resolved::Copied => return Compared::Not,
        Resolved::Untold(why) => return Compared::Untold(why),
    };
    if shown != today {
        return Compared::Differs(format!("{view:?}: the record says {shown:x?}, today's resolver {today:x?}"));
    }
    let strides = [record[WORD_SHAPE] & STRIDE_MASK, stride_today(&view)];
    if shown.is_some() && strides[0] != strides[1] {
        return Compared::Differs(format!("{view:?}: the record says elements of {} bytes, the slot lists {}", strides[0], strides[1]));
    }
    Compared::Same
}

/// Views of the view heap compared behind one walk, and the places looked at for them: most of the heap may be empty.
const TOGETHER: u32 = 16;
const LOOKED_AT: u32 = 256;
/// In place of a program's name.
const VIEW_HEAP: &str = "the view heap";
/// Where in the view heap the next ones are, so that by and by each place comes up where shaders can pick.
static NEXT: AtomicU32 = AtomicU32::new(0);

/// The places of the view heap from its first on that have memory. Asked once, page by page of the kernel: the title makes the heap whole ahead of its first list and keeps it to the end, but that is its word. One with less than shaders can pick from is an error, and nothing behind its end is read.
fn places() -> u32 {
    static THERE: OnceLock<u32> = OnceLock::new();
    *THERE.get_or_init(|| {
        let there = (crate::texture::readable_from(HELD.at as usize, HELD.len as usize) as u64 / VIEW_BYTES) as u32;
        if there < VIEW_HEAP_PLACES {
            tracing::error!(there, expected = VIEW_HEAP_PLACES, at = format_args!("{:#x}", HELD.at), "records: the view heap has memory for fewer places than shaders can pick from; the compare of picked views goes round those alone");
        }
        there
    })
}

/// Compares views of the view heap where a walk of `lists` was compared whose program picks there. Which it picks is known on the card alone, so they are any [`TOGETHER`], one after another. On the submit thread, once the submission's own records are written: those are what the shaders find.
pub(crate) fn compare_picked(lists: &[&HostList]) {
    // Of every list, as each is noted for itself.
    let Some(k) = lists.iter().fold(None, |k, list| list.take_compares_picks().or(k)) else { return };
    let there = places();
    let first = NEXT.load(Relaxed);
    let (mut looked, mut compared, mut looked_at) = (0, 0, Vec::new());
    while looked < LOOKED_AT.min(there) && compared < TOGETHER {
        let place = (first + looked) % there;
        looked += 1;
        let record = at_bind::record_at(HELD.at + u64::from(place) * VIEW_BYTES);
        if matches!(Says::of(&record), Says::Nothing) {
            continue;
        }
        let found = compare(&record, k);
        looked_at.push((place, record, found.clone()));
        match found {
            Compared::Same => {}
            Compared::Differs(how) => report::fault(F::PickedDiffers, &VIEW_HEAP, &(place, how)),
            Compared::Untold(why) => {
                PICKED_UNTOLD.add(why);
                continue;
            }
            Compared::Waits | Compared::Moved | Compared::Not => {
                report::add_now(N::PickedLeft, 1);
                continue;
            }
        }
        report::add_now(N::PickedCompared, 1);
        compared += 1;
    }
    in_set::ask(VIEW_HEAP, k, &looked_at);
    if there != 0 {
        NEXT.store((first + looked) % there, Relaxed);
    }
}

/// Where a bind would have the card read a view of memory now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Resolved {
    Null,
    /// The card's address, and the bytes.
    At(u64, u64),
    /// Constants off the card's grid: the bind copies them.
    Copied,
    Untold(Untold),
}

/// The copy of `peeked`, looked up only: a compare that made one would have other records of that memory name it, and so change what shaders read.
fn copy_in(peeked: Peeked) -> Result<std::sync::Arc<Shadow>, Untold> {
    match peeked {
        Peeked::Copy(copy) => Ok(copy),
        Peeked::Unmade => Err(Untold::Unmade),
        Peeked::Refused => Err(Untold::Refused),
    }
}

fn copy_of(at: u64, len: u64) -> Result<std::sync::Arc<Shadow>, Untold> {
    copy_in(peek(at, len))
}

/// By the looks of a bind. One that would make the copy of the whole resource ends them: a narrower copy that is there is not the bind's answer then.
fn memory_today(view: &View) -> Resolved {
    let Some((at, len)) = memory_of(view).filter(|&(at, _)| !crate::shadow::in_null_page(at)) else { return Resolved::Null };
    let copy = looks(view, at, len).map(copy_in).find(|copy| !matches!(copy, Err(Untold::Refused)));
    match (copy.unwrap_or(Err(Untold::Refused)), view) {
        (Err(why), _) => Resolved::Untold(why),
        (Ok(copy), &View::Constant(at, size)) => constant_place(&copy, at, size).map_or(Resolved::Copied, |card| Resolved::At(card, constant_bytes(size).into())),
        (Ok(copy), _) => Resolved::At(copy.gpu(at), len),
    }
}

#[cfg(test)]
#[path = "differs_tests.rs"]
mod tests;
