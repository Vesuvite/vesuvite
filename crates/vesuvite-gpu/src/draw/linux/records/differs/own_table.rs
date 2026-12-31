//! Whether a table of the bind's own, made where the title's lacks a place, a slot or the zeros behind short constants (`late::own_table`), says what the title's views ask for. [`super::compare`] sees the title's table alone, before that.
//!
//! Each entry the shaders read is worked out a second time, from the title's record and the view it names, and not by the functions that set the table right: where the card has the memory by its view, a copy of constants by the list's own note of it, and a slot the bind made by what the final set shows there. Nothing is sent to the set for it, as such tables are many: the write of a slot may still wait, so a "no" of the set is no fault here but for typed views, which are written at once.
//!
//! Every such table is asked, as a run makes some sixty, up to [`MOST_A_FRAME`]. A difference is a fault only if a second look finds one too and no memory moved since the walk; else nobody can tell. What the copies of constants hold is not read, nor whether the walk named every short entry.
//!
//! `own_cut`: constants that end behind their memory's copy. The table says the bytes up to the copy's end: behind it a shader that declares its reads finds zeros in a padded copy, one that goes by the slot reads zeros, and one that picks by address the neighbour's bytes.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_gpu_abi::view_record::{DESCRIPTOR_ALIGN, NULL_SLOT, NUMBERED, SLOT_MASK, START_SHIFT, UNMADE_SLOT, WORD_ADDRESS, WORD_SHAPE, WORD_SIZE, WORD_SLOT, ZEROS, null};

use super::super::super::State;
use super::super::facts::Facts;
use super::super::late::{Words, address, key, memory_of, shows_memory};
use super::super::report::{self, F};
use super::super::{Short, Table};
use super::tally::{Told, Untold, Untolds};
use super::{Compared, Resolved, compare, copy_of, memory_today};
use crate::descriptor::cardrec::at_bind;
use crate::descriptor::held::{Held, view_held};
use crate::descriptor::{View, stage};

/// Tables compared in one frame, so that a scene that makes many does not pay for each.
const MOST_A_FRAME: u64 = 64;

static TABLES: AtomicU64 = AtomicU64::new(0);
static TABLES_LEFT: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);
static CANNOT_TELL: Untolds = Untolds::new();
static CUT: AtomicU64 = AtomicU64::new(0);

/// Why an entry was not asked about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Why {
    Structure,
    Waits,
    Moved,
    NoView,
    NullPage,
    NoNote,
    Fault,
}

const WHYS: [(Why, &str); 7] = [
    (Why::Structure, "of ray structures, which are compared by themselves"),
    (Why::Waits, "whose upload waits"),
    (Why::Moved, "whose view moved to another slot"),
    (Why::NoView, "whose view ended or whose bytes the record's writer copied"),
    (Why::NullPage, "of memory in the null page"),
    (Why::NoNote, "in a copy that the list has no note of"),
    (Why::Fault, "left null, short or without a slot for a fault that has its own count"),
];
static NOT_ASKED: [AtomicU64; WHYS.len()] = [const { AtomicU64::new(0) }; WHYS.len()];

/// The faults after which an entry stays without its copy or its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::draw::linux::records) struct Faults {
    short: u64,
    slot: u64,
}

pub(in crate::draw::linux::records) fn faults() -> Faults {
    Faults { short: report::faulted(F::ShortUncopied) + report::faulted(F::ShortUnmapped), slot: report::faulted(F::NoSlot) }
}

/// A table of the bind's own, for the title's at root slot `slot`.
pub(in crate::draw::linux::records) struct OwnTable<'a> {
    pub(in crate::draw::linux::records) slot: u8,
    pub(in crate::draw::linux::records) title: &'a Table<'a>,
    pub(in crate::draw::linux::records) own: &'a [Words],
    /// All of the walk.
    pub(in crate::draw::linux::records) shorts: &'a [Short],
    /// Before its entries were set right.
    pub(in crate::draw::linux::records) faults: Faults,
}

/// What an entry turned out to be.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Says {
    Right,
    Wrong(String),
    Untold(Untold),
    NotAsked(Why),
}

/// Where the card has the memory of a view.
struct Place {
    card: u64,
    size: u32,
    cut: bool,
}

fn due(frame: u64) -> bool {
    /// The frame, and in the low half the tables of it.
    static OF_FRAME: AtomicU64 = AtomicU64::new(0);
    let frame = frame << 32;
    let next = |was: u64| if was >> 32 << 32 == frame { was + 1 } else { frame + 1 };
    let was = OF_FRAME.try_update(Relaxed, Relaxed, |was| Some(next(was))).unwrap_or_else(|was| was);
    next(was) - frame <= MOST_A_FRAME
}

impl State {
    /// `seen`: the counts of moved memory before the walk.
    pub(in crate::draw::linux::records) fn compare_own_table(&self, pipeline: &str, facts: &Facts, table: &OwnTable<'_>, seen: (u64, u64, u64)) {
        if !due(crate::frame::current()) {
            TABLES_LEFT.fetch_add(1, Relaxed);
            return;
        }
        TABLES.fetch_add(1, Relaxed);
        let look = Look { state: self, zeros: crate::fixed::zeros_card() + (u64::from(facts.k_high) << 32), k: u64::from(facts.k_high) << 32, table, cut: Cell::new(false) };
        let mut before = None;
        // In order, and twice where both stages read one.
        for entry in facts.in_memory.iter().filter(|at| at.slot == table.slot).map(|at| at.entry) {
            if before.replace(entry) == Some(entry) {
                continue;
            }
            let says = look.says(entry);
            if look.cut.take() {
                CUT.fetch_add(1, Relaxed);
            }
            if let Says::NotAsked(why) = says {
                NOT_ASKED[why as usize].fetch_add(1, Relaxed);
                continue;
            }
            ASKED.fetch_add(1, Relaxed);
            match says {
                Says::Untold(why) => CANNOT_TELL.add(why),
                Says::Right => {}
                Says::Wrong(how) if look.says(entry) == Says::Wrong(how.clone()) && (stage::seq(), crate::bufobj::opened()) == (seen.0, seen.1) => {
                    report::fault(F::OwnDiffers, &pipeline, &format_args!("root slot {}, entry {entry}: {how}", table.slot));
                }
                _ => CANNOT_TELL.add(Untold::Unsure),
            }
        }
    }
}

struct Look<'a> {
    state: &'a State,
    k: u64,
    zeros: u64,
    table: &'a OwnTable<'a>,
    /// The entry looked at last is of constants cut to what their memory's copy holds.
    cut: Cell<bool>,
}

fn wrong(what: &str, own: &Words, wanted: &dyn std::fmt::Debug) -> Says {
    Says::Wrong(format!("{what}: the bind's own table says {own:x?}, wanted {wanted:x?}"))
}

impl Look<'_> {
    /// The furthest end among the stages that read constants of `entry` past the view's.
    fn end(&self, entry: u16) -> Option<u32> {
        self.table.shorts.iter().filter(|short| short.at.is_none() && (short.slot, short.entry) == (self.table.slot, entry)).map(|short| short.end).max()
    }

    fn says(&self, entry: u16) -> Says {
        self.cut.set(false);
        let title = self.table.title.record(entry).filter(|record| key(record).is_some()).unwrap_or(null(0));
        let Some(own) = self.table.own.get(usize::from(entry)) else { return Says::Wrong("the bind's own table ends before it".into()) };
        let end = self.end(entry);
        if !shows_memory(&title) {
            return self.no_memory(own, &title, end);
        }
        let held = key(&title).and_then(view_held);
        let slot = title[WORD_SLOT] & SLOT_MASK;
        let homeless = slot == NULL_SLOT;
        let place = match &held {
            Some(Held::Stands(view)) if homeless => Some(self.place(view)),
            _ => None,
        };
        if let Some(Err(says @ Says::Untold(_))) = &place {
            return says.clone();
        }
        if (homeless || slot == UNMADE_SLOT) && !shows_memory(own) {
            let there = match &place {
                Some(place) => place.is_ok(),
                None => matches!(&held, Some(Held::Stands(view)) if memory_of(view).is_some()),
            };
            return match there {
                true => wrong("memory the card has is null", own, &title),
                false if own[WORD_SIZE..] != null(0)[WORD_SIZE..] || address(own) != end.map_or(address(&null(0)), |_| self.zeros) => wrong("no null view", own, &null(0)),
                false => Says::NotAsked(Why::Fault),
            };
        }
        let place = match place {
            Some(Ok(place)) => place,
            Some(Err(says)) => return says,
            None if homeless => return Says::NotAsked(Why::NoView),
            None => Place { card: address(&title), size: title[WORD_SIZE], cut: false },
        };
        // The stride, the tags and the key are the title's in any case.
        let same = |at: usize| own[at] == title[at];
        if own[WORD_SIZE] != place.size || !same(WORD_SHAPE) || !(WORD_SLOT + 1..title.len()).all(same) {
            return wrong("size, stride or name", own, &(place.size, title));
        }
        self.cut.set(place.cut);
        let view = held.map(Held::view);
        for says in [self.address(own, view.as_ref(), &place, end), self.slot(own, title[WORD_SLOT], view.as_ref(), &place)] {
            if says != Says::Right {
                return says;
            }
        }
        if homeless { Says::Right } else { self.content(&title) }
    }

    /// An image, a ray structure or a null view: the title's words, but the zeros' address where the shader reads constants there.
    fn no_memory(&self, own: &Words, title: &Words, end: Option<u32>) -> Says {
        let mut wanted = *title;
        if end.is_some() {
            (wanted[WORD_ADDRESS], wanted[WORD_ADDRESS + 1]) = (self.zeros as u32, (self.zeros >> 32) as u32);
        }
        if *own != wanted {
            return wrong("a view of no memory", own, &wanted);
        }
        if title[WORD_SHAPE] & NUMBERED == 0 {
            return Says::Right;
        }
        if at_bind::structures().get(title[WORD_SIZE] as usize).is_some_and(|title| title.load(Relaxed) != 0) {
            return Says::NotAsked(Why::Structure);
        }
        self.content(title)
    }

    /// Whether the title's record, whose words the table has, is right itself.
    fn content(&self, title: &Words) -> Says {
        match compare(title, self.k) {
            Compared::Same => Says::Right,
            Compared::Differs(how) => Says::Wrong(how),
            Compared::Waits => Says::NotAsked(Why::Waits),
            Compared::Moved => Says::NotAsked(Why::Moved),
            Compared::Not => Says::NotAsked(Why::NoView),
            Compared::Untold(why) => Says::Untold(why),
        }
    }

    /// Whether the card finds at the entry's address the view's bytes, and zeros behind them up to `end`.
    fn address(&self, own: &Words, view: Option<&View>, place: &Place, end: Option<u32>) -> Says {
        let at = address(own);
        let Some(end) = end.filter(|&end| place.size < end) else {
            return if at == place.card { Says::Right } else { wrong("address", own, &place.card) };
        };
        // `padded` counts each entry it leaves without a copy.
        if faults().short != self.table.faults.short && [place.card, self.zeros].contains(&at) {
            return Says::NotAsked(Why::Fault);
        }
        if [place.card, self.zeros, 0].contains(&at) {
            return wrong("short constants without zeros behind", own, &end);
        }
        let Some((title, _)) = view.and_then(memory_of) else { return Says::NotAsked(Why::NoView) };
        let room = end.next_multiple_of(16);
        let noted = self.state.card_copies(title, place.size, room).or_else(|| self.copied(title, place.size, room));
        match noted {
            Some(copy) if copy == at => Says::Right,
            Some(copy) => wrong("short constants in another copy", own, &(copy, end)),
            // A copy the list knows with less room: the bytes behind it are somebody else's.
            None => wrong("short constants in no copy that reaches as far as the shader", own, &end),
        }
    }

    /// Whether the entry's slot word is `title`, the title's, or names one of the bind's that shows the memory.
    fn slot(&self, own: &Words, title: u32, view: Option<&View>, place: &Place) -> Says {
        let slot = own[WORD_SLOT] & SLOT_MASK;
        if !matches!(title & SLOT_MASK, NULL_SLOT | UNMADE_SLOT) {
            return if own[WORD_SLOT] == title { Says::Right } else { wrong("slot", own, &title) };
        }
        if slot == NULL_SLOT && faults().slot != self.table.faults.slot {
            return Says::NotAsked(Why::Fault);
        }
        if matches!(slot, NULL_SLOT | UNMADE_SLOT) {
            return wrong("no slot", own, &place.card);
        }
        if u64::from(own[WORD_SLOT] >> START_SHIFT) != place.card % DESCRIPTOR_ALIGN {
            return wrong("the place in its descriptor", own, &(place.card % DESCRIPTOR_ALIGN));
        }
        let size = u64::from(place.size);
        let typed = view.filter(|view| at_bind::is_typed(view));
        let shows = match typed {
            Some(view) => [false, true].map(|twin| at_bind::set_shows_typed(slot, place.card, size, view, twin)),
            None => [at_bind::set_shows(slot, place.card, size); 2],
        };
        match shows {
            [Some(true), Some(true)] => Says::Right,
            [Some(false), _] | [_, Some(false)] if typed.is_some() => wrong("a pair of slots that shows something else", own, &(place.card, size)),
            // Nothing is sent for this compare, so it may be what the slot showed before. Typed views are written at once.
            [Some(false), _] | [_, Some(false)] => Says::Untold(Untold::Waits),
            _ => Says::Untold(Untold::Unsure),
        }
    }

    /// Where the card has the memory of `view` now; else what to say of the entry.
    fn place(&self, view: &View) -> Result<Place, Says> {
        let Some((at, len)) = memory_of(view) else { return Err(Says::NotAsked(Why::NoView)) };
        if crate::shadow::in_null_page(at) {
            return Err(Says::NotAsked(Why::NullPage));
        }
        // Memory may lie in one copy inside another: only where both ways to it agree is it sure which one is meant.
        let today = match memory_today(view) {
            Resolved::Untold(why) => return Err(Says::Untold(why)),
            today => today,
        };
        if let View::Constant(_, size) = *view {
            // A shader reads whole vectors of 16 bytes, and 64 KiB at most: what the view says, or up to the copy's end.
            let bytes = size.min(64 << 10).next_multiple_of(16);
            let copy = copy_of(at, size.into()).map_err(Says::Untold)?;
            let (card, there) = (copy.gpu(at), u64::from(bytes).min(copy.left(at)) as u32);
            let named = there != 0 && size % 16 == 0 && there % 16 == 0 && card % 16 == 0;
            return match (named, today) {
                (true, Resolved::At(other, _)) if card == other => Ok(Place { card, size: there, cut: there < bytes }),
                (false, Resolved::Copied) => self.copied(at, size, bytes).map(|card| Place { card, size: bytes, cut: false }).ok_or(Says::NotAsked(Why::NoNote)),
                _ => Err(Says::Untold(Untold::Unsure)),
            };
        }
        let card = copy_of(at, len).map_err(Says::Untold)?.gpu(at);
        match u32::try_from(len) {
            Ok(size) if today == Resolved::At(card, len) => Ok(Place { card, size, cut: false }),
            _ => Err(Says::Untold(Untold::Unsure)),
        }
    }

    /// Where the list has `size` bytes of constants at title address `at` with zeros up to `room`.
    fn copied(&self, at: u64, size: u32, room: u32) -> Option<u64> {
        self.state.records.list.copied.get(&(at, size, room)).copied()
    }
}

/// Since the start.
pub(super) fn told() -> Told {
    let mut not_asked = WHYS.map(|(why, says)| (says, NOT_ASKED[why as usize].load(Relaxed))).to_vec();
    not_asked.push(("whole tables past the most of a frame", TABLES_LEFT.load(Relaxed)));
    Told { what: "entries of a bind's own tables against the title's views", asked: ASKED.load(Relaxed), wrong: report::faulted(F::OwnDiffers), untold: CANNOT_TELL.by_why(), not_asked }
}

/// With what [`told`] leaves out: the tables, and the entries that are right but cut.
pub(in crate::draw::linux::records) fn line() -> String {
    let Told { asked, wrong, not_asked, .. } = told();
    let cannot_tell = CANNOT_TELL.total();
    let [tables, cut] = [&TABLES, &CUT].map(|n| n.load(Relaxed));
    let none = if asked == 0 { " (none looked at)" } else { "" };
    let left: u64 = not_asked.iter().map(|why| why.1).sum();
    format!("records_own_tables[since the start: own_differs={wrong} of {asked}{none} in tables={tables} own_cut={cut} cannot_tell={cannot_tell} not_asked={left}]")
}

#[cfg(test)]
#[path = "own_table_tests.rs"]
mod tests;
