//! Whether a slot still shows, when the card draws, what it showed when a bind named it (`VSV_RECORD_CHECK=1`). The final set is written in place, so a slot that is given away too early shows another view to a list that is not through: no compare of records sees that.
//!
//! A list's packets run after the title's calls, so a slot could be given away in between: who sees the call keeps [`handed`] of each record and gives it to [`OfList::note`] at the run.
//!
//! From the reader's side a list keeps each slot its binds name, and how often that slot had been handed out by then ([`Named`]): asked again as its submission is prepared and once the card is done with it. From the writer's side the free queue asks, as it frees a slot, who may still find it ([`freed`]): a list that named it, or the card's copy of the view heap, which shaders pick from by index.
//!
//! One slot rightly shows another view than the record beside it says: that of a streamed texture whose next range has no copy on the card's queue yet, which keeps the picture before (`record::links`). Who keeps it says so here ([`keeps`]), and only what was said there is not a fault.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Mutex, MutexGuard, OnceLock};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{LAST_HALF, NULL_SLOT, NUMBERED, SLOT_MASK, UNMADE_SLOT, VIEW_WORDS, WORD_ADDRESS, WORD_SHAPE, WORD_SIZE, WORD_SLOT, key_of};

use super::places::{Place, Words};
use super::report;
use super::slots::{SLOTS, Slots, slots};
use crate::fixed::HeapName;
use crate::host::FastMap;
use crate::reclaim::{EpochTicket, HOST};

static BEFORE_RUN: FaultCounter = report::fault("slot_reused_before_run", "slots a bind named that were another view's when the list was sent");
static IN_FLIGHT: FaultCounter = report::fault("slot_reused_in_flight", "slots a bind named that were another view's when the card was done with the list");
static OTHER: FaultCounter = report::fault("slot_shows_other", "slots a bind named whose descriptor shows other memory than the record beside them");
static BEFORE: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.cardrec", "slot_shows_before")
    .what("slots a bind named that show the picture before of a streamed texture whose next range is not on the card yet, and are kept for that");
static FREED_NAMED: FaultCounter = report::fault("slot_freed_while_named", "slots freed while a list that named them was not through");
static FREED_ON_CARD: FaultCounter = report::fault("slot_freed_on_card", "slots freed while the card's copy of the view heap named them, or a submission that could read it there was not through");

/// How many slots showed the picture before.
#[cfg(test)]
pub(crate) fn shown_before() -> u64 {
    BEFORE.get()
}

pub(crate) fn faults() -> [&'static FaultCounter; 5] {
    [&BEFORE_RUN, &IN_FLIGHT, &OTHER, &FREED_NAMED, &FREED_ON_CARD]
}

/// By slot.
struct Of {
    /// How often it was handed out.
    handed: [AtomicU32; SLOTS as usize],
    /// The newest recording whose binds named it.
    by: [AtomicU64; SLOTS as usize],
    /// What was written to it, [`shown`] or [`shown_image`]; 0 for a typed buffer and as long as nothing was.
    shows: [AtomicU64; SLOTS as usize],
    /// Places of the card's view heap that name it, and the last submission that took it off one.
    on_card: [AtomicU32; SLOTS as usize],
    off_card: [AtomicU64; SLOTS as usize],
}

static OF: Of = Of {
    handed: [const { AtomicU32::new(0) }; SLOTS as usize],
    by: [const { AtomicU64::new(0) }; SLOTS as usize],
    shows: [const { AtomicU64::new(0) }; SLOTS as usize],
    on_card: [const { AtomicU32::new(0) }; SLOTS as usize],
    off_card: [const { AtomicU64::new(0) }; SLOTS as usize],
};

/// By place of the view heap, the slot its record on the card names.
static CARD: OnceLock<Box<[AtomicU32]>> = OnceLock::new();

/// Read once, and said once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::patch::check_on();
        tracing::info!("view records: the check of named slots and kept words is {} (VSV_RECORD_CHECK)", if on { "on" } else { "off: its counters say 0 and were never asked" });
        on
    })
}

/// How often each question was asked, so that a 0 of [`faults`] has its number beside it.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Asked {
    /// Binds that said their slots, and those slots.
    Binds,
    Slots,
    /// Of those slots, the ones held against the title's call.
    FromCall,
    /// Slots asked again as their submission was prepared, and as the card was done with it.
    BeforeRun,
    InFlight,
    Freed,
    /// Binds that kept their words and were held against a walk.
    Kept,
}

static ASKED: [AtomicU64; Asked::Kept as usize + 1] = [const { AtomicU64::new(0) }; Asked::Kept as usize + 1];

pub(crate) fn asked(what: Asked, n: u64) {
    ASKED[what as usize].fetch_add(n, Relaxed);
}

/// For the line of the faults.
pub(crate) fn asked_line() -> String {
    if !on() {
        return "record_check=off".into();
    }
    let [binds, slots, from_call, before_run, in_flight, freed, kept] = ASKED.each_ref().map(|n| n.load(Relaxed));
    format!("record_check[binds={binds} slots={slots} slots_from_call={from_call} slots_before_run={before_run} slots_in_flight={in_flight} slots_freed={freed} kept_binds={kept} slots_show_before={}]", BEFORE.get())
}

/// The view of an image under `key`, never 0 and never memory.
fn shown_image(key: u64) -> u64 {
    key & !(3 << 62) | 1 << 62
}

/// `len` bytes at card address `at`, never 0.
fn shown(at: u64, len: u64) -> u64 {
    (at.rotate_left(24) ^ len) | 1 << 63
}

fn say(counter: &'static FaultCounter, what: std::fmt::Arguments<'_>) {
    let count = counter.hit();
    if count <= 16 || should_warn_pow2(count) {
        tracing::error!(fault = counter.name(), count, "view records: {what} (the first 16, then at counts that are a power of two)");
    }
}

/// A slot was handed out: what is written to it from now on is another view.
#[inline]
pub(crate) fn handed_out(slot: u32) {
    if on() && slot != NULL_SLOT {
        OF.shows[slot as usize].store(0, Relaxed);
        OF.handed[slot as usize].fetch_add(1, Release);
    }
}

/// The slot `record` names, if it is one that shows something.
fn slot_in(record: &Words) -> Option<u32> {
    let slot = record[WORD_SLOT] & SLOT_MASK;
    (!matches!(slot, NULL_SLOT | UNMADE_SLOT) && slot < SLOTS).then_some(slot)
}

/// How often the slot in `record` was handed out by now, for [`OfList::note`] to hold against the run. In the title's bind of the table that `record` is read from, behind its fill. 0: it names none, or the check is off, which costs one load. Any thread; takes no lock.
#[inline]
pub(crate) fn handed(record: &Words) -> u32 {
    if on() { slot_in(record).map_or(0, |slot| OF.handed[slot as usize].load(Acquire)) } else { 0 }
}

/// `slot` shows `len` bytes of memory at card address `at` from now on.
#[inline]
pub(super) fn shows_memory(slot: u32, at: u64, len: u64) {
    if on() && let Some(shows) = OF.shows.get(slot as usize) {
        shows.store(shown(at, len), Release);
    }
}

/// `slot` shows an image through the view under `key` from now on.
#[inline]
pub(super) fn shows_image(slot: u32, key: u64) {
    if on() && let Some(shows) = OF.shows.get(slot as usize) {
        shows.store(shown_image(key), Release);
    }
}

/// A slot kept for views that are another range of the texture it shows.
struct Kept {
    /// How often it was handed out, and what it shows, as it was kept.
    handed: u32,
    shows: u64,
    /// Those views, as [`shown_image`] says them.
    by: Vec<u64>,
}

/// By slot, with the check on, until it is freed.
static KEPT: Mutex<Option<FastMap<u32, Kept>>> = Mutex::new(None);

/// The record of the view under `key` names `slot`, which shows the picture before, until the view's own is on the card. Before anyone can read that record.
pub(super) fn keeps(slot: u32, key: u64) {
    if !on() || slot == NULL_SLOT || slot >= SLOTS {
        return;
    }
    let (handed, shows) = (OF.handed[slot as usize].load(Acquire), OF.shows[slot as usize].load(Acquire));
    let mut all = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let kept = all.get_or_insert_default().entry(slot).or_insert(Kept { handed, shows, by: Vec::new() });
    if (kept.handed, kept.shows) != (handed, shows) {
        *kept = Kept { handed, shows, by: Vec::new() };
    }
    if !kept.by.contains(&shown_image(key)) {
        kept.by.push(shown_image(key));
    }
}

/// Whether `slot`, handed out `handed` times, shows `shows` because it is kept for the view of a record that says `wanted` ([`keeps`]).
fn is_kept(slot: u32, handed: u32, shows: u64, wanted: u64) -> bool {
    let all = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    all.as_ref().and_then(|all| all.get(&slot)).is_some_and(|kept| (kept.handed, kept.shows) == (handed, shows) && kept.by.contains(&wanted))
}

/// The records `marked`, by place, are on the card for every list from `submission` on.
pub(super) fn on_card(marked: &[(Place, Words)], submission: u64) {
    if !on() {
        return;
    }
    let card = CARD.get_or_init(|| (0..super::spare::VIEW_PLACES).map(|_| AtomicU32::new(NULL_SLOT)).collect());
    for (place, record) in marked {
        let Some(word) = card.get(*place as usize) else { continue };
        let slot = record[WORD_SLOT] & SLOT_MASK;
        let before = word.swap(slot, AcqRel);
        if before != slot {
            if let Some(on) = OF.on_card.get(slot as usize) {
                on.fetch_add(1, AcqRel);
            }
            if before != NULL_SLOT && let Some(on) = OF.on_card.get(before as usize) {
                OF.off_card[before as usize].store(submission, Release);
                on.fetch_sub(1, AcqRel);
            }
        }
    }
}

/// The free queue of `of` frees `slot`, whose `ticket` is reached.
#[inline]
pub(super) fn freed(of: &Slots, slot: u32, ticket: &EpochTicket) {
    if on() && std::ptr::eq(of, slots()) {
        KEPT.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(|all| all.remove(&slot));
        asked(Asked::Freed, 1);
        ask_who_names(slot, ticket);
    }
}

fn ask_who_names(slot: u32, ticket: &EpochTicket) {
    let at = slot as usize;
    let by = OF.by[at].load(Acquire);
    if by != 0 && HOST.is_live(by) {
        say(&FREED_NAMED, format_args!("slot {slot} is freed while recording {by}, which named it, is not through; its ticket waited for recordings up to {} and batches {:?}, the oldest live one is {}, done are {:?}", ticket.recording(), ticket.queues(), HOST.frontier(), crate::frame::completed()));
    }
    let (on, off, done) = (OF.on_card[at].load(Acquire), OF.off_card[at].load(Acquire), crate::host::finished());
    // The submission that took it off had it no more, those before it could read it.
    if on != 0 || off > done + 1 {
        say(&FREED_ON_CARD, format_args!("slot {slot} is freed while {on} places of the card's view heap name it; submission {off} took it off the last one, {done} is done; its ticket waited for recordings up to {} and batches {:?}", ticket.recording(), ticket.queues()));
    }
}

/// What a bind says of a slot it names.
#[derive(Clone, Debug)]
struct Seen {
    handed: u32,
    /// [`shown`] or [`shown_image`] of the record.
    shows: u64,
    pipeline: Box<str>,
    root_slot: u8,
    entry: u16,
    key: u64,
}

impl Seen {
    fn say(&self, counter: &'static FaultCounter, slot: u32, serial: u64, record: Option<&Words>) {
        let view = crate::descriptor::view_by_itself(self.key);
        let heap = view.as_ref().and_then(crate::descriptor::host::buffer_range).map(|(at, _)| HeapName::of(at).name());
        let (handed, shows) = (OF.handed[slot as usize].load(Acquire), OF.shows[slot as usize].load(Acquire));
        say(counter, format_args!(
            "slot {slot} of recording {serial}, pipeline {}, root slot {} entry {}: {view:?} in {heap:?}, named as handed out {} times, now {handed}; descriptor {shows:#x}, the record's {:#x}; {record:x?}",
            self.pipeline, self.root_slot, self.entry, self.handed, self.shows
        ));
    }
}

/// The slots the binds of one list name.
#[derive(Debug, Default)]
pub(crate) struct Named {
    serial: u64,
    slots: FastMap<u32, Seen>,
}

impl Named {
    fn note(&mut self, slot: u32, seen: Seen, record: &Words) {
        OF.by[slot as usize].fetch_max(self.serial, AcqRel);
        let shows = OF.shows[slot as usize].load(Acquire);
        if seen.shows != 0 && shows != 0 && shows != seen.shows {
            if is_kept(slot, seen.handed, shows, seen.shows) {
                BEFORE.hit();
            } else {
                seen.say(&OTHER, slot, self.serial, Some(record));
            }
        }
        if let Some(before) = self.slots.get(&slot).filter(|before| before.handed != seen.handed) {
            before.say(&BEFORE_RUN, slot, self.serial, Some(record));
        }
        self.slots.insert(slot, seen);
    }

    fn ask(&self, counter: &'static FaultCounter, what: Asked) {
        asked(what, self.slots.len() as u64);
        for (&slot, seen) in &self.slots {
            if OF.handed[slot as usize].load(Acquire) != seen.handed {
                seen.say(counter, slot, self.serial, None);
            }
        }
    }
}

/// The [`Named`] of a list, by whoever has the list.
#[derive(Debug, Default)]
pub(crate) struct OfList(Mutex<Named>);

impl OfList {
    fn lock(&self) -> MutexGuard<'_, Named> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `pipeline`, bound in the list live as `serial`, reads `records`: root slot, entry, record, and [`handed`] of it at the title's bind, 0 where nobody kept that. A slot handed out since counts as `slot_reused_before_run`. At the run, on whichever thread; only with the check on ([`on`]).
    pub(crate) fn note(&self, serial: impl FnOnce() -> u64, pipeline: &str, records: impl Iterator<Item = (u8, u16, Words, u32)>) {
        let mut named = self.lock();
        if named.serial == 0 {
            named.serial = serial();
        }
        let (mut slots, mut from_call) = (0, 0);
        for (root_slot, entry, record, at_call) in records {
            let Some(slot) = slot_in(&record) else { continue };
            const { assert!(LAST_HALF + 4 == VIEW_WORDS) };
            let [.., a, b, c, d] = record;
            let Some(key) = key_of([a, b, c, d]) else { continue };
            let at = u64::from(record[WORD_ADDRESS + 1]) << 32 | u64::from(record[WORD_ADDRESS]);
            let shows = if record[WORD_SHAPE] & NUMBERED == 0 { shown(at, record[WORD_SIZE].into()) } else { shown_image(key) };
            let handed = OF.handed[slot as usize].load(Acquire);
            let seen = Seen { handed, shows, pipeline: pipeline.into(), root_slot, entry, key };
            if at_call != 0 {
                from_call += 1;
                if at_call != handed {
                    Seen { handed: at_call, ..seen.clone() }.say(&BEFORE_RUN, slot, named.serial, Some(&record));
                }
            }
            named.note(slot, seen, &record);
            slots += 1;
        }
        asked(Asked::Binds, 1);
        asked(Asked::Slots, slots);
        asked(Asked::FromCall, from_call);
    }

    /// The submission of the list is being prepared.
    pub(crate) fn before_run(&self) {
        self.lock().ask(&BEFORE_RUN, Asked::BeforeRun);
    }

    /// For the flight that has the list.
    pub(crate) fn take(&self) -> InFlight {
        InFlight(std::mem::take(&mut self.lock()))
    }

    /// The recording starts anew.
    pub(crate) fn clear(&self) {
        *self.lock() = Named::default();
    }
}

/// Asked as it is dropped: the card is done with the list. The recording must still be live then.
#[derive(Debug)]
pub(crate) struct InFlight(Named);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.ask(&IN_FLIGHT, Asked::InFlight);
    }
}

#[cfg(test)]
#[path = "named_tests.rs"]
mod tests;
