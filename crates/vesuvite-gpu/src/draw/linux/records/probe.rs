//! `VSV_RECORDS_PROBE`: what the card has, directly before a draw of records, at every place the draw's bind named. Off unless set; no shader and no key knows of it.
//!
//! **Why.** All records agree with today's resolver at the bind. A picture that is wrong all the same means that the card read other bytes than the CPU saw, or that a slot showed another view.
//!
//! **One sample.** Behind the bind of a chosen draw, in its list, the card copies into memory for the CPU: the entries the shaders read in tables in memory, and up to [`CELL`] bytes at each root view and at the address of each record of memory. A copy ends the render pass and the draw begins it again with its contents, so between copy and draw stand only the new pass and the state the draw sets. The CPU keeps what it saw at the bind. Once the list has left the card a thread of the probe's own compares ([`judge`]); what is another there is copied again by a later sample, which tells late bytes from wrong ones.
//!
//! **Slots.** A record can be right and its slot show a stranger's view. So the descriptor of each slot is compared at the bind with the one the record asks for, and every write of a slot that an open sample names is a fault (`cardrec::watch`).
//!
//! **It heals nothing.** Memory is looked up without an ask: no copy is made, no upload queued, no use noted. A place with no known buffer is skipped and named, never read by its address, and a copy is cut at its buffer's end.
//!
//! **What it cannot see.** Half of the samples have a barrier for all that ran before in front of the copy, which can hide that one is missing; the other half have none but those the backend owes, and may read bytes a draw behind a barrier would not (`barrier`, `bare` in the line). The card's descriptor cache. Buffers a shader picks from the view heap by an index in data (`not_followed`). And each sample splits a render pass, which moves the timing.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use vesuvite_gpu_abi::graphics_heap::{CARD, HELD};
use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, PushPlan, What};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, SLOT_MASK, START_SHIFT, UNMADE_SLOT, WORD_SIZE, WORD_SLOT, start_in_descriptor};
use vesuvite_gpu_abi::{BufferId, CmdListHandle, DrawCall, HostBackend, PipelineId, Writers};

use super::super::{Root, State};
use super::Table;
use super::late::{Words, address, key, memory_of, names_a_place, shows_memory};
use super::live::Bound;
use crate::descriptor::cardrec::{at_bind, watch};
use crate::descriptor::View;
use crate::descriptor::held::{Held, view_held};
use crate::fixed::HeapName;
use crate::host::{FastMap, HostList};
use crate::pipeline::host::HostPipeline;
use crate::shadow::{Peeked, Shadow};

mod judge;
mod report;
mod ring;
#[cfg(test)]
#[path = "probe/probe_tests.rs"]
mod tests;

use judge::{Class, Judged, Look};
use report::Counts;
use ring::{CELL, CELLS, Ring};

const SETTING: &str = "VSV_RECORDS_PROBE";
/// The mesh programs of the first pictures with wrong geometry (`empty-mixed-2`).
const FIRST: [&str; 6] = ["c89489afd89ee7f0", "0bd4d80ad23b106b", "63083c777948927a", "45f081396c2c59ba", "a6a6702e5c2a8ba9", "df4b2c7798c14c90"];
/// What waits for a second look at most.
const MOST_AGAIN: usize = 512;

/// What the switch asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Setup {
    /// Programs whose draws come first, by a part of the pipeline's name.
    programs: Vec<String>,
    /// Of the draws of all other mesh programs, one in so many; 0: none.
    every: u32,
    /// Samples a frame at most.
    frame: u32,
}

impl Setup {
    /// `1`, or `<program>,<program>...`; then `/N`, one in N of the other mesh draws; then `@M`, M samples a frame.
    fn parse(value: &str) -> Result<Option<Self>, String> {
        if matches!(value, "" | "0") {
            return Ok(None);
        }
        let number = |what: &str, text: &str| text.parse::<u32>().map_err(|_| format!("{SETTING}={value:?}: {what} {text:?} is no number"));
        let (rest, frame) = value.split_once('@').map_or(Ok((value, 50)), |(rest, m)| Ok::<_, String>((rest, number("samples a frame", m)?)))?;
        let (names, every) = rest.split_once('/').map_or(Ok((rest, 16)), |(names, n)| Ok::<_, String>((names, number("one in", n)?)))?;
        let programs = if names == "1" { FIRST.map(String::from).to_vec() } else { names.split(',').map(String::from).collect() };
        if let Some(bad) = programs.iter().find(|name| name.len() < 8 || !name.bytes().all(|b| b.is_ascii_hexdigit())) {
            return Err(format!("{SETTING}={value:?}: {bad:?} is no program's hash (8 to 16 hex digits)"));
        }
        Ok(Some(Self { programs, every, frame }))
    }
}

/// How the draws of a frame share its samples.
#[derive(Default)]
struct Pace {
    frame: AtomicU64,
    /// Draws met in this frame and in the last one: of the first programs, and of the rest.
    seen: [AtomicU32; 2],
    last: [AtomicU32; 2],
    taken: AtomicU32,
}

impl Pace {
    /// Whether this draw of `frame` is a sample: spread over the frame by how many draws the last one had. `random` is any number.
    fn takes(&self, frame: u64, rest: bool, setup: &Setup, random: u32) -> bool {
        if self.frame.swap(frame, Relaxed) != frame {
            for (last, seen) in self.last.iter().zip(&self.seen) {
                last.store(seen.swap(0, Relaxed), Relaxed);
            }
            self.taken.store(0, Relaxed);
        }
        let of = usize::from(rest);
        self.seen[of].fetch_add(1, Relaxed);
        if rest && setup.every == 0 {
            return false;
        }
        let half = (setup.frame / 2).max(1);
        let step = self.last[of].load(Relaxed).div_ceil(half).max(if rest { setup.every } else { 1 });
        random.is_multiple_of(step) && self.taken.fetch_add(1, Relaxed) < setup.frame
    }
}

/// What a copied range is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    /// An entry of a table in memory.
    Table,
    Root,
    /// The last bytes of a root view whose size the title's setter said.
    RootEnd,
    /// Those behind it, which a shader finds with an index past the view: another view's.
    BehindRoot,
    /// The memory a record shows.
    View,
}

/// Where the card has a range, by a buffer of ours: found with no ask.
pub(super) struct Source {
    pub(super) buffer: BufferId,
    pub(super) offset: u64,
    /// Bytes from there to the buffer's end, or to the end of what it is a copy of.
    pub(super) left: u64,
    /// `None`: the graphics heap's, which stay.
    pub(super) copy: Option<Arc<Shadow>>,
}

/// One range of a sample.
struct Part {
    of: Of,
    /// Root slot, and entry of its table (0 for a root view).
    place: (u8, u16),
    title: u64,
    card: u64,
    len: usize,
    /// The CPU's bytes at the bind, and where they are from.
    bind: Option<Box<[u8]>>,
    from: &'static str,
    /// Only the card has the right bytes: a list was declared to write there.
    cards_own: bool,
    source: Source,
    view: Option<View>,
}

/// A range that had other bytes on the card, to be looked at once more.
struct Missed {
    part: Part,
    who: Who,
    card: Box<[u8]>,
}

/// The draw of a sample.
#[derive(Clone)]
struct Who {
    pipeline: Arc<str>,
    barrier: bool,
    at: Instant,
    /// Submissions begun by then.
    started: u64,
}

struct Sample {
    who: Who,
    serial: u64,
    room: u32,
    /// By cell from the first on.
    parts: Vec<Part>,
    /// In the cells behind them.
    again: Vec<Missed>,
    slots: Vec<u32>,
}

pub(super) struct Probe {
    setup: Setup,
    ring: Ring,
    pace: Pace,
    open: Mutex<Vec<Sample>>,
    again: Mutex<Vec<Missed>>,
    counts: Counts,
}

fn locked<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

static PROBE: OnceLock<Option<&'static Probe>> = OnceLock::new();

/// The probe of this run, made at the first bind of records that asks; `None` if it is off or has no memory (said).
fn get() -> Option<&'static Probe> {
    *PROBE.get_or_init(|| {
        let value = std::env::var(SETTING).unwrap_or_default();
        let setup = match Setup::parse(&value) {
            Ok(setup) => setup?,
            Err(why) => {
                tracing::error!("records probe: OFF, {why}");
                return None;
            }
        };
        let Some(ring) = Ring::make() else {
            tracing::error!("records probe: OFF, no memory of {} MiB for the CPU to read", ring::BYTES >> 20);
            return None;
        };
        tracing::warn!(?setup, mib = ring::BYTES >> 20, "records probe: ON ({SETTING}={value}); it splits render passes, so this run's times are not to be compared");
        let probe: &'static Probe = Box::leak(Box::new(Probe::new(setup, ring)));
        watch::on();
        if let Err(why) = std::thread::Builder::new().name("vesuvite-records-probe".into()).spawn(|| probe.run()) {
            tracing::error!(%why, "records probe: OFF, its thread did not start");
            return None;
        }
        Some(probe)
    })
}

/// The line of the frame report, if the probe is on.
pub(super) fn report(at_the_end: bool) {
    if std::env::var_os(SETTING).is_some()
        && let Some(probe) = get()
    {
        if at_the_end {
            probe.settle();
        }
        tracing::info!("{}{}", if at_the_end { "at the end: " } else { "" }, probe.counts.line(locked(&probe.open).len(), locked(&probe.again).len()));
    }
}

/// The copy that has `len` bytes of title memory at `at` now, or if no buffer is that long the one with the first of them. No ask: none is made and no use of it noted.
fn copy_now(at: u64, len: u64) -> Option<Arc<Shadow>> {
    let copy = |len| match crate::shadow::peek(at, len) {
        Peeked::Copy(copy) => Some(copy),
        Peeked::Unmade | Peeked::Refused => None,
    };
    copy(len).or_else(|| copy(1))
}

/// Where the card reads title memory `title` now.
pub(super) fn card_now(title: u64, len: u64) -> Option<u64> {
    if HELD.holds(title, len) || CARD.holds(title, len) {
        return Some(crate::fixed::room_card_of(title));
    }
    copy_now(title, len).map(|copy| copy.gpu(title))
}

/// The buffer the card finds at `card`, where a bind named title memory `title` (a table: the same address).
pub(super) fn source(title: u64, card: u64, len: u64) -> Option<Source> {
    if let Some(in_room) = crate::fixed::title_of_room_card(card) {
        for range in [HELD, CARD] {
            if range.holds(in_room, 1) {
                let (buffer, offset) = crate::fixed::graphics_card_at(in_room)?;
                return Some(Source { buffer, offset, left: range.end() - in_room, copy: None });
            }
        }
    }
    let copy = copy_now(title, len).filter(|copy| copy.offset_in(title).is_some() && copy.gpu(title) == card)?;
    Some(Source { buffer: copy.buffer, offset: copy.offset(title), left: copy.left(title), copy: Some(copy) })
}

/// The CPU's bytes of title memory `title`, and what they are; `None` if it has none there.
fn cpu_bytes(title: u64, len: usize, source: &Source) -> Option<(Box<[u8]>, &'static str)> {
    if source.copy.as_ref().is_some_and(|copy| copy.only_the_card_has_it()) {
        return None;
    }
    let (at, from) = if crate::pieces::holds(title, 1) { (crate::pieces::system(title)?, "the piece's system copy") } else { (title, "title memory") };
    let mut bytes = vec![0; len].into_boxed_slice();
    let read = crate::areas::read(at as usize, &mut bytes).unwrap_or_else(|| crate::os::read_mapped(at, &mut bytes));
    read.then_some((bytes, from))
}

/// The first words of title memory `title` as the CPU has them.
pub(in crate::draw::linux) fn cpu_words(title: u64) -> Option<[u32; 8]> {
    let at = if crate::pieces::holds(title, 1) { crate::pieces::system(title)? } else { title };
    let mut bytes = [0; 32];
    let read = crate::areas::read(at as usize, &mut bytes).unwrap_or_else(|| crate::os::read_mapped(at, &mut bytes));
    read.then(|| std::array::from_fn(|n| u32::from_ne_bytes(std::array::from_fn(|k| bytes[4 * n + k]))))
}

/// Whether the CPU's bytes of `title` may be old by right.
fn cards_own(title: u64, len: u64, source: &Source, reader: u64) -> bool {
    let written = source.copy.as_ref().is_some_and(|copy| copy.ever_gpu_written() || copy.only_the_card_has_it());
    written || HeapName::of(title) == HeapName::Graphics && crate::heapfeed::may_be_the_cards(title, len, reader)
}

fn bytes_of(record: &Words) -> Box<[u8]> {
    record.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn random() -> u32 {
    thread_local! {
        static SEED: Cell<u32> = const { Cell::new(0x9e37_79b9) };
    }
    let mut seed = SEED.get();
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    SEED.set(seed);
    seed >> 4
}

impl Sample {
    /// A range of up to [`CELL`] bytes, if there is a cell and a buffer for it.
    #[allow(clippy::too_many_arguments)]
    fn part(&mut self, counts: &Counts, of: Of, place: (u8, u16), title: u64, card: u64, bytes: u64, bind: Option<Box<[u8]>>, view: Option<View>) {
        if self.parts.len() == CELLS {
            return counts.cut();
        }
        let Some(source) = source(title, card, bytes) else {
            return counts.skipped(&self.who, of, place, title, card, view.as_ref());
        };
        let len = bytes.min(source.left).min(CELL as u64) as usize;
        let cards_own = of != Of::Table && cards_own(title, len as u64, &source, self.serial);
        let (bind, from) = match bind {
            Some(bytes) => (Some(bytes), "the table as the bind read it"),
            None => cpu_bytes(title, len, &source).map_or((None, "nowhere"), |(bytes, from)| (Some(bytes), from)),
        };
        self.parts.push(Part { of, place, title, card, len, bind, from, cards_own, source, view });
    }
}

impl State {
    /// Takes a sample of the draw or dispatch `bound` was just made for, if it is one to look at.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn probe_bind(&mut self, backend: &dyn HostBackend, cmd: CmdListHandle, list: &HostList, p: &HostPipeline, plan: &PushPlan, compute: bool, bound: &Bound) {
        if let Some(probe) = get() {
            self.probe_with(probe, backend, cmd, list, p, plan, compute, bound);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_with(&mut self, probe: &Probe, backend: &dyn HostBackend, cmd: CmdListHandle, list: &HostList, p: &HostPipeline, plan: &PushPlan, compute: bool, bound: &Bound) {
        if !probe.takes(p, starts_inside(plan, &bound.walked.push)) {
            return;
        }
        let facts = super::facts::of(p, plan);
        probe.counts.program(&p.name, facts.picks.is_some(), facts.views.len(), facts.read.len());
        let serial = list.live_serial();
        let Some(room) = (serial != 0).then(|| probe.ring.take()).flatten() else {
            return probe.counts.dropped();
        };
        let who = Who { pipeline: p.name.as_str().into(), barrier: random() & 1 == 0, at: Instant::now(), started: crate::host::started() };
        let mut sample = Sample { who, serial, room, parts: Vec::new(), again: Vec::new(), slots: Vec::new() };
        self.gather_parts(probe, backend, plan, facts, compute, bound, &mut sample);
        let mut waiting = locked(&probe.again);
        let from = waiting.len().saturating_sub(CELLS - sample.parts.len());
        sample.again = waiting.split_off(from);
        drop(waiting);
        if sample.parts.is_empty() && sample.again.is_empty() {
            return probe.ring.give(room);
        }
        if !self.pending.is_empty() {
            self.pending.flush(backend, cmd, DrawCall::None);
        }
        for copy in sample.parts.iter().chain(sample.again.iter().map(|missed| &missed.part)).filter_map(|part| part.source.copy.as_ref()) {
            list.retain_arc(copy);
        }
        watch::watch(&sample.slots, serial, &sample.who.pipeline);
        probe.ring.record(backend, cmd, room, sample.who.barrier, sample.parts.iter().chain(sample.again.iter().map(|missed| &missed.part)).map(|part| (part.source.buffer, part.source.offset, part.len)));
        locked(&probe.open).push(sample);
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_parts(&self, probe: &Probe, backend: &dyn HostBackend, plan: &PushPlan, facts: &super::facts::Facts, compute: bool, bound: &Bound, sample: &mut Sample) {
        let (push, counts) = (&bound.walked.push, &probe.counts);
        let mut tables: Vec<(u8, Table<'_>, u64)> = Vec::new();
        for &(slot, at) in facts.table_words.iter() {
            let Some(table) = self.bound_table(compute, slot, facts.lens.get(usize::from(slot)).copied().unwrap_or(0)) else { continue };
            tables.push((slot, table, u64::from(push[usize::from(at)])));
        }
        // Descriptors reach the set late, and those of its slots are read below.
        backend.send_final_buffers(Writers::All);
        let record = |slot: u8, entry: u16| tables.iter().find(|table| table.0 == slot).and_then(|table| table.1.record(entry));
        for at in &facts.in_memory {
            let Some((_, table, card)) = tables.iter().find(|table| table.0 == at.slot) else { continue };
            // A table of the bind's own has other bytes by intent.
            if let Some(record) = table.record(at.entry).filter(|_| u64::from(table.card) == *card) {
                let place = card + 32 * u64::from(at.entry);
                sample.part(counts, Of::Table, (at.slot, at.entry), place, place, 32, Some(bytes_of(&record)), None);
            }
        }
        for &slot in facts.views.iter() {
            let (Some(&Root::View(title, size)), Some(&card)) = (self.roots_ref(compute).get(usize::from(slot)), bound.views.get(usize::from(slot))) else { continue };
            if card == 0 {
                continue;
            }
            let cell = CELL as u64;
            sample.part(counts, Of::Root, (slot, 0), title, card, if size == 0 { cell } else { size }, None, None);
            if size != 0 {
                let last = size.saturating_sub(cell);
                sample.part(counts, Of::RootEnd, (slot, 0), title + last, card + last, size - last, None, None);
                sample.part(counts, Of::BehindRoot, (slot, 0), title + size, card + size, cell, None, None);
            }
        }
        for &(slot, entry) in &facts.read {
            let Some(record) = record(slot, entry) else { continue };
            let shown = record[WORD_SLOT] & SLOT_MASK;
            if !matches!(shown, NULL_SLOT | UNMADE_SLOT) {
                sample.slots.push(shown);
            }
            let Some(view) = key(&record).filter(|_| shows_memory(&record) && names_a_place(&record)).and_then(view_held).map(Held::view) else { continue };
            let Some((title, _)) = memory_of(&view) else { continue };
            let card = address(&record);
            let typed = at_bind::is_typed(&view);
            let descriptor = if shown == UNMADE_SLOT || typed { None } else { backend.final_buffer_is(shown, card, record[WORD_SIZE].into()) };
            if descriptor.is_none() && shown != UNMADE_SLOT && !typed {
                counts.unread_descriptor();
            }
            if descriptor == Some(false) {
                counts.wrong_descriptor(&sample.who, (slot, entry), shown, card, &view);
            }
            // The descriptor begins on 16 bytes, and the shader adds the start the slot word says.
            let start = start_in_descriptor(card);
            let words = plan.first.iter().chain(&plan.pixel).flat_map(|stage| &stage.words);
            let pushed: Vec<u32> = words.filter(|word| (word.slot, word.entry, word.what) == (slot, entry, What::Slot)).map(|word| push[usize::from(word.at)]).collect();
            if shown != UNMADE_SLOT && std::iter::once(&record[WORD_SLOT]).chain(&pushed).any(|word| word >> START_SHIFT != start && word & SLOT_MASK != NULL_SLOT) {
                counts.wrong_start(&sample.who, (slot, entry), &record, &pushed, typed, &view);
            } else if start != 0 {
                counts.off_16(&sample.who, (slot, entry), &record, &pushed, typed, descriptor, &view);
            }
            sample.part(counts, Of::View, (slot, entry), title, card, record[WORD_SIZE].into(), None, Some(view));
        }
        let first = |name: &str| probe.setup.programs.iter().any(|program| name.contains(program.as_str()));
        if first(&sample.who.pipeline) {
            counts.draw(&sample.who, self.roots_ref(compute));
        }
        // What was pushed against the records it was taken from.
        let k = u64::from(facts.k_high) << 32;
        for word in plan.first.iter().chain(&plan.pixel).flat_map(|stage| &stage.words) {
            let Some(record) = record(word.slot, word.entry).filter(|record| key(record).is_some()) else { continue };
            let at = usize::from(word.at);
            let right = match word.what {
                What::Slot => push[at] == record[WORD_SLOT] || record[WORD_SLOT] & SLOT_MASK == UNMADE_SLOT || bound.asks_anew(record[WORD_SLOT] & SLOT_MASK),
                What::Constant { end } if shows_memory(&record) && names_a_place(&record) && record[WORD_SIZE] >= end => {
                    u64::from(push[at + 1]) << 32 | u64::from(push[at]) == address(&record) || address(&record) < k
                }
                _ => true,
            };
            if !right {
                counts.push_differs(&sample.who, (word.slot, word.entry), &format_args!("{:?}: pushed {:#x}, record {record:x?}", word.what, push[at]));
            }
        }
    }
}

/// Whether a buffer view the shaders get by a push word begins off 16 bytes. Those they find in tables in memory are not looked at here.
fn starts_inside(plan: &PushPlan, push: &[u32; PUSH_WORDS as usize]) -> bool {
    let mut words = plan.first.iter().chain(&plan.pixel).flat_map(|stage| &stage.words);
    words.any(|word| word.what == What::Slot && push[usize::from(word.at)] >> START_SHIFT != 0)
}

thread_local! {
    /// By pipeline: `Some(false)` one of the first programs, `Some(true)` another mesh program.
    static CHOICE: RefCell<FastMap<PipelineId, Option<bool>>> = RefCell::default();
}

impl Probe {
    fn new(setup: Setup, ring: Ring) -> Self {
        Self { setup, ring, pace: Pace::default(), open: Mutex::default(), again: Mutex::default(), counts: Counts::default() }
    }

    /// `inside`: [`starts_inside`]; one in 4 of those counts as a draw of the first programs, whatever it is.
    fn takes(&self, p: &HostPipeline, inside: bool) -> bool {
        let choice = CHOICE.with_borrow_mut(|known| {
            *known.entry(p.id).or_insert_with(|| {
                let first = self.setup.programs.iter().any(|program| p.name.contains(program.as_str()));
                if first { Some(false) } else { p.name.contains("mesh ").then_some(true) }
            })
        });
        let choice = if inside && random().is_multiple_of(4) { Some(false) } else { choice };
        choice.is_some_and(|rest| self.pace.takes(crate::frame::current(), rest, &self.setup, random()))
    }

    fn run(&self) {
        loop {
            // The next list may end at any moment; a look costs one lock while nothing did.
            std::thread::sleep(std::time::Duration::from_millis(2));
            self.settle();
        }
    }

    /// Compares every sample whose list has left the card, or never will reach it.
    fn settle(&self) {
        let frontier = crate::reclaim::HOST.frontier();
        let done: Vec<Sample> = locked(&self.open).extract_if(.., |sample| sample.serial < frontier).collect();
        for sample in done {
            let ran = self.ring.has(sample.room);
            self.counts.sample(ran);
            let Sample { who, room, parts, again, slots, serial } = sample;
            let behind = parts.len();
            if ran {
                for (cell, part) in parts.into_iter().enumerate() {
                    self.first_look(&who, part, self.ring.cell(room, cell));
                }
            }
            for (n, missed) in again.into_iter().enumerate() {
                if ran {
                    self.second_look(missed, self.ring.cell(room, behind + n));
                } else {
                    self.look_again(missed);
                }
            }
            watch::unwatch(&slots, serial);
            self.ring.give(room);
        }
    }

    fn first_look(&self, who: &Who, part: Part, card: &[u8; CELL]) {
        let card = &card[..part.len];
        let now = (part.of != Of::Table).then(|| cpu_bytes(part.title, part.len, &part.source)).flatten().map(|(bytes, _)| bytes);
        let replaced = part.of != Of::Table && card_now(part.title, part.len as u64).is_some_and(|at| at != part.card);
        let look = Look { table: part.of == Of::Table, card, bind: part.bind.as_deref(), now: now.as_deref(), cards_own: part.cards_own, replaced };
        match judge::first(&look) {
            Judged::Is(class) => self.counts.judged(who, &part, class, card, now.as_deref()),
            Judged::Again => self.look_again(Missed { card: card.into(), part, who: who.clone() }),
        }
    }

    fn look_again(&self, missed: Missed) {
        let mut waiting = locked(&self.again);
        if waiting.len() < MOST_AGAIN {
            return waiting.push(missed);
        }
        drop(waiting);
        // Said as what is known of it: another than the CPU's.
        self.counts.judged(&missed.who, &missed.part, Class::NotLookedAgain, &missed.card, None);
    }

    fn second_look(&self, missed: Missed, card: &[u8; CELL]) {
        let Missed { part, who, card: was } = missed;
        let now = cpu_bytes(part.title, part.len, &part.source).map(|(bytes, _)| bytes);
        let class = judge::second(&card[..part.len], part.bind.as_deref(), now.as_deref());
        self.counts.judged(&who, &part, class, &was, now.as_deref());
    }
}
