//! The card's copy of the view heap: which records go up with a submission, and how.
//!
//! One submission, on its thread: [`collect`] ahead of `texevents::take_objects`, so that whatever fill a record's slot waits for is in this submission; [`before_lists`] after the texture drain, for what the drain moved; then the side list records [`Patches::steps`] behind the object fills and ahead of the lists; [`Patches::sent`] once the queue has it. Patches dropped before that never ran: their records go back into the place map ahead of the next [`collect`].
//!
//! The versions of persistent tables made since the last one ([`super::versions`]) go in the same list, each into a room no list of before reads.
//!
//! A submission that finds no upload memory for any of it is refused whole ([`Patches::lacks_memory`]).
//!
//! The first submission also fills all that is never marked ([`spare`]): in the same list, behind whatever the backend zeroes ahead of its first submission.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::graphics_heap::{HELD, TitleRange};
use vesuvite_gpu_abi::view_record::{self, NULL_SLOT, NUMBERED, SLOT_MASK, VIEW_WORDS, WORD_SHAPE, WORD_SLOT};
use vesuvite_gpu_abi::{BufferId, CopyBufferRegion};

use super::places::{Places, Words};
use super::report::{self, N};
use super::versions::{TableVersion, Versions};
use super::{shared, spare};
use crate::staging::{HostBuffer, Made, Piece, Staging, Want};

#[path = "patch/sample.rs"]
mod sample;
use sample::{Back, Samples, Shot};

#[cfg(test)]
#[path = "patch_tests.rs"]
pub(crate) mod patch_tests;

const RECORD: u64 = 4 * VIEW_WORDS as u64;
/// Unmarked places between two marked ones that are copied too: the sum of `vesuvite-gpu-vk`'s `mark_space::JOIN_SLOTS` (15 ns a region, 72 bytes in 6 ns) for one region and 32 bytes.
const JOIN_PLACES: u32 = 4;
/// Upload memory is made in blocks of this; a submission takes about 50 KB.
const ARENA: u64 = 2 << 20;
/// Null records, and as many zeros behind them, that the first fill copies from.
const BLOCK: u64 = 64 << 10;

macro_rules! faults {
    ($($name:ident = $label:literal, $what:literal;)*) => {
        $(pub(super) static $name: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.cardrec", $label).what($what);)*
    };
}

faults! {
    NO_CARD_COPY = "no_card_copy", "submissions with no card memory for the view heap's copy or the room behind the graphics heap";
    NO_UPLOAD_MEMORY = "patch_no_memory", "submissions refused because their changed view records or new tables found no upload memory: the next submission has them";
}

fn fault(counter: &'static FaultCounter) {
    let count = counter.hit();
    if should_warn_pow2(count) {
        tracing::error!(fault = counter.name(), count, "view records: the card's copy of the view heap is not brought up to date (counted; said at each count that doubles)");
    }
}

/// Where the card has a title address of the graphics heap's room ([`crate::fixed::graphics_card_at`]).
type Room<'a> = &'a dyn Fn(u64) -> Option<(BufferId, u64)>;

/// The buffer all of `range` lies in, and where.
fn whole(room: Room<'_>, range: TitleRange) -> Option<(BufferId, u64)> {
    let (buffer, at) = room(range.at)?;
    (room(range.end() - 1)? == (buffer, at + range.len - 1)).then_some((buffer, at))
}

/// One thing the side list records, in this order.
#[derive(Debug)]
pub(crate) enum Step {
    Copy { dst: BufferId, src: BufferId, regions: Vec<CopyBufferRegion> },
    /// The copies so far end first: the next ones write the same bytes.
    Wait,
    /// The copies so far end first; these bytes are for the CPU.
    ReadBack { dst: BufferId, src: BufferId, region: CopyBufferRegion },
}

/// What [`CardCopy`] keeps from one submission to the next.
#[derive(Default)]
struct State {
    /// The first fill is on its way ahead of every later submission.
    filled: bool,
    /// The last point 1 passed over a marked place, which a writer had.
    passed_over: bool,
    /// The records of submissions that never ran, by submission.
    unsent: Vec<(u64, Vec<(u32, Words)>)>,
    /// The versions of submissions that never ran.
    unsent_versions: Vec<Arc<TableVersion>>,
    /// Memory for the next plan.
    records: Vec<Words>,
    samples: Option<Samples>,
}

/// The card's copy of the view heap, as the submissions keep it.
pub(crate) struct CardCopy {
    state: Mutex<State>,
    staging: Mutex<Staging>,
    make: fn(Want) -> Option<Made>,
    make_back: fn(u64) -> Option<Back>,
}

static COPY: CardCopy = CardCopy::new(Want::make, make_back);

fn make_back(bytes: u64) -> Option<Back> {
    let backend = crate::backend::backend()?;
    let buffer = HostBuffer::new(crate::host::host_if_initialized()?.read_back_buffer(vesuvite_gpu_abi::MemoryPool::Diagnostics, bytes)?);
    let data = backend.buffer_mapped_ptr(buffer.id())?;
    Some((buffer, data))
}

/// The records one submission sends. Dropped before [`Self::sent`], they go with a later one.
#[derive(Default)]
#[must_use]
pub(crate) struct Patches {
    /// `None`: there are no records.
    of: Option<Of>,
    /// What was marked, by place, each place's newest.
    marked: Vec<(u32, Words)>,
    /// The new versions of tables: here they keep their rooms until the queue has the copy.
    versions: Vec<Arc<TableVersion>>,
    steps: Vec<Step>,
    held: Vec<HostBuffer>,
    shot: Option<Shot>,
    /// No upload memory for what is in here, so the title's lists would read old records or a room with another table's.
    lacks_memory: bool,
}

struct Of {
    copy: &'static CardCopy,
    submission: u64,
    view_heap: (BufferId, u64),
    /// Where the rooms of versions begin.
    rooms: (BufferId, u64),
    /// The first fill's targets, if it goes with this one.
    fill: Option<Fill>,
}

/// Where each range of [`spare::START_NULL`] and [`spare::START_ZERO`] lies.
type Fill = ([(BufferId, u64); 2], [(BufferId, u64); 3]);

/// Point 1: every marked record. Expects: the submit thread, after this submission's free queue and before it takes the objects' fills; no submission between this and the end of its [`Patches`].
pub(crate) fn collect(submission: u64) -> Patches {
    let Some(all) = shared::all() else { return Patches::default() };
    timed(|| COPY.collect(&all.places, submission, &crate::fixed::graphics_card_at))
}

/// Whether the card's copy, for every list from now on, has all that was marked before the last [`collect`]: that one had every marked place, and its submission went. Expects: the submit thread, before this submission's [`collect`].
pub(crate) fn caught_up() -> bool {
    COPY.caught_up()
}

/// Point 2: what was marked since, but for images whose slot `waits_for_fill`, a fill still queued for the next submission; then all of it is staged. Expects: as [`collect`], after the texture drain.
pub(crate) fn before_lists(patches: &mut Patches, waits_for_fill: impl Fn(u32) -> bool) {
    if let Some(all) = shared::all() {
        timed(|| patches.before_lists(&all.places, &all.versions, waits_for_fill));
    }
}

impl CardCopy {
    const fn new(make: fn(Want) -> Option<Made>, make_back: fn(u64) -> Option<Back>) -> Self {
        Self {
            state: Mutex::new(State { filled: false, passed_over: false, unsent: Vec::new(), unsent_versions: Vec::new(), records: Vec::new(), samples: None }),
            staging: Mutex::new(Staging::of_arenas("upload memory of view records", |_, _| {}, ARENA)),
            make,
            make_back,
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn collect(&'static self, places: &Places, submission: u64, room: Room<'_>) -> Patches {
        self.take_back(places);
        if let Some(samples) = &mut self.state().samples {
            samples.settle(crate::host::finished());
        }
        let targets = whole(room, HELD).zip(whole(room, spare::VERSIONS)).zip(fill_targets(room));
        let Some(((view_heap, rooms), fill)) = targets else {
            // The marks stay.
            fault(&NO_CARD_COPY);
            return Patches::default();
        };
        let fill = (!self.state().filled).then_some(fill);
        let mut marked = Vec::new();
        let all = places.collect(|_| true, |place, record| marked.push((place, record)));
        self.state().passed_over = !all;
        Patches { of: Some(Of { copy: self, submission, view_heap, rooms, fill }), marked, versions: Vec::new(), steps: Vec::new(), held: Vec::new(), shot: None, lacks_memory: false }
    }

    fn caught_up(&self) -> bool {
        let state = self.state();
        !state.passed_over && state.unsent.is_empty()
    }

    /// The records of submissions that never ran are marked again.
    fn take_back(&self, places: &Places) {
        let mut unsent = std::mem::take(&mut self.state().unsent);
        // The newest first, as `not_sent` asks: a place freed since keeps the first it is given.
        unsent.sort_unstable_by_key(|&(submission, _)| std::cmp::Reverse(submission));
        for (place, record) in unsent.into_iter().flat_map(|(_, records)| records) {
            places.not_sent(place, record);
        }
    }

    /// Upload memory that `submission` reads; `None` (said, counted) if none can be made.
    fn cut(&self, bytes: u64, submission: u64) -> Option<Piece> {
        let mut made = None;
        loop {
            let mut staging = self.staging.lock().unwrap_or_else(|e| e.into_inner());
            match staging.cut_from(bytes, &mut made) {
                Ok(piece) => {
                    staging.taken(piece.arena, submission);
                    let idle = staging.trim(crate::host::finished(), now_ms());
                    drop(staging);
                    drop((idle, made));
                    return Some(piece);
                }
                Err(want) => {
                    drop(staging);
                    drop(made.take());
                    made = (self.make)(want);
                    if made.is_none() {
                        fault(&NO_UPLOAD_MEMORY);
                        return None;
                    }
                }
            }
        }
    }
}

fn fill_targets(room: Room<'_>) -> Option<Fill> {
    let [heap, table] = spare::START_NULL.map(|range| whole(room, range));
    let [tail, zeros, sink] = spare::START_ZERO.map(|range| whole(room, range));
    Some(([heap?, table?], [tail?, zeros?, sink?]))
}

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Whether `record` shows an image whose slot `waits_for_fill`.
fn waits(record: &Words, waits_for_fill: impl Fn(u32) -> bool) -> bool {
    let slot = record[WORD_SLOT] & SLOT_MASK;
    record[WORD_SHAPE] & NUMBERED != 0 && slot != NULL_SLOT && waits_for_fill(slot)
}

/// `older` and `newer`, both by place, as one; of a place in both, the newer.
fn merged(older: Vec<(u32, Words)>, newer: Vec<(u32, Words)>) -> Vec<(u32, Words)> {
    if newer.is_empty() {
        return older;
    }
    let mut out = Vec::with_capacity(older.len() + newer.len());
    let mut older = older.into_iter().peekable();
    for (place, record) in newer {
        while let Some(old) = older.next_if(|old| old.0 < place) {
            out.push(old);
        }
        older.next_if(|old| old.0 == place);
        out.push((place, record));
    }
    out.extend(older);
    out
}

/// Runs of places, first and count, whose records are put into `records` one behind the other: each of `marked`, and up to [`JOIN_PLACES`] neighbours between two where `beside` has all of them.
fn runs(marked: &[(u32, Words)], records: &mut Vec<Words>, beside: impl Fn(u32) -> Option<Words>) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &(place, record) in marked {
        let joined = runs.last_mut().filter(|(first, count)| place - (*first + *count) <= JOIN_PLACES);
        let joined = joined.filter(|(first, count)| {
            let before = records.len();
            let all = (*first + *count..place).all(|between| beside(between).map(|record| records.push(record)).is_some());
            if !all {
                records.truncate(before);
            }
            all
        });
        match joined {
            Some((first, count)) => *count = place + 1 - *first,
            None => runs.push((place, 1)),
        }
        records.push(record);
    }
    runs
}

/// Copies of `range.len` bytes to `to`, all from the `BLOCK` bytes at `from`.
fn repeated(range: TitleRange, to: u64, from: u64) -> Vec<CopyBufferRegion> {
    let region = |at: u64| CopyBufferRegion { dst_offset: to + at, src_offset: from, size: BLOCK.min(range.len - at) };
    (0..range.len.div_ceil(BLOCK)).map(|n| region(n * BLOCK)).collect()
}

/// Null records, then zeros, [`BLOCK`] bytes each, into `piece`.
fn write_block(piece: &Piece) {
    let null = view_record::null_with_zeros(0, crate::fixed::zeros_card());
    // SAFETY: upload memory of `2 * BLOCK` bytes cut for this alone; on 16 bytes, more than a word needs.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(piece.data.cast::<Words>(), (BLOCK / RECORD) as usize);
        dst.fill(null);
        std::ptr::write_bytes(piece.data.add(BLOCK as usize), 0, BLOCK as usize);
    }
}

impl Patches {
    fn before_lists(&mut self, places: &Places, versions: &Versions, waits_for_fill: impl Fn(u32) -> bool) {
        let Some(of) = &self.of else { return };
        let (copy, submission, (view_heap, start), rooms) = (of.copy, of.submission, of.view_heap, of.rooms);
        let waiting = Cell::new(0);
        let ready = |record: &Words| {
            let waits = waits(record, &waits_for_fill);
            waiting.set(waiting.get() + u64::from(waits));
            !waits
        };
        let mut newer = Vec::new();
        places.collect(ready, |place, record| newer.push((place, record)));
        COUNTS.waiting.fetch_add(waiting.get(), Relaxed);
        self.marked = merged(std::mem::take(&mut self.marked), newer);

        if let Some(([heap, table], zeros)) = of.fill {
            let Some(piece) = copy.cut(2 * BLOCK, submission) else { return self.without_memory() };
            write_block(&piece);
            let src = piece.buffer.id();
            let nulls = spare::START_NULL.into_iter().zip([heap, table]).map(|(range, to)| (range, to, piece.offset));
            let zeros = spare::START_ZERO.into_iter().zip(zeros).map(|(range, to)| (range, to, piece.offset + BLOCK));
            for (range, (dst, to), from) in nulls.chain(zeros) {
                self.steps.push(Step::Copy { dst, src, regions: repeated(range, to, from) });
            }
            self.steps.push(Step::Wait);
            self.held.push(piece.buffer);
        }
        self.versions = std::mem::take(&mut copy.state().unsent_versions);
        self.versions.append(&mut versions.take_unsent());
        if !self.versions.is_empty() && !self.stage_versions(copy, submission, rooms) {
            return self.without_memory();
        }
        if self.marked.is_empty() {
            return;
        }
        let mut records = std::mem::take(&mut copy.state().records);
        records.clear();
        let runs = runs(&self.marked, &mut records, |place| places.beside(place, |record| !waits(record, &waits_for_fill)));
        let bytes = RECORD * records.len() as u64;
        let Some(piece) = copy.cut(bytes, submission) else {
            return self.without_memory();
        };
        // SAFETY: upload memory of `bytes` bytes cut for this alone.
        unsafe { std::ptr::copy_nonoverlapping(records.as_ptr().cast::<u8>(), piece.data, bytes as usize) };
        let mut from = piece.offset;
        let regions: Vec<_> = runs
            .iter()
            .map(|&(first, count)| {
                let size = RECORD * u64::from(count);
                from += size;
                CopyBufferRegion { dst_offset: start + RECORD * u64::from(first), src_offset: from - size, size }
            })
            .collect();
        COUNTS.add_sent([1, self.marked.len() as u64, records.len() as u64, regions.len() as u64]);
        self.steps.push(Step::Copy { dst: view_heap, src: piece.buffer.id(), regions });
        self.held.push(piece.buffer);
        let mut state = copy.state();
        state.records = records;
        let shot = state.samples.get_or_insert_default().take(places, &self.marked, submission, (view_heap, start), copy.make_back);
        if let Some((shot, step)) = shot {
            self.steps.push(step);
            self.shot = Some(shot);
        }
    }

    /// Puts the new versions' bytes into upload memory, and a copy of them into their rooms at `to` behind the steps so far; `false` (said, counted) without that memory.
    fn stage_versions(&mut self, copy: &CardCopy, submission: u64, to: (BufferId, u64)) -> bool {
        let bytes: usize = self.versions.iter().map(|version| size_of_val(version.records())).sum();
        let Some(piece) = copy.cut(bytes as u64, submission) else { return false };
        let mut from = 0;
        let region = |version: &Arc<TableVersion>| {
            let size = size_of_val(version.records());
            // SAFETY: upload memory of all versions' `bytes`, cut for this alone; each has its part.
            unsafe { std::ptr::copy_nonoverlapping(version.records().as_ptr().cast::<u8>(), piece.data.add(from), size) };
            from += size;
            CopyBufferRegion { dst_offset: to.1 + u64::from(version.card()) - u64::from(crate::fixed::versions_card()), src_offset: piece.offset + (from - size) as u64, size: size as u64 }
        };
        let regions = self.versions.iter().map(region).collect();
        report::add(N::VersionsSent, self.versions.len() as u64);
        report::add(N::VersionBytes, bytes as u64);
        self.steps.push(Step::Copy { dst: to.0, src: piece.buffer.id(), regions });
        self.held.push(piece.buffer);
        true
    }

    /// Nothing of this submission's is recorded, the first fill neither, and it must not go.
    fn without_memory(&mut self) {
        self.steps.clear();
        self.lacks_memory = true;
    }

    /// Whether the submission must be refused, and its lists with it.
    pub(crate) fn lacks_memory(&self) -> bool {
        self.lacks_memory
    }

    /// What the side list records, behind the object fills and behind a barrier for all that ran before; a barrier after it lets every stage read.
    pub(crate) fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// The queue has the side list with the [`Self::steps`]; the upload memory to keep until it ran.
    #[must_use]
    pub(crate) fn sent(&mut self) -> Vec<HostBuffer> {
        // Not staged: nothing of it was recorded.
        if !self.steps.is_empty()
            && let Some(of) = self.of.take()
        {
            let mut state = of.copy.state();
            state.filled |= of.fill.is_some();
            if let Some(shot) = self.shot.take() {
                state.samples.get_or_insert_default().sent(shot);
            }
            drop(state);
            super::named::on_card(&self.marked, of.submission);
            self.marked.clear();
            self.versions.clear();
            self.steps.clear();
        }
        std::mem::take(&mut self.held)
    }
}

impl Drop for Patches {
    fn drop(&mut self) {
        let Some(of) = &self.of else { return };
        of.copy.state().unsent_versions.append(&mut self.versions);
        if !self.marked.is_empty() {
            COUNTS.unsent.fetch_add(1, Relaxed);
            of.copy.state().unsent.push((of.submission, std::mem::take(&mut self.marked)));
        }
    }
}

struct Counts {
    /// Submissions with records, the marked places in them, the records copied, the regions.
    sent: [AtomicU64; 4],
    /// Marked places left to the next submission, for their image's fill.
    waiting: AtomicU64,
    unsent: AtomicU64,
    nanos: AtomicU64,
}

static COUNTS: Counts = Counts { sent: [const { AtomicU64::new(0) }; 4], waiting: AtomicU64::new(0), unsent: AtomicU64::new(0), nanos: AtomicU64::new(0) };

impl Counts {
    fn add_sent(&self, add: [u64; 4]) {
        for (count, add) in self.sent.iter().zip(add) {
            count.fetch_add(add, Relaxed);
        }
    }
}

pub(super) fn card_old() -> &'static FaultCounter {
    &sample::CARD_OLD
}

/// Runs a part of the submit thread's work for the records, timed for the report.
pub(crate) fn timed<R>(work: impl FnOnce() -> R) -> R {
    let started = Instant::now();
    let done = work();
    COUNTS.nanos.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    done
}

/// All counts since the start, for [`line`].
pub(super) fn totals() -> [u64; 7] {
    let [submissions, places, records, regions] = COUNTS.sent.each_ref().map(|count| count.load(Relaxed));
    [submissions, places, records, regions, COUNTS.waiting.load(Relaxed), COUNTS.unsent.load(Relaxed), COUNTS.nanos.load(Relaxed)]
}

/// The report's line of what came in `frames` frames.
pub(super) fn line([submissions, places, records, regions, waiting, unsent, nanos]: [u64; 7], frames: u64) -> String {
    let each = |n: u64| n as f64 / submissions.max(1) as f64;
    let a_frame = |n: u64| n as f64 / frames.max(1) as f64;
    format!(
        "card_records[patches: submissions={:.1} a frame, each places={:.0} regions={:.0} bytes={:.0}; waiting={:.1} a frame; unsent={unsent}; serial_us={:.0} a frame]",
        a_frame(submissions),
        each(places),
        each(regions),
        each(records * RECORD),
        a_frame(waiting),
        a_frame(nanos) / 1000.0,
    )
}

/// `VSV_RECORD_CHECK=1`: at the end of the run the card's copy is read back and compared ([`compare`]).
pub(crate) fn check_on() -> bool {
    std::env::var_os("VSV_RECORD_CHECK").is_some_and(|v| v == "1")
}

/// What the check reads back, one behind the other: the view heap's copy, the null table, the zeros.
const CHECKED: [TitleRange; 3] = [HELD, spare::NULL_TABLE, spare::ZEROS];

/// What [`compare`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Compared {
    compared: u32,
    differs: u32,
    /// Freed by the title: the card keeps what RAM has no more.
    held: u32,
    /// Changed since the last submission.
    waiting: u32,
    null_table: u32,
    zeros: u32,
    /// The first place that differs: RAM, card.
    first: Option<(u32, Words, Words)>,
}

impl Compared {
    /// Records and words that are not what they must be.
    pub(crate) fn faults(&self) -> u64 {
        u64::from(self.differs) + u64::from(self.null_table) + u64::from(self.zeros)
    }

    /// Places compared, and places left out because they changed since the last submission.
    #[cfg(test)]
    pub(crate) fn places(&self) -> (u32, u32) {
        (self.compared, self.waiting)
    }
}

/// Compares `card`, read back behind every submission so far, with RAM. Expects: no submission since or meanwhile.
fn compare(copy: &CardCopy, places: &Places, card: &[Words]) -> Compared {
    let (heap, rest) = card.split_at(spare::VIEW_PLACES as usize);
    let (table, zeros) = rest.split_at((spare::NULL_TABLE.len / RECORD) as usize);
    copy.take_back(places);
    let ram: Vec<Option<Words>> = (0..spare::VIEW_PLACES).map(|place| places.beside(place, |_| true)).collect();
    // After the look at RAM: whatever a writer changed before or during it is marked.
    let mut marked = Vec::new();
    places.collect(|_| true, |place, record| marked.push((place, record)));
    let null = view_record::null_with_zeros(0, crate::fixed::zeros_card());
    let mut found = Compared {
        null_table: table.iter().filter(|&&record| record != null).count() as u32,
        zeros: zeros.iter().flatten().filter(|&&word| word != 0).count() as u32,
        ..Compared::default()
    };
    let mut next = marked.iter().map(|&(place, _)| place).peekable();
    for (place, (ram, card)) in (0..).zip(ram.into_iter().zip(heap)) {
        if next.next_if_eq(&place).is_some() {
            found.waiting += 1;
        } else if let Some(ram) = ram {
            found.compared += 1;
            if ram != *card {
                found.differs += 1;
                found.first.get_or_insert((place, ram, *card));
            }
        } else {
            found.held += 1;
        }
    }
    for (place, record) in marked {
        places.not_sent(place, record);
    }
    found
}

/// The check of [`check_on`]: `read` gives the bytes of the ranges asked for (buffer, offset, bytes), one behind the other, behind every submission so far; `None` if the card gives none.
pub(crate) fn check(read: impl FnOnce(&[(BufferId, u64, u64)]) -> Option<Vec<u8>>) -> Option<Compared> {
    static DIFFERS: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "card_differs").what("records of the card's view heap or null table, or words of its zeros, that are not what RAM says");
    let Some(all) = shared::all() else {
        tracing::error!("card_records[check]: not made, the title made no view heap");
        return None;
    };
    let ranges: Option<Vec<_>> = CHECKED.iter().map(|&range| whole(&crate::fixed::graphics_card_at, range).map(|(buffer, at)| (buffer, at, range.len))).collect();
    let filled = COPY.state().filled;
    let Some(bytes) = ranges.filter(|_| filled).and_then(|ranges| read(&ranges)) else {
        tracing::error!(filled, "card_records[check]: not made, the card's copy could not be read");
        return None;
    };
    let card: Vec<Words> = bytes.as_chunks::<{ RECORD as usize }>().0.iter().map(record_of).collect();
    let found = compare(&COPY, &all.places, &card);
    if found.faults() != 0 {
        DIFFERS.add(found.faults());
    }
    let Compared { compared, differs, held, waiting, null_table, zeros, first } = found;
    tracing::info!(
        "card_records[check: card_differs={differs} of {compared} compared (held={held} waiting={waiting} of {}); null_table_differs={null_table} of {}; zeros_differ={zeros} of {} words; first={first:x?}]",
        spare::VIEW_PLACES,
        spare::NULL_TABLE.len / RECORD,
        spare::ZEROS.len / 4,
    );
    Some(found)
}

fn record_of(bytes: &[u8; RECORD as usize]) -> Words {
    let mut words = [0; VIEW_WORDS];
    for (word, bytes) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    words
}
