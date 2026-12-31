//! The view records the card reads (`vesuvite_gpu_abi::view_record`): what a title view says in one, and the slots, numbers and places behind them.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::Writers;

use crate::tablefill::Filled;

mod census;
pub(super) mod cpu_heaps;
pub(crate) mod fill;
pub(crate) mod fill_check;
mod filling;
mod moved;
pub(crate) mod named;
mod notes;
pub(crate) mod now;
pub(crate) mod numbers;
#[allow(dead_code)]
pub(crate) mod places;
#[allow(dead_code)]
pub(crate) mod record;
pub(crate) mod patch;
pub(crate) mod peek;
pub(crate) mod report;
pub(crate) mod shared;
#[allow(dead_code)]
pub(crate) mod slots;
#[allow(dead_code)] // Padded copies of short constants are to come.
pub(crate) mod spare;
#[cfg(test)]
pub(crate) mod test_rig;
pub(crate) mod versions;
pub(crate) mod watch;
pub(crate) mod write;
mod written;

pub(crate) mod at_bind;

static MOVES_TOLD: AtomicU64 = AtomicU64::new(0);

/// Called after `crate::fixed::card_of` may answer otherwise for `[start, end)`, under any lock; only notes the range, and the next submission writes its records again.
pub(crate) fn memory_moved(start: u64, end: u64) {
    debug_assert!(start < end);
    MOVES_TOLD.fetch_add(1, Relaxed);
    if let Some(all) = shared::all() {
        all.unmoved.tell(start, end);
    }
}

static LEFT_ADDRESS: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.desc", "memory_left_its_address")
    .what("Large buffers of pieces and ranges at the title's own address that went; the records of the views of them are written again");

/// Memory at the title's own address, `[start, end)`, went, and its records were told of it ([`memory_moved`]): only counted. Under any lock.
pub(crate) fn memory_left(start: u64, end: u64) {
    let times = LEFT_ADDRESS.hit();
    if should_warn_pow2(times) {
        tracing::info!(start = format_args!("{start:#x}"), end = format_args!("{end:#x}"), times, "memory at the title's own address goes: the records of views of it are written again (said at power-of-two counts)");
    }
}

/// How often [`memory_left`] counted since the start.
#[cfg(test)]
pub(crate) fn memory_left_count() -> u64 {
    LEFT_ADDRESS.get()
}

/// How often [`memory_moved`] was told since the start.
pub(crate) fn moves_told() -> u64 {
    MOVES_TOLD.load(Relaxed)
}

/// Makes the final set 0 unless it was made or refused already, on any thread: a `OnceLock` over the backend's making, with no lock of ours under it. Why there is none, for the rest of the run.
pub(crate) fn make_final_set() -> Result<(), String> {
    shared::set_refused().map_or(Ok(()), Err)
}

/// The state behind `key` is written: every number whose answer rests on it is asked again, by the next submission or a fill before it. **Any thread, under any lock: it only queues the key.** Call it after the state is written, never before.
pub(crate) fn changed(key: now::Key) {
    #[cfg(test)]
    record::links::stops::at(record::links::stops::Stop::BeforeNote, Some(key));
    // No records yet: nothing rests on it, and whoever links later reads what is written now.
    if let Some(all) = shared::all() {
        all.notes.note(key);
    }
    #[cfg(test)]
    record::links::stops::at(record::links::stops::Stop::AfterNote, Some(key));
}

/// Whether the record at `handle`, a place of the title's view heap, is of a view whose image nobody has made yet. A look at two words, with no lock.
pub(super) fn waits_for_its_image(handle: u64) -> bool {
    shared::all().is_some_and(|all| all.waits_at(handle))
}

/// The lists that are about to be sent have one whose shaders pick by index: counts the views in the title's view heap that nobody made an image for, each once ([`report::NULL_FOR_PICKS`]). On the submit thread, behind point 2 of the same submission. Expects: as [`object_waits`].
pub(crate) fn count_nulls_for_picks() {
    if let Some(all) = shared::all() {
        report::black::picks_asked();
        all.count_nulls();
    }
}

/// Whether more than `most` places of the title's view heap have a view of the object with cell `object` whose image nobody has made yet. Takes lock C, so expects: no lock held that a question takes (`now`).
pub(crate) fn object_waits(object: crate::resource::CellId, most: usize) -> bool {
    shared::all().is_some_and(|all| all.object_waits(object, most))
}

/// Asks again for the numbers of every key noted before the call. Expects: no lock held that a question takes (`now`).
pub(crate) fn work_off() {
    if let Some(all) = shared::all() {
        all.work_off();
    }
}

/// Point 1 of a submission. On the submit thread, before the uploads of the title's objects are taken: an image whose slot is read here has its upload among them.
pub(crate) fn collect(submission: u64) -> patch::Patches {
    #[cfg(test)]
    record::links::stops::at(record::links::stops::Stop::Collect, None);
    shared::point_1();
    patch::collect(submission)
}

/// Point 2 of a submission. On the submit thread, once its texture uploads are on the card's queue, before its lists.
pub(crate) fn before_lists(patches: &mut patch::Patches) {
    if let Some(all) = shared::all() {
        shared::point_2(all);
        patch::before_lists(patches, |slot| all.fill_may_wait(slot));
        // Behind every look at a record for this submission.
        patch::timed(|| all.send_slots());
    }
}

/// The title closed a list on this thread: its slots go to the card here, in long writes, and not on the submit thread. No list depends on it ([`shared::CardRecords::send_slots`]).
pub(crate) fn list_closed() {
    if let Some(all) = shared::all() {
        all.outside.send(Writers::Caller);
    }
}

/// What the title's call knows of the table it binds.
pub(crate) enum TableNote {
    /// The calling thread filled the table just before.
    Fill(Filled),
    /// A persistent table's bytes at the call, which the note keeps where they are. Only in a run with final records.
    Version(Arc<versions::TableVersion>),
    Nothing,
}

#[cfg(test)]
impl TableNote {
    pub(crate) fn filled_for_test(&self) -> bool {
        matches!(self, Self::Fill(_))
    }
}

// Each packet of a table has one.
const _: () = assert!(size_of::<TableNote>() == 16);

/// Takes the calling thread's note of `table`: called in the title's bind, on its thread.
pub(crate) fn note(table: u64) -> TableNote {
    if let Some(filled) = crate::tablefill::noted(table) {
        return TableNote::Fill(filled);
    }
    let version = shared::all().and_then(|all| Some(all.version(&crate::tablefill::persists(table)?)));
    version.map_or_else(
        || {
            record::links::unshown::bound_again(table);
            TableNote::Nothing
        },
        TableNote::Version,
    )
}

/// Whether the list of a title's bind is live as `serial`; whether it still is takes a lock, so one bind in 64 of a thread asks.
fn lives(serial: u64) -> bool {
    thread_local! {
        static BINDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    BINDS.set(BINDS.get().wrapping_add(1));
    serial != 0 && (!BINDS.get().is_multiple_of(64) || crate::reclaim::HOST.is_live(serial))
}

/// [`note`] of `table`, which the title binds in a list live as `live`: what the note names stays for lists that are live by now ([`fill`]), so 0, a list that is not, is a fault.
pub(crate) fn bound(table: u64, live: u64) -> TableNote {
    let note = note(table);
    if !matches!(note, TableNote::Nothing) && !lives(live) {
        fill::before_live(table);
    }
    note
}

/// How many views showed the picture before of a streamed texture, and for how long, for a report.
pub(crate) fn picture_before() -> String {
    record::links::kept::line()
}

/// Faults counted here that a run with draws of records is judged by, whether or not one was hit.
pub(crate) fn faults_of_a_run() -> [&'static vesuvite_core::faults::FaultCounter; 14] {
    let [before_run, in_flight, other, freed_named, freed_on_card] = named::faults();
    [before_run, in_flight, other, freed_named, freed_on_card, slots::full(), &at_bind::PICKED_NOWHERE, &shared::buffers::LATE_UNREFRESHED, &write::SAMPLER_REWRITTEN, &versions::FULL, &versions::LONG, &patch::NO_UPLOAD_MEMORY, &fill::BEFORE_LIVE, &fill_check::LEFT_OUT]
}
