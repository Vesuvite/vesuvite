//! What all view calls share: the place map, the final set 0, and lock C.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::graphics_heap::{ASKED, HELD, TitleRange};
use vesuvite_gpu_abi::view_record::VIEW_WORDS;
use vesuvite_gpu_abi::{DescHeapHandle, HostBackend, ViewWrite, Writers};

use super::moved::Unmoved;
use super::notes::Notes;
use super::now::ShownImage;
use super::numbers::Numbers;
use super::places::Places;
use super::record::links::Links;
use super::report::parts::timed;
use super::report::{self, N};
use super::slots::{self, Class, Slots};
use super::versions::Versions;
use super::watch;
use super::write::homeless::Homeless;
use super::write::later::Later;
use super::write::starved::Starved;
use crate::descriptor::View;

#[path = "buffers.rs"]
pub(crate) mod buffers;
use crate::descriptor::host::{make_meta, typed_in_set};
use crate::fixed::CardAt;
use crate::frame::Reached;
use crate::reclaim::EpochTicket;

/// The title memory whose places are mapped: the graphics heap, which begins with the view heap. The persistent tables lie in the view heap, behind the pool of single views and before the end of its first 11 MiB.
pub(super) const MAPPED: TitleRange = TitleRange { at: HELD.at, len: ASKED };
const MAPPED_PLACES: u32 = (MAPPED.len / (4 * VIEW_WORDS as u64)) as u32;

/// Everything a view call needs from outside this module.
pub(super) trait Outside: Sync {
    /// [`crate::fixed::card_of`].
    fn card_of(&self, at: u64, len: u64) -> CardAt;
    /// [`slots::take`]; the null slot if there is no set.
    fn take(&self, class: Class) -> u32;
    /// The lists and batches known to be done, without a look at the card. Asked under lock C.
    fn reached(&self) -> Option<Reached>;
    /// `slot` shows `len` bytes at card address `at` once [`Self::send`] ran behind this; `false`: refused.
    fn show_buffer(&self, slot: u32, at: u64, len: u64) -> bool;
    /// `slot` shows the typed buffer `view`, and `slot + 1` its 16-bit twin, or the same again.
    fn show_typed(&self, slot: u32, view: &View) -> bool;
    fn show_sampler(&self, slot: u32, view: &View) -> bool;
    fn show_image(&self, slot: u32, image: &ShownImage) -> bool;
    /// `slots` are null in every array.
    fn clear(&self, slots: &[u32]);
    /// `slots`, freed ones that showed buffers alone, are null, but for those whose buffer stays for the run.
    fn let_buffers_go(&self, slots: &[u32]);
    /// Whether freed slots of buffers are to be told to [`Self::let_buffers_go`] at all.
    fn nulls_freed_buffers(&self) -> bool;
    /// Whatever [`Self::show_buffer`] was told by `of` before this call is on the card; how many slots this call wrote.
    fn send(&self, of: Writers) -> u32;
    /// Whether `slot` shows `len` bytes at card address `at`, and nothing else; `None`: nobody can tell. Of what is still to be sent it knows nothing.
    fn shows_buffer(&self, slot: u32, at: u64, len: u64) -> Option<bool>;
    /// The same of what [`Self::show_typed`] wrote for `view`, whose `len` bytes are at `at`: in `slot`, or in `slot + 1` for the `twin`.
    fn shows_typed(&self, slot: u32, at: u64, len: u64, view: &View, twin: bool) -> Option<bool>;
    /// The same of [`Self::show_image`]; `None` of every ray structure.
    fn shows_image(&self, slot: u32, image: &ShownImage) -> Option<bool>;
}

/// The final set 0 on the card.
struct FinalSet {
    backend: &'static dyn HostBackend,
    heap: DescHeapHandle,
    nulls_freed: bool,
}

impl Outside for FinalSet {
    fn card_of(&self, at: u64, len: u64) -> CardAt {
        crate::fixed::card_of(at, len)
    }

    fn take(&self, class: Class) -> u32 {
        slots::take(class)
    }

    fn reached(&self) -> Option<Reached> {
        Some(Reached::told())
    }

    fn show_buffer(&self, slot: u32, at: u64, len: u64) -> bool {
        super::named::shows_memory(slot, at, len);
        watch::written(slot, "a buffer");
        self.backend.write_final_buffer_later(slot, at, len) == ViewWrite::Written
    }

    fn show_typed(&self, slot: u32, view: &View) -> bool {
        [slot, slot + 1].into_iter().for_each(|slot| watch::written(slot, "a typed buffer"));
        // Nothing is kept alive for it: the title keeps memory at its final address for as long as its views, and a copy goes by a ticket.
        make_meta(view, self.heap, slot).is_some()
            && make_meta(crate::halves::twin(view).as_ref().unwrap_or(view), self.heap, slot + 1).is_some()
    }

    fn show_sampler(&self, slot: u32, view: &View) -> bool {
        make_meta(view, self.heap, slot).is_some()
    }

    fn show_image(&self, slot: u32, image: &ShownImage) -> bool {
        watch::written(slot, "an image");
        image.write(self.heap, slot).is_some()
    }

    fn clear(&self, slots: &[u32]) {
        slots.iter().for_each(|&slot| watch::written(slot, "null"));
        self.backend.clear_final_slots(slots);
    }

    fn let_buffers_go(&self, slots: &[u32]) {
        // Of one that stays as it is too: nobody may still read it.
        slots.iter().for_each(|&slot| watch::written(slot, "null"));
        self.backend.let_final_buffers_go(slots);
    }

    fn nulls_freed_buffers(&self) -> bool {
        self.nulls_freed
    }

    fn send(&self, of: Writers) -> u32 {
        self.backend.send_final_buffers(of)
    }

    fn shows_buffer(&self, slot: u32, at: u64, len: u64) -> Option<bool> {
        self.backend.final_buffer_is(slot, at, len)
    }

    fn shows_typed(&self, slot: u32, at: u64, len: u64, view: &View, twin: bool) -> Option<bool> {
        let halves = crate::halves::twin(view).filter(|_| twin);
        typed_in_set(self.backend, slot + u32::from(twin), at, len, halves.as_ref().unwrap_or(view))
    }

    fn shows_image(&self, slot: u32, image: &ShownImage) -> Option<bool> {
        image.in_set(self.backend, slot)
    }
}

#[cfg(test)]
pub(in crate::descriptor) fn show_typed_for_test(backend: &'static dyn HostBackend, slot: u32, view: &View) -> bool {
    FinalSet { backend, heap: DescHeapHandle::from_parts(0x5A05, 1), nulls_freed: false }.show_typed(slot, view)
}

#[cfg(test)]
pub(in crate::descriptor) fn shows_typed_for_test(backend: &'static dyn HostBackend, slot: u32, at: u64, len: u64, view: &View, twin: bool) -> Option<bool> {
    FinalSet { backend, heap: DescHeapHandle::from_parts(0x5A05, 1), nulls_freed: false }.shows_typed(slot, at, len, view, twin)
}

/// The final set, made at the first call with a backend there; `None` without one, or where it was refused (said, counted).
pub(super) fn set() -> Option<&'static dyn Outside> {
    made_set()?.as_ref().ok().map(|set| set as &dyn Outside)
}

/// What names the final set in a write of a test's own.
#[cfg(test)]
pub(crate) fn final_heap() -> Option<DescHeapHandle> {
    made_set()?.as_ref().ok().map(|set| set.heap)
}

/// Why [`set`] has none.
pub(super) fn set_refused() -> Option<String> {
    made_set().map_or(Some("no backend to make it".into()), |set| set.as_ref().err().cloned())
}

fn made_set() -> Option<&'static Result<FinalSet, String>> {
    static SET: OnceLock<Result<FinalSet, String>> = OnceLock::new();
    static REFUSED: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "no_final_set").what("no final set 0: every record says slot 0");
    let backend = crate::backend::backend()?;
    Some(SET.get_or_init(|| match backend.create_final_set(slots::SLOTS) {
        Ok(info) => {
            crate::loopreport::show_in_final_set(backend);
            Ok(FinalSet { backend, heap: info.heap, nulls_freed: info.nulls_freed })
        }
        Err(why) => {
            REFUSED.hit();
            tracing::error!(%why, "view records: no final set 0, every record says slot 0 and no pipeline can read them");
            Err(why.to_string())
        }
    }))
}

/// The records of the mapped places.
pub(crate) struct CardRecords {
    pub(super) places: Places,
    pub(super) slots: &'static Slots,
    pub(super) outside: &'static dyn Outside,
    pub(super) unmoved: Unmoved,
    pub(super) notes: Notes,
    /// Lock C (`record::links`).
    pub(super) links: Mutex<Links>,
    /// The submit thread's: every slot let go before its last look at the free queue was written to the card since ([`CardRecords::send_slots`]).
    pub(super) slots_sent: AtomicBool,
    /// Records the card keeps for lists that may pick them. A leaf.
    pub(super) later: Mutex<Later>,
    /// Places of buffer views no slot was left for. A leaf.
    pub(super) starved: Mutex<Starved>,
    /// Places of the view heap whose memory is nowhere, and what was tried for them.
    pub(super) homeless: Homeless,
    /// View-heap buffer copies tracked per place; its inner mutex is a leaf.
    buffers: buffers::Buffers,
    /// It was said that the set fills up ([`super::filling`]).
    pub(super) filling_said: AtomicBool,
    /// Per number, the slot of the moment: written under C, read by a table's fill without it.
    pub(super) words: &'static [AtomicU32],
    /// By number, the title's address of a ray structure (`Numbers::names`).
    pub(super) structures: &'static [AtomicU64],
    /// Counted under C behind each change of such a word while a place has the number ([`CardRecords::moves`]).
    pub(super) moves: AtomicU64,
    /// Of the title's persistent tables.
    pub(super) versions: Versions,
    /// By slot, whether it shows an image whose fill may only be queued.
    pub(super) fills: Box<[AtomicBool]>,
}

static ALL: OnceLock<&'static CardRecords> = OnceLock::new();

/// The process's records, from the title's making of its first heap of views on.
pub(crate) fn all() -> Option<&'static CardRecords> {
    ALL.get().copied()
}

/// `all` is the process's records from here on: for a test alone in its process.
#[cfg(test)]
pub(super) fn install_for_test(all: &'static CardRecords) {
    assert!(ALL.set(all).is_ok(), "one set of records a process");
}

impl CardRecords {
    pub(super) fn new(places: Places, slots: &'static Slots, numbers: Numbers, outside: &'static dyn Outside) -> Self {
        let (words, structures) = (numbers.words(), numbers.structures());
        let links = Mutex::new(Links::new(numbers));
        let fills = (0..slots.count()).map(|_| AtomicBool::new(false)).collect();
        let buffers = buffers::Buffers::new(places.sent());
        Self { places, slots, outside, unmoved: Unmoved::default(), notes: Notes::default(), links, later: Mutex::default(), starved: Mutex::default(), homeless: Homeless::default(), buffers, filling_said: AtomicBool::new(false), words, structures, moves: AtomicU64::new(0), versions: Versions::new(slots), slots_sent: AtomicBool::new(false), fills }
    }

    /// Point 1 of a submission: records of memory that moved are written anew, the copies they named go, changed keys worked off, and what the last lists let go is freed.
    pub(super) fn point_1(&self, caught_up: bool, ticket: impl Fn() -> EpochTicket, reached: &Reached) {
        timed(N::MovedNanos, || crate::shadow::let_leaving_go(caught_up, &ticket, reached, || self.answer_moved(&ticket, reached)));
        let freed = self.work_at_submit(caught_up, ticket, reached);
        timed(N::FreeNanos, || self.feed(freed));
        if let Some(filling) = self.filling() {
            filling.say();
        }
    }

    /// The end of point 2, once nothing more is read for the submission: every slot that anything read so far names is on the card, whoever wrote it and however its list came here. That is all a list needs, since no list goes to the card but behind this.
    pub(crate) fn send_slots(&self) {
        let sent = timed(N::SendNanos, || self.outside.send(Writers::All));
        report::add(N::SentAtSubmit, sent.into());
        self.slots_sent.store(true, Relaxed);
    }

    /// Point 2 of a submission: what its own uploads changed is worked off, and with `checks` some of the records are checked.
    fn point_2_of(&self, checks: bool) {
        timed(N::KeysNanos, || self.work_off());
        if checks {
            timed(N::CheckNanos, || self.check_round());
        }
    }

    #[cfg(test)]
    pub(crate) fn point_2(&self) {
        self.point_2_of(true);
    }
}

/// Point 1, on the submit thread, **before** it takes the queued uploads of the title's objects: an image seen here has its upload in that queue already.
pub(super) fn point_1() {
    let Some(all) = all() else { return };
    let started = Instant::now();
    report::behind(all.notes.waiting());
    all.point_1(super::patch::caught_up(), crate::frame::ticket, &Reached::now());
    report::point(true, started.elapsed());
}

/// Point 2, on the submit thread, once the texture drain is on the card's queue and before the lists are. The first one of a frame checks: a lap takes more submissions so, and a view that is lost and written again in between is not seen.
pub(super) fn point_2(all: &CardRecords) {
    static CHECKED: AtomicU64 = AtomicU64::new(u64::MAX);
    let started = Instant::now();
    let frame = crate::frame::current();
    all.point_2_of(CHECKED.swap(frame, Relaxed) != frame);
    report::point(false, started.elapsed());
}

/// The title made a shader-visible heap of `count` descriptors at `start`.
pub(crate) fn heap_made(samplers: bool, start: u64, count: u32) {
    static ELSEWHERE: FaultCounter =
        FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "view_heap_elsewhere").what("view heaps that do not start where shaders look for them");
    tracing::info!(samplers, start = format_args!("{start:#x}"), count, "view records: the title made a shader-visible heap");
    if samplers {
        return;
    }
    if start != MAPPED.at {
        let count = ELSEWHERE.hit();
        if should_warn_pow2(count) {
            tracing::error!(start = format_args!("{start:#x}"), expected = format_args!("{:#x}", MAPPED.at), count, "view records: a view heap at another address than shaders expect: its records say slot 0");
        }
        return;
    }
    static BEFORE: AtomicBool = AtomicBool::new(false);
    if made().is_some() && BEFORE.swap(true, Relaxed) {
        tracing::warn!("view records: the title made its view heap a second time, the places stay as they are");
    }
}

/// [`all`], made at the first call; `None` without a final set.
pub(super) fn made() -> Option<&'static CardRecords> {
    if ALL.get().is_none() {
        super::write::register();
        super::write::GONE_BEHIND.register();
        super::write::ENDED_BEHIND.register();
        [&crate::resource::MADE_BY_MANY, &crate::descriptor::WRITTEN_WITHOUT, &crate::descriptor::READ_NOT_MADE, &crate::resource::SHOWN_UNTOLD].into_iter().for_each(|counter| counter.register());
        super::report::register();
        super::fill::register();
        super::versions::register();
        let outside = set()?;
        // SAFETY: the title keeps its graphics heap to the end; a place is read only after a view was stored there.
        let places = || unsafe { Places::new(MAPPED.at, MAPPED_PLACES, super::spare::VIEW_PLACES) };
        ALL.get_or_init(|| Box::leak(Box::new(CardRecords::new(places(), slots::slots(), Numbers::new(), outside))));
    }
    all()
}
