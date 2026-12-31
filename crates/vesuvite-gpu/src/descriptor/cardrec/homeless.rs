//! Places of the view heap whose memory the card has nowhere yet, ahead of a list that picks by index.
//!
//! A buffer object's copy is made as somebody first asks for it (`crate::shadow::lookup`). A bind asks for what its tables name; a view that shaders pick by index nobody asks for, so its record would stay null. Here each such place asks, and its record is written at once: the copy is among those the lists use then.
//!
//! **What stays without one.** A mirrored buffer's copy has no name in a record (`crate::fixed::copies`): such a place is asked for again once its memory is told of. A copy that was refused is asked for again a frame later, as nobody tells when it can be made.

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};

use super::*;
use crate::host::FastMap;

static NOT_MADE: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.cardrec", "homeless_not_made")
    .what("Buffer views of the view heap that got no copy a record can name, ahead of a list that picks by index: null until their memory is told of, they are written again, or a try of a later frame gives one (each counted once; gpu.records picked_nowhere counts them at each submission)");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tried {
    /// In vain, and its memory was told of or the place written since: to be tried again.
    Before,
    /// There is a copy, and no record can name it.
    Unnamed,
    /// There is none, in this frame.
    Refused(u64),
    /// The card has the memory, and the place got no slot (counted there): it waits in [`starved`], or for its next write.
    Slotless,
}

/// The places tried in vain, and whether all others were.
#[derive(Default)]
pub(in crate::descriptor::cardrec) struct Homeless {
    /// Places written with memory that is nowhere, ever, and how many of those a pass has been through.
    noted: AtomicU64,
    passed: AtomicU64,
    /// By place, for the view of that key. A leaf.
    tried: std::sync::Mutex<FastMap<u32, (u64, Tried)>>,
}

impl Homeless {
    fn tried(&self) -> std::sync::MutexGuard<'_, FastMap<u32, (u64, Tried)>> {
        self.tried.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `place` is written with memory that is nowhere. Expects: its writer, once `Unmoved` has the place.
    pub(in crate::descriptor::cardrec) fn note(&self, place: u32) {
        self.asks_again(place);
        self.noted.fetch_add(1, Release);
    }

    /// The memory of `place` was told of: its answer may be another.
    pub(in crate::descriptor::cardrec) fn asks_again(&self, place: u32) {
        if let Some(tried) = self.tried().get_mut(&place) {
            tried.1 = Tried::Before;
        }
    }

    /// Whether every place noted before this call was tried.
    pub(in crate::descriptor::cardrec) fn all_tried(&self) -> bool {
        // The passes first: one that ends between the two loads covers no more than was noted by then.
        let passed = self.passed.load(Acquire);
        passed >= self.noted.load(Acquire)
    }
}

impl CardRecords {
    /// Has the copies made of all memory that views in the view heap show and the card has nowhere, and writes their records. Any thread, with no place held and no lock of the shadow table.
    pub(in crate::descriptor::cardrec) fn make_homeless_copies(&self) {
        let noted = self.homeless.noted.load(Acquire);
        for (place, _) in self.unmoved.all_nowhere() {
            if place < self.places.first_cpu() {
                self.make_home(place);
            }
        }
        self.homeless.passed.fetch_max(noted, Release);
    }

    /// The key of the view at the place `busy`, if its memory is nowhere.
    fn homeless_key(&self, busy: &PlaceBusy<'_>, handle: u64) -> Option<u64> {
        let record = read_words(handle);
        if matches!(busy.was(), Holds::Buffer(_)) && names_no_slot(&record) {
            return key_in(&record);
        }
        self.unmoved.settled(busy.place());
        None
    }

    fn make_home(&self, place: u32) {
        let handle = self.places.handle(place);
        // Waits for a writer: what it noted, this call must have seen.
        let key = self.homeless_key(&self.places.take_for(place, For::Homeless), handle);
        let Some(key) = key else {
            self.homeless.tried().remove(&place);
            return;
        };
        // An ended view's place is written as its memory is told of.
        let Some(behind) = view_behind(key) else { return };
        let Shows::Memory(shown) = behind.shows else { return };
        let tried = self.homeless.tried().get(&place).filter(|tried| tried.0 == key).map(|tried| tried.1);
        let nowhere = || matches!(self.outside.card_of(shown.at, shown.size), CardAt::NotMoved(_));
        if nowhere() {
            let frame = crate::frame::current();
            if matches!(tried, Some(Tried::Unnamed)) || tried == Some(Tried::Refused(frame)) {
                return;
            }
            // No place held: it may make a buffer.
            let copy = super::super::shared::buffers::resolve_shadow(&behind.view, shown);
            if nowhere() {
                let now = if copy.is_some() { Tried::Unnamed } else { Tried::Refused(frame) };
                return self.tried_in_vain(place, key, now, &behind.view);
            }
        } else if tried == Some(Tried::Slotless) {
            return;
        }
        let ready = self.ready(place, &behind.view, &behind.shows, key);
        let busy = self.places.take_for(place, For::Homeless);
        // Written meanwhile: that was its writer's to answer, or is noted anew.
        if self.homeless_key(&busy, handle) != Some(key) {
            return;
        }
        {
            // A persistent table changes, as by a device call.
            let _writing = crate::tablefill::writing(handle, 32);
            self.put_behind(busy, handle, behind, key, ready.as_ref());
        }
        let record = read_words(handle);
        if key_in(&record) == Some(key) && names_no_slot(&record) && !nowhere() {
            self.homeless.tried().insert(place, (key, Tried::Slotless));
        }
    }

    fn tried_in_vain(&self, place: u32, key: u64, now: Tried, view: &View) {
        if self.homeless.tried().insert(place, (key, now)).is_some_and(|before| before.0 == key) {
            return;
        }
        let count = NOT_MADE.hit();
        if should_warn_pow2(count) {
            tracing::warn!(place, key = format_args!("{key:#x}"), ?view, tried = ?now, count, "view records: a view a shader may pick by index shows memory no record can name (counted once a view; said at each count that is a power of two)");
        }
    }
}
