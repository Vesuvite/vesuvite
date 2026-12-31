//! View-heap buffer copies tracked per place (`place < places.sent()`), so picking lists can refresh dirty host copies and declare UAV writes.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, NUMBERED, WORD_ADDRESS, WORD_SHAPE};

use super::super::places::{PlaceBusy, Words, Written};
use super::super::record::{Shown, Shows};
use super::super::write::key_in;
use super::CardRecords;
use crate::descriptor::{View, view_behind};
use crate::askwhy::{Ask, Who};
use crate::fixed::CardAt;
use crate::host::{FastMap, HostList};
use crate::shadow::Shadow;

#[path = "marks.rs"]
mod marks;
use marks::{Claim, ListMarks, SetCopies};

#[cfg(test)]
#[path = "buffers_tests.rs"]
mod buffers_tests;
#[cfg(test)]
#[path = "freed_tests.rs"]
mod freed_tests;
#[path = "freed.rs"]
mod freed;

/// Actionable buffer-copy IDs named by view-heap records; read by slice 4b1b.
#[cfg_attr(not(test), expect(dead_code, reason = "read by slice 4b1b"))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BufferCopySets {
    /// Copies needing a host refresh (`!shadow.only_held()`).
    pub(crate) refresh_ids: BTreeSet<u64>,
    /// Copies named by at least one unordered view (`uavs > 0`).
    pub(crate) uav_ids: BTreeSet<u64>,
}

struct Unique {
    shadow: Arc<Shadow>,
    places: u32,
    uavs: u32,
}

#[derive(Default)]
struct State {
    by_place: FastMap<u32, (u64, bool)>,
    unique: FastMap<u64, Unique>,
    freed: freed::Freed,
}

impl State {
    /// Whether the set has the copy `id`, and then whether a view that writes names it.
    fn named(&self, id: Option<u64>) -> Option<bool> {
        self.unique.get(&id?).map(|entry| entry.uavs > 0)
    }

    fn release(&mut self, id: u64, was_uav: bool) -> Option<Arc<Shadow>> {
        let entry = self.unique.get_mut(&id)?;
        debug_assert!(entry.places > 0);
        entry.places -= 1;
        if was_uav {
            debug_assert!(entry.uavs > 0);
            entry.uavs -= 1;
        }
        if entry.places == 0 {
            debug_assert_eq!(entry.uavs, 0);
            return self.unique.remove(&id).map(|u| u.shadow);
        }
        None
    }

    /// Updates `place` to `(new_id, is_uav)` assuming `new_id` either already exists in `unique` or `shadow` is supplied to insert it; returns `(added_bit, dropped_shadow)`.
    fn assign(&mut self, place: u32, new_id: u64, is_uav: bool, shadow: Option<Arc<Shadow>>) -> (bool, Option<Arc<Shadow>>) {
        if self.by_place.get(&place) == Some(&(new_id, is_uav)) {
            return (false, None);
        }
        let old = self.by_place.insert(place, (new_id, is_uav));
        match old {
            Some((old_id, old_uav)) if old_id == new_id => {
                let entry = self.unique.get_mut(&new_id).expect("tracked place has unique entry");
                if is_uav && !old_uav {
                    entry.uavs += 1;
                } else if !is_uav && old_uav {
                    debug_assert!(entry.uavs > 0);
                    entry.uavs -= 1;
                }
                (false, None)
            }
            other => {
                let dropped = other.and_then(|(old_id, old_uav)| self.release(old_id, old_uav));
                match self.unique.get_mut(&new_id) {
                    Some(entry) => {
                        entry.places += 1;
                        if is_uav {
                            entry.uavs += 1;
                        }
                    }
                    None => {
                        let shadow = shadow.expect("new unique copy supplies shadow");
                        self.unique.insert(new_id, Unique { shadow, places: 1, uavs: u32::from(is_uav) });
                    }
                }
                (other.is_none(), dropped)
            }
        }
    }
}

/// Per-place and unique buffer copies for view-heap places (`place < sent`); under `inner` only the lock of `marks` is taken.
pub(super) struct Buffers {
    sent: u32,
    tracked: Box<[AtomicU64]>,
    inner: Mutex<State>,
    marks: ListMarks,
}

impl Buffers {
    pub(super) fn new(sent: u32) -> Self {
        let words = sent.div_ceil(64) as usize;
        Self { sent, tracked: (0..words).map(|_| AtomicU64::new(0)).collect(), inner: Mutex::default(), marks: ListMarks::new() }
    }

    #[inline]
    fn bit(place: u32) -> (usize, u64) {
        (place as usize / 64, 1u64 << (place % 64))
    }

    #[inline]
    fn has(&self, place: u32) -> bool {
        let (word, bit) = Self::bit(place);
        (self.tracked[word].load(Acquire) & bit) != 0
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `change`, which has `place` show the copy `next` or none, and tells the lists' marks what that did to the set.
    fn told<R>(&self, state: &mut State, place: u32, next: Option<u64>, change: impl FnOnce(&mut State) -> R) -> R {
        let copies = [state.by_place.get(&place).map(|now| now.0), next];
        let before = copies.map(|id| state.named(id));
        let done = change(state);
        let after = copies.map(|id| state.named(id));
        if before.iter().zip(&after).any(|(before, after)| after > before) {
            self.marks.renew();
        } else if before != after {
            self.marks.changed();
        }
        done
    }

    fn set(&self, place: u32, shadow: Arc<Shadow>, is_uav: bool) -> Option<Arc<Shadow>> {
        if place >= self.sent {
            return None;
        }
        if shadow.span().1 == 0 {
            return self.clear(place);
        }
        let new_id = shadow.id();
        let mut state = self.lock();
        debug_assert_eq!(self.has(place), state.by_place.contains_key(&place));
        let (added, dropped) = self.told(&mut state, place, Some(new_id), |state| state.assign(place, new_id, is_uav, Some(shadow)));
        if added {
            let (word, bit) = Self::bit(place);
            self.tracked[word].fetch_or(bit, Release);
        }
        state.shown_anew(place, dropped.as_ref());
        drop(state);
        dropped
    }

    fn clear(&self, place: u32) -> Option<Arc<Shadow>> {
        if place >= self.sent || !self.has(place) {
            return None;
        }
        let mut state = self.lock();
        debug_assert_eq!(self.has(place), state.by_place.contains_key(&place));
        let dropped = self.told(&mut state, place, None, |state| state.by_place.remove(&place).and_then(|(old_id, old_uav)| state.release(old_id, old_uav)));
        let (word, bit) = Self::bit(place);
        self.tracked[word].fetch_and(!bit, Release);
        state.shown_anew(place, dropped.as_ref());
        drop(state);
        dropped
    }

    fn copy_in_view_heap(&self, from: u32, to: u32) -> Option<Arc<Shadow>> {
        debug_assert!(from < self.sent && to < self.sent && from != to);
        if !self.has(from) {
            return self.clear(to);
        }
        let mut state = self.lock();
        debug_assert_eq!(self.has(from), state.by_place.contains_key(&from));
        debug_assert_eq!(self.has(to), state.by_place.contains_key(&to));
        let Some(&(src_id, src_uav)) = state.by_place.get(&from) else {
            return None;
        };
        let (added, dropped) = self.told(&mut state, to, Some(src_id), |state| state.assign(to, src_id, src_uav, None));
        if added {
            let (word, bit) = Self::bit(to);
            self.tracked[word].fetch_or(bit, Release);
        }
        state.shown_anew(to, dropped.as_ref());
        drop(state);
        dropped
    }

    /// What `list` still has to do for the set, the set unless that is nothing, whether the list had no entry before, and the generation this is of.
    fn claim(&self, list: u64, stores: bool) -> (Claim, Option<Arc<SetCopies>>, bool, u64) {
        let (claim, entered, generation) = {
            let mut marks = self.marks.lock();
            let (claim, entered) = marks.claim(list, stores);
            if claim == Claim::Skip || marks.set.is_some() {
                return (claim, marks.set.clone().filter(|_| claim != Claim::Skip), entered, marks.generation);
            }
            (claim, entered, marks.generation)
        };
        (claim, Some(self.read_set()), entered, generation)
    }

    /// The set as it is at some point within this call, kept for the next that asks.
    fn read_set(&self) -> Arc<SetCopies> {
        // Whoever writes a view waits for this lock with its place taken: only the names are taken under it.
        let (named, version) = {
            let state = self.lock();
            let named: Vec<(Arc<Shadow>, bool)> = state.unique.values().map(|one| (Arc::clone(&one.shadow), one.uavs > 0)).collect();
            (named, self.marks.lock().version)
        };
        let set = Arc::new(SetCopies::of(named.iter().map(|(copy, uav)| (copy, *uav))));
        #[cfg(test)]
        super::super::record::links::stops::at(super::super::record::links::stops::Stop::SetRead, None);
        {
            let mut marks = self.marks.lock();
            if marks.version == version {
                return Arc::clone(marks.set.get_or_insert(set));
            }
        }
        // Another set by now: a copy no view writes any more must not be declared written, and one that joined needs its refresh in time. Read once more, with nobody able to change it.
        SET_READ_AGAIN.hit();
        let state = self.lock();
        let set = Arc::new(SetCopies::of(state.unique.values().map(|one| (&one.shadow, one.uavs > 0))));
        Arc::clone(self.marks.lock().set.get_or_insert(set))
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "read by slice 4b1b"))]
    fn snapshot(&self) -> BufferCopySets {
        let state = self.lock();
        let mut out = BufferCopySets::default();
        for (&id, entry) in &state.unique {
            if entry.shadow.span().1 == 0 {
                continue;
            }
            if !entry.shadow.only_held() {
                out.refresh_ids.insert(id);
            }
            if entry.uavs > 0 {
                out.uav_ids.insert(id);
            }
        }
        out
    }

    #[cfg(test)]
    fn assert_consistent(&self) {
        let state = self.lock();
        let mut expected_counts: FastMap<u64, (u32, u32)> = FastMap::default();
        for (&place, &(id, is_uav)) in &state.by_place {
            assert!(place < self.sent, "out-of-range place {place} >= {}", self.sent);
            assert!(self.has(place), "tracked bit missing for place {place}");
            let counts = expected_counts.entry(id).or_default();
            counts.0 += 1;
            counts.1 += u32::from(is_uav);
        }
        assert_eq!(state.unique.len(), expected_counts.len(), "unique map count mismatch");
        for (&id, entry) in &state.unique {
            assert!(entry.shadow.span().1 > 0, "zero-length shadow {id} tracked");
            assert_eq!(expected_counts.get(&id).copied(), Some((entry.places, entry.uavs)), "refcount mismatch for copy {id}");
            assert!(entry.places > 0 && entry.uavs <= entry.places);
        }
        state.assert_freed_consistent();
        for place in 0..self.sent {
            assert_eq!(self.has(place), state.by_place.contains_key(&place), "tracked bit drift at place {place}");
        }
    }

    #[cfg(test)]
    fn tracked_places(&self) -> usize {
        self.lock().by_place.len()
    }
}

/// Pre-resolved buffer-copy change prepared before `within` and before taking `buffers`'s leaf lock.
pub(in crate::descriptor::cardrec) enum PendingBuffer {
    Outside,
    Clear,
    Set(Arc<Shadow>, bool),
}

static SET_READ_AGAIN: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.cardrec", "copy_set_read_again")
    .what("Reads of the view heap's buffer copies for a list that found them changed meanwhile, and read them once more under their lock");
static RESOLVED_INSIDE: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.cardrec", "copy_asked_with_place")
    .what("Buffer views written into the view heap whose copy was looked for, or made, with their place taken, as memory moved or the record changed since it was looked for ahead of that: whoever wants the place waits");

/// The copy of a view that is about to be written, looked for before its place is taken: to make one, or to wait for the table of copies, may take milliseconds.
pub(in crate::descriptor::cardrec) struct Ready {
    key: u64,
    /// [`super::super::moves_told`] before the look: whoever ends a copy tells of its range before another can lie at its address.
    moves: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Why a look ahead did not count, and the copy was looked for with the place taken.
#[derive(Clone, Copy)]
enum Outdated {
    /// None was made, or for another view.
    Other,
    /// Memory was told of since.
    Told,
    /// There was no copy.
    NoCopy,
    /// It found another copy than the record names.
    Elsewhere,
}

static LOOKS_COUNTED: AtomicU64 = AtomicU64::new(0);
static LOOKS_OUTDATED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(in crate::descriptor::cardrec) fn looks_line() -> String {
    let [other, told, none, elsewhere] = [Outdated::Other, Outdated::Told, Outdated::NoCopy, Outdated::Elsewhere].map(|why| LOOKS_OUTDATED[why as usize].load(Relaxed));
    format!("copy_looks=[counted={} asked_with_a_place={} of_these[not_looked={other} told_since={told} no_copy_then={none} another_copy={elsewhere}]]", LOOKS_COUNTED.load(Relaxed), RESOLVED_INSIDE.get())
}

fn is_uav_view(view: &View) -> bool {
    matches!(view, View::Unordered(..) | View::Placed(true, ..))
}

/// The copy that holds what `view` shows, made if there is none.
pub(in crate::descriptor::cardrec) fn resolve_shadow(view: &View, shown: Shown) -> Option<Arc<Shadow>> {
    #[cfg(test)]
    buffers_tests::note_resolved(super::super::places::test_has_places());
    let shadow = match view {
        View::Constant(..) => crate::shadow::find(shown.at, shown.size)?,
        _ => crate::descriptor::host::buffer_copy(view)?.0.shared(),
    };
    (shadow.span().1 > 0).then_some(shadow)
}

/// When a list uses the set.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::descriptor::cardrec) enum Use {
    /// Ahead of its submission's refreshes.
    InTime,
    /// Behind them, with the submission's records written.
    Late,
}

static JOINED_LATE: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.records", "picked_joined_late")
    .what("Lists that pick by index and used the view heap's copies once more behind their submission's refreshes, as a copy joined them meanwhile: by a view the title wrote, memory that moved, or a slot that came free");
pub(in crate::descriptor::cardrec) static LATE_UNREFRESHED: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.records", "picked_late_unrefreshed")
    .what("Of picked_joined_late, those with copies whose bytes only a refresh brings up, for which it was too late: shaders may read old bytes");

impl CardRecords {
    /// Has `list` use every buffer copy the view heap's records name, and with `stores` declares written those a view writes: once a list until a copy joins them or [`Self::picks_again_behind_a_copy`]. The generation of the set `list` is through with, for [`Self::picks_stand`].
    pub(in crate::descriptor::cardrec) fn refresh_picked(&self, list: &HostList, stores: bool, when: Use) -> u64 {
        let id = list.id();
        let (claim, set, entered, generation) = self.buffers.claim(id, stores);
        if entered {
            list.hold(Box::new(self.buffers.marks.forget(id)));
        }
        let Some(set) = set else { return generation };
        let (held, refresh) = if claim == Claim::Stores { (&set.uav_held, &*set.uav_refresh) } else { (&set.all_held, &*set.all_refresh) };
        let refresh = match when {
            Use::InTime => refresh,
            Use::Late => {
                JOINED_LATE.hit();
                if !refresh.is_empty() && should_warn_pow2(LATE_UNREFRESHED.hit()) {
                    tracing::error!(list = id, copies = refresh.len(), first = format_args!("{:#x}", refresh[0].span().0), times = LATE_UNREFRESHED.get(), "records: buffers a list may pick by index changed behind its refreshes, some of copies that need one: their bytes may be old (counted; said at counts that are a power of two)");
                }
                &[]
            }
        };
        list.refresh_heap_copy_set(held, refresh, Ask::sizeless(Who::HeapViews));
        if claim != Claim::Read {
            for copy in &set.uavs {
                let (start, len) = copy.span();
                copy.gpu_writes(list, start, len);
            }
        }
        generation
    }

    /// Whether a list that did [`Self::refresh_picked`] of `generation` has nothing to do there again, nor for a view written since. No lock. The places nowhere are looked at first: whoever makes the last of them has its copy in the set by then.
    pub(in crate::descriptor::cardrec) fn picks_stand(&self, generation: u64) -> bool {
        self.homeless.all_tried() && self.buffers.marks.stands(generation)
    }

    /// Whether the list `list`, not reset since, picked with a store.
    pub(in crate::descriptor::cardrec) fn buffers_picked_stored(&self, list: u64) -> bool {
        self.buffers.marks.stored(list)
    }

    /// The list `list` has a title copy behind what it used: it uses the set again for what it reads later.
    pub(in crate::descriptor::cardrec) fn picks_again_behind_a_copy(&self, list: u64) {
        self.buffers.marks.outdate(list);
    }

    /// The copy the view heap's place `place` is tracked with.
    #[cfg(test)]
    pub(in crate::descriptor::cardrec) fn buffer_copy_at(&self, place: u32) -> Option<Arc<Shadow>> {
        let state = self.buffers.lock();
        let (id, _) = state.by_place.get(&place)?;
        Some(Arc::clone(&state.unique[id].shadow))
    }

    /// Snapshot of view-heap buffer copies needing host refresh or `gpu_writes`; read by slice 4b1b.
    #[cfg_attr(not(test), expect(dead_code, reason = "read by slice 4b1b"))]
    pub(crate) fn buffer_copies_snapshot(&self) -> BufferCopySets {
        self.buffers.snapshot()
    }

    /// What a write of `view`, of key `key`, at `place` will ask of the copies, asked now. `None`: nothing. Expects: no place taken by this thread.
    pub(in crate::descriptor::cardrec) fn ready(&self, place: u32, view: &View, shows: &Shows, key: u64) -> Option<Ready> {
        /// The first look may make the copy, which tells of its range.
        const LOOKS: usize = 3;
        let &Shows::Memory(shown) = shows else { return None };
        if place >= self.places.sent() || !is_uav_view(view) && !matches!(self.outside.card_of(shown.at, shown.size), CardAt::Copy(_)) {
            return None;
        }
        let look = || {
            let moves = super::super::moves_told();
            Ready { key, moves, shadow: resolve_shadow(view, shown) }
        };
        let mut ready = look();
        for _ in 1..LOOKS {
            if ready.moves == super::super::moves_told() {
                break;
            }
            ready = look();
        }
        Some(ready)
    }

    /// [`Self::ready`] for the view that `record` names, before the place it is written to is taken; whoever has the place looks whether it is that view still.
    pub(in crate::descriptor::cardrec) fn ready_behind(&self, place: u32, record: &Words) -> Option<Ready> {
        if place >= self.places.sent() || record[WORD_SHAPE] & NUMBERED != 0 {
            return None;
        }
        let key = key_in(record)?;
        let behind = view_behind(key)?;
        self.ready(place, &behind.view, &behind.shows, key)
    }

    /// The copy for `view`, of key `key`, whose record says that its bytes are at `card`: with the place taken, and behind the reading of that address.
    ///
    /// The earlier look counts only if it names what lies there. A new copy can be found, and its address be given to a record, before its range is told of: a look from before that has none, or another, and the count of tellings stands still.
    fn copy_for(&self, ready: Option<&Ready>, key: u64, view: &View, shown: Shown, card: u64) -> Option<Arc<Shadow>> {
        let names = |copy: &Arc<Shadow>| copy.offset_in(shown.at).is_some() && copy.gpu(shown.at) == card;
        let why = match ready {
            Some(ready) if ready.key == key => match &ready.shadow {
                None => Outdated::NoCopy,
                Some(copy) if !names(copy) => Outdated::Elsewhere,
                Some(_) if ready.moves != super::super::moves_told() => Outdated::Told,
                Some(copy) => {
                    LOOKS_COUNTED.fetch_add(1, Relaxed);
                    return Some(Arc::clone(copy));
                }
            },
            _ => Outdated::Other,
        };
        LOOKS_OUTDATED[why as usize].fetch_add(1, Relaxed);
        RESOLVED_INSIDE.hit();
        super::report::COPY_ASKED.time(|| resolve_shadow(view, shown))
    }

    /// Resolves any needed `Shadow` for `write::put` memory writes before `within` and outside `buffers`'s lock.
    pub(in crate::descriptor::cardrec) fn prepare_put_memory(&self, place: u32, view: &View, shown: Shown, card_at: CardAt, slot: u32, key: u64, ready: Option<&Ready>) -> PendingBuffer {
        if place >= self.places.sent() {
            return PendingBuffer::Outside;
        }
        if matches!(card_at, CardAt::NotMoved(_)) {
            self.homeless.note(place);
            return PendingBuffer::Clear;
        }
        if slot == NULL_SLOT {
            return PendingBuffer::Clear;
        }
        let is_uav = is_uav_view(view);
        if matches!(card_at, CardAt::Final(_)) && !is_uav {
            return PendingBuffer::Clear;
        }
        let (CardAt::Final(card) | CardAt::Copy(card)) = card_at else { unreachable!("answered above") };
        match self.copy_for(ready, key, view, shown, card) {
            Some(shadow) => PendingBuffer::Set(shadow, is_uav),
            None => PendingBuffer::Clear,
        }
    }

    /// Prepares clearing `place` for `write::put` non-memory (`Null` / `Sampler`) writes.
    pub(in crate::descriptor::cardrec) fn prepare_put_clear(&self, place: u32) -> PendingBuffer {
        if place >= self.places.sent() { PendingBuffer::Outside } else { PendingBuffer::Clear }
    }

    /// Transition: `write::put` Kept early return (identical record bytes; still refreshes shadow identity or clears `Copy -> Final`).
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_put_kept(&self, busy: &PlaceBusy<'_>, view: &View, shown: Shown, card_at: CardAt, key: u64, ready: Option<&Ready>) -> Option<Arc<Shadow>> {
        let place = busy.place();
        if place >= self.places.sent() {
            return None;
        }
        let is_uav = is_uav_view(view);
        if matches!(card_at, CardAt::Final(_)) && !is_uav {
            return self.buffers.clear(place);
        }
        let (CardAt::Final(card) | CardAt::Copy(card)) = card_at else { unreachable!("the record names the card's memory") };
        match self.copy_for(ready, key, view, shown, card) {
            Some(shadow) => self.buffers.set(place, shadow, is_uav),
            None => self.buffers.clear(place),
        }
    }

    /// Transition: `write::put` committing a memory, null, or sampler record via `replace`.
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_put_replace(&self, busy: &PlaceBusy<'_>, pending: PendingBuffer) -> Option<Arc<Shadow>> {
        match pending {
            PendingBuffer::Outside => None,
            PendingBuffer::Clear => self.buffers.clear(busy.place()),
            PendingBuffer::Set(shadow, is_uav) => self.buffers.set(busy.place(), shadow, is_uav),
        }
    }

    /// Transition: `write::put` overwriting `busy` with an image or ray structure via `link`.
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_put_linked(&self, busy: &PlaceBusy<'_>) -> Option<Arc<Shadow>> {
        self.buffers.clear(busy.place())
    }

    /// Transition: `write::emptied` (`console_record` or `cpu_heap_ended`) clearing `busy`.
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_emptied(&self, busy: &PlaceBusy<'_>) -> Option<Arc<Shadow>> {
        self.buffers.clear(busy.place())
    }

    /// Transition: `write::copy` overwriting `target` with a linked image or ray structure via `link_copy`.
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_copy_linked(&self, target: &PlaceBusy<'_>) -> Option<Arc<Shadow>> {
        self.buffers.clear(target.place())
    }

    /// Transition: `write::copy` re-resolve branch when the source view has ended (`view_behind == None`).
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_copy_ended(&self, target: &PlaceBusy<'_>) -> Option<Arc<Shadow>> {
        self.buffers.clear(target.place())
    }

    /// Transition: `write::copy` fast path propagating a buffer copy or clearing `target` when source has none.
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_copy_fast(&self, source: Option<&PlaceBusy<'_>>, target: &PlaceBusy<'_>, counted: Written, record: &Words, ready: Option<&Ready>) -> Option<Arc<Shadow>> {
        let to = target.place();
        if to >= self.places.sent() {
            return None;
        }
        let (Some(src), Written::Buffer(1..)) = (source, counted) else {
            return self.buffers.clear(to);
        };
        if src.place() < self.places.sent() {
            return self.buffers.copy_in_view_heap(src.place(), to);
        }
        // Source lies outside the view heap (`>= sent`), so resolve its view directly for the target.
        let Some((key, behind)) = key_in(record).and_then(|key| Some((key, view_behind(key)?))) else {
            return self.buffers.clear(to);
        };
        let Shows::Memory(shown) = behind.shows else {
            return self.buffers.clear(to);
        };
        let is_uav = is_uav_view(&behind.view);
        let card_addr = u64::from(record[WORD_ADDRESS + 1]) << 32 | u64::from(record[WORD_ADDRESS]);
        if !is_uav && matches!(self.outside.card_of(shown.at, shown.size), CardAt::Final(c) if c == card_addr) {
            return self.buffers.clear(to);
        }
        match self.copy_for(ready, key, &behind.view, shown, card_addr) {
            Some(shadow) => self.buffers.set(to, shadow, is_uav),
            None => self.buffers.clear(to),
        }
    }

    /// Transition: `write::freed` holding `busy` for live lists; copy stays until `given_back` or overwrite.
    pub(in crate::descriptor::cardrec) fn on_freed(&self, busy: &PlaceBusy<'_>) {
        self.buffers.wait(busy.place());
    }

    /// Transition: `write::given_back` releasing a held place back to the title's pool.
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_given_back(&self, busy: &PlaceBusy<'_>) -> Option<Arc<Shadow>> {
        self.buffers.clear(busy.place())
    }

    /// Transition: `write::ended` nulling `busy` immediately when `!picked_later` (e.g. `HeapName::Pieces`).
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_ended_null(&self, busy: &PlaceBusy<'_>) -> Option<Arc<Shadow>> {
        self.buffers.clear(busy.place())
    }

    /// Transition: `later::keep_for_picks` holding `busy` for live lists; copy stays until `picks_over` or overwrite.
    pub(in crate::descriptor::cardrec) fn on_keep_for_picks(&self, busy: &PlaceBusy<'_>) {
        let _ = busy;
    }

    /// Transition: `later::picks_over` nulling `busy` once its view has ended and live lists are done.
    #[must_use]
    pub(in crate::descriptor::cardrec) fn on_picks_over_null(&self, busy: &PlaceBusy<'_>) -> Option<Arc<Shadow>> {
        self.buffers.clear(busy.place())
    }
}
