//! Structures whose build or copy never ran.
//!
//! A structure counts as built once its build is recorded: later recordings trace it, name it among a top level's instances, update it and copy it. A list that is then refused at its submission leaves the memory as it was, and that may be nothing at all: the card faults on it.
//!
//! So each list notes what it builds and reads ([`OnList`]), and each structure's memory what the lists sent so far leave in it ([`Memory`]):
//! - **An older pose stays.** A bottom level names no other memory. If a build of the same geometry ran there before, that one is traced and updated on, as if the title had not moved it this frame.
//! - **Else it is lost**, and so is a top level always: the one of a frame before names bottom levels that may be gone. It leaves the table ([`never_ran`]), with all that was recorded from it by an update or a copy: views of a top level show the empty one, and a top level recorded from now on leaves out a bottom level.
//! - **A list recorded before that** and tracing, updating or copying a lost structure is refused at its submission ([`refuse_lost`]). One that only may name it among its instances runs with its row of the instances' table emptied, which leaves the instance out: one refusal does not lead to the next.
//! - **Built again.** The title never builds a still bottom level twice. Its description is kept ([`Recipe`]), and the next batches with a top level build it first ([`again`]) until one could. One whose geometry the title has let go since stays out (counted). A moving one comes back with the title's next update of it, which becomes a full build. Both go into memory of the layer's as a prebuilt one: the title's room may be a compacted size.
//! - **Let go unsent.** A list the title drops or records anew changed nothing: its structures leave the table, and what stood there before and is what the memory has stands again ([`let_go`]).
//! - **Compacted sizes** the card never wrote read as the full size: a copy of so many bytes always fits.

use std::sync::atomic::{AtomicBool, AtomicUsize};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::*;
use crate::host::RecordFault;

const fn counter(name: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Fault, "gpu.rt", name)
}
static LOST: FaultCounter = counter("structures_lost").what("structures whose build or copy never ran, as their list was refused");
static REFUSED: FaultCounter = counter("lists_with_lost_structures").what("lists refused as they read a structure whose build never ran");
static KEPT: FaultCounter = counter("structures_kept_older").what("bottom levels whose build never ran and whose memory has an older one of the same geometry: shown as they were then");
static ROWS: FaultCounter = counter("instance_rows_emptied").what("bottom levels taken out of the instances' table of a list recorded before they were lost");
static AGAIN: FaultCounter = counter("structures_built_again").what("lost bottom levels that the layer built again");
static LEFT_OUT: FaultCounter = counter("structures_left_out").what("lost bottom levels the layer cannot build again: they stay out until the title builds or updates them");

/// The lost ones there are now: with none, a submission asks for none.
static LOST_NOW: AtomicUsize = AtomicUsize::new(0);

/// The last build that ran in a structure's memory, once the lists sent so far have.
struct Ran {
    last: std::sync::Weak<Structure>,
    flags: u32,
    sigs: Option<Arc<[BlasGeomSig]>>,
}

#[derive(Default)]
pub(super) struct Memory {
    ran: Mutex<Option<Ran>>,
    lost: Lost,
    /// Of a top level.
    pub(super) builds: picks::Builds,
}

/// How far the build or copy that makes a structure came.
#[derive(Default)]
pub(super) struct Life {
    /// Its list was sent or refused.
    done: AtomicBool,
    /// Its list was let go unsent: it never comes.
    never: Lost,
    /// The layer's own build, which the title does not know of.
    layers: bool,
    /// What stood where it was put, until it is sent.
    over: Mutex<Option<Arc<Structure>>>,
}

impl Life {
    /// Of a build [`again`] gave.
    pub(super) fn of_layer(layers: bool) -> Self {
        Self { layers, ..Self::default() }
    }

    /// Of the same build, told anew.
    pub(super) fn same(&self) -> Self {
        Self::of_layer(self.layers)
    }

    fn over(&self) -> std::sync::MutexGuard<'_, Option<Arc<Structure>>> {
        self.over.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn waits(&self) -> bool {
        !self.done.load(Ordering::Acquire) && !self.never.is()
    }

    /// Its list was sent or refused; what it stood over is held by that list, but not what a list let go stood over.
    fn is_done(&self) {
        self.done.store(true, Ordering::Release);
        let over = self.over().take();
        if let Some(over) = over.filter(|over| over.life.never.is()) {
            crate::frame::retire(over);
        }
    }
}

impl Memory {
    fn ran(&self) -> std::sync::MutexGuard<'_, Option<Ran>> {
        self.ran.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn built(&self, s: &Arc<Structure>) {
        *self.ran() = Some(Ran { last: Arc::downgrade(s), flags: s.flags, sigs: s.blas_sigs.clone() });
        self.lost.set(false);
    }

    /// Whether the build of `s` itself is what is here.
    fn has(&self, s: &Arc<Structure>) -> bool {
        !self.lost.is() && self.ran().as_ref().is_some_and(|ran| std::ptr::eq(ran.last.as_ptr(), Arc::as_ptr(s)))
    }

    /// Whether nothing that may be traced is here for one who recorded `s`.
    fn is_empty(&self, s: &Arc<Structure>) -> bool {
        self.lost.is() || s.life.never.is() && self.ran().is_none()
    }

    /// Whether one who recorded `s` may not read what is here: also if the build of `s` never comes, and what is here has another geometry, or is a top level whose bottom levels nobody holds.
    fn refuses(&self, s: &Arc<Structure>) -> bool {
        let held = || s.top && self.ran().as_ref().is_some_and(|ran| ran.last.strong_count() != 0);
        self.is_empty(s) || s.life.never.is() && !self.has_older(s) && !held()
    }

    /// Whether a build of the geometry of `s` ran here that may be traced, updated and copied in its place.
    fn has_older(&self, s: &Structure) -> bool {
        self.ran().as_ref().is_some_and(|ran| !s.top && s.blas_sigs.is_some() && ran.sigs == s.blas_sigs && (ran.flags ^ s.flags) & !PERFORM_UPDATE == 0)
    }

    pub(super) fn is_lost(&self) -> bool {
        self.lost.is()
    }
}

/// What an update or a copy was recorded from: the structure, and its memory, where a later build may be.
#[derive(Clone)]
pub(super) struct Source {
    structure: std::sync::Weak<Structure>,
    memory: std::sync::Weak<AccelOwned>,
}

impl Source {
    pub(super) fn of(s: &Arc<Structure>) -> Self {
        Self { structure: Arc::downgrade(s), memory: Arc::downgrade(&s.owned) }
    }
}

/// Whether nobody may read what a structure's memory has.
#[derive(Default)]
struct Lost(AtomicBool);

impl Lost {
    fn set(&self, lost: bool) {
        if self.0.swap(lost, Ordering::AcqRel) != lost {
            if lost { LOST_NOW.fetch_add(1, Ordering::AcqRel) } else { LOST_NOW.fetch_sub(1, Ordering::AcqRel) };
        }
    }

    fn is(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl Drop for Lost {
    fn drop(&mut self) {
        self.set(false);
    }
}

/// What it takes to build a bottom level again: its full build's description, with the pieces its geometry lies in.
pub(super) struct Recipe {
    pub(super) flags: u32,
    pub(super) count: u32,
    pub(super) sizing: AccelStructInputs,
    pub(super) descs: Vec<Described>,
    /// Each address the build reads, and the piece it is in.
    from: Vec<(u64, u64)>,
}

impl Recipe {
    /// None if it reads anything but pieces, whose bytes stay as long as they live: what moves the title builds again itself.
    pub(super) fn of(flags: u32, count: u32, sizing: &AccelStructInputs, descs: &[Described]) -> Option<Arc<Self>> {
        let reads = descs.iter().flat_map(|d| [d.vb, d.ib, d.transform]).filter(|&at| at != 0);
        let from = reads.map(|at| Some((at, crate::pieces::live_at(at)?))).collect::<Option<Vec<_>>>()?;
        Some(Arc::new(Self { flags, count, sizing: sizing.clone(), descs: descs.to_vec(), from }))
    }

    fn holds(&self) -> bool {
        self.from.iter().all(|&(at, piece)| crate::pieces::live_at(at) == Some(piece))
    }
}

/// What a list does with structures.
pub(crate) enum Use {
    /// Its build or copy writes this one, for title address `dest`; `size` is where the card writes its compacted size.
    Writes { dest: u64, structure: Written, size: Option<Slot> },
    /// It traces, updates or copies it.
    Reads(Written),
    /// A top level it builds may name any of these.
    Names(Named),
    /// It gives the title a compacted size, at `to`.
    Size { to: usize, from: Slot },
}

/// Opaque outside: a structure, the bottom levels of a table, a compacted size's place.
pub(crate) struct Written(Arc<Structure>);
pub(crate) struct Named(Arc<BlasTable>);
pub(crate) struct Slot(Arc<PostBuild>, u32);

impl Use {
    pub(super) fn reads(s: &Arc<Structure>) -> Self {
        Self::Reads(Written(s.clone()))
    }

    pub(super) fn names(table: &Arc<BlasTable>) -> Self {
        Self::Names(Named(table.clone()))
    }

    pub(super) fn writes(dest: u64, s: &Arc<Structure>, size: Option<&(Arc<PostBuild>, u32)>) -> Self {
        Self::Writes { dest, structure: Written(s.clone()), size: size.map(|(post, slot)| Slot(post.clone(), *slot)) }
    }

    /// A [`Self::writes`] where `stood` stood.
    pub(super) fn over(self, stood: Option<&Arc<Structure>>) -> Self {
        if let Self::Writes { structure: Written(s), .. } = &self {
            if let Some(stood) = stood {
                picks::recorded_over(s, stood);
            }
            *s.life.over() = stood.cloned();
        }
        self
    }

    pub(super) fn size(to: usize, post: &Arc<PostBuild>, slot: u32) -> Self {
        Self::Size { to, from: Slot(post.clone(), slot) }
    }
}

impl Slot {
    fn at(&self) -> *mut u64 {
        // SAFETY: one of its buffer's slots.
        unsafe { self.0.data.add(self.1 as usize).cast_mut() }
    }

    /// `size` where the card wrote none.
    fn fill(&self, size: u64) {
        // SAFETY: mapped memory; the card writes it no more, as the build that would never ran.
        unsafe {
            if self.at().read_volatile() == 0 {
                self.at().write_volatile(size);
            }
        }
    }
}

/// A list's uses, in the order it records them, whether it was sent, and how many it had when its shaders first picked a structure from the view heap ([`picks`]).
#[derive(Default)]
pub(crate) struct OnList {
    uses: Vec<Use>,
    sent: bool,
    first_pick: Option<usize>,
}

impl OnList {
    pub(crate) fn note(&mut self, used: Use) {
        self.uses.push(used);
    }

    pub(crate) fn note_pick(&mut self) {
        self.first_pick.get_or_insert(self.uses.len());
    }

    pub(crate) fn first_pick(&self) -> Option<usize> {
        self.first_pick
    }

    pub(crate) fn clear(&mut self) {
        self.uses.clear();
        self.sent = false;
        self.first_pick = None;
    }

    /// Whether it reads a lost structure that none of `written`, the memory built before it in its batch, makes whole; its own go in there. The rows of those it only may name are emptied.
    fn reads_lost(&self, written: &mut BTreeSet<usize>) -> bool {
        let is_written = |s: &Arc<Structure>, written: &BTreeSet<usize>| written.contains(&(Arc::as_ptr(&s.owned) as usize));
        let gone = |s: &Arc<Structure>, written: &BTreeSet<usize>| s.owned.memory.is_empty(s) && !is_written(s, written);
        for used in &self.uses {
            match used {
                Use::Writes { structure, .. } => {
                    written.insert(Arc::as_ptr(&structure.0.owned) as usize);
                }
                Use::Reads(s) if s.0.owned.memory.refuses(&s.0) && !is_written(&s.0, written) => return true,
                Use::Names(table) => {
                    for (row, _) in table.0.holds.iter().enumerate().filter(|(_, s)| gone(s, written)) {
                        table.0.leave_out(row);
                        ROWS.hit();
                    }
                }
                Use::Reads(_) | Use::Size { .. } => {}
            }
        }
        false
    }
}

/// Before `lists` are sent, in this order: refuses each that reads a lost structure ([`OnList::reads_lost`]).
pub(crate) fn refuse_lost(lists: &[&HostList]) {
    if LOST_NOW.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut written = BTreeSet::new();
    for list in lists {
        if list.structures(|on| on.reads_lost(&mut written)) {
            list.fail(RecordFault::StructureLost);
            let refused = REFUSED.hit();
            if should_warn_pow2(refused) {
                tracing::error!(list = list.id(), refused, "host ray tracing: a list reads a structure whose build never ran, as its own list was refused; this one is refused too (counted; said at each count that doubles)");
            }
        }
    }
}

/// `lists` go to the card: their builds are what the memory has.
pub(crate) fn sent(lists: &[&HostList]) {
    let batch = picks::next_batch();
    for (n, list) in lists.iter().enumerate() {
        list.structures(|on| {
            on.sent = true;
            for (step, used) in on.uses.iter().enumerate() {
                if let Use::Writes { structure: Written(s), .. } = used {
                    s.owned.memory.built(s);
                    s.owned.memory.builds.sent(s, picks::At { batch, list: n, step });
                    s.life.is_done();
                }
            }
        });
    }
}

/// The structures of `lost` leave the table, and so do those that stand and were recorded from one, whose lists will be refused. A later full build in the same memory stays. With `sent` false their memory is as it was, and what was recorded from another structure there stays too.
fn ends(lost: &[Arc<Structure>], sent: bool) {
    let gone = {
        let map = MAP.lock().unwrap_or_else(|e| e.into_inner());
        let mut made_from: BTreeMap<usize, Vec<(u64, &Arc<Structure>)>> = BTreeMap::new();
        let ended: BTreeSet<usize> = lost.iter().map(|s| Arc::as_ptr(s) as usize).collect();
        let mut goes: Vec<(u64, Arc<Structure>)> = Vec::new();
        for (&dest, x) in map.iter() {
            if ended.contains(&(Arc::as_ptr(x) as usize)) {
                goes.push((dest, x.clone()));
            } else if let Some(from) = &x.made_from {
                let from = if sent { from.memory.as_ptr() as usize } else { from.structure.as_ptr() as usize };
                made_from.entry(from).or_default().push((dest, x));
            }
        }
        let key = |s: &Arc<Structure>| if sent { Arc::as_ptr(&s.owned) as usize } else { Arc::as_ptr(s) as usize };
        let mut sources: Vec<usize> = lost.iter().map(key).collect();
        while let Some(source) = sources.pop() {
            for (dest, x) in made_from.remove(&source).unwrap_or_default() {
                if key(x) == source || !x.owned.memory.has_older(x) {
                    goes.push((dest, x.clone()));
                    sources.push(key(x));
                }
            }
        }
        goes
    };
    let removed = BlasStoreRef::global().remove_these(&gone);
    for (dest, x) in &removed {
        if x.top {
            remake_shown(*dest);
        } else {
            wanted(*dest, x.recipe.clone());
        }
    }
    // The card may still trace what was there before.
    crate::frame::retire((gone, removed));
}

/// `list` will not run: what it would have built is lost where no older build of it ran, and the compacted sizes it would have given the title are written now.
pub(crate) fn never_ran(list: &HostList) {
    // Whether it picks stays: the title may send it again as it is.
    let (uses, sent) = list.structures(|on| (std::mem::take(&mut on.uses), std::mem::take(&mut on.sent)));
    let mut lost: Vec<Arc<Structure>> = Vec::new();
    let mut first = 0;
    for used in uses {
        match used {
            Use::Writes { dest, structure: Written(s), size } => {
                s.life.is_done();
                if let Some(slot) = size {
                    slot.fill(s.size);
                }
                if sent {
                    // It was to run, and what was there before is not known any more.
                    *s.owned.memory.ran() = None;
                    s.owned.memory.builds.unknown();
                }
                if s.owned.memory.has_older(&s) {
                    // Also where another geometry was refused there in between.
                    s.owned.memory.lost.set(false);
                    KEPT.hit();
                    continue;
                }
                s.owned.memory.lost.set(true);
                first = if first == 0 { dest } else { first };
                lost.push(s);
            }
            Use::Size { to, from } => {
                let whole = || {
                    let standing = MAP.lock().unwrap_or_else(|e| e.into_inner());
                    let built = |s: &&Arc<Structure>| s.post.as_ref().is_some_and(|(post, slot)| Arc::ptr_eq(post, &from.0) && *slot == from.1);
                    standing.values().find(built).map(|s| s.size)
                };
                // SAFETY: as `Slot::fill`.
                let size = Some(unsafe { from.at().read_volatile() }).filter(|&n| n != 0).or_else(whole);
                if let Some(size) = size {
                    crate::queue::Written::Value(size).write(to as *mut u8, 8);
                }
            }
            Use::Reads(_) | Use::Names(_) => {}
        }
    }
    if !lost.is_empty() {
        ends(&lost, true);
        let tops = lost.iter().filter(|s| s.top).count() as u64;
        let bottoms = lost.len() as u64 - tops;
        crate::frame::retire(lost);
        let before = LOST.get();
        LOST.add(bottoms + tops);
        if crosses_power_of_two(before, before + bottoms + tops) {
            tracing::error!(list = list.id(), bottoms, tops, first = format_args!("{first:#x}"), lost = before + bottoms + tops, "host ray tracing: a list that builds structures was refused; they count as not built (counted; said at each count that doubles)");
        }
    }
}

/// Structures of lists never sent: no fault.
static LET_GO: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.rt", "structures_let_go").what("structures whose list the title recorded anew or let go without sending it");

/// What stands in place of `s`, which never comes: what it was put over if that is what the memory has or its list still waits, else, over others that never come, what they were put over, else what the memory has.
fn before(s: &Arc<Structure>) -> Option<Arc<Structure>> {
    let mut over = s.life.over().clone();
    while let Some(x) = over {
        if x.life.waits() || x.owned.memory.has(&x) {
            return Some(x);
        }
        over = x.life.over().clone().filter(|_| x.life.never.is());
    }
    let memory = &s.owned.memory;
    let last = memory.ran().as_ref().and_then(|ran| ran.last.upgrade());
    last.filter(|last| last.top == s.top && memory.has(last)).or_else(|| memory.has_older(s).then(|| s.clone()))
}

/// `list` goes away or is recorded anew. If it was never sent, it changed nothing: where one of its structures stands, the one before stands again ([`before`]). Nothing is written to the title, and no memory is marked: only who recorded a read of one of these may be refused.
pub(crate) fn let_go(list: &HostList) {
    if list.structures(|on| on.sent || on.uses.is_empty()) {
        return;
    }
    let mut gone = Vec::new();
    for used in list.structures(std::mem::take).uses {
        let Use::Writes { dest, structure: Written(s), size } = used else { continue };
        LET_GO.hit();
        s.life.never.set(true);
        if let Some(slot) = size {
            slot.fill(s.size);
        }
        gone.push((dest, s));
    }
    let store = BlasStoreRef::global();
    let mut remade = BTreeSet::new();
    let mut again = Vec::new();
    for (dest, s) in &gone {
        let mut s = s.clone();
        loop {
            let back = before(&s);
            if !store.stands_again(*dest, &s, back.clone()) {
                break;
            }
            if s.top || back.as_ref().is_some_and(|back| back.top) {
                remade.insert(*dest);
            }
            // The title does not know of the layer's.
            if s.life.layers && back.is_none() {
                again.push((*dest, s.recipe.clone()));
            }
            // Its list may have been let go on another thread since it was looked at.
            match back.filter(|back| back.life.never.is() && !Arc::ptr_eq(back, &s)) {
                Some(back) => s = back,
                None => break,
            }
        }
    }
    remade.into_iter().for_each(remake_shown);
    again.into_iter().for_each(|(dest, recipe)| wanted(dest, recipe));
    let never: Vec<Arc<Structure>> = gone.iter().filter(|(_, s)| !s.owned.memory.has_older(s)).map(|(_, s)| s.clone()).collect();
    if !never.is_empty() {
        ends(&never, false);
    }
    // The card may still trace what was there before.
    crate::frame::retire((gone, never));
}

fn stands_at(dest: u64) -> bool {
    MAP.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&dest)
}

/// Lost bottom levels to build again, by title address.
static WANTED: Mutex<BTreeMap<u64, Arc<Wanted>>> = Mutex::new(BTreeMap::new());
static WANTED_NOW: AtomicUsize = AtomicUsize::new(0);

struct Wanted {
    recipe: Arc<Recipe>,
    /// The title let go of its memory.
    let_go: AtomicBool,
}

fn wanted_now() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Wanted>>> {
    WANTED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bottom level at `dest` is to be built again, if it can.
fn wanted(dest: u64, recipe: Option<Arc<Recipe>>) {
    let Some(recipe) = recipe else {
        left_out(dest);
        return;
    };
    let mut wanted = wanted_now();
    wanted.insert(dest, Arc::new(Wanted { recipe, let_go: AtomicBool::new(false) }));
    WANTED_NOW.store(wanted.len(), Ordering::Release);
}

fn left_out(dest: u64) {
    let n = LEFT_OUT.hit();
    if should_warn_pow2(n) {
        tracing::warn!(dest = format_args!("{dest:#x}"), n, "host ray tracing: a lost bottom level cannot be built again by the layer; it is out until the title builds or updates it (counted; said at each count that doubles)");
    }
}

/// A copy of the lost structure at `source` to `dest` is asked for: `dest` is built in its place. False if `source` is not one that waits.
pub(super) fn copy_wanted(dest: u64, source: u64) -> bool {
    if WANTED_NOW.load(Ordering::Acquire) == 0 {
        return false;
    }
    let recipe = wanted_now().get(&source).map(|w| w.recipe.clone());
    let found = recipe.is_some();
    if found {
        wanted(dest, recipe);
    }
    found
}

/// The title let go of `[start, end)`: nothing is built there again.
pub(super) fn unwanted(start: u64, end: u64) {
    if WANTED_NOW.load(Ordering::Acquire) != 0 {
        let mut wanted = wanted_now();
        wanted.retain(|&dest, one| {
            let stays = dest < start || dest >= end;
            if !stays {
                one.let_go.store(true, Ordering::Release);
            }
            stays
        });
        WANTED_NOW.store(wanted.len(), Ordering::Release);
    }
}

/// The one at `dest` is not wanted any more, for a reason of the layer's.
fn settled(dest: u64) {
    let mut wanted = wanted_now();
    wanted.remove(&dest);
    WANTED_NOW.store(wanted.len(), Ordering::Release);
}

/// After a batch in which one could not be built, the frame the next try is for.
static TRY_AT: AtomicU64 = AtomicU64::new(0);
const TRY_EVERY: u64 = 30;

/// The builds [`again`] gave, by title address.
pub(super) struct Asked(Vec<(u64, Arc<Wanted>)>);

/// The builds to record ahead of `raw`, a batch of the title's: those wanted, if it has a top level that may name them. They stay wanted until [`built_again`].
pub(super) fn again(raw: &[BatchEntry]) -> (Vec<BatchEntry>, Asked) {
    let asked = to_build(raw);
    (asked.iter().map(|(dest, one)| BatchEntry::Again { dest: *dest, recipe: one.recipe.clone() }).collect(), Asked(asked))
}

/// It goes into memory nothing ran in, and the title does not know that a list builds it: until that is sent, one sent before that names it leaves it out. Before it stands in the table.
pub(super) fn not_sent_yet(owned: &AccelOwned) {
    if owned.memory.ran().is_none() {
        owned.memory.lost.set(true);
    }
}

fn to_build(raw: &[BatchEntry]) -> Vec<(u64, Arc<Wanted>)> {
    let has_top = || raw.iter().any(|entry| matches!(entry, BatchEntry::Build { h, .. } if h.top));
    if WANTED_NOW.load(Ordering::Acquire) == 0 || crate::frame::current() < TRY_AT.load(Ordering::Relaxed) || !has_top() {
        return Vec::new();
    }
    let all: Vec<(u64, Arc<Wanted>)> = wanted_now().iter().map(|(&dest, one)| (dest, one.clone())).collect();
    let mut builds = Vec::new();
    for (dest, one) in all {
        // The title builds it in this batch.
        if raw.iter().any(|entry| entry.dest() == dest) {
            continue;
        }
        let stands = stands_at(dest);
        if stands || !one.recipe.holds() {
            settled(dest);
            if !stands {
                left_out(dest);
            }
            continue;
        }
        builds.push((dest, one));
    }
    builds
}

/// The batch with the builds of [`again`] is recorded: those that were refused stay wanted, and the next try waits. One whose memory the title let go meanwhile ends.
pub(super) fn built_again(asked: &Asked) {
    for &(dest, ref one) in &asked.0 {
        let stands = MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&dest).cloned();
        let Some(s) = stands else {
            TRY_AT.store(crate::frame::current() + TRY_EVERY, Ordering::Relaxed);
            continue;
        };
        if one.let_go.load(Ordering::Acquire) && s.life.layers {
            crate::frame::retire(BlasStoreRef::global().remove_these(&[(dest, s)]));
        } else {
            settled(dest);
            AGAIN.hit();
        }
    }
}

#[cfg(test)]
#[path = "unrun_tests.rs"]
mod tests;
