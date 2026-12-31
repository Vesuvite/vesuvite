//! Placed ReBAR arenas (`VSV_PLACED_ARENAS=1`, `crate::perf_flags::placed_arenas`): a write-only buffer object of the write-combined heap whose whole 64 KiB blocks its allocation holds alone gets, at its first use, a copy in card memory the CPU maps, filled from title memory and then mapped over it in place, so the title writes where the card reads and nothing goes up; it is registered `Placed` in `crate::titlepages`, and taken out of title memory, its range kept reserved, when a write lock opens while a list that used it may still run, the object leaves its class, or its memory is released or handed out again (its bytes put back in plain title memory first while the object lives).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use vesuvite_gpu_abi::BufferId;

use crate::bufobj::Object;
use crate::frame::Reached;
use crate::reclaim::{EpochTicket, ReclaimEpoch, Reclaimed};
use crate::titlepages::{Held, Registry, RunId};

/// What an arena covers whole: the console's page, `crate::titlepages`'s granule for a placed run.
const BLOCK: usize = 0x1_0000;

/// The card side of an arena: the host backend in the game, a recorder in the tests.
pub(crate) trait Card: Send + Sync {
    /// An arena for title memory `[at, at + len)` holding `bytes` from its start: its buffer and GPU address.
    fn create(&self, at: usize, len: usize, bytes: &[u8]) -> Option<(BufferId, u64)>;
    /// Maps the arena over its title memory.
    fn place(&self, buffer: BufferId) -> bool;
    /// Takes it out of title memory, the range left reserved and inaccessible.
    fn unplace(&self, buffer: BufferId) -> bool;
    /// Lets it go, once nothing may read it.
    fn release(&self, buffer: BufferId);
}

struct Backend;

impl Card for Backend {
    fn create(&self, at: usize, len: usize, bytes: &[u8]) -> Option<(BufferId, u64)> {
        let backend = crate::backend::backend()?;
        let made = backend.create_placed_arena(at as *mut u8, len as u64, bytes).ok()?;
        backend.set_buffer_debug_name(made.buffer, &format!("buffer object {at:#x}+{len:#x}, placed arena"));
        Some((made.buffer, made.gpu_va))
    }

    fn place(&self, buffer: BufferId) -> bool {
        crate::backend::backend().is_some_and(|b| b.place_arena(buffer).is_ok())
    }

    fn unplace(&self, buffer: BufferId) -> bool {
        crate::backend::backend().is_some_and(|b| b.unplace_arena(buffer))
    }

    fn release(&self, buffer: BufferId) {
        if let Some(backend) = crate::backend::backend() {
            backend.release_placed_arena(buffer);
        }
    }
}

/// Since the start: arenas made, placed, made and not placed (the object changed since the fill, or its pages had an owner), taken out for a write lock opened over a list that may still run, for a leave of the class, at the object's release, at its memory's reuse, unmappings that failed, and closes of a write lock with nothing to send.
const MADE: usize = 0;
const PLACED: usize = 1;
const NOT_PLACED: usize = 2;
const IN_FLIGHT: usize = 3;
const LEFT: usize = 4;
const RELEASED: usize = 5;
const REUSED: usize = 6;
const FAILED: usize = 7;
const CLOSES: usize = 8;
const N: usize = 9;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// Arenas alive and their bytes; of them placed over title memory now and their bytes.
static NOW: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn count(what: usize) {
    EVER[what].fetch_add(1, Relaxed);
}

/// The placed arenas by their title address, for the heap's frees and allocations ([`reused`]).
static PLACED_AT: Mutex<BTreeMap<usize, Weak<Arena>>> = Mutex::new(BTreeMap::new());

fn placed_at() -> MutexGuard<'static, BTreeMap<usize, Weak<Arena>>> {
    PLACED_AT.lock().unwrap_or_else(|e| e.into_inner())
}

/// How an arena leaves title memory ([`Arena::take_out`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Out {
    /// The object lives: its bytes are read first and written into plain title memory made again under them.
    Keep,
    /// Its bytes are dead (a release) but the allocation still is: plain title memory, empty.
    Commit,
    /// The range is given up or handed out again: left reserved and inaccessible.
    Reserve,
}

#[derive(Default)]
struct State {
    placed: bool,
    run: Option<RunId>,
    /// Taken out, or its placing failed: never placed again.
    done: bool,
    /// The object left its class while a write lock on it was open: taken out at the lock's close.
    out_at_close: bool,
}

/// Where an arena's run is registered and retired: the process's registry behind the host-wide epoch, or a test's own.
#[derive(Clone, Copy)]
struct Pages {
    registry: &'static Registry,
    epoch: &'static ReclaimEpoch<Reclaimed>,
}

impl Pages {
    fn process() -> Pages {
        Pages { registry: crate::titlepages::registry(), epoch: &crate::reclaim::HOST }
    }

    fn retire(self, run: RunId) {
        self.registry.retire(self.epoch, crate::frame::submitted(), run);
    }
}

/// A buffer object's copy in card memory the CPU maps, over its title memory once placed ([`Arena::place`]).
pub(crate) struct Arena {
    card: Arc<dyn Card>,
    pages: Pages,
    pub(crate) buffer: BufferId,
    pub(crate) gpu: u64,
    start: usize,
    len: usize,
    /// The object's events when its bytes were read into the arena ([`Object::events`]).
    filled_at: u64,
    state: Mutex<State>,
    /// A ticket taken at the latest first hold of a list (`HostList::hold_copy`): reached, no list that used the arena may run.
    last_use: Mutex<Option<EpochTicket>>,
}

/// The arena's hold on its `crate::titlepages` run: released after the run's ticket, which takes the arena out and recommits if it is still placed.
struct Keep(Arc<Arena>);

impl Drop for Keep {
    fn drop(&mut self) {
        if self.0.take_out(Out::Keep) {
            count(REUSED);
        }
    }
}

/// An arena's buffer on its way out, behind the host's retire.
struct Release {
    card: Arc<dyn Card>,
    buffer: BufferId,
}

impl Drop for Release {
    fn drop(&mut self) {
        self.card.release(self.buffer);
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        let still_placed = if self.state.get_mut().unwrap_or_else(|e| e.into_inner()).placed {
            !self.take_out(Out::Keep)
        } else {
            false
        };
        NOW[0].fetch_sub(1, Relaxed);
        NOW[1].fetch_sub(self.len as u64, Relaxed);
        crate::hostmem::sub(crate::hostmem::Pool::Copies as usize, crate::hostmem::Place::Card as usize, self.len as u64);
        if still_placed {
            self.unlist();
            NOW[2].fetch_sub(1, Relaxed);
            NOW[3].fetch_sub(self.len as u64, Relaxed);
        } else {
            crate::host::retire(Release { card: self.card.clone(), buffer: self.buffer });
        }
    }
}

impl Arena {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the arena is over its title memory now.
    pub(crate) fn placed(&self) -> bool {
        self.state().placed
    }

    /// Whether `object` is as its bytes were when they were read into the arena: no write lock open, no event since.
    pub(crate) fn fresh(&self, object: &Object) -> bool {
        !object.lock_open() && object.events() == self.filled_at
    }

    /// A list holds the arena for the first time in its recording.
    pub(crate) fn used(&self) {
        self.used_at(crate::frame::ticket());
    }

    fn used_at(&self, ticket: EpochTicket) {
        *self.last_use.lock().unwrap_or_else(|e| e.into_inner()) = Some(ticket);
    }

    /// Whether a list that used the arena may still run, by `reached`.
    fn in_flight(&self, reached: &Reached) -> bool {
        self.last_use.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| !reached.covers(&t))
    }

    /// Maps the arena over `object`'s title memory, registered `Placed`: false, the arena then a copy as any other, where a write of the title's may have come since the fill, the object left its class or was released, its memory is no longer one live allocation of the heap's, or the pages have an owner (the caller sends the object's bytes up), or the mapping failed.
    pub(crate) fn place(self: &Arc<Self>, object: &Object) -> bool {
        // A release marks the object gone before it takes this slot (`placed::released`): checked under it, a release either came first or waits for the placement and takes it out.
        let mut slot = object.placement();
        let mut s = self.state();
        if object.gone() || !self.fresh(object) || !object.in_class() || s.placed || s.done {
            drop(s);
            count(NOT_PLACED);
            return false;
        }
        let run = match self.pages.registry.register(self.start, self.start + self.len, Held::Placed, Box::new(Keep(self.clone()))) {
            Ok(run) => run,
            Err((_, keep)) => {
                s.done = true;
                drop((s, slot));
                drop(keep);
                count(NOT_PLACED);
                return false;
            }
        };
        // Listed before the heap is asked: a free after the check below finds the arena here, and its reuse waits for this placement and takes it out.
        placed_at().insert(self.start, Arc::downgrade(self));
        let freed = crate::wcdemand::in_span(self.start, self.len) && !crate::wcdemand::exclusive(self.start, self.len);
        if freed || !self.card.place(self.buffer) {
            s.done = true;
            self.unlist();
            drop((s, slot));
            self.pages.retire(run);
            count(NOT_PLACED);
            return false;
        }
        s.placed = true;
        s.run = Some(run);
        *slot = Some(Arc::downgrade(self));
        // No read of these bytes in place is guarded against: the title reads none, and the layer reads a placed object's nowhere.
        crate::watch::remapped_guards(self.start, self.len);
        count(PLACED);
        NOW[2].fetch_add(1, Relaxed);
        NOW[3].fetch_add(self.len as u64, Relaxed);
        true
    }

    /// Off the placed arenas by address, if it is the one listed at its start.
    fn unlist(&self) {
        let mut at = placed_at();
        if at.get(&self.start).is_some_and(|w| std::ptr::eq(w.as_ptr(), self)) {
            at.remove(&self.start);
        }
    }

    /// Takes the arena out of title memory as `how` says, its run retired; false if it was not over title memory or the unmapping failed (it then stays, the title's bytes in it). One transition under the arena's state: a reuse of the range ([`reused`]) waits for the bytes put back.
    fn take_out(&self, how: Out) -> bool {
        let mut state = self.state();
        if !state.placed {
            return false;
        }
        let bytes = (how == Out::Keep).then(|| {
            let mut bytes = vec![0u8; self.len];
            // SAFETY: the arena is mapped over `[start, start + len)` until the unmapping below.
            unsafe { std::ptr::copy_nonoverlapping(self.start as *const u8, bytes.as_mut_ptr(), self.len) };
            bytes
        });
        let unplace = || self.card.unplace(self.buffer);
        // SAFETY: the range is the object's allocation, reserved and inaccessible since the unmapping.
        let commit = || unsafe { crate::os::commit(self.start as *mut std::ffi::c_void, self.len) };
        let _release = (how != Out::Reserve).then(|| crate::titleread::begin_release(self.start, self.start.saturating_add(self.len)));
        let taken = match how {
            Out::Reserve => crate::wcdemand::decommit_placed(self.start, self.len, unplace).then_some(false),
            Out::Keep | Out::Commit => crate::wcdemand::replace_placed(self.start, self.len, unplace, commit),
        };
        let Some(committed) = taken else {
            count(FAILED);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::error!(at = format_args!("{:#x}", self.start), len = self.len, "placed arena: could not be taken out of title memory; it stays (said once; counted)");
            });
            return false;
        };
        #[cfg(all(test, target_os = "linux"))]
        tests::restoring(self.start);
        match bytes {
            // SAFETY: committed read-write just now, `len` bytes.
            Some(bytes) if committed => unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.start as *mut u8, self.len) },
            _ if how != Out::Reserve && !committed => tracing::error!(at = format_args!("{:#x}", self.start), len = self.len, "placed arena: title memory could not be made again under it"),
            _ => {}
        }
        drop(_release);
        state.placed = false;
        state.done = true;
        let run = state.run.take();
        self.unlist();
        NOW[2].fetch_sub(1, Relaxed);
        NOW[3].fetch_sub(self.len as u64, Relaxed);
        crate::watch::remapped_guards(self.start, self.len);
        drop(state);
        // Retired with the state and the map's pages let go: the run's release may run its frees' deferred give-backs on this thread.
        if let Some(run) = run {
            self.pages.retire(run);
        }
        true
    }
}

fn supported_on_os() -> bool {
    #[cfg(windows)]
    {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!("VSV_PLACED_ARENAS=1 is not yet supported on Windows; using copy path");
        });
        false
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// The arena for `object`'s first copy, filled with its bytes: `None` where arenas are off, the object may not have one ([`crate::wcheap::placeable`], the copy alone over its memory), the device cannot make one, the card's budget has no room, or making it failed. The object keeps the copy path then.
pub(crate) fn make(object: &Object) -> Option<Arc<Arena>> {
    if !crate::perf_flags::placed_arenas()
        || !supported_on_os()
        || !object.in_class()
        || !object.placeable()
        || object.lock_open()
        || !crate::wcheap::placeable(object.start, object.len)
        || !super::registry::alone(object)
        || crate::backend::backend().and_then(|b| b.placed_arena_alignment()).is_none_or(|a| a > BLOCK as u64)
        || !crate::cardmem::may_place_arena(object.len as u64)
    {
        return None;
    }
    make_with(Arc::new(Backend), Pages::process(), object, |bytes| crate::host::read_into(object.start as *const u8, bytes))
}

/// [`make`] past its checks: the object's events are read before its bytes, by `read`.
fn make_with(card: Arc<dyn Card>, pages: Pages, object: &Object, read: impl FnOnce(&mut [u8]) -> bool) -> Option<Arc<Arena>> {
    let filled_at = object.events();
    let mut bytes = vec![0u8; object.len];
    if !read(&mut bytes) {
        return None;
    }
    let (buffer, gpu) = card.create(object.start, object.len, &bytes)?;
    count(MADE);
    NOW[0].fetch_add(1, Relaxed);
    NOW[1].fetch_add(object.len as u64, Relaxed);
    crate::hostmem::add(crate::hostmem::Pool::Copies, crate::hostmem::Place::Card, object.len as u64);
    Some(Arc::new(Arena {
        card,
        pages,
        buffer,
        gpu,
        start: object.start,
        len: object.len,
        filled_at,
        state: Mutex::default(),
        last_use: Mutex::new(None),
    }))
}

fn arena_of(slot: &Option<Weak<Arena>>) -> Option<Arc<Arena>> {
    slot.as_ref().and_then(Weak::upgrade)
}

/// A write lock opened on `object` (the title has not its pointer yet): its arena is taken out, the bytes kept, if a list that used it may still run, so the title's writes never meet the card's reads.
pub(crate) fn lock_opened(object: &Object) {
    if crate::perf_flags::placed_arenas() {
        lock_opened_with(object, Reached::now);
    }
}

fn lock_opened_with(object: &Object, reached: impl FnOnce() -> Reached) {
    let slot = object.placement();
    let Some(arena) = arena_of(&slot) else { return };
    if arena.placed() && arena.in_flight(&reached()) && arena.take_out(Out::Keep) {
        count(IN_FLIGHT);
    }
}

/// A write lock on `object` is closing (the title's writes under it are done): an arena whose object left its class meanwhile is taken out once no lock is open.
pub(crate) fn lock_closing(object: &Object) {
    if crate::perf_flags::placed_arenas() {
        lock_closing_now(object);
    }
}

fn lock_closing_now(object: &Object) {
    if object.lock_open() {
        return;
    }
    let slot = object.placement();
    let Some(arena) = arena_of(&slot) else { return };
    let due = std::mem::take(&mut arena.state().out_at_close);
    if due && arena.take_out(Out::Keep) {
        count(LEFT);
    }
}

/// `object` left its class: its arena is taken out, the bytes kept, now, or at the close of the write lock open on it.
pub(crate) fn left(object: &Object) {
    if crate::perf_flags::placed_arenas() {
        left_now(object);
    }
}

fn left_now(object: &Object) {
    let slot = object.placement();
    let Some(arena) = arena_of(&slot) else { return };
    if object.lock_open() {
        arena.state().out_at_close = true;
    } else if arena.take_out(Out::Keep) {
        count(LEFT);
    }
}

/// `object` is released: its arena, if placed, is taken out and its allocation left plain title memory, empty.
pub(crate) fn released(object: &Object) {
    if crate::perf_flags::placed_arenas() {
        released_now(object);
    }
}

fn released_now(object: &Object) {
    let mut slot = object.placement();
    if let Some(arena) = slot.take().and_then(|w| w.upgrade())
        && arena.take_out(Out::Commit)
    {
        count(RELEASED);
    }
}

/// The write-combined heap frees, or hands out again, title memory `[from, to)` (`crate::wcdemand`): the arenas over it are taken out, the range left reserved and marked decommitted in the heap's map ([`crate::wcdemand::decommit_placed`]) for the heap's own decommit or commit.
pub(crate) fn reused(from: usize, to: usize) {
    if crate::perf_flags::placed_arenas() {
        reused_now(from, to);
    }
}

fn reused_now(from: usize, to: usize) {
    let met: Vec<Arc<Arena>> = {
        let at = placed_at();
        let below = at.range(..from).next_back().filter(|(s, w)| w.upgrade().is_some_and(|a| **s + a.len > from));
        below.into_iter().chain(at.range(from..to)).filter_map(|(_, w)| w.upgrade()).collect()
    };
    for arena in met {
        if arena.take_out(Out::Reserve) {
            count(REUSED);
        }
    }
}

/// A close of a write lock on a placed object, or a submission of a list that used it under one: nothing to send.
pub(crate) fn closed() {
    count(CLOSES);
}

/// The arenas' part of the memory line (`crate::hostmem`), empty while they are off.
pub(crate) fn line() -> String {
    if cfg!(windows) || !crate::perf_flags::placed_arenas() {
        return String::new();
    }
    let e: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let [live, live_bytes, placed, placed_bytes] = NOW.each_ref().map(|c| c.load(Relaxed));
    format!(
        "; placed arenas: placed={placed}/{}MB, alive {live} ({} MB); since the start made {}, placed {}, not placed {}, \
         taken out for a write lock over a list that may run {}, for a leave of the class {}, at a release {}, at a reuse {}, \
         unmappings failed {}; closes with nothing sent {}",
        placed_bytes >> 20,
        live_bytes >> 20,
        e[MADE],
        e[PLACED],
        e[NOT_PLACED],
        e[IN_FLIGHT],
        e[LEFT],
        e[RELEASED],
        e[REUSED],
        e[FAILED],
        e[CLOSES],
    )
}


#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::reclaim::{ReclaimEpoch, Reclaimed};
    use crate::titlepages::Backing;

    /// The tests read and move process-wide counts: one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A take-out of the arena at the address given pauses here, its memory made again and its bytes not yet put back, until the test lets it go.
    static RESTORING: Mutex<Option<(usize, Arc<std::sync::Barrier>)>> = Mutex::new(None);

    /// [`Arena::take_out`] between making the memory again and putting the bytes back: meets the test's gate twice (paused, then let go) for its arena.
    pub(super) fn restoring(at: usize) {
        let gate = RESTORING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|(a, _)| *a == at).map(|(_, g)| g.clone());
        if let Some(gate) = gate {
            gate.wait();
            gate.wait();
        }
    }

    /// Title memory of the test's own: `blocks` 64 KiB blocks at a block, read-write.
    struct Title {
        map: *mut libc::c_void,
        map_len: usize,
        at: usize,
        len: usize,
    }

    impl Title {
        fn new(blocks: usize) -> Title {
            let len = blocks * BLOCK;
            let map_len = len + BLOCK;
            // SAFETY: an anonymous private mapping of our own.
            let map = unsafe {
                libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
            };
            assert_ne!(map, libc::MAP_FAILED);
            Title { map, map_len, at: (map as usize).next_multiple_of(BLOCK), len }
        }

        fn bytes(&self) -> &mut [u8] {
            // SAFETY: inside the mapping, read-write whenever a test reads it.
            unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
        }

        /// The protections of the range's pages, from the kernel's maps.
        fn perms(&self) -> Vec<String> {
            let text = std::fs::read_to_string("/proc/self/maps").unwrap();
            let mut perms: Vec<String> = Vec::new();
            for line in text.lines() {
                let mut it = line.split_whitespace();
                let (Some(range), Some(p)) = (it.next(), it.next()) else { continue };
                let (lo, hi) = range.split_once('-').unwrap();
                let (lo, hi) = (usize::from_str_radix(lo, 16).unwrap(), usize::from_str_radix(hi, 16).unwrap());
                if lo < self.at + self.len && hi > self.at && !perms.iter().any(|x| x == p) {
                    perms.push(p.to_owned());
                }
            }
            perms
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            // SAFETY: the mapping made in `new`.
            unsafe { libc::munmap(self.map, self.map_len) };
        }
    }

    /// The card as the tests see it: placing keeps the title's pages, which show the bytes the arena was filled with; taking out replaces them with a reserved, inaccessible, empty range, as `VK_MEMORY_UNMAP_RESERVE_BIT_EXT` does.
    struct Recorder {
        at: usize,
        len: usize,
        filled: Mutex<Vec<u8>>,
        calls: Mutex<Vec<&'static str>>,
        refuse_place: bool,
        refuse_unplace: std::sync::atomic::AtomicBool,
    }

    impl Recorder {
        fn over(title: &Title) -> Arc<Recorder> {
            Arc::new(Recorder {
                at: title.at,
                len: title.len,
                filled: Mutex::default(),
                calls: Mutex::default(),
                refuse_place: false,
                refuse_unplace: std::sync::atomic::AtomicBool::new(false),
            })
        }

        fn calls(&self) -> Vec<&'static str> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl Card for Recorder {
        fn create(&self, _at: usize, _len: usize, bytes: &[u8]) -> Option<(BufferId, u64)> {
            *self.filled.lock().unwrap() = bytes.to_vec();
            self.calls.lock().unwrap().push("create");
            Some((BufferId::from_parts(0x77, 1), 0xd000_0000))
        }

        fn place(&self, _buffer: BufferId) -> bool {
            self.calls.lock().unwrap().push("place");
            !self.refuse_place
        }

        fn unplace(&self, _buffer: BufferId) -> bool {
            if self.refuse_unplace.load(Relaxed) {
                self.calls.lock().unwrap().push("unplace_refused");
                return false;
            }
            // SAFETY: the test's own mapping, replaced in place by an inaccessible one.
            let p = unsafe {
                libc::mmap(
                    self.at as *mut _,
                    self.len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert_eq!(p as usize, self.at);
            self.calls.lock().unwrap().push("unplace");
            true
        }

        fn release(&self, _buffer: BufferId) {
            self.calls.lock().unwrap().push("release");
        }
    }

    fn object_over(title: &Title) -> Arc<Object> {
        Object::new(title.at, title.len, 0, 0, crate::bufobj::Heap::WcHeap, true, false)
    }

    /// A registry and an epoch of the test's own: with no list live, a retired run is released at once.
    fn pages() -> Pages {
        Pages { registry: Box::leak(Box::new(Registry::new())), epoch: Box::leak(Box::new(ReclaimEpoch::new())) }
    }

    fn arena_over(title: &Title, object: &Object, card: &Arc<Recorder>, pages: Pages) -> Arc<Arena> {
        let card: Arc<dyn Card> = card.clone();
        make_with(card, pages, object, |bytes| {
            bytes.copy_from_slice(title.bytes());
            true
        })
        .expect("made")
    }

    #[test]
    fn a_promotion_fills_the_arena_with_the_bytes_already_written_and_registers_the_run_placed() {
        let _one = serial();
        let title = Title::new(2);
        title.bytes().iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let own = pages();
        let arena = arena_over(&title, &object, &card, own);
        assert_eq!(*card.filled.lock().unwrap(), title.bytes().to_vec(), "every byte written before the promotion is in the arena");
        assert!(arena.place(&object));
        assert!(arena.placed());
        assert_eq!(own.registry.backing(title.at), Backing::Placed);
        assert_eq!(own.registry.backing(title.at + title.len - 1), Backing::Placed);
        assert!(!arena.place(&object), "placed once");
        released_now(&object);
        assert!(!arena.placed());
        assert_eq!(own.registry.backing(title.at), Backing::Title, "its run's ticket was reached: released, pages free");
        assert_eq!(title.perms(), ["rw-p"], "a released object's allocation stays plain title memory");
        assert_eq!(card.calls(), ["create", "place", "unplace"]);
    }

    #[test]
    fn a_write_since_the_fill_or_an_owner_of_the_pages_leaves_the_object_on_the_copy_path() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        crate::bufobj::lock_opened(&object);
        assert!(!arena.fresh(&object), "a write lock opened since the fill");
        assert!(!arena.place(&object));
        crate::bufobj::lock_closing(&object);
        assert!(!arena.place(&object), "an event since the fill: the bytes read may be old");
        assert_eq!(card.calls(), ["create"], "never mapped over title memory");

        let other = Title::new(1);
        let object = object_over(&other);
        let other_pages = pages();
        let held = other_pages.registry.register(other.at, other.at + BLOCK, Held::HostImport, Box::new(())).ok().expect("free pages");
        let card = Recorder::over(&other);
        let arena = arena_over(&other, &object, &card, other_pages);
        assert!(!arena.place(&object), "pages another run owns");
        assert!(!arena.placed());
        assert_eq!(other_pages.registry.backing(other.at), Backing::HostImport, "the owner keeps them");
        assert_eq!(card.calls(), ["create"]);
        assert!(other_pages.registry.retire(other_pages.epoch, [0; 3], held));
    }

    #[test]
    fn a_refused_mapping_gives_the_run_back_and_the_arena_is_never_placed() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Arc::new(Recorder { refuse_place: true, ..Arc::into_inner(Recorder::over(&title)).unwrap() });
        let arena = arena_over(&title, &object, &card, pages());
        assert!(!arena.place(&object));
        assert!(!arena.placed());
        assert!(!arena.take_out(Out::Keep), "nothing to take out");
        assert_eq!(card.calls(), ["create", "place"]);
    }

    #[test]
    fn a_lock_opened_while_a_using_list_may_run_takes_the_arena_out_with_its_bytes() {
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let _one = serial();
        let title = Title::new(2);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        assert!(arena.place(&object));
        title.bytes()[..4].copy_from_slice(b"seen");
        title.bytes()[title.len - 4..].copy_from_slice(b"tail");

        let live = EPOCH.begin();
        arena.used_at(EPOCH.ticket([4, 0, 0]));
        lock_opened_with(&object, || Reached::of(&EPOCH, [9, 9, 9]));
        let _ = EPOCH.end(live);
        assert!(!arena.placed(), "the list that used it is live: taken out before the title has its pointer");
        assert_eq!(&title.bytes()[..4], b"seen", "what the arena held is plain title memory again");
        assert_eq!(&title.bytes()[title.len - 4..], b"tail");
        assert_eq!(title.perms(), ["rw-p"], "never a hole");
        assert!(!arena.place(&object), "never placed again: the copy path from now on");
        assert_eq!(card.calls(), ["create", "place", "unplace"]);
    }

    #[test]
    fn a_lock_opened_once_every_using_batch_is_done_keeps_the_placement_and_a_later_use_does_not() {
        static EPOCH: ReclaimEpoch<Reclaimed> = ReclaimEpoch::new();
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        assert!(arena.place(&object));
        lock_opened_with(&object, || Reached::of(&EPOCH, [0, 0, 0]));
        assert!(arena.placed(), "never used: the title may write the arena");
        arena.used_at(EPOCH.ticket([5, 0, 0]));
        lock_opened_with(&object, || Reached::of(&EPOCH, [5, 0, 0]));
        assert!(arena.placed(), "its batch is done");
        title.bytes()[100] = 42;
        arena.used_at(EPOCH.ticket([6, 0, 0]));
        lock_opened_with(&object, || Reached::of(&EPOCH, [5, 0, 0]));
        assert!(!arena.placed(), "a batch that used it may run");
        assert_eq!(title.bytes()[100], 42);
    }

    #[test]
    fn a_leave_under_an_open_lock_waits_for_its_close_and_keeps_what_the_title_wrote() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        assert!(arena.place(&object));
        crate::bufobj::lock_opened(&object);
        left_now(&object);
        assert!(arena.placed(), "the title may be writing it");
        title.bytes()[7] = 7;
        crate::bufobj::lock_closing(&object);
        lock_closing_now(&object);
        assert!(!arena.placed());
        assert_eq!(title.bytes()[7], 7, "what the title wrote under the lock is kept");
        assert_eq!(card.calls(), ["create", "place", "unplace"]);
    }

    #[test]
    fn a_leave_with_no_lock_open_takes_the_arena_out_at_once() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        assert!(arena.place(&object));
        title.bytes()[3] = 3;
        left_now(&object);
        assert!(!arena.placed());
        assert_eq!(title.bytes()[3], 3);
    }

    #[test]
    fn a_reuse_of_its_memory_leaves_the_range_reserved_and_the_runs_release_never_unmaps_twice() {
        let _one = serial();
        let title = Title::new(2);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        assert!(arena.place(&object));
        reused_now(title.at + BLOCK, title.at + BLOCK + 0x1000);
        assert!(!arena.placed(), "a block of it handed out again");
        assert_eq!(title.perms(), ["---p"], "reserved and inaccessible: no hole another mapping could take");
        reused_now(title.at, title.at + title.len);
        released_now(&object);
        drop(arena);
        assert_eq!(card.calls(), ["create", "place", "unplace", "release"], "unmapped once, released once nothing holds it");
    }

    #[test]
    fn an_arena_counts_its_card_memory_while_it_lives_and_its_placement_while_placed() {
        let _one = serial();
        let title = Title::new(3);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let copies = || crate::hostmem::now().pools[crate::hostmem::Pool::Copies as usize][crate::hostmem::Place::Card as usize];
        let now = || NOW.each_ref().map(|c| c.load(Relaxed));
        let (bytes, counts) = (copies(), now());
        let arena = arena_over(&title, &object, &card, pages());
        assert_eq!(copies(), bytes + title.len as u64, "its card memory is in the account");
        assert_eq!(now(), [counts[0] + 1, counts[1] + title.len as u64, counts[2], counts[3]]);
        assert!(arena.place(&object));
        assert_eq!(now(), [counts[0] + 1, counts[1] + title.len as u64, counts[2] + 1, counts[3] + title.len as u64]);
        released_now(&object);
        assert_eq!(now()[2..], counts[2..]);
        drop(arena);
        assert_eq!(copies(), bytes);
        assert_eq!(now(), counts);
        assert_eq!(card.calls(), ["create", "place", "unplace", "release"]);
    }

    #[test]
    fn leaving_class_between_fill_and_place_refuses_placement() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let own = pages();
        let arena = arena_over(&title, &object, &card, own);
        object.leave(crate::bufobj::Leave::ReadLock);
        assert!(!object.in_class());
        assert!(!arena.place(&object), "object left class before placement");
        assert!(!arena.placed());
        assert_eq!(own.registry.backing(title.at), Backing::Title);
        assert_eq!(card.calls(), ["create"]);
    }

    #[test]
    fn a_reuse_during_a_take_out_waits_for_the_old_bytes_and_is_never_overwritten_by_them() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        assert!(arena.place(&object));
        title.bytes()[..4].copy_from_slice(b"OLD!");
        let gate = Arc::new(std::sync::Barrier::new(2));
        *RESTORING.lock().unwrap() = Some((title.at, gate.clone()));
        let (at, end) = (title.at, title.at + title.len);
        let seen = Mutex::new([0u8; 4]);
        std::thread::scope(|s| {
            let old = s.spawn(|| assert!(arena.take_out(Out::Keep)));
            gate.wait();
            assert!(arena.state.try_lock().is_err(), "paused mid-restoration: the arena's transition is still held");
            assert!(placed_at().get(&at).is_some_and(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(&arena))), "and still listed, so a reuse finds it and waits");
            let mut during = [0xA5u8; 4];
            assert_eq!(
                crate::titleread::read_resident_since(crate::titleread::release_epoch(), at, &mut during, crate::titleread::Site::Refresh),
                crate::titleread::Readout::Released,
                "a title read during copy-back returns Released, never publishing zeroed or partial bytes"
            );
            assert_eq!(during, [0xA5; 4], "refused read leaves dst untouched");
            let new = s.spawn(|| {
                reused_now(at, end);
                // SAFETY: the test's mapping, read-write again once the take-out put the bytes back.
                unsafe {
                    std::ptr::copy_nonoverlapping(at as *const u8, seen.lock().unwrap().as_mut_ptr(), 4);
                    std::ptr::copy_nonoverlapping(b"NEW!".as_ptr(), at as *mut u8, 4);
                }
            });
            gate.wait();
            old.join().unwrap();
            new.join().unwrap();
        });
        *RESTORING.lock().unwrap() = None;
        assert_eq!(&*seen.lock().unwrap(), b"OLD!", "the reuse returned only once the old bytes were back");
        assert_eq!(&title.bytes()[..4], b"NEW!", "the later allocation's bytes stay");
        assert!(!arena.placed());
        assert!(placed_at().get(&at).is_none_or(|w| !std::ptr::eq(w.as_ptr(), Arc::as_ptr(&arena))));
        assert_eq!(card.calls(), ["create", "place", "unplace"], "taken out once");
    }

    #[test]
    fn a_placement_delayed_past_the_release_and_reuse_of_its_range_never_maps_over_it() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let own = pages();
        let arena = arena_over(&title, &object, &card, own);
        object.mark_gone();
        released_now(&object);
        reused_now(title.at, title.at + title.len);
        title.bytes()[..4].copy_from_slice(b"NEW!");
        assert!(arena.fresh(&object) && object.in_class(), "a release changes neither");
        assert!(!arena.place(&object), "released before the placement: never mapped");
        assert!(!arena.placed());
        assert_eq!(own.registry.backing(title.at), Backing::Title, "no run registered over the reused range");
        assert!(placed_at().get(&title.at).is_none_or(|w| !std::ptr::eq(w.as_ptr(), Arc::as_ptr(&arena))), "not listed");
        assert_eq!(&title.bytes()[..4], b"NEW!", "the new allocation's bytes untouched");
        assert_eq!(title.perms(), ["rw-p"]);
        assert_eq!(card.calls(), ["create"]);
    }

    #[test]
    fn hostlist_hold_copy_stamps_arena_used_on_first_insert() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let arena = arena_over(&title, &object, &card, pages());
        assert!(arena.place(&object));
        assert!(arena.last_use.lock().unwrap().is_none());
        let shadow = crate::shadow::Shadow::with_arena_for_test(arena.clone());
        let list = crate::host::HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(911, 1));
        assert!(list.hold_copy(&shadow));
        let first = *arena.last_use.lock().unwrap();
        assert!(first.is_some(), "first hold_copy must stamp arena.used()");
        assert!(!list.hold_copy(&shadow), "second hold_copy on same list is a no-op");
        assert_eq!(*arena.last_use.lock().unwrap(), first);
        let list2 = crate::host::HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(912, 1));
        *arena.last_use.lock().unwrap() = None;
        list2.refresh_heap_shadows(&[shadow.clone()], crate::askwhy::Ask::sizeless(crate::askwhy::Who::CopySource));
        assert!(arena.last_use.lock().unwrap().is_some(), "refresh_heap_shadows must also stamp arena.used()");
        list.release();
        list2.release();
        released_now(&object);
    }

    #[test]
    fn titlepages_ended_retire_recommits_and_preserves_bytes() {
        let _one = serial();
        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let own = pages();
        let arena = arena_over(&title, &object, &card, own);
        assert!(arena.place(&object));
        let live = own.epoch.begin();
        own.registry.ended(own.epoch, || [0; 3], title.at, title.at + title.len);
        assert!(arena.placed(), "still placed while live list holds epoch");
        title.bytes()[16] = 0xAB;
        crate::reclaim::release(own.epoch.end(live).ready);
        assert!(!arena.placed(), "Keep::drop took the arena out on retire");
        assert_eq!(title.perms(), ["rw-p"], "retire must recommit plain title memory, never leave PROT_NONE");
        assert_eq!(title.bytes()[16], 0xAB, "bytes written before Keep::drop are preserved");
        assert_eq!(own.registry.backing(title.at), Backing::Title);
        drop(arena);
        assert_eq!(card.calls(), ["create", "place", "unplace", "release"]);
    }

    #[test]
    fn arena_drop_after_failed_take_out_recommits_or_stays_permanently() {
        let _one = serial();
        let now = || NOW.each_ref().map(|c| c.load(Relaxed));
        let base_counts = now();

        let title = Title::new(1);
        let object = object_over(&title);
        let card = Recorder::over(&title);
        let own = pages();
        let arena = arena_over(&title, &object, &card, own);
        assert!(arena.place(&object));
        title.bytes()[24] = 0xCD;
        card.refuse_unplace.store(true, Relaxed);
        released_now(&object);
        assert!(arena.placed(), "failed unplace leaves arena placed");
        own.registry.ended(own.epoch, || [0; 3], title.at, title.at + title.len);
        assert!(arena.placed(), "Keep::drop also failed unplace");
        card.refuse_unplace.store(false, Relaxed);
        drop(arena);
        assert_eq!(title.perms(), ["rw-p"], "Arena::drop recommits live allocation when unplace succeeds");
        assert_eq!(title.bytes()[24], 0xCD);
        assert_eq!(now(), base_counts);
        assert_eq!(card.calls(), ["create", "place", "unplace_refused", "unplace_refused", "unplace", "release"]);

        let title2 = Title::new(1);
        let object2 = object_over(&title2);
        let card2 = Recorder::over(&title2);
        let own2 = pages();
        let arena2 = arena_over(&title2, &object2, &card2, own2);
        assert!(arena2.place(&object2));
        card2.refuse_unplace.store(true, Relaxed);
        released_now(&object2);
        own2.registry.ended(own2.epoch, || [0; 3], title2.at, title2.at + title2.len);
        drop(arena2);
        assert_eq!(title2.perms(), ["rw-p"], "permanently failed unplace never leaves PROT_NONE");
        assert_eq!(now(), base_counts);
        assert_eq!(card2.calls(), ["create", "place", "unplace_refused", "unplace_refused", "unplace_refused"]);
    }
}
