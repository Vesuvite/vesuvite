//! Buffers of the title's write-combined heap in areas of their own: 64 MiB each, one memory object and one buffer on the card at the title's address (`crate::fixed`), one [`Kind`] of buffer per area.
//!
//! What the CPU writes lies in card memory the CPU has mapped, so the title's own store is what the card reads: nothing is copied, watched or asked about. What only the card writes lies in card-only memory; its CPU side is closed ([`closed`]). What the CPU writes while a list may still read the bytes before lies in card-only memory too; its CPU side is RAM, and the writes go up in the lists' order ([`ordered`]).
//!
//! Behind every buffer handed out lie 36 MiB of areas already made, zero where nothing was handed out yet: a shader reads a table bound by address with no size, and no read may leave the card's memory ([`Book::give`]).
//!
//! The areas are the last part of the heap's addresses ([`BUFFER_AREAS`]), cut from the title's allocator at its first use ([`cut`]). The front end asks here before the title's allocate, free and size functions. A buffer whose kind the title's creation does not say, and one the areas have no room for, stays with the title's allocator and on the way it took before ([`Other`], counted).
//!
//! The CPU does not read mapped card memory (527 ns a load): the layer's readers go through [`read`], which streams and counts.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_core::wc;
use vesuvite_gpu_abi::MemoryKind;
use vesuvite_gpu_abi::address_map::BUFFER_AREAS;
use vesuvite_gpu_abi::graphics_heap::TitleRange;

use crate::fixed::Heap;
use crate::fixed::alias::Zeros;
use crate::reclaim::Open;

mod book;
mod closed;
mod line;
mod live;
mod ordered;
mod rings;

pub(crate) use book::{Kind, Maker};
use book::{Book, Buffer, Home, Rest, STEP, UNIT};
use live::Live;
use rings::{Frames, Pick, Rings, Turn};
pub(crate) use line::line;
pub(crate) use ordered::Opened;

/// The system did not open the pages of a title buffer that a read was to fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagesRefused;

/// Areas made at start on a card with room: what the CPU writes, and what only the card writes. A run uses 3 and 5 of them (the most of 140 runs on 24 Dec 2026, resets among them: 65 MiB of what the CPU writes, 24 of what the card writes too, 275 of the card's alone, 9 of [`Kind::Ordered`]). The next is made as it is needed.
const MAPPED_AT_START: u64 = 4;
const CARD_AT_START: u64 = 6;
/// On a card with little memory, what an area grows by for all but [`Kind::Card`]: a run has 65 MiB of what the CPU writes, 24 of what the card writes too and 7.5 of [`Kind::Ordered`].
const STEP_ON_SMALL: u64 = STEP;
/// Such areas of mapped memory at start; the next is made on a thread when a kind has less than [`AHEAD`] left in one piece.
const MAPPED_ON_SMALL: u64 = 6;
const AHEAD: u64 = 4 << 20;
/// What the title's allocator is asked to cut the areas on.
const CUT_ALIGNMENT: u64 = 2 << 20;

const _: () = assert!((MAPPED_AT_START + CARD_AT_START) * UNIT <= BUFFER_AREAS.len && BUFFER_AREAS.at.is_multiple_of(UNIT));

/// Why an allocation of the title's heap stays with the title's allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Other {
    /// Not made for a buffer: textures, render targets.
    NoBuffer = 0,
    /// The card writes it and the title reads it back.
    ReadBack = 1,
    /// A ring's member the card writes, of a ring nobody has looked at.
    CardRing = 2,
    /// Its kind is known and the areas have no room for it.
    NoRoom = 3,
}

const OTHERS: [&str; 4] = ["no_buffer", "read_back", "card_ring", "no_room"];

/// The areas of the start are made ([`at_start`]).
static IN_PLAY: AtomicBool = AtomicBool::new(false);
static MORE: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.areas", "made_in_play").what("areas made after the start, as a kind of buffer had little room left");
static NO_ROOM: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.areas", "no_room").what("buffers of a known kind the areas had no room for");
static IN_RAM: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.areas", "in_ram").what("areas of what the CPU writes made in RAM");
static NOT_SENT: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.areas", "not_sent").what("CPU writes to card-only buffers that did not go up");
static KERNEL_REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.areas", "kernel_refused").what("reads into a buffer that failed before they began, as its pages did not open");
static STRAY_FREE: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.areas", "stray_free").what("frees of an address in the areas where no buffer starts");
static CARD_READ: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.areas", "card_read").what("CPU reads of card-only buffers");

static SENT_AFTER: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.areas", "ring_list_sent_after").what("lists sent after a ring member of their frame was written again (lists that existed, not lists that read it: black frames count, whose lists read none)");
static RING_IN_USE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.areas", "ring_in_use").what("ring members the title wrote while the card had not finished the lists of the frame they were written for (lists that existed, not lists that read it: black frames count, whose lists read none)");

/// What the pool asks of the layer around it.
trait Card: Send + Sync {
    /// Makes `[at, at + len)` memory of `home`'s kind; false if it could not (said, counted there).
    fn area(&self, at: u64, len: u64, home: Home) -> bool;
    /// Zeroes new memory the CPU has mapped; the card zeroes its own ahead of the first submission that follows.
    fn zero(&self, at: u64, len: u64);
    /// Lets `freed` go once no list and no submission of now can read its bytes.
    fn retire(&self, freed: Arc<Lease>);
    /// Sends the title's `len` bytes at `at` to the card ahead of the next submission's lists, `lease` held until that is done; false if it could not.
    fn send(&self, at: u64, len: u64, lease: Arc<Lease>) -> bool;
    /// Which lists of these serials are not done, those done taken out; `mark` has those not sent yet watched ([`list_sent`]).
    fn open(&self, lists: &mut Vec<u64>, mark: bool) -> Open;
    /// Looks at what the card has completed: a submission counts as finished when it is reaped, which may lag behind.
    fn catch_up(&self);
    /// Lets go what the card is done with by now.
    fn reap(&self);
}

struct Host;

impl Card for Host {
    fn area(&self, at: u64, len: u64, home: Home) -> bool {
        let kind = match home {
            Home::Mapped => MemoryKind::CardMapped,
            Home::Ram => MemoryKind::Shared,
            Home::Card => MemoryKind::Card,
        };
        let made = crate::fixed::make(Heap::Buffers, at, len, kind);
        if made && home == Home::Mapped {
            // Before any buffer there; all below is mapped too, or nobody's.
            wc::window(BUFFER_AREAS.at as usize, (at + len - BUFFER_AREAS.at) as usize);
        }
        made
    }
    fn zero(&self, at: u64, len: u64) {
        // SAFETY: an area just made, which nobody else knows of yet, mapped at its address.
        unsafe { wc::fill(at as *mut u8, 0, len as usize) };
    }
    fn retire(&self, freed: Arc<Lease>) {
        crate::frame::retire(freed);
    }
    fn send(&self, at: u64, len: u64, lease: Arc<Lease>) -> bool {
        crate::fixed::answer(at).is_some_and(|shadow| crate::shadow::send_to_fixed(&shadow, at, len, lease))
    }
    fn open(&self, lists: &mut Vec<u64>, mark: bool) -> Open {
        crate::reclaim::HOST.open_of(lists, crate::host::finished(), mark)
    }
    fn catch_up(&self) {
        crate::host::reap_completed();
    }
    fn reap(&self) {
        crate::frame::reap();
    }
}

#[derive(Default)]
struct Counts {
    /// Allocations that stayed with the title's allocator, by [`Other`], and their bytes.
    others: [[AtomicU64; 2]; OTHERS.len()],
    given: AtomicU64,
    freed: AtomicU64,
    peak: [AtomicU64; Kind::ALL.len()],
    /// Write locks on ring members, on others at their first write, on others written before; read locks; locks on card-only buffers.
    locks: [AtomicU64; 5],
    /// Those of the write locks that may read too: slow in memory the card has.
    read_write: AtomicU64,
    /// By [`rings::Picked`].
    rings: [RingCounts; 2],
    /// Write locks on ring members with no frame to go by.
    no_frame: AtomicU64,
    /// The latest member in use since the last line.
    last_in_use: Mutex<Option<String>>,
    sizes_asked: AtomicU64,
    longest_make_us: AtomicU64,
}

/// Write locks on ring members one counter picked.
#[derive(Default)]
struct RingCounts {
    /// Members not written before, and written for the same frame before.
    first: AtomicU64,
    same: AtomicU64,
    /// Members written for an earlier frame, and those of them with a list of that frame unfinished, and with one of the next frame.
    later: AtomicU64,
    in_use: AtomicU64,
    next_unfinished: AtomicU64,
    /// Members with no such list on the card, but one that was not sent.
    unsent: AtomicU64,
    /// The most the game's counter was ahead of the render frame, and how often it was more than one.
    ahead: AtomicU64,
    far_ahead: AtomicU64,
}

const RING: usize = 0;
const FIRST: usize = 1;
const AGAIN: usize = 2;
const READ: usize = 3;
const CARD_ONLY: usize = 4;

/// The title's lock mode that reads and writes.
const READ_WRITE: u8 = 3;

struct Pool {
    window: TitleRange,
    /// The card has little memory.
    small: bool,
    card: Box<dyn Card>,
    book: Mutex<Book>,
    /// Held while an area is made: a driver call, with `book` free for buffers that need none.
    making: Mutex<()>,
    /// A thread makes the next mapped area; the card gave no more of that memory once, and is not asked again.
    making_ahead: AtomicBool,
    no_more_mapped: AtomicBool,
    /// Ranges of card-only memory to zero ahead of the next submission, by address.
    zeros: Mutex<Vec<(u64, u64)>>,
    /// The buffers alive, as binds read them; changed with `book` held.
    live: Live,
    /// The CPU side of the buffers of [`Kind::Ordered`].
    ordered: ordered::Pages,
    rings: Mutex<Rings>,
    /// The lists each render frame recorded.
    frames: Mutex<Frames>,
    counts: Counts,
}

/// Who still needs a buffer's range: the title, and sends to it that the card has not done. Free again when the last lets it go after the title's free.
struct Lease {
    pool: Arc<Pool>,
    rest: Rest,
    freed: AtomicBool,
}

impl Lease {
    fn new(pool: &Arc<Pool>, rest: Rest) -> Arc<Self> {
        Arc::new(Self { pool: pool.clone(), rest, freed: AtomicBool::new(false) })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if *self.freed.get_mut() {
            self.pool.book().rested(self.rest);
        }
    }
}

static POOL: OnceLock<Arc<Pool>> = OnceLock::new();

fn bump(count: &AtomicU64, n: u64) {
    count.fetch_add(n, Relaxed);
}

type Said = Mutex<Option<HashSet<(usize, Maker, u64)>>>;

/// Whether `this` was not said yet, and 64 others neither.
fn first(said: &Said, (why, maker, size): (usize, Maker, u64)) -> bool {
    let this = (why, maker.of_any_ring(), size);
    let mut said = said.lock().unwrap_or_else(|e| e.into_inner());
    let said = said.get_or_insert_default();
    said.len() < 64 && said.insert(this)
}

/// A buffer of a known kind stays with the title's allocator, and `why`.
fn no_room(why: &str, kind: Kind, size: u64, alignment: u64, maker: Maker, areas: usize) {
    let refused = NO_ROOM.hit();
    if should_warn_pow2(refused) {
        tracing::error!(?kind, size, alignment, ?maker, areas, refused, "areas: {why}; it stays on the way it took before (counted; said at each count that doubles)");
    }
}

impl Pool {
    fn new(window: TitleRange, small: bool, card: Box<dyn Card>) -> Arc<Self> {
        Arc::new(Self { window, small, card, ordered: ordered::Pages::new(window.at), book: Mutex::new(Book::new()), making: Mutex::new(()), making_ahead: AtomicBool::new(false), no_more_mapped: AtomicBool::new(false), zeros: Mutex::default(), live: Live::new(), rings: Mutex::default(), frames: Mutex::default(), counts: Counts::default() })
    }

    /// The [`STEP`] of the window that holds `at`, by number.
    fn place(&self, at: u64) -> usize {
        ((at - self.window.at) / STEP) as usize
    }

    fn book(&self) -> MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The addresses for areas of `home`. The first third is for mapped memory, which grows during play: the layer's reads tell it by its addresses ([`wc::window`]).
    fn addresses(&self, home: Home) -> (u64, u64) {
        let (from, end) = (self.window.at, self.window.end());
        let mapped = from + self.window.len / UNIT / 3 * UNIT;
        match home {
            Home::Mapped => (from, mapped),
            Home::Ram | Home::Card => (mapped, end),
        }
    }

    /// Makes an area of `home` and `len` bytes, unless another thread did since there were `had`. False if the window is used up or the memory could not be made.
    fn grow(&self, had: usize, home: Home, len: u64) -> bool {
        let _making = self.making.lock().unwrap_or_else(|e| e.into_inner());
        let (from, end) = self.addresses(home);
        let (areas, at) = {
            let book = self.book();
            (book.areas(), book.end(from, end))
        };
        if areas != had {
            return true;
        }
        if at >= end || len > end - at {
            return false;
        }
        let began = Instant::now();
        let made = self.card.area(at, len, home);
        self.counts.longest_make_us.fetch_max(began.elapsed().as_micros() as u64, Relaxed);
        if made {
            if home == Home::Card {
                closed::add(at, len);
            } else {
                // Before it stands behind another: what is read there must be zero.
                self.card.zero(at, len);
            }
            let areas = {
                let mut book = self.book();
                book.add(at, len, home);
                self.live.area(self.place(at));
                book.areas()
            };
            if IN_PLAY.load(Relaxed) {
                let more = MORE.hit();
                let ahead = self.making_ahead.load(Relaxed);
                tracing::info!(?home, mb = len >> 20, areas, ahead, ms = began.elapsed().as_secs_f64() * 1e3, more, "areas: one more than at the start");
            }
        } else if home == Home::Mapped {
            self.no_more_mapped.store(true, Relaxed);
        }
        made
    }

    /// Makes the start's areas of what the CPU writes: mapped card memory, or RAM where `ram` is the way, and where the card gives none. The bytes of each; an error where RAM is the way and not all of it was made, as nothing else could take its place.
    fn first_written(&self, ram: bool) -> Result<[u64; 2], String> {
        let (wanted, len) = if self.small { (MAPPED_ON_SMALL, STEP_ON_SMALL) } else { (MAPPED_AT_START, UNIT) };
        let home = if ram { Home::Ram } else { Home::Mapped };
        self.no_more_mapped.store(ram, Relaxed);
        for made in 0..wanted {
            if !self.grow(made as usize, home, len) {
                if ram {
                    return Err(format!("{made} of the {wanted} areas of {} MiB of RAM for the title's buffers were made ({})", len >> 20, crate::fixed::why_not_made()));
                }
                tracing::error!(made, wanted, "areas: the card gave less memory the CPU can map; the rest of what the CPU writes goes to RAM");
                break;
            }
        }
        let made = self.book().areas() as u64 * len;
        if made != 0 {
            return Ok(if ram { [0, made] } else { [made, 0] });
        }
        if !self.grow(0, Home::Ram, len) {
            tracing::error!("areas: no memory at all could be mapped at their addresses; the title's buffers stay on the way they took before");
        }
        Ok([0, self.book().areas() as u64 * len])
    }

    /// The next area is made on a thread if `kind` has little left where it lies and what was freed there does not make up for it: with little memory only what the CPU writes, as each takes from the rest of the game.
    fn ahead(self: &Arc<Self>, kind: Kind) {
        let home = if kind.on_the_card_alone() { Home::Card } else { Home::Mapped };
        if home == Home::Card && self.small || home == Home::Mapped && self.no_more_mapped.load(Relaxed) {
            return;
        }
        let had = {
            let book = self.book();
            (book.room(kind, home) < AHEAD).then(|| book.areas())
        };
        let Some(had) = had else { return };
        if self.making_ahead.swap(true, Relaxed) {
            return;
        }
        let pool = self.clone();
        let make = move || {
            pool.card.reap();
            let enough = pool.book().room(kind, home) >= AHEAD;
            // No room left at its addresses: the next allocation that finds none goes to RAM.
            let step = if pool.small { STEP_ON_SMALL } else { UNIT };
            let len = || pool.book().behind(kind, home, AHEAD, 1, step).unwrap_or(step);
            if !enough && !pool.grow(had, home, len()) && home == Home::Mapped {
                pool.no_more_mapped.store(true, Relaxed);
            }
            pool.making_ahead.store(false, Relaxed);
        };
        if let Err(error) = std::thread::Builder::new().name("vesuvite-areas".into()).spawn(make) {
            self.making_ahead.store(false, Relaxed);
            tracing::error!(%error, "areas: no thread to make the next one ahead of need; the allocation that needs it makes it and waits");
        }
    }

    /// `size` bytes on `alignment` for a buffer of `kind`, zeroed.
    fn allocate(self: &Arc<Self>, kind: Kind, size: u64, alignment: u64, maker: Maker) -> Option<u64> {
        let mut reaped = false;
        let given = loop {
            let had = {
                let mut book = self.book();
                if let Some(given) = book.give(kind, size, alignment, maker) {
                    let taken = book.figures().0[kind as usize].taken;
                    self.counts.peak[kind as usize].fetch_max(taken, Relaxed);
                    self.live.add(self.place(given.at), (given.at, given.at + given.taken));
                    break given;
                }
                book.areas()
            };
            if !std::mem::replace(&mut reaped, true) {
                self.card.reap();
                continue;
            }
            let step = if self.small && kind != Kind::Card { STEP_ON_SMALL } else { UNIT };
            let mapped = !kind.on_the_card_alone() && !self.no_more_mapped.load(Relaxed);
            // One that would do and has too little behind it gets that, not a second of its size.
            let len = |home| self.book().behind(kind, home, size, alignment, step).unwrap_or_else(|| Book::area_for(size, step));
            if mapped && self.grow(had, Home::Mapped, len(Home::Mapped)) {
                continue;
            }
            let home = if kind.on_the_card_alone() { Home::Card } else { Home::Ram };
            if !self.grow(had, home, len(home)) {
                no_room("no room for a buffer", kind, size, alignment, maker, had);
                return None;
            }
            if home == Home::Ram {
                let in_ram = IN_RAM.hit();
                tracing::warn!(?kind, size, in_ram, "areas: an area of what the CPU writes was made in RAM; the card reads it over the bus");
            }
        };
        bump(&self.counts.given, 1);
        self.ahead(kind);
        if given.home == Home::Card {
            if given.used > 0 {
                self.zeros.lock().unwrap_or_else(|e| e.into_inner()).push((given.at, given.at + given.used));
            }
            if kind == Kind::Ordered {
                static SAID: Said = Mutex::new(None);
                if first(&SAID, (0, maker, size)) {
                    tracing::info!(
                        at = format_args!("{:#x}", given.at),
                        size,
                        bind = format_args!("{:#x}", maker.bind),
                        mem_flags = format_args!("{:#x}", maker.mem_flags),
                        data = maker.data,
                        "areas: a buffer of the title's coherent memory lies here, its writes go up in the lists' order (each kind of buffer once, 64 at most)"
                    );
                }
                if !self.ordered.begin(given.at, given.taken, given.used > 0, maker.data) {
                    self.free(given.at);
                    no_room("the system gave no pages for a buffer", kind, size, alignment, maker, self.book().areas());
                    return None;
                }
            } else if given.used > 0 {
                // An earlier buffer there may have left its RAM ([`ordered::Pages::end`]).
                closed::close(given.at, given.taken);
            }
        } else {
            // SAFETY: a range just handed out, in an area the CPU has mapped, that no list reads any more.
            unsafe { wc::fill(given.at as *mut u8, 0, given.taken as usize) };
        }
        Some(given.at)
    }

    /// The title frees the buffer at `at`.
    fn free(self: &Arc<Self>, at: u64) {
        let freed = {
            let mut book = self.book();
            let freed = book.free(at);
            if let Some((rest, buffer, _)) = &freed {
                self.live.remove(self.place(at), at);
                if buffer.kind == Kind::Ordered {
                    self.ordered.end(at, rest.taken);
                }
            }
            freed
        };
        let Some((rest, buffer, home)) = freed else {
            let stray = STRAY_FREE.hit();
            if should_warn_pow2(stray) {
                tracing::error!(at = format_args!("{at:#x}"), stray, "areas: the title freed an address where no buffer starts (counted)");
            }
            return;
        };
        bump(&self.counts.freed, 1);
        if buffer.kind == Kind::Card && (buffer.opened || closed::touched() > 0) {
            closed::close(rest.at, rest.taken);
        }
        if buffer.maker.ring.is_some() {
            self.rings.lock().unwrap_or_else(|e| e.into_inner()).freed(at);
        }
        let lease = buffer.lease.unwrap_or_else(|| Lease::new(self, rest));
        lease.freed.store(true, Relaxed);
        self.card.retire(lease);
    }

    /// A buffer stays with the title's allocator: each kind of it said once, 64 at most.
    fn left_out(&self, other: Other, maker: Maker, size: u64) {
        static SAID: Said = Mutex::new(None);
        if first(&SAID, (other as usize, maker, size)) {
            tracing::info!(
                why = OTHERS[other as usize],
                size,
                bind = format_args!("{:#x}", maker.bind),
                mem_flags = format_args!("{:#x}", maker.mem_flags),
                ring = maker.ring.is_some(),
                data = maker.data,
                "areas: a buffer stays on the way it took before (each kind of buffer once, 64 at most)"
            );
        }
    }

    /// The title locked `size` bytes at `ptr`; `mode` 1 reads.
    fn locked(&self, ptr: u64, mode: u8, size: u64) {
        let Some((start, buffer, home)) = self.book().holding(ptr).map(|(at, b, home)| (at, b.clone(), home)) else { return };
        if buffer.kind == Kind::Ordered {
            if mode != 1 {
                self.ordered.open(ptr, ptr.saturating_add(size).min(start + buffer.asked).max(ptr));
            }
            return;
        }
        if mode == READ_WRITE {
            bump(&self.counts.read_write, 1);
        }
        let class = match buffer.maker.ring {
            _ if mode == 1 => READ,
            _ if home == Home::Card => CARD_ONLY,
            Some(_) => {
                bump(&self.counts.locks[RING], 1);
                return self.ring_locked(start, &buffer, Pick::now());
            }
            None if buffer.written == 0 => FIRST,
            None => AGAIN,
        };
        bump(&self.counts.locks[class], 1);
        if class == FIRST {
            return;
        }
        static SAID: Said = Mutex::new(None);
        if first(&SAID, (class, buffer.maker, buffer.asked)) {
            tracing::warn!(
                buffer = %Named(start, &buffer),
                mode,
                size,
                writes_before = buffer.written,
                "areas: {} (each kind of buffer once, 64 at most)",
                match class {
                    READ => "the title locks a buffer to read it",
                    CARD_ONLY => "the title locks a buffer to write it that it was taken not to write: its bytes go up when the lock closes",
                    _ => "the title writes a buffer again that is no ring's: a list that still runs would see the new bytes",
                }
            );
        }
    }

    /// The title is about to write the ring's member at `at`, whose bytes the card reads where they lie, for the frame `pick` says.
    fn ring_locked(&self, at: u64, buffer: &Buffer, pick: Option<Pick>) {
        let Some(pick) = pick else {
            bump(&self.counts.no_frame, 1);
            return;
        };
        let counts = &self.counts.rings[pick.by as usize];
        counts.ahead.fetch_max(u64::from(pick.ahead), Relaxed);
        bump(&counts.far_ahead, u64::from(pick.ahead > 1));
        let turn = self.rings.lock().unwrap_or_else(|e| e.into_inner()).locked(at, pick.frame);
        let frame = match turn {
            Turn::First => return bump(&counts.first, 1),
            Turn::Same => return bump(&counts.same, 1),
            Turn::Again(frame) => frame,
        };
        bump(&counts.later, 1);
        let ask = |after, mark| self.frames.lock().unwrap_or_else(|e| e.into_inner()).open(frame, after, |lists| self.card.open(lists, mark));
        if ask(true, false).running.is_some() {
            bump(&counts.next_unfinished, 1);
        }
        let mut open = ask(false, true);
        if open.running.is_some() {
            self.card.catch_up();
            open = ask(false, true);
        }
        let Some(list) = open.running else {
            bump(&counts.unsent, u64::from(open.unsent.is_some()));
            return;
        };
        bump(&counts.in_use, 1);
        let met = RING_IN_USE.hit();
        let case = format!("{} picked_by={:?} for_frame={} ahead={} written_for={frame} not_done={list}", Named(at, buffer), pick.by, pick.frame, pick.ahead);
        static SAID: Said = Mutex::new(None);
        if first(&SAID, (RING + pick.by as usize, buffer.maker, buffer.asked)) || should_warn_pow2(met) {
            tracing::warn!(met, "areas: ring member in use: {case}: the title writes it while the card has a list of the frame it was written for before (lists that existed, not lists that read it: one that does may see the new bytes) (each kind of buffer once a counter, 64 at most, and at each count that doubles)");
        }
        *self.counts.last_in_use.lock().unwrap_or_else(|e| e.into_inner()) = Some(case);
    }

    /// The title unlocks what it locked: a write to card-only memory goes up, and its CPU side is closed again with its bytes.
    fn unlocking(self: &Arc<Self>, ptr: u64, mode: u8, size: u64) {
        let writes = mode != 1;
        let held = self.book().holding(ptr).map(|(start, buffer, home)| {
            buffer.written = buffer.written.saturating_add(u32::from(writes));
            let rest = buffer.rest(start);
            // One of [`Kind::Ordered`] has its writes noted: the next submission takes them.
            let home = if buffer.kind == Kind::Ordered { Home::Ram } else { home };
            let lease = (home == Home::Card && writes).then(|| buffer.lease.get_or_insert_with(|| Lease::new(self, rest)).clone());
            (start, buffer.asked, home, lease)
        });
        let Some((start, asked, home, lease)) = held else { return };
        if home != Home::Card {
            if writes {
                wc::fence();
            }
            return;
        }
        if let Some(lease) = lease {
            let (from, to) = (ptr.max(start), ptr.saturating_add(size).min(start + asked));
            if from >= to || !self.card.send(from, to - from, lease) {
                let lost = NOT_SENT.hit();
                if should_warn_pow2(lost) {
                    tracing::error!(at = format_args!("{from:#x}"), to = format_args!("{to:#x}"), lost, "areas: what the title wrote to a card-only buffer did not go up (counted)");
                }
            }
        }
        // Under the book, so that no other lock's opening comes between.
        if let Some((start, buffer, _)) = self.book().holding(ptr) {
            buffer.openers = buffer.openers.saturating_sub(1);
            if buffer.openers == 0 {
                closed::shut(start, buffer.asked);
            }
        }
    }

    /// A send of `[at, at + len)` that held `range` never ran: the next submission takes the title's bytes of now. False if the buffer is another's by now.
    fn send_again(self: &Arc<Self>, at: u64, len: u64, range: &Lease) -> bool {
        let kind = self.book().holding(at).and_then(|(_, buffer, _)| {
            let same = buffer.lease.as_deref().is_some_and(|lease| std::ptr::eq(lease, range));
            same.then_some(buffer.kind)
        });
        match kind {
            Some(Kind::Ordered) => self.ordered.note(at, at + len),
            // As a write lock would: its bytes lie closed since the last one.
            Some(_) if self.open(at) => self.unlocking(at, 2, len),
            _ => return false,
        }
        true
    }

    /// Opens the CPU side of the card-only buffer at `memory` for a lock, before the title gets its address. False for any other buffer.
    fn open(&self, memory: u64) -> bool {
        let mut book = self.book();
        let Some((start, buffer, _)) = book.holding(memory).filter(|(_, _, home)| *home == Home::Card) else { return false };
        // Its RAM can be read, and the lock's own event opens it to writes ([`Pool::locked`]).
        if buffer.kind == Kind::Ordered {
            return true;
        }
        buffer.opened = true;
        buffer.openers += 1;
        if buffer.openers == 1 {
            closed::open(start, buffer.asked);
        }
        true
    }
}

/// A buffer in a log line: where it is, and what its creation said.
struct Named<'a>(u64, &'a Buffer);

impl std::fmt::Display for Named<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Maker { bind, mem_flags, ring, data } = self.1.maker;
        write!(f, "{:#x}+{:#x} bind={bind:#x} mem_flags={mem_flags:#x} ring={ring:?} data={data}", self.0, self.1.asked)
    }
}

/// Takes the areas' memory: right after list memory and before anything else on the card, as mapped card memory gets scarce with what else a process holds. The line for the start-up summary; an error ends the start.
pub fn at_start() -> Result<String, String> {
    // Its 0 is to show.
    crate::fixed::past_end::NOTHING_BEHIND.register();
    let small = !crate::cardmem::room_for_areas();
    let pool = Pool::new(BUFFER_AREAS, small, Box::new(Host));
    let [mapped, in_ram] = pool.first_written(crate::fixed::ram_is_the_way())?;
    let had = pool.book().areas() as u64;
    if !small {
        for made in 0..CARD_AT_START {
            if !pool.grow((had + made) as usize, Home::Card, UNIT) {
                return Err(format!("the buffer heap's {} MiB of card memory could not be made (why is in the log)", CARD_AT_START * UNIT >> 20));
            }
        }
    }
    closed::install()?;
    let card = pool.book().areas() as u64 - had;
    IN_PLAY.store(true, Relaxed);
    let _ = POOL.set(pool);
    let kind = if small { format!("{}: the rest made as they are needed", crate::cardmem::why_small()) } else { "the next made as they are needed".to_owned() };
    let in_ram = if in_ram == 0 { String::new() } else { format!("{} MiB in RAM, ", in_ram >> 20) };
    Ok(format!(
        "buffer areas   {} MiB mapped, {in_ram}{} MiB card-only from {:#x} ({kind}), refused {}",
        mapped >> 20,
        card * UNIT >> 20,
        BUFFER_AREAS.at,
        Heap::Buffers.elsewhere().get()
    ))
}

/// Whether what the title's CPU writes has memory at its own addresses, card or RAM: at the end of [`at_start`], a pool that got none has not.
pub(crate) fn made() -> bool {
    POOL.get().is_some_and(|pool| pool.book().has_written())
}

/// The size and alignment the title's allocator is to cut from the heap's end before its first allocation, if `allocator` is the heap's.
pub fn to_cut(allocator: usize) -> Option<(u64, u64)> {
    (crate::wcdemand::is_the_heaps(allocator) && POOL.get().is_some()).then_some((BUFFER_AREAS.len, CUT_ALIGNMENT))
}

/// The title's allocator gave up the bytes at `at`: they must be the areas, or the process ends.
pub fn cut(at: u64) {
    if at != BUFFER_AREAS.at {
        crate::fixed::stop(&format!("the title's buffer heap gave up its end at {at:#x}, and the areas lie at {:#x}", BUFFER_AREAS.at));
    }
    tracing::info!(at = format_args!("{at:#x}"), len = BUFFER_AREAS.len, "areas: cut from the end of the title's buffer heap");
}

/// The title's heap is asked for `size` bytes on `alignment`: their address in an area, if the creation under way on this thread says the buffer's kind.
pub fn allocate(size: u64, alignment: u64) -> Option<u64> {
    let pool = POOL.get()?;
    closed::say();
    let other = match crate::wcheap::being_made() {
        Ok((kind, maker)) => match pool.allocate(kind, size, alignment, maker) {
            Some(at) => return Some(at),
            None => Other::NoRoom,
        },
        Err((other, maker)) => {
            if let Some(maker) = maker {
                pool.left_out(other, maker, size);
            }
            other
        }
    };
    let [count, bytes] = &pool.counts.others[other as usize];
    bump(count, 1);
    bump(bytes, size);
    None
}

/// The title's heap is told `at` is free. False if it is not in the areas.
pub fn freed(at: u64) -> bool {
    let Some(pool) = POOL.get().filter(|_| in_window(at)) else { return false };
    pool.free(at);
    true
}

/// What the title's heap answers for the size of the allocation at `at`: 0 where none starts, `None` outside the areas.
pub fn size_of(at: u64) -> Option<u64> {
    let pool = POOL.get().filter(|_| in_window(at))?;
    bump(&pool.counts.sizes_asked, 1);
    Some(pool.book().holding(at).filter(|(start, ..)| *start == at).map_or(0, |(_, buffer, _)| buffer.asked))
}

/// The title is about to lock the buffer at `memory`: true if only the card has its memory, which is then opened for the CPU as RAM.
pub fn opened_for_lock(memory: u64) -> bool {
    in_window(memory) && POOL.get().is_some_and(|pool| pool.open(memory))
}

/// The list with recording serial `serial` has its first call of the title's, or is about to name its first resource: it is one of the frame being rendered.
pub(crate) fn list_names(serial: u64) {
    if serial != 0
        && let Some(pool) = POOL.get()
        && let Some(frame) = crate::wcheap::ticks::render()
    {
        pool.frames.lock().unwrap_or_else(|e| e.into_inner()).names(frame, serial);
    }
}

/// Host submission `submission` takes the recording `list`. A fault if it was recorded, but not sent, when the title wrote a ring's member of its frame again: it sees the new bytes if it reads that member.
pub(crate) fn list_sent(list: &mut crate::reclaim::Live, submission: u64) {
    if list.sent(submission) {
        let sent = SENT_AFTER.hit();
        if should_warn_pow2(sent) {
            tracing::warn!(serial = list.serial(), submission, sent, "areas: a list is sent after the title wrote a ring's member of its frame again (a list that existed, not one that read it) (counted; said at each count that doubles)");
        }
    }
}

/// Whether `at` lies in the areas' addresses.
#[inline]
pub(crate) fn in_window(at: u64) -> bool {
    BUFFER_AREAS.at <= at && at < BUFFER_AREAS.end()
}

pub(crate) fn locked(ptr: u64, mode: u8, size: u64) {
    if let Some(pool) = POOL.get() {
        pool.locked(ptr, mode, size);
    }
}

pub(crate) fn unlocking(ptr: u64, mode: u8, size: u64) {
    if let Some(pool) = POOL.get() {
        pool.unlocking(ptr, mode, size);
    }
}

/// The title buffer that holds `address`, its padding included, and where the next one of its area starts; `None` outside the areas. No lock.
#[inline]
pub(crate) fn title_buffer(address: u64) -> Option<(Option<crate::fixed::alias::Bytes>, Option<u64>)> {
    if !in_window(address) {
        return None;
    }
    let pool = POOL.get()?;
    Some(pool.live.around(pool.place(address), address))
}

/// Bytes from `address` to the end of the title buffer there, none where no title buffer lies; `None` outside the areas.
pub(crate) fn left_in_title_buffer(address: u64) -> Option<Option<u64>> {
    let pool = POOL.get().filter(|_| in_window(address))?;
    Some(pool.book().holding(address).and_then(|(start, buffer, _)| (start + buffer.asked).checked_sub(address)).filter(|&left| left > 0))
}

/// The card's buffer that holds title address `at`, and the place in it. For the card tests.
#[doc(hidden)]
pub fn on_card(at: u64) -> Option<(vesuvite_gpu_abi::BufferId, u64)> {
    let area = crate::fixed::answer(at).filter(|_| in_window(at))?;
    Some((area.buffer, area.offset(at)))
}

/// Whether all of `[at, at + len)` is card-only memory with RAM on the CPU side that has the title's bytes ([`ordered`]).
pub(crate) fn cpu_reads(at: u64, len: u64) -> bool {
    in_window(at) && POOL.get().is_some_and(|pool| (at / 4096..=(at + len.max(1) - 1) / 4096).all(|page| pool.ordered.holds(page * 4096)))
}

/// The kernel is to write title memory `[at, at + len)`: a closed page would fail its write, not fault. What was opened goes to [`kernel_wrote`]; an error (said, counted) if a page did not open, and then nothing may be written.
pub(crate) fn kernel_writes(at: u64, len: u64) -> Result<Option<Opened>, PagesRefused> {
    let Some(pool) = POOL.get().filter(|_| at < BUFFER_AREAS.end() && at.saturating_add(len) > BUFFER_AREAS.at) else { return Ok(None) };
    if let Some(opened) = pool.ordered.kernel_writes(at, at.saturating_add(len)) {
        return Ok(Some(opened));
    }
    let refused = KERNEL_REFUSED.hit();
    if should_warn_pow2(refused) {
        tracing::error!(at = format_args!("{at:#x}"), len, refused, "areas: the pages for a read into a buffer did not open; the read fails before it began (counted; said at each count that doubles)");
    }
    Err(PagesRefused)
}

/// The kernel's write that [`kernel_writes`] opened pages for is done, whole, in part or not at all.
pub(crate) fn kernel_wrote(opened: Opened) {
    if let Some(pool) = POOL.get() {
        pool.ordered.kernel_wrote(opened);
    }
}

/// A send of the title's `len` bytes at `at` to card-only memory, which held `range`, never ran ([`Pool::send_again`]).
pub(crate) fn send_again(at: u64, len: u64, range: &(dyn std::any::Any + Send + Sync)) -> bool {
    POOL.get().zip(range.downcast_ref::<Lease>()).is_some_and(|(pool, lease)| pool.send_again(at, len, lease))
}

/// What the title wrote to buffers of [`Kind::Ordered`] goes up ahead of the lists of the submission being prepared.
pub(crate) fn send_written() {
    if let Some(pool) = POOL.get() {
        pool.send_written();
    }
}

/// The layer reads title memory at `src`: done here by streaming loads (counted) if it is mapped card memory, refused (counted) if only the card has it. `None` for any other memory.
#[inline]
pub(crate) fn read(src: usize, dst: &mut [u8]) -> Option<bool> {
    if !in_window(src as u64) {
        return None;
    }
    if wc::holds(src) && wc::holds(src + dst.len().max(1) - 1) {
        // SAFETY: mapped card memory from the start of the process to its end, and `dst` is the caller's.
        unsafe { wc::copy(dst.as_mut_ptr(), src as *const u8, dst.len()) };
        return Some(true);
    }
    if closed::holds(src) && !cpu_reads(src as u64, dst.len() as u64) {
        let asked = CARD_READ.hit();
        if should_warn_pow2(asked) {
            tracing::error!(at = format_args!("{src:#x}"), len = dst.len(), asked, "areas: the layer asked to read a card-only buffer with the CPU, refused (counted)");
        }
        return Some(false);
    }
    None
}

/// The ranges waiting to be zeroed, for the submission being prepared: by the areas' buffers.
pub(crate) fn take_zeros() -> Vec<Zeros> {
    let Some(pool) = POOL.get() else { return Vec::new() };
    let ranges = std::mem::take(&mut *pool.zeros.lock().unwrap_or_else(|e| e.into_inner()));
    by_buffer(ranges)
}

fn by_buffer(mut ranges: Vec<(u64, u64)>) -> Vec<Zeros> {
    ranges.sort_unstable();
    let mut zeros: Vec<Zeros> = Vec::new();
    for (from, to) in ranges {
        let Some(area) = crate::fixed::answer(from) else {
            vesuvite_core::invariant_failed!("gpu.areas", "zeros_outside", "a range to zero at {from:#x} is in no area");
            continue;
        };
        let base = area.span().0;
        match zeros.last_mut().filter(|z| z.base == base) {
            Some(z) => z.ranges.push((from - base, to - from)),
            None => zeros.push(Zeros { buffer: Some(area.buffer), base, ranges: vec![(from - base, to - from)] }),
        }
    }
    zeros
}

/// A submission that was to zero `ranges` never ran: the next one takes them.
pub(crate) fn zero_again(ranges: impl Iterator<Item = (u64, u64)>) {
    if let Some(pool) = POOL.get() {
        pool.zeros.lock().unwrap_or_else(|e| e.into_inner()).extend(ranges);
    }
}

#[cfg(test)]
mod tests;
