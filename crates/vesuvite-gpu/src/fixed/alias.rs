//! The title's alias pool on the card: one reserved buffer over the pool's whole window, made at start and kept over frame resets, with memory where the pool's title buffers lie. Every title buffer is a part of it, at its own address.
//!
//! **The addresses.** The title adds up the sizes of all resources of the pool and lays them end to end (0x142473ec8), so no two share an address; under them it maps few pages, again and again. Its render targets and other textures are images of their own here (`crate::resource`): their addresses hold nothing. So the card has memory for the title buffers alone, in chunks of [`CHUNK`], and the window may be as large as the largest request.
//!
//! **Past a title buffer** a read finds the next one, if one lies there, else 0. (On the console it finds whatever resource the title laid there.)
//!
//! **Contents.** On the console a new title buffer holds whatever lay in its pages. Here it reads zeros, as each had a zeroed buffer of its own before this: the card zeroes it ahead of the next submission. That is ours, not the console's.
//!
//! **Release.** A title buffer's chunks lose their memory once the lists and submissions of its last release are done and nothing else lies in them for a while (`crate::sparse`).
//!
//! A card with little memory, or a driver that cannot hold such a buffer (`crate::cardmem::driver_lack`), has none of this: the pool's resources share memory there (`crate::poolheap`), each title buffer with a buffer of its own.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use arc_swap::ArcSwapOption;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::address_map::ALIAS_POOL;
use vesuvite_gpu_abi::BufferId;

use super::Heap;
use crate::shader_interface::{RefusalKind, StartRefused};
use crate::shadow::Shadow;
use crate::sparse::{Class, Span, Sparse};

const GRANULE: u64 = 64 << 10;
/// What of the pool gets memory together.
const CHUNK: u64 = 2 << 20;

/// The pool's buffer on the card and its memory, once made.
struct Pool {
    buffer: BufferId,
    memory: Arc<Sparse>,
}

static MADE: OnceLock<Pool> = OnceLock::new();

static NO_MEMORY: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.fixed", "alias_pool_no_memory").what("title buffers of the alias pool the card had no memory for: they read 0 and keep nothing");

static OVER_LIVE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.fixed", "alias_pool_over_live").what("title buffers of the alias pool made over another that is still there");
static NOT_ZEROED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.fixed", "alias_pool_not_zeroed").what("submissions that did not zero the ranges of new title buffers of the alias pool");
/// Title buffers alive as (start, end), in order: what binds read, with no lock. A change puts another list in its place, under [`BOOK`].
static LIVE: ArcSwapOption<Vec<Bytes>> = ArcSwapOption::const_empty();
static FREED_WHILE_HELD: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.lists", "alias_pool_freed_while_held")
    .what("frees of the alias pool while the title's lists held packets, whose root views find other lengths then");

/// How often the title freed the pool.
static FREED: AtomicU64 = AtomicU64::new(0);

static ZEROED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) type Bytes = (u64, u64);

/// A title buffer: its end, and its memory.
struct Live {
    end: u64,
    memory: Option<Span>,
}

#[derive(Default)]
struct Book {
    /// By start and resource.
    live: BTreeMap<(u64, usize), Live>,
    /// To be zeroed ahead of the next submission.
    zeros: Vec<Bytes>,
    /// Title buffers registered since the start, and the most at once.
    made: u64,
    peak: usize,
}

static BOOK: Mutex<Book> =
    Mutex::new(Book { live: BTreeMap::new(), zeros: Vec::new(), made: 0, peak: 0 });

fn book() -> MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

/// What is left of `ranges` outside `by`.
fn without(ranges: Vec<Bytes>, by: Bytes) -> Vec<Bytes> {
    let cut = |(from, to): Bytes| [(from, to.min(by.0)), (from.max(by.1), to)];
    ranges.into_iter().flat_map(cut).filter(|r| r.0 < r.1).collect()
}

impl Book {
    /// Title buffer `resource` lies at `[start, end)` from now on, with `memory` under it, to be zeroed where no other one alive lies. Gives the live title buffer it was made over, if any, and what lay there under the same name.
    fn registered(&mut self, resource: usize, start: u64, end: u64, memory: Option<Span>) -> (Option<Bytes>, Option<Live>) {
        let old = self.live.remove(&(start, resource));
        let end = end.next_multiple_of(GRANULE);
        let met: Vec<Bytes> = self.alive().into_iter().filter(|r| r.0 < end && start < r.1).collect();
        let new = met.iter().fold(vec![(start, end)], |left, &live| without(left, live));
        self.zeros.extend(new);
        self.live.insert((start, resource), Live { end, memory });
        self.made += 1;
        self.peak = self.peak.max(self.live.len());
        (met.first().copied(), old)
    }

    /// The buffers alive, for [`LIVE`].
    fn alive(&self) -> Vec<Bytes> {
        self.live.iter().map(|(&(from, _), live)| (from, live.end)).collect()
    }

    fn publish(&self) {
        LIVE.store(Some(Arc::new(self.alive())));
    }
}

/// The innermost title buffer of `live` that holds `address`, and where the next one behind it starts.
pub(crate) fn around(live: &[Bytes], address: u64) -> (Option<Bytes>, Option<u64>) {
    let holding = live[..live.partition_point(|r| r.0 <= address)].iter().rfind(|r| address < r.1).copied();
    let next = holding.and_then(|r| live.get(live.partition_point(|b| b.0 < r.1)).map(|b| b.0));
    (holding, next)
}

/// [`around`] over the buffers alive now.
fn around_now(address: u64) -> (Option<Bytes>, Option<u64>) {
    LIVE.load().as_ref().map_or((None, None), |live| around(live, address))
}

/// The title buffer that holds `address` of the pool, and where the next one starts; `None` outside the pool, or with no pool on the card.
#[inline]
pub(super) fn title_buffer(address: u64) -> Option<(Option<Bytes>, Option<u64>)> {
    (ALIAS_POOL.holds(address, 1) && MADE.get().is_some()).then(|| around_now(address))
}

/// Takes the pool's window on the card. Right after the first segment of list memory; an error ends the start. The line for the start-up summary.
pub fn alias_pool_at_start() -> Result<String, StartRefused> {
    if let Some(why) = crate::cardmem::switch_refused() {
        return Err(StartRefused::of(RefusalKind::Switch, why));
    }
    if crate::cardmem::share_pool() {
        let why = crate::cardmem::why_small();
        if let Some(lack) = crate::cardmem::driver_lack() {
            tracing::warn!(lack, "fixed[alias]: the driver cannot hold the pool in buffers of its own; the game runs as on a card with little memory");
        }
        tracing::info!(why, "fixed[alias]: none, the pool's resources share memory on this card");
        return Ok(format!("alias pool     shared memory ({why})"));
    }
    made_at_start().map_err(|why| StartRefused::of(RefusalKind::Addresses, why))
}

fn made_at_start() -> Result<String, String> {
    let failed = |error| format!("the alias pool's window of {} GiB could not be made on the card: {error}", ALIAS_POOL.len >> 30);
    let backend = crate::backend::backend().ok_or("no backend")?;
    let (buffer, card) = backend.create_reserved_buffer_at(ALIAS_POOL.len, ALIAS_POOL.at).map_err(failed)?;
    if card != ALIAS_POOL.at {
        let refused = Heap::Alias.refused();
        tracing::error!(title = format_args!("{:#x}", ALIAS_POOL.at), card = format_args!("{card:#x}"), refused, "fixed[alias]: the driver put the pool at another card address than the title's (counted)");
    }
    backend.set_buffer_debug_name(buffer, "the title's alias pool");
    // For 12-byte elements: 64 KiB is 4 bytes past a whole number of them, so of three lines one is a grid for any title buffer.
    let mut grids = [(0, buffer); 2];
    for (grid, line) in grids.iter_mut().zip([1, 2]) {
        *grid = (line * GRANULE, backend.create_reserved_buffer(ALIAS_POOL.len - line * GRANULE, 0).map_err(failed)?);
        backend.set_buffer_debug_name(grid.1, "the title's alias pool, for elements of 12 bytes");
    }
    super::insert(Shadow::fixed(buffer, card, ALIAS_POOL.at, ALIAS_POOL.len).card_only(grids), None);
    let others = grids.map(|(from, buffer)| (buffer, (from / GRANULE) as u32)).to_vec();
    let _ = MADE.set(Pool { buffer, memory: Sparse::over(buffer, others, ALIAS_POOL.len, CHUNK, Class::AliasPool) });
    let refused = Heap::Alias.elsewhere().get();
    Ok(format!("alias pool     {} GiB of addresses at card address {card:#x} (title {:#x}), refused {refused}; memory as its buffers are made", ALIAS_POOL.len >> 30, ALIAS_POOL.at))
}

/// The title made a buffer over `[start, start + len)`.
pub(crate) fn registered(resource: usize, start: u64, len: u64) {
    let Some(pool) = MADE.get().filter(|_| ALIAS_POOL.holds(start, len) && len != 0) else { return };
    // Its memory ahead of its zeros: a send maps what was asked for before it, and zeroes what was noted before that.
    let memory = pool.memory.span(start - ALIAS_POOL.at, len);
    if memory.is_none() {
        let refused = NO_MEMORY.hit();
        if should_warn_pow2(refused) {
            tracing::error!(start = format_args!("{start:#x}"), len, refused, "alias pool: the card has no memory for a title buffer; it reads 0 and keeps nothing (counted; said at each count that doubles)");
        }
    }
    let (met, old) = {
        let mut book = book();
        let changed = book.registered(resource, start, start + len, memory);
        book.publish();
        changed
    };
    let_go(old);
    if let Some((from, to)) = met {
        let over = OVER_LIVE.hit();
        if should_warn_pow2(over) {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                len,
                live = format_args!("{from:#x}+{:#x}", to - from),
                over,
                "alias pool: a title buffer was made over one that is still there; both have the same bytes, and the shared ones are not zeroed (counted)"
            );
        }
    }
}

/// The memory of `gone` title buffers goes once the lists and submissions of now are done. With no lock held.
fn let_go(gone: impl IntoIterator<Item = Live>) {
    let spans: Vec<Span> = gone.into_iter().filter_map(|live| live.memory).collect();
    if !spans.is_empty() {
        crate::frame::retire(spans);
    }
}

/// The title let a buffer at `start` go.
pub(crate) fn unregistered(resource: usize, start: u64) {
    if !ALIAS_POOL.holds(start, 0) {
        return;
    }
    let gone = {
        let mut book = book();
        let gone = book.live.remove(&(start, resource));
        if gone.is_some() {
            book.publish();
        }
        gone
    };
    let_go(gone);
}

/// The title freed the pool's addresses `[at, at + len)` (a frame reset): what it has not released of its buffers there names no memory any more, and the ones it makes next are over nothing.
pub fn pool_freed(at: u64, len: u64) {
    FREED.fetch_add(1, Relaxed);
    if crate::list::pending().is_some() {
        FREED_WHILE_HELD.hit();
        tracing::warn!(at = format_args!("{at:#x}"), len, "alias pool: the title freed it while its lists held packets; root views they bind find other lengths (counted)");
    }
    let gone = {
        let mut book = book();
        let (gone, stay) = std::mem::take(&mut book.live).into_iter().partition::<BTreeMap<_, _>, _>(|((start, _), _)| (at..at + len).contains(start));
        book.live = stay;
        book.publish();
        gone
    };
    let_go(gone.into_values());
}

/// How often the title freed the pool since the start.
pub fn pool_frees() -> u64 {
    FREED.load(Relaxed)
}

/// Bytes from `address` to the end of the pool's title buffer there, `Some(None)` where there is none; `None` outside the pool.
pub(crate) fn left_in_title_buffer(address: u64) -> Option<Option<u64>> {
    (MADE.get().is_some() && ALIAS_POOL.holds(address, 1)).then(|| around_now(address).0.map(|r| r.1 - address))
}

/// Ranges of new title buffers to zero ahead of a submission, as offsets and bytes in `buffer`, whose first byte lies at title address `base`.
#[derive(Debug, Default)]
pub(crate) struct Zeros {
    pub(crate) buffer: Option<BufferId>,
    pub(crate) base: u64,
    pub(crate) ranges: Vec<Bytes>,
}

impl Zeros {
    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// The backend recorded none of them: said, counted. If that poisoned the list, its caller drops the uploads too.
    pub(crate) fn refused(&self) {
        let not_zeroed = NOT_ZEROED.hit();
        if should_warn_pow2(not_zeroed) {
            tracing::error!(ranges = self.ranges.len(), not_zeroed, "alias pool: new title buffers were not zeroed; they start with what lay there (counted; said at each count that doubles)");
        }
    }

    /// They never ran: the next submission takes them again (counted).
    pub(crate) fn dropped(&self) {
        if self.is_empty() {
            return;
        }
        NOT_ZEROED.hit();
        let ranges = self.ranges.iter().map(|&(at, len)| (self.base + at, self.base + at + len));
        if ALIAS_POOL.holds(self.base, 1) {
            book().zeros.extend(ranges);
        } else {
            crate::areas::zero_again(ranges);
        }
    }
}

/// The ranges waiting, for the submission being prepared; ahead of the last send of its tile mappings (`crate::sparse::send`), so that all of them have memory.
pub(crate) fn take_zeros() -> Zeros {
    let Some(buffer) = MADE.get().map(|pool| pool.buffer) else { return Zeros::default() };
    let ranges: Vec<Bytes> = std::mem::take(&mut book().zeros).into_iter().map(|(from, to)| (from - ALIAS_POOL.at, to - from)).collect();
    if !ranges.is_empty() {
        ZEROED[0].fetch_add(ranges.len() as u64, Relaxed);
        ZEROED[1].fetch_add(ranges.iter().map(|r| r.1).sum(), Relaxed);
    }
    Zeros { buffer: Some(buffer), base: ALIAS_POOL.at, ranges }
}

/// The memory line of every ten seconds, the counts since the start.
pub(crate) fn line() {
    let Some(_) = MADE.get() else { return };
    let (live, bytes, made, peak, waiting) = {
        let book = book();
        let bytes = book.alive().iter().map(|r| r.1 - r.0).sum::<u64>();
        (book.live.len(), bytes, book.made, book.peak, book.zeros.len())
    };
    let views = super::past_end::ALIAS.counts();
    let card = crate::hostmem::now().pools[crate::hostmem::Pool::AliasPool as usize][crate::hostmem::Place::Card as usize];
    tracing::info!(
        "fixed[alias]: buffers={live} mb={} card_mb={} made={made} peak={peak} freed={} zeroed_ranges={} zeroed_mb={} zeros_waiting={waiting} not_zeroed={} no_memory={} over_live={} \
         root_views={} root_views_past_end={} sized_past_end={} no_title_buffer={} (graphics heap and list memory: not asked) root_views_not_said={} grid_views={} refused={}",
        bytes >> 20,
        card >> 20,
        pool_frees(),
        ZEROED[0].load(Relaxed),
        ZEROED[1].load(Relaxed) >> 20,
        NOT_ZEROED.get(),
        NO_MEMORY.get(),
        OVER_LIVE.get(),
        views[0],
        views[1],
        views[2],
        views[3],
        super::past_end::not_said(),
        super::GRID_VIEWS.load(Relaxed),
        Heap::Alias.elsewhere().get(),
    );
}

#[cfg(test)]
#[path = "alias_tests.rs"]
mod tests;
