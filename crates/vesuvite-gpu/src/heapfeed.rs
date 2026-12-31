//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far are taken ([`take_for_send`]) and go to the copy queue with the submission's other copies (`Host::submit`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! Each thread queues in a lane of its own, so threads that record never
//! wait for each other; a send takes what all of them queued, in the order
//! of the announcements ([`lanes`]). Only the check, the reconciling and the
//! census put announcements one after another ([`checking`]).
//!
//! Every build, `VSV_HEAP_CHECK=1` ([`Verify`] too): the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. Diagnostics builds, too: at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};
use std::time::Instant;

use vesuvite_gpu_abi::BufferId;

use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

type CardBuffer = BufferId;
type HostBuffer = crate::host::OwnedBuffer;

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The title's job wrote back all that a frame heap holds, whoever wrote it.
    WriteBackAll,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::WriteBackAll => "the write-back of a whole frame heap",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 10;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the title-side hooks are in: the heap is fed from its first use on. Without them no title runs (`vesuvite`'s run asks).
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): the heap can be fed, or the process ends. There
/// is no other way: a copy of a buffer of the heap for itself has the 12-byte
/// typed views on it off its elements two times in three (the title places
/// them on 16 bytes), and shaders that read nothing there hang the card.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if made() {
        return true;
    }
    if let Err(why) = can_feed(start, len) {
        crate::fixed::stop(&format!("the title's graphics heap, asked for at {start:#x}+{len:#x}: {why}"));
    }
    true
}

fn can_feed(start: u64, len: u64) -> Result<(), String> {
    let room = vesuvite_gpu_abi::graphics_heap::ROOM;
    if !room.holds(start, len) {
        return Err(format!("it is not in {:#x}..{:#x}, where its card memory was made", room.at, room.end()));
    }
    if !on() {
        return Err("the heap events' hooks, the title's statements that a range of the heap is written, are not all in (`apps/vesuvite` `heap_events`)".into());
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        return Err("the runtime's views do not show all of its memory".into());
    }
    Ok(())
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    LANES.range().is_some()
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// Every thread's lane, for the title's one graphics heap.
static LANES: Lanes = Lanes::new();

/// What the title writes back whole of it each frame.
static RESENT: Resent = Resent::new();

/// What the check keeps ([`checking`]). Its lock is taken before any lane's, and by no announcement without a check.
struct Checks {
    /// The heap's named parts ([`regions`]), for the check's report.
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    model: Option<Vec<u8>>,
    /// The write watch against the announcements.
    verify: Verify,
    /// The differing ranges of lists' reads being followed to the
    /// announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
    /// With the census (`crate::droptrap::census`): the ranges by the submission that carries their latest bytes ([`Lag`]).
    #[cfg(feature = "diagnostics")]
    lag: Lag,
}

impl Checks {
    const fn new() -> Checks {
        Checks {
            regions: Vec::new(),
            model: None,
            verify: Verify::new(),
            #[cfg(feature = "diagnostics")]
            follow: Follow::new(),
            #[cfg(feature = "diagnostics")]
            lag: Lag::new(),
        }
    }

    /// Ahead of the first fill's read of `[start, end)`.
    fn begin(&mut self, start: usize, end: usize) {
        if verify_on() {
            self.verify.baseline(start, end, crate::watch::writes);
        }
        if check_on() {
            self.model = Some(vec![0; end - start]);
        }
    }

    /// The first fill is queued.
    fn filled(&mut self, start: usize, end: usize) {
        if check_on() {
            tracing::info!(
                watched_bytes = self.verify.watched_bytes(),
                unwatched_bytes = (end - start) as u64 - self.verify.watched_bytes(),
                "the fed graphics heap's check (VSV_HEAP_CHECK=1): at each flip, title memory against what went up and \
                 the write watch's written pages against the announcements, read-only and counted"
            );
        }
        #[cfg(feature = "diagnostics")]
        if crate::droptrap::census() {
            self.lag.carried(start, end, crate::host::started() + 1);
        }
    }

    /// `[from, to)` of the heap from `start` was queued for an announcement `event`; `record`ed as the title's.
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    fn announced(&mut self, start: usize, from: usize, to: usize, event: Event, record: bool) {
        if record {
            self.verify.announced(from, to);
        }
        #[cfg(feature = "diagnostics")]
        if let Checks { follow, model: Some(model), .. } = self {
            follow.stated(from, to, event, model, start);
        }
    }
}

static CHECKS: Mutex<Checks> = Mutex::new(Checks::new());

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `VSV_HEAP_CHECK=1`: the counted checker of what went up against title memory and the write watch, at each flip (every build) and at each list's submission (diagnostics builds).
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VSV_HEAP_CHECK").is_some_and(|v| v == "1"))
}

fn reconcile_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VSV_HEAP_RECONCILE").is_some_and(|v| v == "1"))
}

fn verify_enabled(check: bool, reconcile: bool) -> bool {
    check || reconcile
}

fn verify_on() -> bool {
    verify_enabled(check_on(), reconcile_on())
}

fn checks() -> MutexGuard<'static, Checks> {
    CHECKS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Idle upload arenas go back.
pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = LANES.trim(finished, now);
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

/// Reads of title memory that faulted, and the microseconds sends took to take the queued copies, since the last frame line.
static FAULTED: AtomicU64 = AtomicU64::new(0);
static TAKE_US: AtomicU64 = AtomicU64::new(0);

/// The lanes' upload arenas made since the start, in bytes: idle ones go back, so a number that goes on growing says that they are made again and again.
static ARENAS_MADE: AtomicU64 = AtomicU64::new(0);

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    if arena {
        ARENAS_MADE.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read; a range the kernel cannot read either is not taken (false): the caller counts it ([`unreadable`]) and queues nothing for it.
fn take(src: usize, dst: *mut u8, len: usize) -> bool {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return true;
    }
    FAULTED.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `dst` is mapped upload memory of `len` bytes cut for this read alone, under its lane's lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    crate::host::read_title(src as *const u8, into)
}

/// Told of each piece of an announcement: queued, or not (unreadable, no upload memory, no card buffer yet).
trait PieceSink {
    fn succeeded(&mut self, a: usize, b: usize);
    fn failed(&mut self, a: usize, b: usize);
}

impl PieceSink for () {
    fn succeeded(&mut self, _: usize, _: usize) {}
    fn failed(&mut self, _: usize, _: usize) {}
}

impl PieceSink for QueueOutcome {
    fn succeeded(&mut self, a: usize, b: usize) {
        self.succeeded.push((a, b));
    }
    fn failed(&mut self, a: usize, b: usize) {
        self.failed.push((a, b));
    }
}

/// What an announcement does outside its lane: read title memory, say a range unreadable, make upload memory, say a range found none ([`Title`]; tests stand in their own).
trait TitleIo: Card {
    fn read(&self, src: usize, dst: *mut u8, len: usize) -> bool;
    fn unreadable(&self, bytes: u64);
    fn make(&self, want: Want) -> Option<Made>;
    fn no_upload_memory(&self, bytes: u64);
}

/// Title memory and the host, as announcements meet them.
struct Title;

impl TitleIo for Title {
    fn read(&self, src: usize, dst: *mut u8, len: usize) -> bool {
        take(src, dst, len)
    }
    fn unreadable(&self, bytes: u64) {
        unreadable(bytes);
    }
    fn make(&self, want: Want) -> Option<Made> {
        want.make()
    }
    fn no_upload_memory(&self, bytes: u64) {
        no_upload_memory(bytes);
    }
}

/// What did not go up, since the start: ranges of title memory that could not be read and their bytes; ranges that found no upload memory and their bytes.
static FAILED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const UNREAD: usize = 0;
const NO_UPLOAD: usize = 2;
/// The frame [`failed`] last said a line for.
static FAILED_SAID: AtomicU64 = AtomicU64::new(u64::MAX);

/// A range of `bytes` bytes did not go up, for `why` at `what` ([`UNREAD`], [`NO_UPLOAD`]): counted, and an error said at most once a frame with the counts since the start; the card's copy keeps what it held.
fn failed(what: usize, bytes: u64, why: &str) {
    FAILED[what].fetch_add(1, Ordering::Relaxed);
    FAILED[what + 1].fetch_add(bytes, Ordering::Relaxed);
    let frame = crate::queue::presented();
    if FAILED_SAID.swap(frame, Ordering::Relaxed) != frame {
        tracing::error!(
            frame,
            unread_ranges = FAILED[UNREAD].load(Ordering::Relaxed),
            unread_bytes = FAILED[UNREAD + 1].load(Ordering::Relaxed),
            no_upload_ranges = FAILED[NO_UPLOAD].load(Ordering::Relaxed),
            no_upload_bytes = FAILED[NO_UPLOAD + 1].load(Ordering::Relaxed),
            "the fed graphics heap: a range did not go up, the card keeps what it held ({why}; said once a frame, counted since the start)"
        );
    }
}

/// `bytes` of the heap found no upload memory: they did not go up.
fn no_upload_memory(bytes: u64) {
    failed(NO_UPLOAD, bytes, "no upload memory");
}

/// `bytes` of the heap could not be read from title memory: they did not go up.
fn unreadable(bytes: u64) {
    crate::titleread::note_unreadable(crate::titleread::Site::HeapFeed);
    failed(UNREAD, bytes, "title memory could not be read");
}

/// The fed heap `shadow` (`Shadow::fed`) is made: its whole range goes up from title memory, and announcements are its from then on ([`Lanes::fill`]). False if no upload memory could be had for it (the heap is then not fed), or if another fill came first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let range = (start as usize, (start + len) as usize);
    let heap = crate::backend::backend().and_then(|b| b.graphics_heap()).filter(|heap| heap.buffer == shadow.buffer && heap.is_of(start, len));
    let card = heap.and_then(|heap| heap.cpu).map(std::num::NonZeroUsize::get);
    // (Before the range: a caller that finds the range finds the copy.)
    let filled = LANES.fill(range, card, &CHECKS, &Title, || {
        let _ = FED.set(shadow.clone());
    });
    if filled {
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        match card {
            Some(_) => tracing::info!("the title's graphics heap: write-backs into the frame heaps and released transient pages are written into the card's memory with no copy, once the lists of their last use have left the card"),
            None => tracing::warn!("the title's graphics heap: the CPU has no mapping of its card memory; every write of the title's goes up as a copy"),
        }
    }
    filled
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy.
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // No lock: `fill` sets `FED` to `heap`'s Arc before it publishes `RANGE` (`:428-432`).
    held(holds(start, len), &FED)
}

/// What `fed` holds if `within`, with no lock ([`holding`]).
fn held<T: Clone>(within: bool, fed: &OnceLock<T>) -> Option<T> {
    if within { fed.get().cloned() } else { None }
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    LANES.range().is_some_and(|(start, end)| at >= start as u64 && at.saturating_add(len) <= end as u64)
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made.
pub(crate) fn card_buffer() -> Option<(CardBuffer, u64, u64)> {
    let (start, end) = LANES.range()?;
    Some((FED.get()?.buffer, start as u64, (end - start) as u64))
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    while let Some((a, b)) = next_outside(at, to, skip) {
        out.push((a, b));
        at = b;
    }
    out
}

/// The first piece of `[at, to)` outside the ranges in `skip` (sorted and apart), with nothing allocated: [`outside`] one piece at a time.
fn next_outside(mut at: usize, to: usize, skip: &[(usize, usize)]) -> Option<(usize, usize)> {
    let mut i = skip.partition_point(|&(_, b)| b <= at);
    while let Some(&(a, b)) = skip.get(i)
        && a <= at
    {
        at = at.max(b);
        i += 1;
    }
    (at < to).then(|| (at, skip.get(i).map_or(to, |&(a, _)| a.min(to))))
}

/// These bytes of title memory, `[address, address + len)`, are final now (`event`: the title's announcement), from any title thread: cut to the heap's range, their copy into the card buffer is queued ahead of the next host submission; what lies in the card's own ranges ([`cards_own`]) is refused, and before the card buffer is made they are dropped (both counted; its first fill carries them). A thread queues in a lane of its own ([`Lanes`]); a later copy of the same bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    written_inner(address, len, event, true, &mut ());
}

#[derive(Default)]
struct QueueOutcome {
    succeeded: Vec<(usize, usize)>,
    failed: Vec<(usize, usize)>,
}

fn written_inner<S: PieceSink>(address: usize, len: usize, event: Event, record_announced: bool, sink: &mut S) {
    if len == 0 || !on() {
        return;
    }
    if LANES.range().is_some_and(|(start, end)| address >= end || address.saturating_add(len) <= start) {
        return;
    }
    // Ahead of the lock, and not under it ([`direct::Card::left`]): what is reaped may write a value a list leaves into the heap, which is announced here, under the reaping's own lock. That one never goes straight and asks nothing of the card.
    if checking() && event != Event::Layer {
        crate::host::reap_completed();
    }
    // With a check, announcements go one after another: their records are in the order of their copies.
    let mut checks = checking().then(checks);
    let checked = checks.as_deref_mut().map(|checks| Checked { checks, record: verify_on() && record_announced });
    RESENT.announce(&LANES, lanes::mine(), address, len, event, checked, sink, &Title);
}

/// Whether announcements are recorded: the check, the reconciling, or (diagnostics) the census.
fn checking() -> bool {
    #[cfg(feature = "diagnostics")]
    let census = crate::droptrap::census();
    #[cfg(not(feature = "diagnostics"))]
    let census = false;
    verify_on() || census
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    if LANES.range().is_some_and(|(start, end)| at < end && at.saturating_add(len) > start) {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    LANES.set_own(joined);
}

/// Whether some byte of `[address, address + len)` is one that the card alone writes ([`cards_own`]), or that a list was declared to write, sent or not, in the time of the list live as `reader` or by one that lives (`turns`): title memory does not have it. `reader` 0: for whoever reads now.
pub(crate) fn may_be_the_cards(address: u64, len: u64, reader: u64) -> bool {
    let (from, to) = (address as usize, address.saturating_add(len) as usize);
    let own = LANES.own();
    own.get(own.partition_point(|&(_, end)| end <= from)).is_some_and(|&(start, _)| start < to)
        || LANES.direct.lines().is_some_and(|lines| lines.any_is_the_cards(from, to, reader))
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    if check_on() {
        let mut checks = checks();
        if checks.regions.len() != named.len() || checks.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            checks.regions = named.to_vec();
        }
    }
}

/// The title writes `[from, to)` of the heap back whole each frame, whatever changed in it: only that goes up ([`resent`]). Told at each flip.
pub fn written_back_whole(from: usize, to: usize) {
    if from < to {
        RESENT.set(from, to);
    }
}

/// A draw binds title address `address` as a root view, for the program `name` names, which may write it there if `writes`: counted if it lies in the buffer of a frame heap's ring of two that is not the one filled now ([`direct`]).
#[inline]
pub(crate) fn root_view(address: u64, writes: bool, name: impl Fn() -> String) {
    if writes {
        history::root_writes(address as usize, &name);
    }
    history::root_reads(address as usize, &name);
    if LANES.direct.is_late(address as usize) {
        direct::late_view(address, name());
    }
}

/// Programs of the list live as `by` may write `[address, address + len)` of the heap on the card. Whether the list is to keep that for its submission ([`take_for_send`]).
#[track_caller]
#[must_use]
pub(crate) fn card_writes(address: u64, len: u64, by: u64) -> bool {
    history::list_writes(address as usize, (address + len) as usize, std::panic::Location::caller());
    RESENT.card_writes(address as usize, len as usize, std::panic::Location::caller());
    if len as usize > lines::DECLARED_MOST {
        no_size::declared(address, len, std::panic::Location::caller());
    }
    LANES.direct.lines().is_some_and(|lines| lines.takes(address as usize, (address + len) as usize, by))
}

/// The next list of the submission being prepared, in the order they run, live as `by`, writes each of `writes` on the card (kept as [`card_writes`] said).
pub(crate) fn list_goes(writes: &[(usize, usize)], by: u64) {
    if let Some(lines) = LANES.direct.lines() {
        writes.iter().for_each(|&(from, to)| lines.goes(from, to, by));
    }
}

/// Whether a list that went ([`list_goes`]) in the time of the list live as `reader`, or that lives, writes a word of `[from, to)`: title memory does not have it.
pub(crate) fn a_list_that_went_writes(from: usize, to: usize, reader: u64) -> bool {
    LANES.direct.lines().is_some_and(|lines| lines.went(from, to, reader))
}

/// Lists whose writes [`take_for_send`] was given never ran.
pub(crate) fn lists_never_ran() {
    if let Some(lines) = LANES.direct.lines() {
        lines.never_ran();
    }
}

/// Copies [`take_for_send`] gave a submission never reached the card (said by the host).
pub(crate) fn unsent() {
    if let Some(lines) = LANES.direct.lines() {
        lines.forget();
    }
    RESENT.forget();
}

/// The title's frame heaps flipped, and `buffers` are the ones they turn through: the ones it fills from here on take its write-backs with no copy ([`direct`]). Told at each flip, once it is done.
pub fn turned(buffers: &[FrameBuffer]) {
    if made() {
        LANES.direct.turned(buffers, Title.readers());
        on_card::turned();
        history::turned();
    }
}

/// The title's frame heaps flipped (after the flip's own [`written`] calls): with the check, [`check`], the flip counted ([`FLIPS`]), [`verify_flip`], and in diagnostics builds the followed ranges settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if crate::droptrap::census() && made() {
        checks().lag.landed(crate::host::finished());
    }
    if verify_on() && on() && made() {
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        verify_flip(flips);
        if check_on() {
            check();
            #[cfg(feature = "diagnostics")]
            {
                let lines = checks().follow.flipped(flips);
                for line in lines {
                    tracing::debug!("{line}");
                }
            }
        }
    }
}

mod direct;
use direct::Card;
pub use direct::FrameBuffer;

mod declared;
mod turns;
mod lines;
mod no_size;
pub(crate) use no_size::name as name_no_size;

mod resent;
use resent::Resent;

pub mod on_card;
pub(crate) mod history;

mod lanes;
pub(crate) use lanes::Queued;
use lanes::{Checked, Lanes};

mod verify;
use verify::*;

#[cfg(feature = "diagnostics")]
mod program;
#[cfg(feature = "diagnostics")]
pub use program::*;

mod reads_sent;
#[allow(unused_imports)]
pub use reads_sent::*;

mod settle;
#[allow(unused_imports)]
pub use settle::*;

mod follow;
#[allow(unused_imports)]
pub use follow::*;

mod compare;
#[allow(unused_imports)]
pub use compare::*;

mod report;
#[allow(unused_imports)]
pub use report::*;

mod handoff;
use handoff::{lie, lie_line};

/// Coalesces contiguous `(src_buf, src_off, dst_off, len)` slices in place while preserving queue order and skipping empty slices.
fn coalesce_contiguous(mut queued: Vec<Queued>) -> Vec<Queued> {
    let mut write = 0usize;
    for read in 0..queued.len() {
        if queued[read].len == 0 {
            continue;
        }
        if write > 0 {
            let (left, right) = queued.split_at_mut(read);
            let prev = &mut left[write - 1];
            let cur = &right[0];
            if prev.buffer == cur.buffer
                && prev.offset.checked_add(prev.len) == Some(cur.offset)
                && prev.at.checked_add(prev.len) == Some(cur.at)
                && prev.len.checked_add(cur.len).is_some()
            {
                prev.len += cur.len;
                continue;
            }
        }
        if write != read {
            queued.swap(write, read);
        }
        write += 1;
    }
    queued.truncate(write);
    queued
}

/// The copies queued by now, for submission `number`, contiguous ones joined; and the card buffer. Its lists write each of `writes` on the card (kept as [`card_writes`] said).
pub(crate) fn take_for_send(number: u64, writes: &[(usize, usize)]) -> Option<(Vec<Queued>, CardBuffer)> {
    let buffer = FED.get()?.buffer;
    // First what is the card's, then the copies: one the title's job queued without knowing goes ahead of these lists, not behind them.
    if let Some(lines) = LANES.direct.lines() {
        lines.stamp(writes);
    }
    if !LANES.has_queued() {
        return None;
    }
    let taking = Instant::now();
    let queued = LANES.take(number);
    TAKE_US.fetch_add(taking.elapsed().as_micros() as u64, Ordering::Relaxed);
    if queued.is_empty() {
        return None;
    }
    if crate::cardzones::times() {
        lie(&queued);
    }
    let coalesced = coalesce_contiguous(queued);
    (!coalesced.is_empty()).then_some((coalesced, buffer))
}

/// Whether copies wait for a submission.
#[cfg(test)]
pub(crate) fn queued_for_test() -> bool {
    LANES.has_queued()
}

/// The heap's lines over title addresses `[start, end)` alone, for a test in its own process; nothing goes up.
#[cfg(test)]
pub(crate) fn lines_for_test(start: usize, end: usize) {
    LANES.direct.open((start, end), 0, direct::Readers { recording: 0, submission: 0 });
}

/// A flip of the title's frame heaps, for the lines alone.
#[cfg(test)]
pub(crate) fn flip_for_test() {
    LANES.direct.turned(&[], direct::Readers { recording: 0, submission: 0 });
}

#[cfg(test)]
mod direct_tests;
#[cfg(test)]
mod lanes_tests;
#[cfg(test)]
mod lines_tests;
#[cfg(test)]
mod resent_tests;
#[cfg(test)]
mod verify_tests;
