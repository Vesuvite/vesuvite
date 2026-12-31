//! Buffers of streamed memory on the card: pieces of the layer's own
//! buffers, named by addresses of the layer's.
//!
//! **What the title does.** A buffer object (`rage_gpu_buffer`) holds its
//! CPU memory at +0x18 and the address the GPU reads at +0x38 (for bind & 4
//! a constant-view record made from it). The title's `gbuf_create_resource`
//! is the one writer of both for the buffers it creates and those placed in
//! a streamed resource; on the console the two are the same bytes. The
//! streaming allocator's arena (`crate::pager`) holds the system copy of
//! every streamed buffer: the bytes the loader read, final from the place
//! to the release (`crate::streamed`), and a vertex copy's bytes, written
//! at each of its fills.
//!
//! **What is done with it.** The front end replaces `gbuf_create_resource`
//! (`apps/vesuvite` `pieces.rs`): a buffer whose memory lies in the arena
//! gets a piece here ([`make`]), its +0x18 stays the system copy and its
//! +0x38 is the piece's address, and the title's readers of +0x38 as a GPU
//! address (the root view setters, the ray-tracing geometry, its views and
//! resource objects, made from it by the title's own callers) name the
//! piece. Its readers of +0x18 as one are rewritten to read +0x38.
//!
//! - **The address.** A range the front end reserves beside the arena at
//!   start-up, by the same call, and never backs with memory ([`open`]): a
//!   piece's address is a number under the title's 40 bits, held wherever
//!   the title and the layer hold a title address (views, records, the
//!   raw-view directory), told apart by a range test ([`holds`]), and a CPU
//!   access through one faults at once. Each [`LARGE`] bytes of the range
//!   is a slot: a large buffer's, or one of an own buffer's.
//! - **The buffers.** Large buffers: buffers on the card of [`LARGE`]
//!   bytes (one raw-view section, `crate::memory`), which shaders may write
//!   (the compute graph's constants are written by programs), made as they
//!   are needed; pieces take their first [`LARGE`] - [`TAIL`] bytes, so a
//!   read rounded up past a piece at the end (a constant view's size to
//!   256, the packed indices' estimate), or gone wrong by a mesh's header,
//!   stays inside the buffer. A piece
//!   over half of one gets a committed buffer of its own, of its size and
//!   the tail.
//! - **Each buffer lies at its own slot's address on the card**
//!   ([`buffers`]): whole, made ahead of need on a thread of the layer's,
//!   so a piece's address is where the card has it. Card memory; RAM the
//!   card reads at the same address where the card has no room.
//! - **A piece** is a range of one: on 256 bytes (a constant view's
//!   alignment), its length the buffer's count times stride rounded up to
//!   256. Free space per large buffer: a first-fit list in 256-byte units.
//! - **Bytes up.** At the making the system copy's bytes are read into
//!   upload memory on the making thread (a placed buffer's are final then);
//!   a vertex copy's go up again at each fill ([`filled`]). The copies go
//!   to the copy queue ahead of the next host submission, which runs behind
//!   them (`Host::pieces_send`, [`take`]). Upload bytes waiting are bounded
//!   ([`MOST`]): a making past the bound waits for a submission to take
//!   them, at most a second. The table's lock protects the table: upload
//!   memory is made with no lock held and installed under the lock
//!   afterwards ([`upload`]).
//! - **A piece lives as long as its buffer object.** It is made where the
//!   title makes the object's resource (`gbuf_create_resource`) and
//!   released where the title ends it: `gbuf_release`, which every buffer
//!   class's destructor reaches while the object has memory or a resource,
//!   and which the title also calls on an object it will make again
//!   ([`ended`], told by the front end's detour). Some placed objects the
//!   title never ends: their headers are file data in a chunk, gone when
//!   the chunk is used again.
//!   Those are released
//!   with the system copy: every piece whose system range meets memory the
//!   streaming allocator takes back, a block or a small page's slots
//!   (`crate::pager`, [`released`]), whatever the memory was handed out
//!   for. The title releases memory and waits for no GPU work, and
//!   nothing of its ties a release to the lists that name the buffer. So a
//!   released piece's space, and an own buffer's slots, rest ([`Resting`])
//!   until every title list that was made or reset before the release is
//!   done (run, sent and off the card, or reset or released unsent), and
//!   every submission of before: whatever such a list names, also after the
//!   release, it reads the piece's bytes. A list the title keeps open or
//!   unsent holds all the space released since, as it holds everything else
//!   let go (`crate::reclaim::watch_oldest` names it). Only a list reset
//!   after the release that names the piece all the same reads what the
//!   space holds by then, as the console's card reads memory the title has
//!   freed (counted: `stale`).
//! - **Several buffer objects over the same bytes.** The title makes more
//!   than one buffer object over one range, or over a part of another's (a
//!   geometry's vertex buffer and its meshlet descriptors' buffers; the
//!   instance lists of map data, each a part of the data another object
//!   holds). Each object has a piece of its own, with the bytes as they
//!   are at its making: nothing is concluded from two objects' addresses
//!   meeting, as nothing tells whether the earlier one is still the
//!   title's. The title's CPU code writes no placed buffer's bytes after
//!   the load, so the copies are equal; a program's write through one
//!   object is not seen through another (the compute graph's constants,
//!   the one place the title does that, name their source's piece:
//!   [`alias_source`]). The makings over bytes a live piece has are
//!   counted, with those bytes.
//! - **Found** by address (a bind; the layer's reads, [`system`]), by
//!   system range (the release, the fills) and by buffer object (the
//!   compute graph's constants, [`alias_source`]).
//!
//! **A bind.** Each large or own buffer has one host copy object
//! (`Shadow::pieces`), owned (the card's memory is the only holder) and
//! never refreshed; `crate::shadow` `found` answers an address in the range
//! with it ([`answer`]) before anything else, so every path that reaches
//! the card through a title address serves pieces with no change. Shader
//! writes declared into one mark the piece ([`gpu_written`]): it is the
//! GPU's from then on, and nothing is copied back.
//!
//! **Where the layer itself reads or writes memory at an address it was
//! given**, a piece's address is not memory. A read goes to the piece's
//! system copy ([`readable`]), counted when a program was declared to
//! write the piece; a write is refused and counted ([`refused`]); none is
//! expected. A copy to or from a piece is made on the card (`crate::list`
//! `copy_owned`).
//!
//! Diagnostics builds count it in the frame lines ([`report`]), with the
//! title's premises the design rests on.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{BackendError, BufferId, MemoryKind, MemoryPool};

use crate::oneblock::{Blocks, Cuts, Lacks, Making};
use crate::shadow::Shadow;
use crate::titleread::Readout;

type CardBuffer = BufferId;
type HostBuffer = crate::host::OwnedBuffer;

/// A large buffer's bytes, and a slot of the address range.
pub(crate) const LARGE: u64 = 256 << 20;
/// The bytes at the end of every buffer no piece takes: nothing writes them, and they start as zeros, as the whole buffer does. A shader on records reads a mesh's stream at `base + start + number * stride` with no size to stop it, as on the console: a wrong header or number there must read those, not leave the card's memory, which loses the device.
pub(crate) const TAIL: u64 = 36 << 20;
/// The furthest such a read ends behind the mesh's first byte: a start of 25 bits on 4 bytes, 16 bits of vertex number, the largest stride, 12 bytes to the last part of an element, and the longest read there. So it covers a read from the last byte a piece may have. A read whose offset the title's data can carry farther is held inside [`vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL`] by the shader compiler.
pub(crate) const FURTHEST_READ: u64 = 0x1FF_FFFC + 0xFFFF * 60 + 12 + 16;
const _: () = assert!(TAIL >= FURTHEST_READ + UNIT && TAIL >= vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL && TAIL.is_multiple_of(1 << 20));
/// A piece's alignment and unit.
const UNIT: u64 = 256;
/// A piece over this many bytes gets a buffer of its own.
const OWN: u64 = LARGE / 2;
const _: () = assert!(OWN + TAIL <= LARGE);
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const UPLOAD: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;

/// Whether a cut of `len` bytes gets upload memory of its own, not a part of an upload buffer ([`State::cut`]).
fn own_upload(len: u64) -> bool {
    len > OWN_UPLOAD
}
/// The most upload bytes that wait for a submission before a making waits.
const MOST: u64 = 256 << 20;
/// The arena's bytes one entry of the index by system copy stands for.
const REACH: usize = 1 << 16;

/// The reserved range: start and length (0 before [`open`]).
static RANGE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The address range `[base, base + len)` was reserved for pieces (by the
/// front end, beside the arena, before the title runs).
pub fn open(base: usize, len: usize) {
    let slots = len as u64 / LARGE;
    RANGE[0].store(base as u64, Relaxed);
    RANGE[1].store(slots * LARGE, Relaxed);
    *SHADOWS.write().unwrap_or_else(|e| e.into_inner()) = vec![None; slots as usize];
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", slots * LARGE),
        slots,
        "pieces: buffers of streamed memory are named by addresses in this range"
    );
    buffers::make_ahead();
}

/// Ends and joins the thread that makes buffers ahead of need, before the process takes its device down; false where there was none.
pub fn join_worker() -> bool {
    buffers::join_worker()
}

/// Whether `[at, at + len)` starts in the range of pieces' addresses.
#[inline]
pub fn holds(at: u64, len: u64) -> bool {
    let _ = len;
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    at.wrapping_sub(base) < size
}

/// The classes of buffer objects a piece is counted by: the vtables of a
/// buffer placed in a streamed resource (`gbuf_place_from_resource`) and of
/// a vertex buffer (`gbuf_vertex_buffer_create`; in the arena, a vertex
/// copy's). Set by the front end before the title runs.
static CLASSES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub fn classes(placed: usize, vertex: usize) {
    CLASSES[0].store(placed, Relaxed);
    CLASSES[1].store(vertex, Relaxed);
}

/// A piece's kind, by its buffer object's class; for the report only.
/// The class of placed buffers is also that of the title's plain buffer
/// objects whose bind has no vertex, index or constant bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Placed = 0,
    VertexCopy = 1,
    Other = 2,
}

#[cfg(feature = "diagnostics")]
const KINDS: [&str; 3] = ["placed", "vertex copy", "other"];

fn kind_of(vtable: usize) -> Kind {
    if vtable != 0 && vtable == CLASSES[0].load(Relaxed) {
        Kind::Placed
    } else if vtable != 0 && vtable == CLASSES[1].load(Relaxed) {
        Kind::VertexCopy
    } else {
        Kind::Other
    }
}

struct Piece {
    /// Which making this is (a copy queued for an older one is dropped).
    id: u64,
    /// The slot of its buffer, its offset there and its bytes (on 256).
    slot: u32,
    offset: u64,
    len: u64,
    /// The system copy: the buffer object's memory, and the bytes it uses
    /// (count x stride).
    system: usize,
    used: usize,
    object: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: Kind,
    /// A program was declared to write it.
    written: bool,
    /// The [`State::batch`] its last copy up was queued in.
    copies: Option<u64>,
    /// A bind was answered from it (diagnostics).
    #[cfg(feature = "diagnostics")]
    bound: bool,
}

impl Piece {
    fn meets(&self, a: usize, b: usize) -> bool {
        self.system < b && a < self.system + self.used.max(1)
    }
}

/// A released piece's space, free again once no list that may name the piece is left: the submissions started by the release have finished, and its ticket is reached (`crate::reclaim`: the title's lists live then, each from its making or reset to its submission's end, and the queues' batches).
struct Resting {
    started: u64,
    ticket: crate::reclaim::EpochTicket,
    since: Instant,
    bytes: u64,
    /// The piece's own: its copies go up as long as this rests, for the lists that may read them, and are dropped with it.
    copies: Option<u64>,
    rest: Rest,
}

/// What [`State::settle`] took out.
#[derive(Default)]
struct Gone {
    /// Those no piece needs any more.
    buffers: Vec<Buffer>,
    /// Those into space that is free again.
    copies: Vec<crate::host::CopyUp>,
}

/// The bytes that rest now, the most pieces and bytes that ever did, and the longest time one has.
#[derive(Clone, Copy, Default)]
struct Rested {
    bytes: u64,
    most: (usize, u64),
    longest: Duration,
}

enum Rest {
    /// Units of a large buffer.
    Units(u32, u32, u32),
    /// An own buffer's slots.
    Own(u32),
}

struct Upload {
    buffer: HostBuffer,
    data: *mut u8,
    used: u64,
}

#[derive(Default)]
struct State {
    /// By first slot.
    buffers: BTreeMap<u32, Buffer>,
    /// Slots taken, by any buffer.
    taken: Vec<bool>,
    /// By address.
    pieces: BTreeMap<u64, Piece>,
    /// By each [`REACH`] bytes of the arena its system copy meets (pieces'
    /// system ranges may meet each other's).
    by_system: crate::host::FastMap<usize, Vec<u64>>,
    /// A buffer object's piece.
    by_object: crate::host::FastMap<usize, u64>,
    /// In the order of the releases, so of their tickets.
    resting: VecDeque<Resting>,
    rested: Rested,
    /// Copies waiting for the next submission, and their bytes.
    copies: Vec<crate::host::CopyUp>,
    bytes: u64,
    /// How often submissions took copies: the number of those queued now.
    batch: u64,
    upload: Option<Upload>,
    /// A thread makes the next one ([`crate::oneblock`]).
    upload_making: Option<Making>,
    next_id: u64,
    /// Fills that found no upload memory, to go up when some is to be had.
    owed: Vec<Owed>,
}

/// A fill of `len` bytes of the system copy at `system`, `at` bytes into piece `id` at `address`, that found no upload memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owed {
    address: u64,
    id: u64,
    system: usize,
    len: usize,
    at: u64,
}
// SAFETY: D3D12 objects are free-threaded; the upload mapping is written
// only by the thread that cut its range.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Lock-free mirrors of `State::copies` non-empty and the earliest
/// `State::resting` submission number so [`take`] skips `STATE` when idle.
static HAS_COPIES: AtomicBool = AtomicBool::new(false);
static NEXT_REST: AtomicU64 = AtomicU64::new(u64::MAX);
/// Lock-free mirror of `State::owed.len()`, so [`retry_owed`] skips `STATE` when nothing is owed.
static OWED_LEN: AtomicUsize = AtomicUsize::new(0);
/// Signalled when a submission took what waited.
static DRAINED: Condvar = Condvar::new();

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The host copy object of each slot (an own buffer's in each of its
/// slots), read at every bind without the state's lock.
static SHADOWS: RwLock<Vec<Option<Arc<Shadow>>>> = RwLock::new(Vec::new());

fn slot_of(address: u64) -> u32 {
    ((address - RANGE[0].load(Relaxed)) / LARGE) as u32
}

fn slot_address(slot: u32) -> u64 {
    RANGE[0].load(Relaxed) + u64::from(slot) * LARGE
}

pub(crate) mod buffers;
pub(crate) use buffers::line;
pub use buffers::ram_can_be_had;
#[cfg(test)]
pub(crate) use buffers::tests as buffers_for_test;
use buffers::Buffer;

mod state;
#[allow(unused_imports)]
pub use state::*;

pub(crate) mod stale;
#[cfg(test)]
pub(crate) use stale::{names_said, stale_binds};

/// Upload memory made for a [`Lacks`], with no lock held ([`make_upload`]).
enum Made {
    Own(HostBuffer, *mut u8),
    Upload(Upload),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes.
type Cut = (HostBuffer, u64, *mut u8);

/// Why upload memory could not be had.
#[derive(Debug)]
enum NoUpload {
    NoBackend,
    Create(BackendError),
    NotMapped,
    StillShort,
}

impl std::fmt::Display for NoUpload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoBackend => f.write_str("no backend"),
            Self::Create(e) => write!(f, "creating the upload buffer failed: {e}"),
            Self::NotMapped => f.write_str("the upload buffer has no CPU mapping"),
            Self::StillShort => f.write_str("the upload buffer made still lacked room"),
        }
    }
}

const USER: &str = "the pieces' upload memory";

/// The upload memory a cut lacks. Called with no lock held: a creation is a driver call.
fn make_upload(lacks: Lacks) -> Result<Made, NoUpload> {
    let backend = crate::backend::backend().ok_or(NoUpload::NoBackend)?;
    let (size, own) = match lacks {
        Lacks::Own(len) => (len, true),
        Lacks::Block => (UPLOAD, false),
    };
    let buffer = backend.create_buffer(MemoryKind::UploadCard, MemoryPool::Upload, size, false, false).map_err(NoUpload::Create)?;
    let Some(data) = backend.buffer_mapped_ptr(buffer) else {
        backend.destroy_buffer(buffer);
        return Err(NoUpload::NotMapped);
    };
    let buffer = crate::host::OwnedBuffer::new(buffer);
    crate::uploadheld::made(backend, USER, &buffer, size);
    if own {
        return Ok(Made::Own(buffer, data));
    }
    backend.set_buffer_debug_name(buffer.id(), USER);
    Ok(Made::Upload(Upload { buffer, data, used: 0 }))
}

/// Who waits for the upload buffer.
pub(crate) static UPLOADS: Blocks = Blocks::new(USER);

/// `len` bytes of upload memory (the buffer, the offset in it, where the CPU writes them), made with the lock let go ([`make_upload`]) so a submission's [`take`] is not held up by a creation. One thread makes an upload buffer, the others that lack room wait for it ([`crate::oneblock`]).
#[track_caller]
fn upload(len: u64) -> Result<Cut, NoUpload> {
    UPLOADS.cut(&STATE, len, make_upload).map_err(|refusal| refusal.unwrap_or(NoUpload::StillShort))
}

/// `len` bytes of upload memory counted with the bytes waiting for a submission (a caller that may wait, waits for room first; the submission thread never does).
#[track_caller]
fn cut_up(len: u64, wait: bool) -> Result<Cut, NoUpload> {
    if wait {
        wait_for_room(len);
    } else {
        state().get_or_insert_with(State::default).bytes += len;
    }
    upload(len).inspect_err(|_| release_room(len))
}

/// `n` units from the first free run that has them.
fn take_units(free: &mut BTreeMap<u32, u32>, n: u32) -> Option<u32> {
    let (&first, &len) = free.iter().find(|&(_, &len)| len >= n)?;
    free.remove(&first);
    if len > n {
        free.insert(first + n, len - n);
    }
    Some(first)
}

/// Units `[first, first + n)` free again, joined with their neighbours.
fn give(free: &mut BTreeMap<u32, u32>, mut first: u32, mut n: u32) {
    if let Some((&a, &len)) = free.range(..first).next_back()
        && a + len == first
    {
        free.remove(&a);
        first = a;
        n += len;
    }
    if let Some(&len) = free.get(&(first + n)) {
        free.remove(&(first + n));
        n += len;
    }
    free.insert(first, n);
}

/// The title creates buffer object `object` (its vtable `vtable`, bind
/// `bind`) over `len` bytes of memory at `system` (`gbuf_create_resource`,
/// replaced by the front end). Memory in the arena gets a piece: its
/// address, which the object's +0x38 holds from now on, its bytes as they
/// are now on their way up. None for memory outside the arena, and
/// (counted) when neither the card nor the system has memory, or the range
/// no room: the buffer is then served from title memory as any other.
pub fn make(object: usize, vtable: usize, system: usize, len: usize, bind: u16) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !crate::pager::in_arena(system, len.max(1)) {
        forget_remade(object);
        return None;
    }
    make_in_arena(object, vtable, system, len, bind)
}

/// The object was made before, over memory in the arena, and not ended since: that piece is not its any more.
fn forget_remade(object: usize) {
    if let Some(s) = state().as_mut() {
        s.made_again(object);
    }
}

/// [`make`] for memory in the arena: its upload memory is cut before the piece is entered, so a refusal leaves the table as it was.
fn make_in_arena(object: usize, vtable: usize, system: usize, len: usize, bind: u16) -> Option<u64> {
    let _zone = vesuvite_tracy::zone!("pieces: made");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let kind = kind_of(vtable);
    let plen = (len as u64).max(1).next_multiple_of(UNIT);
    retry_owed_waiting();
    let cut = if len == 0 {
        None
    } else {
        match cut_up(len as u64, true) {
            Ok(cut) => Some(cut),
            Err(why) => {
                refused_making(len as u64, &why);
                forget_remade(object);
                return None;
            }
        }
    };
    let mut looked = false;
    let placed = buffers::place(plen, |s, room| {
        if !std::mem::replace(&mut looked, true) {
            s.made_again(object);
            s.note_over(object, vtable, system, len, bind);
        }
        let (slot, offset) = room?;
        Some(s.enter(object, slot, offset, system, len, bind, kind, plen))
    });
    let Some((address, id)) = placed else {
        if cut.is_some() {
            release_room(len as u64);
        }
        add(REFUSED, 1);
        return None;
    };
    add(MADE + kind as usize, 1);
    #[cfg(feature = "diagnostics")]
    made_bind(bind, kind, vtable);
    if let Some(cut) = cut {
        let fill = Owed { address, id, system, len, at: 0 };
        publish(fill, cut, false, |into| read_fill(&fill, into));
    }
    add(MADE_BYTES, len as u64);
    #[cfg(feature = "diagnostics")]
    add(MADE_US, began.elapsed().as_micros() as u64);
    Some(address)
}

/// The piece made at `address` was not used after all (the title's
/// creation failed after it): released at once.
pub fn unmade(address: u64) {
    let mut g = state();
    if let Some(s) = g.as_mut() {
        s.release(address);
    }
}

/// The title ends buffer object `object`, whose memory is at `system`
/// (`gbuf_release`, before it runs): its piece is released. An object in
/// the arena with no piece is counted (one refused a piece, or one over a
/// piece's address: the compute graph's).
pub fn ended(object: usize, system: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    match s.by_object.get(&object).copied() {
        Some(address) => {
            add(ENDED, 1);
            s.release(address);
        }
        None => {
            if crate::pager::in_arena(system, 1) {
                add(ENDED_NO_PIECE, 1);
            }
        }
    }
}

/// Per stripe of piece addresses: held from reading a piece's bytes to queuing their copy, and around owing a fill, so a piece's copies queue in the order their bytes were read. Taken before `STATE`, one at a time, never across a cut of upload memory.
static PUBLISHING: [Mutex<()>; 256] = [const { Mutex::new(()) }; 256];

fn publishing(address: u64) -> std::sync::MutexGuard<'static, ()> {
    PUBLISHING[(address / UNIT) as usize % PUBLISHING.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's bytes of `fill`, read into `into` unless released or discarded.
fn read_fill(fill: &Owed, into: &mut [u8]) -> Readout {
    crate::titleread::read_resident(fill.system, into, crate::titleread::Site::Pieces)
}

/// `fill`'s bytes read (`read`) into the upload memory `cut` and queued for the next submission, the two under its piece's [`PUBLISHING`] lock; an `owed` fill is queued only while owed exactly so, and leaves the owed list in the same step. False if dropped: its bytes not read (never queued stale), its piece gone, or the owed fill already queued or joined with a later one.
fn publish(fill: Owed, cut: Cut, owed: bool, read: impl FnOnce(&mut [u8]) -> Readout) -> bool {
    let Owed { address, id, len, at, .. } = fill;
    let (buffer, offset, data) = cut;
    let _publishing = publishing(address);
    // SAFETY: the upload memory cut for these `len` bytes.
    let into = unsafe { std::slice::from_raw_parts_mut(data, len) };
    let read = read(into);
    if read == Readout::Unreadable {
        add(UNREADABLE, 1);
    }
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    let to = s
        .pieces
        .get(&address)
        .filter(|p| p.id == id && read == Readout::Read)
        .and_then(|p| Some((s.buffers.get(&p.slot)?.resource, p.offset)));
    let refused = match to {
        Some((to, offset_in)) => {
            let copy = crate::host::CopyUp { class: crate::host::CopyClass::Pieces, to, from: buffer, offset, at: offset_in + at, len: len as u64 };
            if !owed {
                s.queue(address, copy);
                return true;
            }
            match s.settle_owed(fill, copy) {
                Ok(()) => return true,
                Err(copy) => Some(copy),
            }
        }
        None => None,
    };
    s.bytes = s.bytes.saturating_sub(len as u64);
    drop(g);
    drop(refused);
    false
}

/// The new fill `fill` goes up, or is owed if there is no upload memory for it; `wait` lets it wait for room.
fn send_fill(fill: Owed, wait: bool) {
    match cut_up(fill.len as u64, wait) {
        Ok(cut) => {
            publish(fill, cut, false, |into| read_fill(&fill, into));
        }
        Err(why) => {
            failed_fill(fill.len as u64, &why);
            let _publishing = publishing(fill.address);
            let mut g = state();
            g.get_or_insert_with(State::default).owe(fill);
        }
    }
}

/// The fills owed go up, each waiting for room if it must (the callers that make or fill, never the submission thread).
fn retry_owed_waiting() {
    retry_owed_with(true);
}

fn retry_owed_with(wait: bool) {
    retry_owed_by(|len| cut_up(len, wait), read_fill);
}

/// The fills owed go up with upload memory from `cut`; each stays owed, seen by every retrier, until it is queued. After a fill finds no memory only shorter ones of its kind of upload memory ([`own_upload`]) are tried.
fn retry_owed_by(mut cut: impl FnMut(u64) -> Result<Cut, NoUpload>, read: impl Fn(&Owed, &mut [u8]) -> Readout) {
    if OWED_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let owed = match state().as_mut() {
        Some(s) => s.owed_now(),
        None => return,
    };
    let mut failed_min_len: [Option<usize>; 2] = [None, None];
    for fill in owed {
        let failed = &mut failed_min_len[usize::from(own_upload(fill.len as u64))];
        if failed.is_some_and(|m| fill.len >= m) {
            continue;
        }
        match cut(fill.len as u64) {
            Ok(c) => {
                publish(fill, c, true, |into| read(&fill, into));
            }
            Err(why) => {
                failed_fill(fill.len as u64, &why);
                *failed = Some(fill.len);
            }
        }
    }
}

/// The fills that found no upload memory go up now that some may be had: called on the submission thread beside [`take`], so it never waits for room (a wait there would be the thread waiting for itself), only for a block another thread makes, which needs no submission; the copies it queues go with the next submission.
pub(crate) fn retry_owed() {
    retry_owed_with(false);
}

/// Waits, if upload bytes over the bound wait for a submission, until one
/// took them (at most a second, counted); then counts `len` with them.
fn wait_for_room(len: u64) {
    let mut g = state();
    let busy = |g: &Option<State>| g.as_ref().is_some_and(|s| s.bytes > 0 && s.bytes + len > MOST);
    if busy(&g) {
        add(WAITS, 1);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while busy(&g) {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                add(WAIT_TIMEOUTS, 1);
                break;
            }
            g = DRAINED.wait_timeout(g, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
    g.get_or_insert_with(State::default).bytes += len;
}

fn release_room(len: u64) {
    if let Some(s) = state().as_mut() {
        s.bytes = s.bytes.saturating_sub(len);
    }
}

/// The copies waiting for the submission about to start (`Host::pieces_send`,
/// ahead of its lists).
pub(crate) fn take() -> Vec<crate::host::CopyUp> {
    if !HAS_COPIES.load(Ordering::Acquire)
        && NEXT_REST.load(Ordering::Acquire) > crate::host::submissions().1
    {
        return Vec::new();
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return Vec::new() };
    let settled = s.settle();
    let copies = s.take_copies();
    let had = s.bytes;
    s.bytes = 0;
    drop(g);
    drop(settled);
    if had != 0 {
        DRAINED.notify_all();
    }
    copies
}

/// Copies taken for a submission that never reached the card, and their bytes, since the start ([`unsent`]).
static UNSENT: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The copies [`take`] gave a submission were not sent (`why`): the pieces keep their old bytes on the card until refilled; counted and said.
pub(crate) fn unsent(copies: &[crate::host::CopyUp], why: &str) {
    let bytes: u64 = copies.iter().map(|c| c.len).sum();
    if copies.is_empty() {
        return;
    }
    let n = UNSENT[0].fetch_add(copies.len() as u64, Relaxed) + copies.len() as u64;
    let all_bytes = UNSENT[1].fetch_add(bytes, Relaxed) + bytes;
    tracing::error!(why, copies = copies.len(), bytes, unsent = n, unsent_bytes = all_bytes, "pieces: a submission's piece uploads were dropped (counted)");
}

/// The title finished writing a vertex copy whose vertex buffer uses `len`
/// bytes at `system` (`crate::streamed::filled`): those bytes of its pieces
/// go up again.
pub(crate) fn filled(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 || len == 0 {
        return;
    }
    let found: Vec<(u64, u64, usize, usize, u64)> = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let (a, b) = (system, system + len);
        let meeting = s.meeting(a, b);
        meeting
            .into_iter()
            .filter_map(|address| {
                let p = s.pieces.get_mut(&address)?;
                #[cfg(feature = "diagnostics")]
                if p.bound {
                    add(FILLED_BOUND, 1);
                    p.bound = false;
                }
                let from = a.max(p.system);
                let to = b.min(p.system + p.used);
                (to > from).then(|| (address, p.id, from, to - from, (from - p.system) as u64))
            })
            .collect()
    };
    if found.is_empty() {
        add(FILLS_NO_PIECE, 1);
    }
    retry_owed_waiting();
    for (address, id, from, n, at) in found {
        send_fill(Owed { address, id, system: from, len: n, at }, true);
        add(FILLS, 1);
        add(FILL_BYTES, n as u64);
    }
}

/// The streaming allocator takes the memory `[system, system + len)` back
/// (`crate::pager`, under its lock): the pieces whose system copies meet it are released ([`State::release`]).
pub(crate) fn released(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    let met = s.meeting(system, system + len.max(1));
    for &address in &met {
        s.release(address);
        add(RELEASED, 1);
    }
    drop(g);
    crate::list::pager_released(crate::list::Lay::Pieces, system as u64, len as u64, met.len());
}

mod queries;
#[allow(unused_imports)]
pub use queries::*;

mod diag;
#[allow(unused_imports)]
pub use diag::*;
use at::*;

#[cfg(test)]
mod tests;
