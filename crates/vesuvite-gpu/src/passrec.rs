//! Diagnostics: the pass recorder. For chosen
//! programs (`VSV_RECORD`), everything an execution reads and writes, on
//! the card: its textures copied before and after it, its tables' constants
//! as the title had them at the bind and at the submission and as the card
//! reads them, and where it stands among the run's submissions. The title's
//! clears are lines among them ([`clear`]).
//!
//! Two ways to keep it:
//! - The ring: the copies go into one buffer on the card, the records of the
//!   last [`RING_FRAMES`] frames are kept, and nothing is read back
//!   until a trigger fires (a flash in the presented picture,
//!   `VSV_RECORD_FLASH=1`). Then the ring is read back and saved as
//!   `record-<frame>-<n>/`.
//! - The toggle (F8): every
//!   frame's copies go straight into read-back buffers of a pool, and a
//!   writer thread saves each once the card has run its list, into
//!   `record-toggle-<first frame>/`.
//!
//! A copy goes into a buffer with the texture's placed footprint (the bytes
//! a texture of the same format holds, row by row), as `PRB1` files hold
//! them. The toggle's copies are not files of their own: a read-back chunk
//! is one file and a frame's constants are one, and `packs.txt` says where
//! each name lies in them ([`write_chunks`]). Nothing here changes a texture's layout for the title: a copy takes its
//! texture from the layout the list's last use of it needs to the copy
//! source layout and back (`crate::barriers::read_first`).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

type HostBuf = vesuvite_gpu_abi::BufferId;

/// Placed footprints start on 512 bytes.
const ALIGN: u64 = 512;
/// The read-back buffer a save of the ring goes through.
const STAGING: u64 = 64 << 20;
/// Frames after which a list's watched executions that were never
/// submitted, and a toggle chunk's copies whose lists were never submitted,
/// are given up.
const GIVE_UP: u64 = 120;

// ----------------------------------------------------------------------------
// Switches

struct Watch {
    /// 8 or 16 lowercase hex digits: the program hash's first digits.
    prefix: String,
    /// Textures too (no `:c` suffix).
    textures: bool,
}

/// Frames the ring keeps, sized to the flash detector's 4 slots (`SLOTS`): a
/// flash in frame b is found once frame b+1's rows are read, up to 3
/// presents later, so at that present the ring must still hold b-1 to b+4.
const RING_FRAMES: usize = 8;
/// The most bytes of one constant range kept.
const CONST_MAX: u32 = 4096;
/// Saves of the ring at most, and the frames between two.
const MOST_SAVES: u32 = 6;
const REARM: u64 = 120;
/// The flash detector: rows and columns of blocks sampled in the presented
/// picture (rows a multiple of 4), the jump from both neighbours that is a
/// flash where the neighbours agree within `AGREE`, and the blocks that must
/// show it.
const FLASH_ROWS: u32 = 36;
const FLASH_COLUMNS: u32 = 32;
const JUMP: f32 = 0.06;
const AGREE: f32 = 0.02;
const FLASH_BLOCKS: u32 = 1;
/// The crop applies to textures of this many texels or more a side.
const CROP_MIN: u32 = 64;

struct Config {
    watch: Vec<Watch>,
    /// Executions of a watched program recorded in full per frame.
    first: u32,
    /// Texture copies and constant ranges a frame.
    copies: u32,
    consts: u32,
    ring: u64,
    flash: bool,
    /// x, y, w, h in fractions of each texture.
    crop: Option<[f32; 4]>,
    /// Depth textures are copied too.
    depth: bool,
    pool: u64,
    chunk: u64,
    backlog: u64,
    session_cap: u64,
}

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG.get_or_init(read_config).as_ref()
}

fn read_config() -> Option<Config> {
    let list = std::env::var("VSV_RECORD").ok()?;
    let mut watch = Vec::new();
    for entry in list.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let (hash, mode) = entry.split_once(':').unwrap_or((entry, ""));
        let hash = hash.trim().trim_start_matches("0x").to_ascii_lowercase();
        let mode = mode.trim();
        if !matches!(hash.len(), 8 | 16) || !hash.bytes().all(|b| b.is_ascii_hexdigit()) || !matches!(mode, "" | "c") {
            tracing::warn!("VSV_RECORD: {entry:?} is not 8 or 16 hex digits with an optional :c; left out");
            continue;
        }
        watch.push(Watch { prefix: hash, textures: mode != "c" });
    }
    if watch.is_empty() {
        tracing::warn!("VSV_RECORD: names no program, the pass recorder is off");
        return None;
    }
    let crop = std::env::var("VSV_RECORD_CROP").ok().and_then(|v| {
        let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let ok = f.len() == 4
            && f.iter().all(|x| (0.0..=1.0).contains(x))
            && f[2] > 0.0
            && f[3] > 0.0
            && f[0] + f[2] <= 1.0 + 1e-6
            && f[1] + f[3] <= 1.0 + 1e-6;
        if !ok {
            tracing::warn!("VSV_RECORD_CROP: {v:?} is not x,y,w,h in fractions of a texture, textures are copied whole");
        }
        ok.then(|| [f[0], f[1], f[2], f[3]])
    });
    let mb = |name: &str, default: u64| var(name, default).max(1) << 20;
    let c = Config {
        watch,
        first: var("VSV_RECORD_FIRST", 4u32).max(1),
        copies: var("VSV_RECORD_COPIES", 64u32),
        consts: var("VSV_RECORD_CONSTANTS", 512u32),
        ring: mb("VSV_RECORD_RING_MB", 2048),
        flash: std::env::var_os("VSV_RECORD_FLASH").is_some_and(|v| v == "1"),
        crop,
        depth: var("VSV_RECORD_DEPTH", 1u32) != 0,
        pool: mb("VSV_RECORD_POOL_MB", 1024),
        chunk: mb("VSV_RECORD_CHUNK_MB", 128),
        backlog: mb("VSV_RECORD_BACKLOG_MB", 1536),
        session_cap: var("VSV_RECORD_TOGGLE_GB", 40u64).max(1) << 30,
    };
    let watched: Vec<String> =
        c.watch.iter().map(|w| format!("{}{}", w.prefix, if w.textures { "" } else { ":c" })).collect();
    tracing::debug!(
        "pass recorder (VSV_RECORD): watching {}; the first {} executions of each a frame in full; {} frames kept, \
         ring {} MiB, at most {} texture copies and {} constant ranges ({} bytes each) a frame; flash detector {}; \
         {} saves at most, {} frames apart; toggle pool {} MiB in chunks of {} MiB, backlog {} MiB, {} GiB a session; \
         crop {}, depth textures {}; F8 starts and stops continuous recording",
        watched.join(", "),
        c.first,
        RING_FRAMES,
        c.ring >> 20,
        c.copies,
        c.consts,
        CONST_MAX,
        if c.flash {
            format!(
                "on ({} rows, {} columns, a block jumps by more than {} from both neighbours that agree within {}, {} \
                 block(s))",
                FLASH_ROWS, FLASH_COLUMNS, JUMP, AGREE, FLASH_BLOCKS
            )
        } else {
            "off".to_owned()
        },
        MOST_SAVES,
        REARM,
        c.pool >> 20,
        c.chunk >> 20,
        c.backlog >> 20,
        c.session_cap >> 30,
        c.crop.map_or_else(|| "none".to_owned(), |f| format!("{:?} (textures of {} texels or more a side)", f, CROP_MIN)),
        if c.depth { "copied whole" } else { "left out" },
    );
    Some(c)
}

/// Whether the recorder is on (`VSV_RECORD` names a program).
pub fn on() -> bool {
    config().is_some()
}

// ----------------------------------------------------------------------------
// Counts

mod at {
    pub(super) const WATCHED: usize = 0;
    pub(super) const FULL: usize = 1;
    pub(super) const COUNTED: usize = 2;
    pub(super) const COPIES: usize = 3;
    pub(super) const COPY_BYTES: usize = 4;
    pub(super) const CAP: usize = 5;
    pub(super) const ROOM: usize = 6;
    pub(super) const FROZEN: usize = 7;
    pub(super) const STATE: usize = 8;
    pub(super) const KIND: usize = 9;
    pub(super) const DROPPED: usize = 10;
    pub(super) const SAME: usize = 11;
    pub(super) const ASSET: usize = 12;
    pub(super) const CONSTS: usize = 13;
    pub(super) const CONSTS_CAP: usize = 14;
    pub(super) const CONSTS_CUT: usize = 15;
    pub(super) const CARD: usize = 16;
    pub(super) const CARD_NONE: usize = 17;
    pub(super) const PENDING_LOST: usize = 18;
    pub(super) const ROWS: usize = 19;
    pub(super) const ROWS_BUSY: usize = 20;
    pub(super) const TOGGLE_FRAMES: usize = 21;
    pub(super) const TOGGLE_DROPPED: usize = 22;
    pub(super) const QUEUED_BYTES: usize = 23;
    pub(super) const WRITTEN_BYTES: usize = 24;
    pub(super) const LOST: usize = 25;
    pub(super) const RING_BYTES: usize = 26;
    pub(super) const N: usize = 27;
}

/// Since the last report.
static COUNTS: [AtomicU64; at::N] = [const { AtomicU64::new(0) }; at::N];
/// Since the start: flashes found, triggers that were not saved (no saves
/// left, not re-armed, the toggle on), saves written.
static TRIGGERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Bytes handed to the writer and not yet written.
static QUEUED: AtomicU64 = AtomicU64::new(0);
/// The largest flash score since the last report (f32 bits).
static BEST: AtomicU32 = AtomicU32::new(0);

fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

// ----------------------------------------------------------------------------
// Records

/// Where a copy's bytes are on the card.
#[derive(Clone, Copy)]
enum Dest {
    /// At this position of the ring's stream (the byte is `pos % cap`).
    Ring { pos: u64, len: u64 },
    /// In a toggle chunk.
    Pool { chunk: usize, offset: u64 },
}

/// What came of a texture copy.
enum Outcome {
    Copied(Dest),
    /// Copied before (this frame as an input, or this session as an asset
    /// texture): the execution and the place of that copy.
    Same(u64, String),
    Refused(&'static str),
}

struct TexCopy {
    /// `in` (before the execution) or `out` (after it).
    role: &'static str,
    place: String,
    /// The title's resource and the host texture.
    resource: usize,
    host: usize,
    format: u32,
    /// The footprint's format, and the texture's size (w, h, depth or
    /// slices).
    footprint: u32,
    size: [u32; 3],
    /// The box copied, in texels: x, y, w, h.
    boxed: [u32; 4],
    pitch: u32,
    rows: u32,
    state: u32,
    outcome: Outcome,
}

impl TexCopy {
    fn tail(&self, exec: u64) -> String {
        format!("e{exec}-{}-{}.prb", self.role, file_word(&self.place))
    }

    fn header(&self) -> [u32; 5] {
        [self.boxed[2], self.boxed[3], self.footprint, self.pitch, self.rows]
    }
}

struct ConstRange {
    place: String,
    address: u64,
    /// The bytes kept, and the view's size.
    size: u32,
    view: u32,
    bind: Vec<u8>,
    submit: Option<Vec<u8>>,
    card: Result<Dest, &'static str>,
}

struct Exec {
    id: u64,
    program: String,
    what: String,
    list: u64,
    /// Its place among the list's watched executions.
    pos: u32,
    record_frame: u64,
    toggle: bool,
    /// Set at the list's submission: the run's submission ordinal, the
    /// list's place in it, the frame.
    submission: u64,
    in_submission: u32,
    frame: u64,
    full: bool,
    copies: Vec<TexCopy>,
    consts: Vec<ConstRange>,
}

#[derive(Default)]
struct Frame {
    frame: u64,
    /// Submission ordinals at the title's heap flips, at its present, and
    /// after the host's present.
    flips: Vec<u64>,
    present: Option<u64>,
    host_present: Option<u64>,
    execs: Vec<Exec>,
    /// Executions counted only: program, count, first and last submission.
    counted: Vec<(String, u64, u64, u64)>,
}

#[derive(Default)]
struct Frames {
    ring: VecDeque<Frame>,
    toggle: VecDeque<Frame>,
}

fn frame_in(frames: &mut VecDeque<Frame>, frame: u64) -> &mut Frame {
    let at = match frames.iter().rposition(|f| f.frame == frame) {
        Some(at) => at,
        None => {
            let at = frames.iter().rposition(|f| f.frame < frame).map_or(0, |i| i + 1);
            frames.insert(at, Frame { frame, ..Frame::default() });
            at
        }
    };
    &mut frames[at]
}

static FRAMES: Mutex<Frames> = Mutex::new(Frames { ring: VecDeque::new(), toggle: VecDeque::new() });
/// Watched executions of lists not yet submitted, by list id.
static PENDING: Mutex<Option<HashMap<u64, Vec<Exec>>>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);
/// Per watched entry: the frame and the executions of it so far.
static FIRSTS: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ----------------------------------------------------------------------------
// The card's side: the ring and the pool

struct Ring {
    buffer: HostBuf,
    cap: u64,
    head: u64,
}

struct Entry {
    offset: u64,
    len: u64,
    record_frame: u64,
    tail: String,
    head: Option<[u32; 5]>,
    ordinal: Option<u64>,
    path: Option<PathBuf>,
    dropped: bool,
}

struct Chunk {
    buffer: HostBuf,
    used: u64,
    /// Taken from the free chunks, and not given back yet.
    busy: bool,
    /// The frame it was sealed at (no copy goes in after).
    sealed: Option<u64>,
    writing: bool,
    entries: Vec<Entry>,
}

#[derive(Default)]
struct Alloc {
    /// The frame (at recording) the per-frame caps count.
    frame: u64,
    copies: u32,
    consts: u32,
    /// Host textures copied as inputs this frame: the execution and place.
    inputs: HashMap<usize, (u64, String)>,
    ring: Option<Ring>,
    ring_failed: bool,
    frozen: bool,
    chunks: Vec<Chunk>,
    current: Option<usize>,
    /// The current frame's toggle copies are dropped.
    dropped_now: bool,
    /// Frames (at recording) whose toggle copies were dropped.
    dropped: Vec<u64>,
    /// Asset textures copied this session: (resource, host texture).
    assets: HashMap<(usize, usize), (u64, String)>,
}

static ALLOC: Mutex<Option<Alloc>> = Mutex::new(None);

fn with_alloc<R>(f: impl FnOnce(&mut Alloc) -> R) -> R {
    let mut a = lock(&ALLOC);
    f(a.get_or_insert_with(Alloc::default))
}

/// The caps, the inputs copied and the toggle's chunk are a frame's; a
/// thread still recording for the frame before (lists straddle a present)
/// counts into the newer one.
fn frame_turn(a: &mut Alloc, frame: u64) {
    if frame <= a.frame {
        return;
    }
    a.frame = frame;
    a.copies = 0;
    a.consts = 0;
    a.inputs.clear();
    a.dropped_now = false;
    seal(a);
}

fn seal(a: &mut Alloc) {
    if let Some(c) = a.current.take() {
        a.chunks[c].sealed = Some(crate::queue::presented());
    }
}

fn make_ring_buffer(size: u64) -> Option<HostBuf> {
    crate::backend::backend()?
        .create_buffer(vesuvite_gpu_abi::MemoryKind::Card, vesuvite_gpu_abi::MemoryPool::Diagnostics, size, false, false)
        .ok()
}

fn make_readback_buffer(size: u64) -> Option<HostBuf> {
    crate::backend::backend()?
        .create_buffer(vesuvite_gpu_abi::MemoryKind::ReadBack, vesuvite_gpu_abi::MemoryPool::Diagnostics, size, false, false)
        .ok()
}

fn with_mapped_read(buffer: &HostBuf, len: usize, f: impl FnOnce(&[u8])) -> bool {
    let Some(backend) = crate::backend::backend() else { return false };
    let Some(data) = backend.buffer_mapped_ptr(*buffer) else { return false };
    // SAFETY: persistent read-back mapping spans at least len bytes and copies have completed.
    f(unsafe { std::slice::from_raw_parts(data, len) });
    true
}

#[allow(dead_code)]
fn alloc(
    a: &mut Alloc,
    len: u64,
    record_frame: u64,
    tail: String,
    head: Option<[u32; 5]>,
) -> Result<(HostBuf, u64, Dest), &'static str> {
    let c = config().ok_or("off")?;
    if a.frozen {
        return Err("the ring was being saved");
    }
    if TOGGLE.load(Relaxed) {
        if a.dropped_now {
            return Err("the frame's copies were dropped");
        }
        if len > c.chunk {
            return Err("larger than a chunk of the pool");
        }
        let waiting: u64 = a.chunks.iter().filter(|ch| ch.busy && ch.sealed.is_some()).map(|ch| ch.used).sum();
        let fits = a.current.is_some_and(|i| a.chunks[i].used.next_multiple_of(ALIGN) + len <= c.chunk);
        let behind = waiting + QUEUED.load(Relaxed) > c.backlog;
        if !fits {
            seal(a);
            let free = if behind { None } else { a.chunks.iter().position(|ch| !ch.busy) };
            match free {
                Some(i) => {
                    a.chunks[i].busy = true;
                    a.chunks[i].used = 0;
                    a.current = Some(i);
                }
                None => {
                    drop_frame(a, record_frame);
                    return Err(if behind { "the writer was behind" } else { "the pool was empty" });
                }
            }
        } else if behind {
            drop_frame(a, record_frame);
            return Err("the writer was behind");
        }
        let i = a.current.ok_or("no chunk")?;
        let ch = &mut a.chunks[i];
        let offset = ch.used.next_multiple_of(ALIGN);
        ch.used = offset + len;
        ch.entries.push(Entry { offset, len, record_frame, tail, head, ordinal: None, path: None, dropped: false });
        return Ok((ch.buffer.clone(), offset, Dest::Pool { chunk: i, offset }));
    }
    if a.ring.is_none() && !a.ring_failed {
        a.ring = make_ring_buffer(c.ring).map(|buffer| Ring { buffer, cap: c.ring, head: 0 });
        a.ring_failed = a.ring.is_none();
        if a.ring_failed {
            tracing::warn!("pass recorder: no ring of {} MiB on the card; nothing is recorded into it", c.ring >> 20);
        }
    }
    let ring = a.ring.as_mut().ok_or("no ring")?;
    if len > ring.cap / 2 {
        return Err("larger than half the ring");
    }
    let mut pos = ring.head.next_multiple_of(ALIGN);
    if pos % ring.cap + len > ring.cap {
        pos = pos.next_multiple_of(ring.cap);
    }
    ring.head = pos + len;
    add(at::RING_BYTES, len);
    Ok((ring.buffer.clone(), pos % ring.cap, Dest::Ring { pos, len }))
}

fn drop_frame(a: &mut Alloc, record_frame: u64) {
    a.dropped_now = true;
    if !a.dropped.contains(&record_frame) {
        a.dropped.push(record_frame);
        add(at::TOGGLE_DROPPED, 1);
    }
    for ch in a.chunks.iter_mut().filter(|ch| ch.busy) {
        for e in ch.entries.iter_mut().filter(|e| e.record_frame == record_frame) {
            e.dropped = true;
        }
    }
}

// ----------------------------------------------------------------------------
// Recording, on the title's recording threads


mod texture;
#[allow(unused_imports)]
pub use texture::*;

mod submit;
#[allow(unused_imports)]
pub use submit::*;

mod dump;
#[allow(unused_imports)]
pub use dump::*;

mod toggle;
#[allow(unused_imports)]
pub use toggle::*;

mod rows;
#[allow(unused_imports)]
pub use rows::*;

mod flash;
#[allow(unused_imports)]
pub use flash::*;
