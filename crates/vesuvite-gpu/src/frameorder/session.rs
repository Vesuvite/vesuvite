//! Which frames are recorded, and their submissions from the send until the card's times are read.

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use super::log::{Entry, Log};
use super::touch::{Place, Shadows};
use super::write::Writer;
use super::{LANDING, LOGGING, OFF, PHASE, Start, WAITING};
use crate::cardzones::TitleQueue;
use crate::host::FastMap;

/// Presents from the start of the logs to the first recorded frame: by then every list in use has a log from its first command.
pub(crate) const WARM: u64 = 3;
/// Presents a `.veprof` recording runs before the logs start.
pub(super) const SETTLE: u64 = 10;
/// Presents the last submissions get to run.
pub(super) const PATIENCE: u64 = 240;

/// Contents are compared up to this many bytes a buffer range and a frame.
const MOST_HASHED: u64 = 8 << 20;
const MOST_HASHED_FRAME: u64 = 512 << 20;

/// The timestamps, in nanoseconds, of one submission's lists by their place in it, and of the layer's own lists in their order.
#[derive(Debug, Default)]
pub(crate) struct Landed {
    pub(crate) lists: Vec<(usize, Vec<u64>)>,
    pub(crate) layers: Vec<Vec<u64>>,
}

/// A list of the layer's own: the title list it runs ahead of (one past the last: behind all), its name and its log.
pub(crate) struct LayerLog {
    pub(crate) before: usize,
    pub(crate) name: Cow<'static, str>,
    pub(crate) log: Option<Box<Log>>,
}

/// One list of a submission: whether it holds commands, and its log.
type Listed = (bool, Option<Box<Log>>);

/// A submission on its way through the card.
pub(super) struct Sent {
    pub(super) seq: u64,
    pub(super) submission: u64,
    pub(super) frame: u64,
    pub(super) queue: TitleQueue,
    pub(super) lists: Vec<Listed>,
    pub(super) layers: Vec<LayerLog>,
    /// Which title memory the host buffers they copy were copies of.
    pub(super) shadows: Shadows,
    /// The content of each buffer range it reads, as it is now; `None` where it was not looked at.
    pub(super) contents: Vec<(Place, Option<u64>)>,
}

pub(super) struct Session {
    want: u64,
    start: Start,
    presents: u64,
    /// Presents the running `.veprof` recording has seen.
    recording: u64,
    since: u64,
    seq: u64,
    pending: Vec<Sent>,
    contents: FastMap<(u64, u64), Option<u64>>,
    hashed: u64,
    out: Option<Writer>,
}

static SESSION: Mutex<Option<Session>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Session) -> R) -> Option<R> {
    SESSION.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(f)
}

pub(super) fn wait(want: u64, start: Start) {
    wait_into(want, start, None);
}

pub(super) fn wait_into(want: u64, start: Start, out: Option<Writer>) {
    let session = Session {
        want,
        start,
        presents: 0,
        recording: 0,
        since: 0,
        seq: 0,
        pending: Vec::new(),
        contents: FastMap::default(),
        hashed: 0,
        out,
    };
    *SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(session);
    PHASE.store(WAITING, Ordering::Release);
}

fn path(present: u64) -> PathBuf {
    crate::capture::dump_dir(present).join("frame-order.jsonl")
}

fn stop() {
    vesuvite_gpu_abi::count_unlisted_barriers(false);
    PHASE.store(OFF, Ordering::Release);
    *SESSION.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub(super) fn presented(recording: bool) {
    let over = with(|s| s.presented(recording)).unwrap_or(true);
    if over {
        stop();
    }
}

pub(super) fn edge(what: &'static str, queue: Option<TitleQueue>, object: u64, value: u64) {
    let _ = with(|s| {
        if s.records() {
            let (seq, frame) = (s.next(), s.frame());
            s.write(|out| out.edge(seq, frame, what, queue, object, value));
        }
    });
}

pub(super) fn sent(submission: u64, queue: TitleQueue, lists: Vec<Listed>, layers: Vec<LayerLog>) {
    let _ = with(|s| {
        if !s.records() {
            return;
        }
        let contents = s.look_at(&lists);
        let logs = layers.iter().filter_map(|l| l.log.as_ref()).chain(lists.iter().filter_map(|l| l.1.as_ref()));
        let copies = logs.flat_map(|l| &l.entries).any(|e| matches!(e, Entry::Copies(..)));
        let shadows = if copies { crate::shadow::host_buffers() } else { Shadows::default() };
        let (seq, frame) = (s.next(), s.frame());
        s.pending.push(Sent { seq, submission, frame, queue, lists, layers, shadows, contents });
    });
}

pub(super) fn awaits(submission: u64) -> bool {
    with(|s| s.pending.iter().any(|p| p.submission == submission)).unwrap_or(false)
}

pub(super) fn landed(submission: u64, times: Landed) {
    let _ = with(|s| {
        if let Some(at) = s.pending.iter().position(|p| p.submission == submission) {
            let sent = s.pending.swap_remove(at);
            s.write(|out| out.submission(&sent, &times));
        }
    });
}

impl Session {
    fn next(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    /// Whether what is sent now belongs to a wanted frame.
    fn records(&self) -> bool {
        PHASE.load(Ordering::Relaxed) == LOGGING && self.presents >= self.since + WARM
    }

    /// The recorded frame that runs now, from 0.
    fn frame(&self) -> u64 {
        self.presents - self.since - WARM
    }

    /// A file that cannot be written ends the recording, loudly.
    fn write(&mut self, f: impl FnOnce(&mut Writer) -> std::io::Result<()>) {
        let Some(out) = self.out.as_mut() else { return };
        if let Err(error) = f(out) {
            tracing::error!(%error, path = %out.path().display(), "frame order: the file cannot be written; the recording ends");
            self.out = None;
        }
    }

    fn begins(&mut self) {
        self.since = self.presents;
        if self.out.is_none() {
            let path = path(self.presents);
            match Writer::create(&path) {
                Ok(out) => self.out = Some(out),
                Err(error) => {
                    tracing::error!(%error, path = %path.display(), "frame order: the file cannot be made; nothing is recorded");
                    return;
                }
            }
        }
        let (want, present) = (self.want, self.presents + WARM);
        self.write(|out| out.head(want, present));
        tracing::info!(frames = want, from = present, "frame order: recording");
        vesuvite_gpu_abi::count_unlisted_barriers(true);
        PHASE.store(LOGGING, Ordering::Release);
    }

    /// True once there is nothing left to do.
    fn presented(&mut self, recording: bool) -> bool {
        self.presents += 1;
        self.recording = if recording { self.recording + 1 } else { 0 };
        match PHASE.load(Ordering::Relaxed) {
            WAITING => {
                let due = match self.start {
                    Start::Recording => self.recording > SETTLE,
                    Start::Present(at) => self.presents >= at,
                };
                if due {
                    self.begins();
                }
                return due && self.out.is_none();
            }
            LOGGING if self.records() => {
                self.contents.clear();
                self.hashed = 0;
                let unlisted = vesuvite_gpu_abi::take_unlisted_barriers();
                if let Some(ended) = self.frame().checked_sub(1) {
                    self.write(|out| out.unlisted(ended, &unlisted));
                }
                if self.frame() >= self.want {
                    PHASE.store(LANDING, Ordering::Release);
                }
            }
            _ => {}
        }
        let landing = PHASE.load(Ordering::Relaxed) == LANDING;
        let late = self.presents > self.since + WARM + self.want + PATIENCE;
        if self.out.is_some() && !(landing && (self.pending.is_empty() || late)) {
            return false;
        }
        let (want, unread) = (self.want, self.pending.len() as u64);
        if unread > 0 {
            tracing::warn!(submissions = unread, "frame order: submissions that never ran are missing from the file");
        }
        self.write(|out| out.end(want, unread));
        true
    }

    /// The content of every buffer range the submission only reads; the card has not run it, so the title keeps those bytes.
    fn look_at(&mut self, lists: &[Listed]) -> Vec<(Place, Option<u64>)> {
        let mut seen = crate::host::FastSet::default();
        let mut found = Vec::new();
        let ops = lists.iter().filter_map(|(_, log)| log.as_ref()).flat_map(|log| &log.entries);
        for touch in ops.filter_map(|e| if let Entry::Op(op) = e { Some(&op.touches) } else { None }).flatten() {
            let Place::Buffer { at, len } = touch.place else { continue };
            if touch.reads && !touch.writes && seen.insert((at, len)) {
                found.push((touch.place.clone(), self.content(at, len)));
            }
        }
        found
    }

    fn content(&mut self, at: u64, len: u64) -> Option<u64> {
        if let Some(&known) = self.contents.get(&(at, len)) {
            return known;
        }
        let hash = (len <= MOST_HASHED && self.hashed + len <= MOST_HASHED_FRAME && readable(at, len))
            .then(|| {
                self.hashed += len;
                hash_of(at, len)
            })
            .flatten();
        self.contents.insert((at, len), hash);
        hash
    }
}

/// Whether title memory itself holds the bytes: not the card's, not behind the bus.
fn readable(at: u64, len: u64) -> bool {
    use crate::titlepages::Backing;
    let (start, last) = (at as usize, (at + len - 1) as usize);
    !crate::regions::touches_owned(start, len as usize)
        && !crate::pieces::holds(at, len)
        && [start, last].iter().all(|&p| matches!(crate::titlepages::backing(p), Backing::Title | Backing::HostImport))
}

/// Copies title memory through the kernel, which refuses a page that is gone where a load would fault.
#[cfg(target_os = "linux")]
fn read(at: u64, into: &mut [u8]) -> bool {
    let local = libc::iovec { iov_base: into.as_mut_ptr().cast(), iov_len: into.len() };
    let remote = libc::iovec { iov_base: at as *mut libc::c_void, iov_len: into.len() };
    // SAFETY: `local` is `into`'s own memory; the kernel checks `remote`.
    let copied = unsafe { libc::process_vm_readv(libc::getpid(), &raw const local, 1, &raw const remote, 1, 0) };
    copied == into.len() as isize
}

#[cfg(not(target_os = "linux"))]
fn read(at: u64, into: &mut [u8]) -> bool {
    crate::host::read_into(at as *const u8, into)
}

fn hash_of(at: u64, len: u64) -> Option<u64> {
    let mut hash = blake3::Hasher::new();
    let mut piece = vec![0u8; len.min(256 << 10) as usize];
    let mut done = 0;
    while done < len {
        let n = (len - done).min(piece.len() as u64) as usize;
        if !read(at + done, &mut piece[..n]) {
            return None;
        }
        hash.update(&piece[..n]);
        done += n as u64;
    }
    hash.finalize().as_bytes().first_chunk().map(|b| u64::from_le_bytes(*b))
}
