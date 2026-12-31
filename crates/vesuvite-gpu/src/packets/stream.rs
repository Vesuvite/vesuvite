//! The words of one list's packets: 64 KiB chunks from a global pool, written by the title's thread and read once by whoever runs the list.
//!
//! A packet is a header word and its payload. The header has [`MARK`] in bits 24-31, the kind in 16-23 and the packet's length in words, itself included, in 0-15; the length [`LONG`] says that the next word holds it. No header of the title's own packets has that mark. A payload begins on an even word, so what it holds is aligned to 8 bytes: a [`Kind::Pad`] word goes ahead of the header where that needs one. No packet spans two chunks; one longer than a chunk has its own allocation.

use std::collections::VecDeque;
use std::fmt;
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::kinds::{Kind, Packet};
use crate::descriptor::cardrec::TableNote;

pub(super) const CHUNK_WORDS: usize = (64 << 10) / size_of::<Word>();
/// The table notes a chunk has room for beside its words, so that a note costs no allocation.
pub(super) const CHUNK_NOTES: usize = 1024;
const CHUNK_BYTES: usize = CHUNK_WORDS * size_of::<Word>() + CHUNK_NOTES * size_of::<Option<TableNote>>();
/// The most the pool keeps for later lists.
pub(super) const MOST_IDLE_BYTES: usize = 8 << 20;

const MARK: u32 = 0x2D;
const LONG: u32 = 0xFFFF;

/// A word of a chunk: the padding of a value copied in is not initialised.
pub(super) type Word = MaybeUninit<u32>;

/// A value a payload holds as its bytes.
///
/// # Safety
/// The type may be copied as bytes, needs no more than 8 bytes of alignment and has no destructor.
pub(crate) unsafe trait Plain: Copy {}

/// The words a `T` takes in a payload.
pub(super) const fn words_of<T: Plain>() -> usize {
    const { assert!(align_of::<T>() <= 8) };
    size_of::<T>().div_ceil(size_of::<Word>())
}

/// Words that begin at 8 bytes.
struct Words(Box<[MaybeUninit<u64>]>);

impl std::ops::Deref for Words {
    type Target = [Word];

    #[inline]
    fn deref(&self) -> &[Word] {
        // SAFETY: the same bytes, two words to each value.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), 2 * self.0.len()) }
    }
}

impl std::ops::DerefMut for Words {
    #[inline]
    fn deref_mut(&mut self) -> &mut [Word] {
        // SAFETY: as in `deref`.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), 2 * self.0.len()) }
    }
}

pub(super) struct Chunk {
    words: Words,
    used: usize,
    /// What the packets of this chunk own; a packet holds its note's place.
    notes: Vec<Option<TableNote>>,
}

impl Chunk {
    fn new(words: usize) -> Self {
        let notes = if words == CHUNK_WORDS { CHUNK_NOTES } else { 0 };
        Self { words: Words(Box::new_uninit_slice(words.div_ceil(2))), used: 0, notes: Vec::with_capacity(notes) }
    }

    fn is_pooled(&self) -> bool {
        self.words.len() == CHUNK_WORDS
    }

    fn bytes(&self) -> usize {
        if self.is_pooled() { CHUNK_BYTES } else { size_of_val(&*self.words) }
    }
}

/// The bytes of all lists' chunks: held by lists now and at most so far, and kept for later lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Usage {
    pub(crate) live: u64,
    pub(crate) peak: u64,
    pub(crate) idle: u64,
}

pub(super) struct Pool {
    idle: Mutex<Vec<Chunk>>,
    live: AtomicU64,
    peak: AtomicU64,
}

static POOL: Pool = Pool::new();

pub(crate) fn usage() -> Usage {
    POOL.usage()
}

impl Pool {
    pub(super) const fn new() -> Self {
        Self { idle: Mutex::new(Vec::new()), live: AtomicU64::new(0), peak: AtomicU64::new(0) }
    }

    /// An empty chunk with room for `words`.
    pub(super) fn take(&self, words: usize) -> Chunk {
        let kept = if words <= CHUNK_WORDS { self.idle.lock().unwrap_or_else(|e| e.into_inner()).pop() } else { None };
        let chunk = kept.unwrap_or_else(|| Chunk::new(words.max(CHUNK_WORDS)));
        let bytes = chunk.bytes() as u64;
        self.peak.fetch_max(self.live.fetch_add(bytes, Relaxed) + bytes, Relaxed);
        chunk
    }

    /// Takes back a chunk whose packets are done with.
    pub(super) fn give(&self, mut chunk: Chunk) {
        self.live.fetch_sub(chunk.bytes() as u64, Relaxed);
        chunk.used = 0;
        chunk.notes.clear();
        if chunk.is_pooled() {
            let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
            if (idle.len() + 1) * CHUNK_BYTES <= MOST_IDLE_BYTES {
                idle.push(chunk);
            }
        }
    }

    pub(super) fn usage(&self) -> Usage {
        let idle = self.idle.lock().unwrap_or_else(|e| e.into_inner()).len() * CHUNK_BYTES;
        Usage { live: self.live.load(Relaxed), peak: self.peak.load(Relaxed), idle: idle as u64 }
    }
}

/// The packets of one list not yet taken by a reader.
#[derive(Default)]
pub(crate) struct Stream {
    filled: Vec<Chunk>,
    /// The words of the first of `filled` read before they were put back.
    at: usize,
    /// The chunk written now, which holds a packet: `None` with none appended since the last take.
    open: Option<Chunk>,
}

impl Stream {
    pub(crate) const fn new() -> Self {
        Self { filled: Vec::new(), at: 0, open: None }
    }

    /// Whether no packet waits.
    pub(crate) fn is_empty(&self) -> bool {
        self.open.is_none() && self.filled.is_empty()
    }

    /// The words that wait, the packets' headers and pads with them.
    pub(crate) fn words(&self) -> usize {
        self.filled.iter().chain(&self.open).map(|c| c.used).sum::<usize>() - self.at
    }

    /// Hands every packet appended so far to a reader; what is appended from here on is for the next one.
    pub(crate) fn take(&mut self) -> Taken {
        let mut chunks = VecDeque::from(std::mem::take(&mut self.filled));
        chunks.extend(self.open.take());
        Taken { chunks, at: std::mem::take(&mut self.at) }
    }

    /// Puts what is left of the last take ahead of what was appended since.
    pub(crate) fn put_back(&mut self, mut left: Taken) {
        if left.is_empty() {
            return;
        }
        let mut chunks = Vec::from(std::mem::take(&mut left.chunks));
        chunks.append(&mut self.filled);
        (self.filled, self.at) = (chunks, left.at);
    }

    /// Writes the header of `packet` with `words` words of payload, which the caller fills whole, and notes what it names. There is no other way to write one.
    #[inline]
    pub(super) fn append(&mut self, packet: &Packet<'_>, words: usize) -> Payload<'_> {
        super::names::of(packet, crate::list::named::named);
        let kind = packet.kind();
        let long = words + 1 >= LONG as usize;
        let head = 1 + usize::from(long);
        let whole = u32::try_from(head + words).expect("a packet's length fits 32 bits");
        let fits = self.open.as_ref().is_some_and(|c| c.used + pad(c.used, head) + head + words <= c.words.len());
        if !fits {
            self.next_chunk(1 + head + words);
        }
        let chunk = self.open.as_mut().expect("a chunk was opened");
        let at = chunk.used + pad(chunk.used, head);
        let end = at + head + words;
        if at != chunk.used {
            chunk.words[chunk.used].write(header(Kind::Pad, 1));
        }
        chunk.used = end;
        let (first, payload) = chunk.words[at..end].split_at_mut(head);
        first[0].write(header(kind, if long { LONG } else { whole }));
        if long {
            first[1].write(whole);
        }
        Payload(payload)
    }

    /// [`Stream::append`] of a packet that owns `note`, with the note's place, which the payload must hold.
    #[inline]
    pub(super) fn append_with(&mut self, packet: &Packet<'_>, words: usize, note: TableNote) -> (Payload<'_>, u32) {
        if self.open.as_ref().is_some_and(|c| c.notes.len() == c.notes.capacity()) {
            self.next_chunk(0);
        }
        self.append(packet, words);
        let chunk = self.open.as_mut().expect("the packet's chunk");
        let place = chunk.notes.len() as u32;
        chunk.notes.push(Some(note));
        let start = chunk.used - words;
        (Payload(&mut chunk.words[start..chunk.used]), place)
    }

    #[cold]
    fn next_chunk(&mut self, words: usize) {
        self.filled.extend(self.open.take());
        self.open = Some(POOL.take(words));
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.filled.drain(..).chain(self.open.take()).for_each(|c| POOL.give(c));
    }
}

/// The words between `used` and a header of `head` words whose payload lies on an even word.
const fn pad(used: usize, head: usize) -> usize {
    (used + head) & 1
}

const fn header(kind: Kind, length: u32) -> u32 {
    MARK << 24 | (kind as u32) << 16 | length
}

/// The rest of a payload to write.
pub(super) struct Payload<'a>(&'a mut [Word]);

impl<'a> Payload<'a> {
    /// The next `words` words apart from the rest.
    pub(super) fn split(&mut self, words: usize) -> Payload<'a> {
        let (first, rest) = std::mem::take(&mut self.0).split_at_mut(words);
        self.0 = rest;
        Payload(first)
    }

    #[inline]
    pub(super) fn put<T: Plain>(&mut self, value: T) {
        let to = self.split(words_of::<T>());
        // SAFETY: `to` has room for the bytes of a `T`, which may be copied as such.
        unsafe { std::ptr::copy_nonoverlapping((&raw const value).cast::<u8>(), to.0.as_mut_ptr().cast(), size_of::<T>()) };
    }

    /// Copies `values`, and says where they are now: for as long as the packet is kept.
    #[inline]
    pub(super) fn put_all<T: Plain>(&mut self, values: &[T]) -> *const T {
        const { assert!(size_of::<T>().is_multiple_of(size_of::<Word>())) };
        let to = self.split(size_of_val(values) / size_of::<Word>());
        // SAFETY: as in `put`, for each value.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr().cast::<Word>(), to.0.as_mut_ptr(), to.0.len()) };
        to.0.as_ptr().cast()
    }
}

/// Why words are no packet.
pub(super) type Why = &'static str;

/// The rest of a payload to read.
pub(super) struct Fields<'a>(&'a [Word]);

impl<'a> Fields<'a> {
    fn split(&mut self, words: usize) -> Result<&'a [Word], Why> {
        let (first, rest) = self.0.split_at_checked(words).ok_or("the packet is shorter than its kind needs")?;
        self.0 = rest;
        Ok(first)
    }

    #[inline]
    pub(super) fn one<T: Plain>(&mut self) -> Result<&'a T, Why> {
        let at = self.split(words_of::<T>())?.as_ptr().cast::<T>();
        // SAFETY: in the payload; the appending side put a `T` here for this kind.
        if at.is_aligned() { Ok(unsafe { &*at }) } else { Err("a value in the packet is not aligned") }
    }

    #[inline]
    pub(super) fn all<T: Plain>(&mut self, count: usize) -> Result<&'a [T], Why> {
        let words = count.checked_mul(words_of::<T>()).ok_or("the packet counts more than there can be")?;
        let at = self.split(words)?.as_ptr().cast::<T>();
        // SAFETY: as in `one`, for each value.
        if at.is_aligned() { Ok(unsafe { std::slice::from_raw_parts(at, count) }) } else { Err("the packet's array is not aligned") }
    }

    pub(super) fn end(&self) -> Result<(), Why> {
        if self.0.is_empty() { Ok(()) } else { Err("the packet is longer than its kind needs") }
    }
}

/// A packet's place in its chunk.
struct Place {
    kind: Kind,
    payload: usize,
    end: usize,
}

/// The packet that begins at word `at` of `words`, the words written; only its header is judged.
fn place(words: &[Word], at: usize) -> Result<Place, Why> {
    // SAFETY: a header stands where the packet before it ends, and a long one's length behind it: both were written.
    let word = |i: usize| words.get(i).map(|w| unsafe { w.assume_init() }).ok_or("the packet's header is cut off");
    let first = word(at)?;
    if first >> 24 != MARK {
        return Err("no packet header");
    }
    let kind = Kind::of((first >> 16) as u8).ok_or("unknown packet kind")?;
    let short = first & 0xFFFF;
    let (head, length) = if short == LONG { (2, word(at + 1)?) } else { (1, short) };
    if (length as usize) < head {
        return Err("the packet is shorter than its header");
    }
    if kind == Kind::Pad && length != 1 {
        return Err("a pad is one word");
    }
    match at.checked_add(length as usize) {
        Some(end) if end <= words.len() => Ok(Place { kind, payload: at + head, end }),
        _ => Err("the packet is longer than what was written"),
    }
}

/// Words that are no packet, with 16 of the words around them.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Damaged {
    pub(crate) why: &'static str,
    /// The packet's first word in its chunk, and the chunk's words in use.
    pub(crate) at: usize,
    pub(crate) used: usize,
    /// The words from word `first` on.
    pub(crate) first: usize,
    pub(crate) around: Vec<u32>,
}

impl Damaged {
    #[cold]
    fn new(words: &[Word], at: usize, why: Why) -> Self {
        const AROUND: usize = 16;
        let first = at.saturating_sub(AROUND / 2).min(words.len().saturating_sub(AROUND));
        let shown = &words[first..words.len().min(first + AROUND)];
        let mut bytes = [0u8; AROUND * size_of::<Word>()];
        let bytes = &mut bytes[..size_of_val(shown)];
        // Read as foreign memory: a value's padding has no defined content for the compiler.
        let around = if crate::host::read_into(shown.as_ptr().cast(), bytes) {
            bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        } else {
            Vec::new()
        };
        Self { why, at, used: words.len(), first, around }
    }
}

impl fmt::Display for Damaged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at word {} of {}; words from {}:", self.why, self.at, self.used, self.first)?;
        self.around.iter().try_for_each(|w| write!(f, " {w:08x}"))
    }
}

/// Packets taken from a stream, read once in the order of the calls. Each chunk goes back to the pool when the packet behind it is asked for.
#[derive(Default)]
pub(crate) struct Taken {
    chunks: VecDeque<Chunk>,
    /// The words of the first chunk that are read.
    at: usize,
}

/// The next packets of a [`Taken`], up to a number of them.
pub(crate) struct Packets<'a> {
    from: &'a mut Taken,
    left: usize,
}

impl Packets<'_> {
    /// The next packet, or none past the last of these.
    pub(crate) fn next(&mut self) -> Option<Packet<'_>> {
        self.left = self.left.checked_sub(1)?;
        self.from.next()
    }
}

impl Taken {
    /// The next `most` packets, which this then gives no more.
    pub(crate) fn part(&mut self, most: usize) -> Packets<'_> {
        Packets { from: self, left: most }
    }

    /// Whether every packet was read.
    pub(crate) fn is_empty(&self) -> bool {
        self.words() == 0
    }

    /// The words still to read.
    pub(crate) fn words(&self) -> usize {
        self.chunks.iter().map(|c| c.used).sum::<usize>() - self.at
    }

    /// The kinds of the packets still to read, in order, none of them taken; it ends at damaged words, which [`Taken::next`] tells.
    pub(crate) fn ahead(&self) -> impl Iterator<Item = Kind> {
        let mut chunks = self.chunks.iter();
        let (mut words, mut at, mut first): (&[Word], _, _) = (&[], 0, self.at);
        std::iter::from_fn(move || {
            loop {
                if at == words.len() {
                    let chunk = chunks.next()?;
                    (words, at) = (&chunk.words[..chunk.used], std::mem::take(&mut first));
                    continue;
                }
                let found = place(words, at).ok()?;
                at = found.end;
                if found.kind != Kind::Pad {
                    return Some(found.kind);
                }
            }
        })
    }

    /// The next packet. Words that are none end the process: what the list would do is not known.
    pub(crate) fn next(&mut self) -> Option<Packet<'_>> {
        self.try_next().unwrap_or_else(|damaged| stop(&damaged))
    }

    /// [`Taken::next`], with damage as an error.
    pub(super) fn try_next(&mut self) -> Result<Option<Packet<'_>>, Damaged> {
        let (at, found) = loop {
            let Some(chunk) = self.chunks.front() else { return Ok(None) };
            if self.at == chunk.used {
                self.chunks.pop_front().into_iter().for_each(|c| POOL.give(c));
                self.at = 0;
                continue;
            }
            let (at, words) = (self.at, &chunk.words[..chunk.used]);
            let found = place(words, at).map_err(|why| Damaged::new(words, at, why))?;
            self.at = found.end;
            if found.kind != Kind::Pad {
                break (at, found);
            }
        };
        let Chunk { words, used, notes } = self.chunks.front_mut().expect("the packet's chunk");
        let mut fields = Fields(&words[found.payload..found.end]);
        let packet = Packet::read(found.kind, &mut fields, notes).and_then(|packet| fields.end().map(|()| packet));
        packet.map(Some).map_err(|why| Damaged::new(&words[..*used], at, why))
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.chunks.drain(..).for_each(|c| POOL.give(c));
    }
}

/// Ends the process: a list's packets cannot be read, a fault of ours.
fn stop(damaged: &Damaged) -> ! {
    tracing::error!(%damaged, "stopping: a command list's packets are damaged");
    eprintln!("vesuvite: a command list's packets are damaged: {damaged}; stopping");
    #[cfg(target_os = "linux")]
    vesuvite_win32_linux::end_process_and_park(vesuvite_win32_linux::ProcessEnd { code: 1, reason: "a command list's packets are damaged", suspend_title: false, detach_images: false });
    #[cfg(not(target_os = "linux"))]
    std::process::abort()
}

#[cfg(test)]
mod tests;
