//! Memory the title writes back whole each frame, whatever changed in it: the gpupool region, 12 MB. On the console a write-back sends what the cache has changed. Here only the lines that differ from what went up last are announced to the lanes ([`Resent::announce`]).
//!
//! Lists read this memory all the time and nothing of the title's orders its writes against them, so what does go up goes as copies in the order of the lists, never straight ([`super::direct`]).
//!
//! What the card itself writes there stays, as on the console, where a write-back sends no line the CPU has not written. One difference is left: a CPU write of the bytes that were there before is sent on the console, over what the card wrote; here nothing has changed and nothing goes up. So a program that writes there is counted ([`Resent::card_writes`]): with none it makes no difference.
//!
//! **What went up last** is kept beside the region, by 64 KiB. Every announcement of these bytes goes through here, of whatever event, and holds its part's lock until its copy is queued: so the kept bytes are those of the last copy, and bytes equal to them are on the card already, or on their way ahead of any later submission. A part is known once it went up whole, and nothing is any more when a submission's copies are lost ([`Resent::forget`]).

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::*;

const PART: usize = 64 << 10;
/// What is compared, and sent at the least.
const LINE: usize = 64;

static CARD_WRITES: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.heapfeed", "whole_region_card_writes")
    .what("ranges programs were declared to write that begin in the region the title writes back whole: a title write of unchanged bytes over them would be missed");
static CARD_WRITES_FROM_BEFORE: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.heapfeed", "whole_region_card_writes_from_before")
    .what("ranges programs were declared to write that begin before that region and reach into it, as a root view with no size does");

#[derive(Default)]
struct Part {
    /// Its bytes as they went up last; none before it went up whole.
    sent: Option<Box<[u8]>>,
}

struct Region {
    from: usize,
    to: usize,
    parts: Box<[Mutex<Part>]>,
}

/// The region, once the title has said where it is.
pub(super) struct Resent {
    region: OnceLock<Region>,
    /// Since the last line: bytes compared, and those of them that went up again.
    compared: AtomicU64,
    changed: AtomicU64,
    /// And the nanoseconds the write-backs spent reading and comparing, on the title's threads.
    compare_ns: AtomicU64,
}

/// Bytes already read, in the place of title memory `[from, from + bytes.len())`.
struct Read<'a, Io> {
    from: usize,
    bytes: &'a [u8],
    io: &'a Io,
}

impl<Io: Card> Card for Read<'_, Io> {
    fn readers(&self) -> direct::Readers {
        self.io.readers()
    }
    fn frontier(&self) -> u64 {
        self.io.frontier()
    }
    fn finished(&self) -> u64 {
        self.io.finished()
    }
}

impl<Io: TitleIo> TitleIo for Read<'_, Io> {
    fn read(&self, src: usize, dst: *mut u8, len: usize) -> bool {
        let bytes = &self.bytes[src - self.from..][..len];
        // SAFETY: memory of `len` bytes cut for this read, as `TitleIo::read` is given it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, len) };
        true
    }
    fn unreadable(&self, bytes: u64) {
        self.io.unreadable(bytes);
    }
    fn make(&self, want: Want) -> Option<Made> {
        self.io.make(want)
    }
    fn no_upload_memory(&self, bytes: u64) {
        self.io.no_upload_memory(bytes);
    }
}

/// Passes on what happened to each piece, and keeps whether any failed.
struct Watched<'a, S> {
    sink: &'a mut S,
    failed: bool,
}

impl<S: PieceSink> PieceSink for Watched<'_, S> {
    fn succeeded(&mut self, a: usize, b: usize) {
        self.sink.succeeded(a, b);
    }
    fn failed(&mut self, a: usize, b: usize) {
        self.failed = true;
        self.sink.failed(a, b);
    }
}

/// The runs `[a, b)` of lines in which `now` differs from `sent`. A line that is the same is in none: the card may have written it.
fn changed(now: &[u8], sent: &[u8]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (block, (now, sent)) in now.chunks(4096).zip(sent.chunks(4096)).enumerate() {
        if now == sent {
            continue;
        }
        for (line, _) in now.chunks(LINE).zip(sent.chunks(LINE)).enumerate().filter(|(_, (now, sent))| now != sent) {
            let a = block * 4096 + line * LINE;
            let b = a + LINE.min(now.len() - line * LINE);
            match runs.last_mut() {
                Some(last) if a == last.1 => last.1 = b,
                _ => runs.push((a, b)),
            }
        }
    }
    runs
}

thread_local! {
    static NOW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Resent {
    pub(super) const fn new() -> Resent {
        Resent { region: OnceLock::new(), compared: AtomicU64::new(0), changed: AtomicU64::new(0), compare_ns: AtomicU64::new(0) }
    }

    /// The title writes `[from, to)` back whole; it stays where it is for the run.
    pub(super) fn set(&self, from: usize, to: usize) {
        let region = self.region.get_or_init(|| Region { from, to, parts: (0..(to - from).div_ceil(PART)).map(|_| Mutex::default()).collect() });
        if (region.from, region.to) != (from, to) {
            static MOVED: std::sync::Once = std::sync::Once::new();
            MOVED.call_once(|| tracing::warn!(was = format_args!("{:#x}..{:#x}", region.from, region.to), now = format_args!("{from:#x}..{to:#x}"), "the fed graphics heap: the region the title writes back whole has moved; it goes up whole each frame from now on"));
        }
    }

    /// [`Lanes::announce`], but for the bytes of the region that went up before and are the same.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn announce<S: PieceSink>(&self, lanes: &Lanes, lane: usize, address: usize, len: usize, event: Event, mut checked: Option<Checked<'_>>, sink: &mut S, io: &impl TitleIo) {
        let end = address.saturating_add(len);
        let mut plain = |from: usize, to: usize, checked: &mut Option<Checked<'_>>, sink: &mut S| {
            if from < to {
                lanes.announce(lane, from, to - from, event, checked.as_mut().map(|c| Checked { checks: c.checks, record: c.record }), sink, io);
            }
        };
        let Some(region) = self.region.get().filter(|r| r.from < end && address < r.to && lanes.range().is_some()) else {
            return plain(address, end, &mut checked, sink);
        };
        plain(address, region.from, &mut checked, sink);
        let (mut at, to) = (address.max(region.from), end.min(region.to));
        while at < to {
            let index = (at - region.from) / PART;
            let part_from = region.from + index * PART;
            let part_to = (part_from + PART).min(region.to);
            let upto = to.min(part_to);
            let mut part = region.parts[index].lock().unwrap_or_else(PoisonError::into_inner);
            let whole = (at, upto) == (part_from, part_to);
            NOW.with_borrow_mut(|now| {
                now.resize(PART, 0);
                let now = &mut now[..upto - at];
                let began = Instant::now();
                if !io.read(at, now.as_mut_ptr(), now.len()) {
                    // The lanes find it unreadable too, and count it.
                    part.sent = None;
                    return plain(at, upto, &mut checked, sink);
                }
                let of = at - part_from;
                let runs = match &part.sent {
                    Some(sent) if event == Event::WriteBack => {
                        let runs = changed(now, &sent[of..of + now.len()]);
                        self.compare_ns.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        self.compared.fetch_add(now.len() as u64, Ordering::Relaxed);
                        self.changed.fetch_add(runs.iter().map(|r| (r.1 - r.0) as u64).sum(), Ordering::Relaxed);
                        // All of it counts as announced: what is not sent again is as it went up.
                        if let Some(c) = checked.as_mut().filter(|c| c.record) {
                            c.checks.verify.announced(at, upto);
                        }
                        runs
                    }
                    _ => vec![(0, now.len())],
                };
                let read = Read { from: at, bytes: now, io };
                let mut watched = Watched { sink, failed: false };
                for &(a, b) in &runs {
                    lanes.announce(lane, at + a, b - a, event, checked.as_mut().map(|c| Checked { checks: c.checks, record: c.record }), &mut watched, &read);
                }
                if watched.failed {
                    part.sent = None;
                } else if let Some(sent) = &mut part.sent {
                    for (a, b) in runs {
                        sent[of + a..of + b].copy_from_slice(&now[a..b]);
                    }
                } else if whole {
                    part.sent = Some(now.to_vec().into());
                }
            });
            drop(part);
            at = upto;
        }
        plain(region.to.max(address), end, &mut checked, sink);
    }

    /// `list`'s programs may write `[address, address + len)` of the heap on the card, declared at `by`: counted if it meets the region.
    pub(super) fn card_writes(&self, address: usize, len: usize, by: &std::panic::Location<'_>) {
        let Some(region) = self.region.get().filter(|r| address < r.to && r.from < address.saturating_add(len)) else { return };
        let counter = if address >= region.from { &CARD_WRITES } else { &CARD_WRITES_FROM_BEFORE };
        let hits = counter.hit();
        if should_warn_pow2(hits) {
            tracing::warn!(address = format_args!("{address:#x}"), len, region = format_args!("{:#x}..{:#x}", region.from, region.to), %by, count = counter.name(), hits, "the fed graphics heap: a program may write the region the title writes back whole (said at each count that doubles)");
        }
    }

    /// Copies of the heap never reached the card: all of the region goes up again.
    pub(super) fn forget(&self) {
        for part in self.region.get().iter().flat_map(|region| &region.parts) {
            part.lock().unwrap_or_else(PoisonError::into_inner).sent = None;
        }
    }

    /// The region's parts known to be on the card or on their way to it, by lines no copy waits for in `lanes`, touching ones joined.
    pub(super) fn sent_by_now(&self, lanes: &Lanes) -> Vec<(usize, Vec<u8>)> {
        let Some(region) = self.region.get() else { return Vec::new() };
        let mut out = Vec::new();
        for (i, part) in region.parts.iter().enumerate() {
            let part = part.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(sent) = &part.sent else { continue };
            let from = region.from + i * PART;
            // With the part held no copy of it is queued meanwhile.
            for (a, b) in outside(from, from + sent.len(), &lanes.waiting_in(from, from + sent.len())) {
                out.push((a, sent[a - from..b - from].to_vec()));
            }
        }
        out
    }

    /// Bytes compared since the last call, those of them that went up again, and the nanoseconds of comparing.
    pub(super) fn counts(&self) -> [u64; 3] {
        [&self.compared, &self.changed, &self.compare_ns].map(|c| c.swap(0, Ordering::Relaxed))
    }
}
