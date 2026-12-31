//! Card-only memory whose bytes the title writes at no moment the card is known to be done with them: its CPU side is RAM at the same address, and what was written goes up ahead of the next submission, so each list reads the bytes of its turn.
//!
//! **No write is missed.** The RAM can be read at any time and is closed to writes. A write lock opens its range and notes the pages ([`Pages::open`]); any other write faults, opens that one page and notes it ([`Pages::fault`], from the fault handler). A page that does not open is never noted: the fault stands and ends the game. The kernel's own writes, a file read into it, would fail there: they are told ahead, and their pages stay open and noted until they are done ([`Pages::kernel_writes`], [`Pages::kernel_wrote`]). [`Pool::send_written`] closes each noted page before it reads it, so what is written later faults and is noted for the submission after.

use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Relaxed, Release}};

use super::*;

const PAGE: u64 = 4096;
const WORDS: usize = (BUFFER_AREAS.len / PAGE / 64) as usize;

/// What the CPU side cost since the last line.
#[derive(Default)]
pub(super) struct Costs {
    /// Write locks, the pages they opened and the time that took, on the title's threads.
    locks: AtomicU64,
    lock_pages: AtomicU64,
    lock_ns: AtomicU64,
    /// Writes to a page that was closed, and the time in the handler alone. The kernel's part comes on top: a test measures 4.7 us for the whole of one, 1.7 us of it here.
    faults: AtomicU64,
    fault_ns: AtomicU64,
    /// Sends, their bytes, and the time of closing and copying, on the thread that submits.
    sends: AtomicU64,
    sent: AtomicU64,
    send_ns: AtomicU64,
}

/// A write of the kernel's under way ([`Pages::kernel_writes`]): its bytes, and the pages opened for it as runs of addresses.
#[must_use]
#[derive(Debug)]
pub(crate) struct Opened {
    range: (u64, u64),
    pages: Vec<(u64, u64)>,
}

/// What [`Pages::fault`] says of a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Answer {
    /// No page of a live buffer.
    Nobodys,
    /// The page is open and noted: the write goes on.
    Opened,
    /// A page of a live buffer that does not open, or one that could not be read: nothing is noted, and nobody else may open it.
    Refused,
}

/// The CPU side of a window's buffers of [`Kind::Ordered`], a bit a page.
pub(super) struct Pages {
    at: u64,
    /// Pages of a live buffer: RAM that can be read.
    live: Box<[AtomicU64]>,
    /// Pages open to writes since they last went up.
    noted: Box<[AtomicU64]>,
    /// The words of `noted` that may hold a bit.
    words: Box<[AtomicU64]>,
    /// Where the kernel writes now.
    kernel: Mutex<Vec<(u64, u64)>>,
    /// Faults answered [`Answer::Refused`] since the start (must be 0).
    refused: AtomicU64,
    pub(super) costs: Costs,
}

fn bits(words: usize) -> Box<[AtomicU64]> {
    (0..words).map(|_| AtomicU64::new(0)).collect()
}

/// `with` the word and the bits in it of pages `[from, to)`.
fn masks(from: usize, to: usize, mut with: impl FnMut(usize, u64)) {
    let mut page = from;
    while page < to {
        let end = to.min((page / 64 + 1) * 64);
        with(page / 64, u64::MAX >> (64 - (end - page)) << (page % 64));
        page = end;
    }
}

fn since(began: Instant) -> u64 {
    began.elapsed().as_nanos() as u64
}

impl Pages {
    pub(super) fn new(at: u64) -> Self {
        Self { at, live: bits(WORDS), noted: bits(WORDS), words: bits(WORDS.div_ceil(64)), kernel: Mutex::default(), refused: AtomicU64::new(0), costs: Costs::default() }
    }

    /// The pages that meet `[at, end)`, by number.
    fn pages(&self, at: u64, end: u64) -> (usize, usize) {
        (((at - self.at) / PAGE) as usize, (end - self.at).div_ceil(PAGE) as usize)
    }

    /// Whether `at` lies in a page of a live buffer. No lock: the fault handler asks.
    #[inline]
    pub(super) fn holds(&self, at: u64) -> bool {
        let Some(page) = at.checked_sub(self.at).map(|off| (off / PAGE) as usize) else { return false };
        self.live.get(page / 64).is_some_and(|word| word.load(Relaxed) >> (page % 64) & 1 != 0)
    }

    /// The title may have written the pages of `[at, end)`, which are open: the next submission takes them.
    pub(super) fn note(&self, at: u64, end: u64) {
        let (from, to) = self.pages(at, end);
        masks(from, to, |word, mask| {
            self.noted[word].fetch_or(mask, Release);
            self.words[word / 64].fetch_or(1 << (word % 64), Release);
        });
    }

    /// A buffer of `[at, at + taken)` begins, `reused` memory of an earlier one or not; with initial `data` its pages are open and noted. False if its pages are not there: then it did not begin, and none is noted.
    pub(super) fn begin(&self, at: u64, taken: u64, reused: bool, data: bool) -> bool {
        if reused {
            closed::close(at, taken);
        }
        let there = if data { closed::open(at, taken) } else { closed::read_only(at, taken) };
        if !there {
            // A part of them may be.
            closed::close(at, taken);
            return false;
        }
        let (from, to) = self.pages(at, at + taken);
        masks(from, to, |word, mask| {
            self.live[word].fetch_or(mask, Release);
        });
        if data {
            self.note(at, at + taken);
        }
        true
    }

    /// The buffer of `[at, at + taken)` ends. Its bytes stay readable, as a send may be reading them; the next buffer there clears them. One that did not begin has none.
    pub(super) fn end(&self, at: u64, taken: u64) {
        if !self.holds(at) {
            return;
        }
        let (from, to) = self.pages(at, at + taken);
        masks(from, to, |word, mask| {
            self.live[word].fetch_and(!mask, Release);
            self.noted[word].fetch_and(!mask, Release);
        });
        let _ = closed::read_only(at, taken);
    }

    /// Opens the pages of `[at, end)` and notes them; false, and none noted, if one did not open.
    fn opens(&self, at: u64, end: u64) -> bool {
        let began = Instant::now();
        // Opened first: a page noted before it is open could be closed again with no note left.
        if !closed::open(at, end - at) {
            return false;
        }
        self.note(at, end);
        let (from, to) = self.pages(at, end);
        self.costs.locks.fetch_add(1, Relaxed);
        self.costs.lock_pages.fetch_add((to - from) as u64, Relaxed);
        self.costs.lock_ns.fetch_add(since(began), Relaxed);
        true
    }

    /// The title is about to write `[at, end)` under a lock.
    pub(super) fn open(&self, at: u64, end: u64) {
        if !self.opens(at, end) {
            // Not noted, so none of them may stay open: the title's write is to fault.
            let _ = closed::read_only(at, end - at);
        }
    }

    fn kernel(&self) -> MutexGuard<'_, Vec<(u64, u64)>> {
        self.kernel.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The kernel is to write `[at, end)`: its pages of live buffers are opened and stay so until [`Self::kernel_wrote`]. `None` if one did not open: then nothing may be written.
    pub(super) fn kernel_writes(&self, at: u64, end: u64) -> Option<Opened> {
        // Held while the pages open, so that none is closed in between ([`Pool::send_written`]).
        let mut writes = self.kernel();
        let (from, to) = (at.max(self.at), end.min(self.at + BUFFER_AREAS.len));
        let mut pages: Vec<(u64, u64)> = Vec::new();
        let mut page = from & !(PAGE - 1);
        while from < to && page < to {
            if self.holds(page) {
                if !self.opens(page, page + PAGE) {
                    // Those opened before it stay noted: another thread may have written there meanwhile.
                    let opened = pages.iter().flat_map(|run| (run.0..run.1).step_by(PAGE as usize));
                    for page in opened.chain([page]).filter(|page| !writes.iter().any(|w| w.0 < page + PAGE && *page < w.1)) {
                        let _ = closed::read_only(page, PAGE);
                    }
                    return None;
                }
                match pages.last_mut() {
                    Some(run) if run.1 == page => run.1 += PAGE,
                    _ => pages.push((page, page + PAGE)),
                }
            }
            page += PAGE;
        }
        writes.push((at, end));
        Some(Opened { range: (at, end), pages })
    }

    /// The kernel is done with what [`Self::kernel_writes`] opened, whether it wrote all, a part or nothing.
    pub(super) fn kernel_wrote(&self, opened: Opened) {
        let mut writes = self.kernel();
        // Every page that was opened stays noted, not only the bytes the read reports: while it was open another thread's write there met no fault,
        // and only the note tells of it. A page nobody wrote goes up as it is, which changes nothing: the card only reads these buffers, so their
        // RAM is what the card has or is owed.
        for (from, to) in opened.pages {
            for page in (from..to).step_by(PAGE as usize).filter(|page| self.holds(*page)) {
                self.note(page, page + PAGE);
            }
        }
        if let Some(i) = writes.iter().position(|w| *w == opened.range) {
            writes.swap_remove(i);
        }
    }

    /// Closes `[at, end)` to writes; false if it stays open.
    fn close(&self, at: u64, end: u64) -> bool {
        let writes = self.kernel();
        !writes.iter().any(|w| w.0 < end && at < w.1) && closed::read_only(at, end - at)
    }

    /// An access of `at` faulted: a `write` met a closed page, a read one that is not there. In the fault handler: atomics, the clock and the page's protection alone.
    pub(super) fn fault(&self, at: u64, write: bool) -> Answer {
        if !self.holds(at) {
            return Answer::Nobodys;
        }
        let began = Instant::now();
        let page = at & !(PAGE - 1);
        if !write || !closed::commit(page, PAGE) {
            self.refused.fetch_add(1, Relaxed);
            return Answer::Refused;
        }
        self.note(page, page + PAGE);
        self.costs.faults.fetch_add(1, Relaxed);
        self.costs.fault_ns.fetch_add(since(began), Relaxed);
        Answer::Opened
    }

    /// The noted pages as runs of addresses, their notes taken.
    fn take(&self) -> Vec<(u64, u64)> {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (i, words) in self.words.iter().enumerate() {
            if words.load(Relaxed) == 0 {
                continue;
            }
            // The summary first: a note made meanwhile sets it again.
            let mut left = words.swap(0, AcqRel);
            while left != 0 {
                let word = i * 64 + left.trailing_zeros() as usize;
                left &= left - 1;
                let mut pages = self.noted[word].swap(0, AcqRel);
                while pages != 0 {
                    let first = pages.trailing_zeros();
                    let count = (pages >> first).trailing_ones();
                    pages &= !(u64::MAX >> (64 - count) << first);
                    let from = self.at + (word as u64 * 64 + u64::from(first)) * PAGE;
                    let to = from + u64::from(count) * PAGE;
                    match runs.last_mut() {
                        Some(run) if run.1 == from => run.1 = to,
                        _ => runs.push((from, to)),
                    }
                }
            }
        }
        runs
    }

    /// The costs since the last line, per frame.
    pub(super) fn line(&self, frames: f64) -> String {
        let c = &self.costs;
        let [locks, lock_pages, lock_ns, faults, fault_ns, sends, sent, send_ns] =
            [&c.locks, &c.lock_pages, &c.lock_ns, &c.faults, &c.fault_ns, &c.sends, &c.sent, &c.send_ns].map(|n| n.swap(0, Relaxed) as f64 / frames);
        format!(
            "areas_ordered: per frame locks={locks:.2} lock_pages={lock_pages:.1} lock_us={:.1} faults={faults:.2} fault_us={:.1} (the handler alone) sends={sends:.2} mb={:.3} send_us={:.1}; refused since the start={}",
            lock_ns / 1e3,
            fault_ns / 1e3,
            sent / 1e6,
            send_ns / 1e3,
            self.refused.load(Relaxed)
        )
    }
}

impl Pool {
    /// Sends what the title wrote to buffers of [`Kind::Ordered`] since the last submission took it, ahead of the lists of the one being prepared.
    pub(super) fn send_written(self: &Arc<Self>) {
        let runs = self.ordered.take();
        if runs.is_empty() {
            return;
        }
        let began = Instant::now();
        let costs = &self.ordered.costs;
        for (mut from, to) in runs {
            while from < to {
                let part = {
                    let mut book = self.book();
                    book.holding(from).filter(|(_, buffer, _)| buffer.kind == Kind::Ordered).map(|(start, buffer, _)| {
                        let rest = buffer.rest(start);
                        let end = to.min(start + rest.taken);
                        // Closed before the bytes are read, and with the book held, so that no end of the buffer comes between.
                        if !self.ordered.close(from, end) {
                            // Open still: they go up with every submission, so that no write is missed.
                            self.ordered.note(from, end);
                        }
                        (end, end.min(start + buffer.asked), buffer.lease.get_or_insert_with(|| Lease::new(self, rest)).clone())
                    })
                };
                // Freed since it was noted.
                let Some((end, written, lease)) = part else {
                    from += PAGE;
                    continue;
                };
                if from < written {
                    if self.card.send(from, written - from, lease) {
                        costs.sends.fetch_add(1, Relaxed);
                        costs.sent.fetch_add(written - from, Relaxed);
                    } else {
                        // The next submission tries again; this one's lists read the bytes before.
                        self.ordered.note(from, written);
                        let lost = NOT_SENT.hit();
                        if should_warn_pow2(lost) {
                            tracing::error!(at = format_args!("{from:#x}"), to = format_args!("{written:#x}"), lost, "areas: what the title wrote did not go up ahead of a submission that may read it (counted; tried again at the next)");
                        }
                    }
                }
                from = end;
            }
        }
        costs.send_ns.fetch_add(since(began), Relaxed);
    }
}

#[cfg(test)]
#[path = "ordered_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "kernel_tests.rs"]
mod kernel_tests;
