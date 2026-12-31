//! The title's view slots go back to its pool only when no list in flight
//! can name them, and their host slots keep what they showed until then.
//!
//! The title gives a view slot back with `desc_view_pool_free`, a lock-free
//! push onto a list that is last in, first out, with no frame count and no
//! fence: the slot freed last is the next one handed out.
//! Two of its paths free a slot
//! while frames in flight still pick it by the index in their data (a
//! material's parameter change, the mip record's release): lists recorded
//! before the free, and for the mip record's release lists of the frame
//! being recorded at the free, recorded after it, carry the index (the same
//! section). On the console that shows nothing: at most one frame is in
//! flight, and a slot handed out again names nothing until its texture's
//! reads are complete, then complete memory. Here the slot's next view is of
//! a host texture whose bytes are copied in at the next submission, and a
//! list sent before reads the texture's piece of the heap as it was left.
//!
//! So the push waits: [`defer`] (from the detour of `desc_view_pool_free`,
//! on the title's thread) queues the slot, and it is pushed ([`send`], and
//! at each later free) when [`FRAMES`] frames have begun since and every
//! submission started by then has finished. The frames counted are the
//! title's submit thread's (`crate::frame::current`: the frame-begin items it
//! has processed), not its render thread's, and a frame's lists are all
//! submitted once the submit thread begins the next frame. While the render
//! thread records frame M, the last frame whose lists can name the slot is
//! M, and the count is M-2 at least: the render thread waits for the present
//! before the last, no more.
//! Once it has recorded M, that last frame is M+1, which the update thread
//! builds then and whose draw data may name the slot, and the count is M-1
//! at least. Either way the count rises by three before every such list is
//! submitted. Until the
//! push no view can be written in the slot: the pool does not have it. The
//! slot's record reads as no view from the title's call on ([`defer`] clears
//! its tag and key; the push stores the list's link in its first word; no
//! title code reads a freed slot's record).
//!
//! The same wait keeps what the card has of the slot, for the lists above,
//! which may run up to the push: its record and the slot it names
//! (`crate::descriptor::cardrec::write::freed`), and the buffer's copy behind
//! it, which the lists go on bringing up to date. The title may give that
//! buffer's memory back meanwhile; a read that fails then refuses no list
//! (`crate::descriptor::only_freed_slots_name`). Just before the push
//! `given_back` ends all of it: after the push the pool may give the slot to
//! a view on any thread at once. So one clock, this module's, ends every hold.
//!
//! The pool has no count of its own and `desc_view_pool_alloc` returns 0
//! from an empty list, untested by its callers. More than [`LIMIT`] slots waiting is a stall of the ticket's, not a licence to push: a slot goes back only once its ticket is reached, whatever the queue's length, counted per call that finds it and said once.
//!
//! What the push calls is the title's function as it was, which is a
//! compare-and-exchange loop on the pool's globals and may run on any
//! thread.

use std::cell::LazyCell;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use crate::frame::Reached;
use crate::reclaim::EpochTicket;

/// Frames the submit thread must have begun since a free before its ticket is taken (module comment): the title's lists, not the host's work.
const FRAMES: u64 = 3;

/// Slots waiting at most. The pool holds 327,680; a driven run frees up to
/// some 2,800 a frame.
const LIMIT: usize = 65_536;

struct Waiting {
    slot: u64,
    /// The frame of the free.
    frame: u64,
    /// The ticket taken when [`FRAMES`] frames had begun since the free.
    stamp: Option<EpochTicket>,
}

struct Queue {
    entries: VecDeque<Waiting>,
    /// Length of the stamped prefix `entries[0..stamped]` whose entries all
    /// have a stamp; every entry at `stamped..` still has none.
    /// Advancing this cursor avoids rescanning thousands of already-stamped
    /// entries on every `defer` / `send`.
    stamped: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            stamped: 0,
        }
    }

    fn push(&mut self, slot: u64, frame: u64) {
        self.entries.push_back(Waiting { slot, frame, stamp: None });
    }

    /// Stamps newly eligible entries from `self.stamped` with one `ticket` and drains those `reached` covers; the middle value is 1 when more than `LIMIT` still wait.
    fn take_ready(
        &mut self,
        frame: u64,
        ticket: impl FnOnce() -> EpochTicket,
        reached: impl FnOnce() -> Reached,
    ) -> (Vec<u64>, u64, u64) {
        if self.entries.is_empty() {
            return (Vec::new(), 0, 0);
        }
        // Oldest first, so the frames and the stamps rise along the queue.
        let ticket = LazyCell::new(ticket);
        while let Some(w) = self.entries.get_mut(self.stamped) {
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = Some(*ticket);
            self.stamped += 1;
        }
        let at = LazyCell::new(reached);
        let mut ready = Vec::new();
        let mut waited_frames = 0u64;
        while let Some(w) = self.entries.front() {
            if !w.stamp.is_some_and(|t| at.covers(&t)) {
                break;
            }
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            self.entries.pop_front();
            self.stamped -= 1;
        }
        (ready, u64::from(self.entries.len() > LIMIT), waited_frames)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
/// Lock-free mirror of `!QUEUE.entries.is_empty()` so [`send`] skips locking
/// `QUEUE` when idle.
static HAS_WAITING: AtomicBool = AtomicBool::new(false);

/// `desc_view_pool_free` as it was (`apps/vesuvite` `hooks`), as an address;
/// 0 until the detour is placed.
static PUSH: AtomicUsize = AtomicUsize::new(0);

const DEFERRED: usize = 0;
const PUSHED: usize = 1;
const OVER_LIMIT: usize = 2;
const WAITED_FRAMES: usize = 3;
const COUNTS: usize = 4;
static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static MOST: AtomicU64 = AtomicU64::new(0);
static OVER_SAID: AtomicU64 = AtomicU64::new(0);
/// The slots in [`QUEUE`], by their record's address, for [`waits`]: in here before the record is cleared, out before it goes back.
static WAITING: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// The slots (their records' addresses) held back from the title's pool now (`crate::texprobe`).
pub(crate) fn held_back() -> std::collections::HashSet<u64> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.iter().map(|w| w.slot).collect()
}

/// Whether the slot at `slot` (its record's address) waits here for its
/// push: its record reads as no view, and lists may still pick it by index.
pub(crate) fn waits(slot: u64) -> bool {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&slot))
}

/// The detour is placed: `push` is `desc_view_pool_free` as it was.
pub fn placed(push: usize) {
    PUSH.store(push, Relaxed);
}

/// The title freed the view slot at `slot` (its record's address), and the
/// layer has been told: the record reads as no view from here on, and the
/// slot goes back to the title's pool when no list in flight can name it
/// (module comment). The slots that can go back now do.
pub fn defer(slot: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(slot);
    // The title gave the record up with this call, and no thread writes it until the pool hands the slot out again.
    crate::descriptor::cardrec::write::freed(slot);
    FRAME[DEFERRED].fetch_add(1, Relaxed);
    let push = PUSH.load(Relaxed);
    let (ready, over, waited_frames) = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let frame = crate::frame::current();
        q.push(slot, frame);
        MOST.fetch_max(q.entries.len() as u64, Relaxed);
        let out = if push != 0 {
            q.take_ready(frame, crate::frame::ticket, Reached::now)
        } else {
            (Vec::new(), 0, 0)
        };
        HAS_WAITING.store(!q.entries.is_empty(), Release);
        out
    };
    if push != 0 {
        finish_send(push, ready, over, waited_frames);
    }
}

/// Pushes the slots whose wait is over (module comment), each after its
/// record's hold is ended, outside the queue's lock; from [`defer`] and once
/// a submission (`Host::submit`).
pub(crate) fn send() {
    let push = PUSH.load(Relaxed);
    if push == 0 || !HAS_WAITING.load(Acquire) {
        return;
    }
    let (ready, over, waited_frames) = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
            return;
        }
        let frame = crate::frame::current();
        let out = q.take_ready(frame, crate::frame::ticket, Reached::now);
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
        }
        out
    };
    finish_send(push, ready, over, waited_frames);
}

fn finish_send(push: usize, ready: Vec<u64>, over: u64, waited_frames: u64) {
    if waited_frames > 0 {
        FRAME[WAITED_FRAMES].fetch_add(waited_frames, Relaxed);
    }
    if over > 0 {
        FRAME[OVER_LIMIT].fetch_add(over, Relaxed);
        if OVER_SAID.swap(1, Relaxed) == 0 {
            tracing::warn!(
                "freed view slots: more than {LIMIT} wait to go back to the title's pool; none goes back before its \
                 ticket is reached, so a stall of the lists or the queues ends in an empty pool (said once; counted in \
                 the periodic line)"
            );
        }
    }
    if ready.is_empty() {
        return;
    }
    FRAME[PUSHED].fetch_add(ready.len() as u64, Relaxed);
    if let Some(w) = WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for &slot in &ready {
            w.remove(&slot);
        }
    }
    // SAFETY: `desc_view_pool_free(slot)` as it was, for a slot the title
    // freed and nothing has taken since; a compare-and-exchange loop on the
    // pool's list, on any thread.
    let push: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    for slot in ready {
        // Before the push: once the pool has the slot, another thread may write a view there.
        crate::descriptor::cardrec::write::given_back(slot);
        push(slot);
    }
}

/// The periodic line (diagnostics builds): per frame, the frees held back
/// and the slots pushed, how long they waited, the calls that found more than [`LIMIT`] waiting (must be 0).
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64);
        let waiting = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
        if c[DEFERRED] > 0.0 || waiting > 0 {
            tracing::debug!(
                "freed view slots per frame: {:.1} held back from the title's pool, {:.1} given back (after {:.1} frames \
                 on average), {:.2} calls that found more than {LIMIT} waiting (expected 0); \
                 now {waiting} wait, the most since the start {}",
                c[DEFERRED] / frames,
                c[PUSHED] / frames,
                if c[PUSHED] > 0.0 { c[WAITED_FRAMES] / c[PUSHED] } else { 0.0 },
                c[OVER_LIMIT] / frames,
                MOST.load(Relaxed),
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::reclaim::ReclaimEpoch;

    static EPOCH: ReclaimEpoch<()> = ReclaimEpoch::new();

    fn stamp(started: u64) -> EpochTicket {
        EPOCH.ticket([started, 0, 0])
    }

    fn take(q: &mut Queue, frame: u64, started: u64, finished: u64) -> (Vec<u64>, u64, u64) {
        q.take_ready(frame, || stamp(started), || Reached::of(&EPOCH, [finished, 0, 0]))
    }

    fn ref_take_ready(
        q: &mut VecDeque<Waiting>,
        frame: u64,
        started: u64,
        finished: u64,
    ) -> (Vec<u64>, u64, u64) {
        if q.is_empty() {
            return (Vec::new(), 0, 0);
        }
        for w in q.iter_mut() {
            if w.stamp.is_some() {
                continue;
            }
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = Some(stamp(started));
        }
        let mut ready = Vec::new();
        let mut waited_frames = 0u64;
        while let Some(w) = q.front() {
            if w.stamp.is_none_or(|t| finished < t.queues()[0]) {
                break;
            }
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            q.pop_front();
        }
        (ready, u64::from(q.len() > LIMIT), waited_frames)
    }

    #[test]
    fn queue_stamp_cursor_matches_full_scan_and_limit_stall() {
        let mut fast = Queue::new();
        let mut reference: VecDeque<Waiting> = VecDeque::new();
        let mut slot = 0x1000u64;
        let mut frame = 1u64;
        let mut started = 1u64;
        let mut finished = 0u64;

        let check_invariant = |q: &Queue, r: &VecDeque<Waiting>| {
            assert_eq!(q.entries.len(), r.len());
            assert!(q.stamped <= q.entries.len());
            for (i, (a, b)) in q.entries.iter().zip(r.iter()).enumerate() {
                assert_eq!((a.slot, a.frame, a.stamp), (b.slot, b.frame, b.stamp));
                if i < q.stamped {
                    assert!(a.stamp.is_some(), "prefix index {i} must be stamped");
                } else {
                    assert!(a.stamp.is_none(), "suffix index {i} must be unstamped");
                }
            }
        };

        // Steady-state frames with staggered submissions & finishes.
        for step in 0..400u64 {
            if step % 20 == 0 {
                frame += 1;
            }
            if step % 7 == 0 {
                started += 1;
            }
            if step % 11 == 0 && finished < started {
                finished += 1;
            }
            for _ in 0..5 {
                slot += 0x20;
                fast.push(slot, frame);
                reference.push_back(Waiting { slot, frame, stamp: None });
                let got = take(&mut fast, frame, started, finished);
                let exp = ref_take_ready(&mut reference, frame, started, finished);
                assert_eq!(got, exp);
                check_invariant(&fast, &reference);
            }
        }

        // Drain everything.
        frame += FRAMES + 1;
        started += 1;
        finished = started;
        let got = take(&mut fast, frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert!(fast.entries.is_empty());
        assert_eq!(fast.stamped, 0);

        // Past LIMIT with nothing stamped: nothing goes back, the stall is reported.
        for _ in 0..=LIMIT + 10 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: None });
        }
        let got = take(&mut fast, frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!((got.0.len(), got.1), (0, 1));
        assert_eq!(fast.entries.len(), LIMIT + 11);
        assert_eq!(fast.stamped, 0);
        check_invariant(&fast, &reference);

        // Past LIMIT with every entry stamped and unfinished: still nothing goes back.
        frame += FRAMES;
        started += 10;
        let got = take(&mut fast, frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!((got.0.len(), got.1), (0, 1));
        assert_eq!(fast.stamped, LIMIT + 11);
        check_invariant(&fast, &reference);

        // The ticket reached: all go back and the stall is over.
        finished = started;
        let got = take(&mut fast, frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!((got.0.len(), got.1), (LIMIT + 11, 0));
        assert!(fast.entries.is_empty());
        assert_eq!(fast.stamped, 0);
        check_invariant(&fast, &reference);
    }

    #[test]
    fn a_slot_past_the_limit_is_never_pushed_before_its_ticket() {
        let mut q = Queue::new();
        for i in 0..=LIMIT as u64 {
            q.push(0x1000 + i * 0x20, 1);
        }
        let (ready, over, _) = take(&mut q, 1 + FRAMES, 9, 8);
        assert!(ready.is_empty());
        assert_eq!(over, 1);
        assert_eq!(q.entries.len(), LIMIT + 1);
        let (ready, over, _) = take(&mut q, 1 + FRAMES, 9, 9);
        assert_eq!((ready.len(), over), (LIMIT + 1, 0));
        assert_eq!(ready[0], 0x1000, "oldest first");
    }

    #[test]
    fn a_slot_goes_back_once_the_ticket_taken_frames_after_its_free_is_reached() {
        let mut q = Queue::new();
        q.push(0x40, 10);
        assert!(take(&mut q, 10 + FRAMES - 1, 5, 99).0.is_empty(), "the title's frames come first");
        assert!(take(&mut q, 10 + FRAMES, 7, 6).0.is_empty(), "stamped with the batches submitted then");
        assert!(take(&mut q, 10 + FRAMES + 1, 50, 6).0.is_empty(), "a stamp is taken once");
        assert_eq!(take(&mut q, 10 + FRAMES + 1, 50, 7).0, vec![0x40]);
    }

    #[test]
    fn a_list_live_at_the_stamp_holds_the_slot_back() {
        let epoch: ReclaimEpoch<()> = ReclaimEpoch::new();
        let mut q = Queue::new();
        q.push(0x40, 1);
        let live = epoch.begin();
        let step = |q: &mut Queue| q.take_ready(1 + FRAMES, || epoch.ticket([0; 3]), || Reached::of(&epoch, [0; 3])).0;
        assert!(step(&mut q).is_empty());
        let _ = epoch.end(live);
        assert_eq!(step(&mut q), vec![0x40]);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_slotfree_cursor_vs_full_scan() {
        use std::time::Instant;

        // Driven run: ~2,800 frees/frame x 3+ frames queued (~8,400 entries, first 2,800 stamped waiting on GPU finish).
        let mut fast = Queue::new();
        let mut old: VecDeque<Waiting> = VecDeque::new();
        for f in 1..=4u64 {
            for i in 0..2_800u64 {
                let s = (f << 20) + i * 32;
                fast.push(s, f);
                old.push_back(Waiting { slot: s, frame: f, stamp: None });
            }
        }
        // Frame 4: frame-1 entries get stamped with stamp=10 (still in flight, finished=9).
        let _ = take(&mut fast, 4, 10, 9);
        let _ = ref_take_ready(&mut old, 4, 10, 9);

        let defers = 2_800u64;
        let t0 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            old.push_back(Waiting { slot: s, frame: 4, stamp: None });
            let (ready, _, _) = ref_take_ready(&mut old, 4, 10, 9);
            std::hint::black_box(ready);
        }
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            fast.push(s, 4);
            let (ready, _, _) = take(&mut fast, 4, 10, 9);
            std::hint::black_box(ready);
        }
        let new_dt = t1.elapsed();

        eprintln!(
            "{defers} defers in one frame (2,800 stamped + 8,400 queued): old(O(N^2) rescan)={:.3} ms -> new(O(1) cursor)={:.3} ms, speedup={:.1}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }
}
