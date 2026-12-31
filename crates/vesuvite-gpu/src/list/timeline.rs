//! When the title's lists were closed, run and sent, for the report's lines `list_waits:` and `list_frame:`. Kept only while there are list workers.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::work::{Cause, Work};

/// The lists a window names.
const NAMED: usize = 5;

/// `at` on the clock of this module, which never says 0.
pub(super) fn ns(at: Instant) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    at.saturating_duration_since(*START.get_or_init(Instant::now)).as_nanos() as u64 + 1
}

/// A run of a recording's packets, or several that follow each other.
#[derive(Clone, Copy, Debug)]
pub(super) struct Run {
    pub(super) began: u64,
    pub(super) ended: u64,
    pub(super) packets: u64,
    pub(super) cause: Cause,
}

/// The title's Close of a recording: when, 0 for none, and in which frame.
#[derive(Default)]
pub(super) struct Closed {
    at: AtomicU64,
    frame: AtomicU64,
    /// Which of the frame's lists it is, by their Closes.
    number: AtomicU64,
    runs: Mutex<Runs>,
}

/// What ran of a recording.
#[derive(Debug, Default)]
struct Runs {
    ahead: Ahead,
    /// What ended after the title's Close.
    after: Option<Run>,
    /// Each, with the worker whose it is.
    all: Vec<(Run, Option<usize>)>,
    /// Its frame has it: a list sent again is not noted twice.
    noted: bool,
}

/// Runs of one worker closer together than this are noted as one: it follows an open list in small pieces.
const JOINED: u64 = 20_000;

impl Runs {
    /// `closed`: the title's Close, 0 for none yet; what ran before it stays apart from what ran after.
    fn note(&mut self, run: Run, worker: Option<usize>, closed: u64) {
        if let Some((last, who)) = self.all.last_mut()
            && worker.is_some()
            && *who == worker
            && run.began.saturating_sub(last.ended) < JOINED
            && (closed == 0 || last.ended > closed)
        {
            (last.ended, last.packets) = (run.ended, last.packets + run.packets);
        } else {
            self.all.push((run, worker));
        }
    }
}

/// Packets that ran before the title closed their list, and the time that took.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Ahead {
    pub(super) packets: u64,
    pub(super) ns: u64,
}

impl Ahead {
    fn add(&mut self, run: Run) {
        self.packets += run.packets;
        self.ns += run.ended.saturating_sub(run.began);
    }
}

/// The lists closed in one frame: from the first Close to the last end of a run, and the workers' time in between.
pub(super) struct Span {
    pub(super) frame: u64,
    pub(super) first_close: u64,
    pub(super) last_end: u64,
    pub(super) busy: u64,
    /// How many were closed, and those of them that were sent, in that order.
    pub(super) closed: u64,
    pub(super) lists: Vec<Listed>,
    /// Of all [`Self::lists`].
    pub(super) runs: Vec<(Run, Option<usize>)>,
    /// Lists that were sent and found no room here ([`MOST_LISTS`]): while nothing is presented, a frame goes on and on.
    pub(super) no_room: u64,
}

/// The lists of a frame that are kept, and how many runs of theirs: several times what a frame in play has.
const MOST_LISTS: usize = 1024;
const MOST_RUNS: usize = 8 * MOST_LISTS;

impl Span {
    pub(super) fn len(&self) -> u64 {
        self.last_end.saturating_sub(self.first_close)
    }
}

/// A sent list of a [`Span`].
pub(super) struct Listed {
    pub(super) number: u64,
    pub(super) closed: u64,
    /// When its ExecuteCommandLists began, which no other's did.
    pub(super) sent: u64,
    pub(super) runs: std::ops::Range<usize>,
}

/// A list its submission had to wait for or run itself.
#[derive(Clone, Copy, Debug)]
pub(super) struct Waited {
    /// What the title was recording at the first draw, or in a list without one at the first dispatch.
    pub(super) phase: Option<&'static str>,
    pub(super) run: Run,
    pub(super) ahead: Ahead,
    pub(super) closed: u64,
    pub(super) sent: u64,
    /// The submission's time for it: the wait left at its place in the submission, or its run there.
    pub(super) cost: u64,
}

/// What a window saw.
pub(super) struct Kept {
    /// Of this frame and the one before, by the number's lowest bit.
    spans: [Option<Span>; 2],
    /// Over the frames that are through.
    pub(super) frames: u64,
    pub(super) span_ns: u64,
    pub(super) busy_ns: u64,
    /// Runs that ended two frames or more after their list's Close, in no frame's span.
    pub(super) strays: u64,
    pub(super) ahead: Ahead,
    /// How often a job let an open list go for a thread that wanted the recording.
    pub(super) let_go: u64,
    /// The dearest first.
    pub(super) dearest: Vec<Waited>,
    /// The longest of the frames that are through.
    pub(super) longest: Option<Span>,
    /// Lists sent when their frame was through already and another had its place: in no frame's lists.
    pub(super) sent_late: u64,
}

impl Kept {
    const NEW: Self = Self { spans: [const { None }; 2], frames: 0, span_ns: 0, busy_ns: 0, strays: 0, ahead: Ahead { packets: 0, ns: 0 }, let_go: 0, dearest: Vec::new(), longest: None, sent_late: 0 };
}

static KEPT: Mutex<Kept> = Mutex::new(Kept::NEW);

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

/// A job let an open list go for a thread that wanted the recording.
pub(super) fn let_go() {
    kept().let_go += 1;
}

impl Closed {
    fn runs(&self) -> MutexGuard<'_, Runs> {
        self.runs.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The title closes the list.
    pub(super) fn now(&self) {
        if !crate::workers::on() {
            return;
        }
        let (at, frame) = (ns(Instant::now()), crate::queue::presented());
        self.frame.store(frame, Relaxed);
        self.at.store(at, Relaxed);
        let mut kept = kept();
        let kept = &mut *kept;
        let span = &mut kept.spans[frame as usize & 1];
        if span.as_ref().is_none_or(|span| span.frame != frame) {
            if let Some(over) = span.take().filter(|span| span.last_end != 0) {
                kept.frames += 1;
                kept.span_ns += over.len();
                kept.busy_ns += over.busy;
                if kept.longest.as_ref().is_none_or(|longest| longest.len() < over.len()) {
                    kept.longest = Some(over);
                }
            }
            *span = Some(Span { frame, first_close: at, last_end: 0, busy: 0, closed: 0, lists: Vec::new(), runs: Vec::new(), no_room: 0 });
        }
        if let Some(span) = span {
            self.number.store(span.closed, Relaxed);
            span.closed += 1;
        }
    }

    pub(super) fn reset(&self) {
        self.at.store(0, Relaxed);
        let mut runs = self.runs();
        let mut all = std::mem::take(&mut runs.all);
        all.clear();
        *runs = Runs { all, ..Runs::default() };
    }

    /// Packets of the list have run.
    pub(super) fn ran(&self, run: Run) {
        if !crate::workers::on() {
            return;
        }
        let closed = self.at.load(Relaxed);
        let worker = (run.cause == Cause::Worker).then(crate::workers::number).flatten();
        self.runs().note(run, worker, closed);
        if closed == 0 || run.ended <= closed {
            self.runs().ahead.add(run);
            kept().ahead.add(run);
            return;
        }
        {
            let after = &mut self.runs().after;
            *after = Some(after.map_or(run, |before| Run { began: before.began, packets: before.packets + run.packets, ..run }));
        }
        let frame = self.frame.load(Relaxed);
        let mut kept = kept();
        let Some(span) = kept.spans[frame as usize & 1].as_mut().filter(|span| span.frame == frame) else {
            kept.strays += 1;
            return;
        };
        span.last_end = span.last_end.max(run.ended);
        if run.cause == Cause::Worker {
            span.busy += run.ended.saturating_sub(run.began.max(closed));
        }
    }
}

impl Closed {
    /// The list closed at `closed` goes to its frame, if that is still kept and has room; else it is counted.
    fn noted(&self, closed: u64, sent: u64, runs: &[(Run, Option<usize>)]) {
        let frame = self.frame.load(Relaxed);
        let mut kept = kept();
        let Some(span) = kept.spans[frame as usize & 1].as_mut().filter(|span| span.frame == frame) else {
            kept.sent_late += 1;
            return;
        };
        if span.lists.len() < MOST_LISTS && span.runs.len() + runs.len() <= MOST_RUNS {
            let from = span.runs.len();
            span.runs.extend_from_slice(runs);
            span.lists.push(Listed { number: self.number.load(Relaxed), closed, sent, runs: from..span.runs.len() });
        } else {
            span.no_room += 1;
        }
    }
}

/// A submission that began at `sent` has `work`'s packets behind it, after `waited` for the thread that ran them.
pub(super) fn sent(work: &Work, sent: u64, waited: Duration) {
    let closed = work.closed_at.at.load(Relaxed);
    let phase = work.lock().tally.drew_in();
    let (ahead, after) = {
        let mut runs = work.closed_at.runs();
        if closed != 0 && !std::mem::replace(&mut runs.noted, true) {
            work.closed_at.noted(closed, sent, &runs.all);
        }
        (runs.ahead, runs.after)
    };
    let Some(run) = after.filter(|_| closed != 0) else { return };
    let own = run.cause == Cause::Submission && run.began >= sent;
    let cost = if own { run.ended.saturating_sub(run.began) } else { waited.as_nanos() as u64 };
    if cost == 0 {
        return;
    }
    let dearest = &mut kept().dearest;
    let place = dearest.partition_point(|other| other.cost >= cost);
    dearest.insert(place, Waited { phase, run, ahead, closed, sent, cost });
    dearest.truncate(NAMED);
}

/// The window up to now; frames still under way stay for the next.
pub(super) fn take() -> Kept {
    let mut kept = kept();
    let spans = std::mem::take(&mut kept.spans);
    std::mem::replace(&mut *kept, Kept { spans, ..Kept::NEW })
}

/// The report's lines of the window since the last call; none without workers.
///
/// `list_waits`: the lists that held submissions up the longest, and how the workers filled the time from a frame's first Close to its last list's end.
///
/// `ahead_*` of a list ran before its Close, the rest is its `packets` and `run_ms`; `followed` sums the first by frame. A list closed late has a short `close_to_submission_ms`, one that stood in the queue a long `close_to_start_ms`, a long one a `run_ms` far above that of the others (`run_ms` over `lists` in the packets line).
///
/// `list_frame`: every list of the longest of the frames averaged there ([`Span::lines`]).
pub(crate) fn waits_lines() -> Vec<String> {
    if !crate::workers::on() {
        return Vec::new();
    }
    let Kept { frames, span_ns, busy_ns, strays, ahead, let_go, dearest, longest, sent_late, .. } = take();
    if frames == 0 && dearest.is_empty() && ahead.packets == 0 {
        return Vec::new();
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let named: Vec<String> = dearest
        .iter()
        .map(|w| {
            format!(
                "[phase={:?},cost_ms={:.2},by={},packets={},run_ms={:.2},ahead_packets={},ahead_ms={:.2},close_to_start_ms={:.2},close_to_submission_ms={:.2}]",
                w.phase.unwrap_or("none"),
                ms(w.cost),
                w.run.cause.name(),
                w.run.packets,
                ms(w.run.ended.saturating_sub(w.run.began)),
                w.ahead.packets,
                ms(w.ahead.ns),
                ms(w.run.began.saturating_sub(w.closed)),
                ms(w.sent.saturating_sub(w.closed)),
            )
        })
        .collect();
    let per = |n: f64| n / frames.max(1) as f64;
    let waits = format!(
        "list_waits: frames={frames} first_close_to_last_end_ms={:.2} busy_workers={:.2} strays={strays} sent_late={sent_late} followed=[packets={:.1},ms={:.2},let_go={:.2}] longest={}",
        per(ms(span_ns)),
        busy_ns as f64 / span_ns.max(1) as f64,
        per(ahead.packets as f64),
        per(ms(ahead.ns)),
        per(let_go as f64),
        named.join(","),
    );
    std::iter::once(waits).chain(longest.iter().flat_map(|span| span.lines(MOST_BYTES))).collect()
}

/// The most of a frame's lists that one line holds.
const MOST_BYTES: usize = 15_000;

impl Span {
    /// Every list of the frame that was sent, in lines of `most` bytes of lists; `part` says which line of how many. All times are in us from the frame's first Close, what ran before it below 0.
    ///
    /// `calls=[N@SENT{LIST,PACKETS,CLOSED,RUN,RUN..}{..},N@SENT..]`: the frame's ExecuteCommandLists by when they began, each with its lists in their order; `closed` less `sent` were never sent or, over the window, `sent_late` of `list_waits`, and `no_room` were sent and are not listed. LIST counts the frame's Closes from 0. A RUN is `WHO@BEGAN-ENDED/PACKETS`: `wN` a worker, its runs under 20 us apart as one, `s` the submission's own thread, else the name of the call that needed the list.
    pub(super) fn lines(&self, most: usize) -> Vec<String> {
        let us = |at: u64| ((at as f64 - self.first_close as f64) / 1e3).round() as i64;
        let run = |(run, worker): &(Run, Option<usize>)| {
            let who = match (worker, run.cause) {
                (Some(worker), _) => format!("w{worker}"),
                (None, Cause::Submission) => "s".to_owned(),
                (None, cause) => cause.name().to_owned(),
            };
            format!(",{who}@{}-{}/{}", us(run.began), us(run.ended), run.packets)
        };
        let mut calls: Vec<u64> = self.lists.iter().map(|list| list.sent).collect();
        calls.sort_unstable();
        calls.dedup();
        let mut parts = vec![String::new()];
        for (n, &sent) in calls.iter().enumerate() {
            let head = format!("{n}@{}", us(sent));
            let mut begun = false;
            for list in self.lists.iter().filter(|list| list.sent == sent) {
                let runs = &self.runs[list.runs.clone()];
                let packets: u64 = runs.iter().map(|(run, _)| run.packets).sum();
                let text = format!("{{{},{packets},{}{}}}", list.number, us(list.closed), runs.iter().map(run).collect::<String>());
                let mut part = parts.last_mut().expect("one at least");
                if !part.is_empty() && part.len() + head.len() + 1 + text.len() > most {
                    parts.push(String::new());
                    (part, begun) = (parts.last_mut().expect("the new one"), false);
                }
                if !std::mem::replace(&mut begun, true) {
                    if !part.is_empty() {
                        part.push(',');
                    }
                    part.push_str(&head);
                }
                part.push_str(&text);
            }
        }
        let of = parts.len();
        let line = |(i, part): (usize, &String)| {
            format!(
                "list_frame: frame={} part={}/{of} first_close_to_last_end_us={} busy_us={} closed={} sent={} no_room={} calls=[{part}]",
                self.frame,
                i + 1,
                self.len() / 1000,
                self.busy / 1000,
                self.closed,
                self.lists.len() as u64 + self.no_room,
                self.no_room,
            )
        };
        parts.iter().enumerate().map(line).collect()
    }
}
