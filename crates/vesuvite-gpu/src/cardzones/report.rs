#[allow(unused_imports)]
use super::*;

/// A list landed on a host queue: its first and last timestamp, how it was
/// sent, and the name of its last mark; `work`: when its first command
/// that is no barrier began, none for a list of barriers alone.
pub(super) struct Span {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) work: Option<u64>,
    pub(super) sent: Sending,
    pub(super) last: Cow<'static, str>,
}

/// A host queue's landed lists since the last report, and of those before the one that reached furthest: its last timestamp, mark, submission and title queue.
pub(super) struct Spans {
    pub(super) spans: Vec<Span>,
    pub(super) reach: u64,
    pub(super) last: Cow<'static, str>,
    pub(super) submission: u64,
    pub(super) kind: TitleQueue,
}

/// [`Spans`] per host queue.
pub(super) static SPANS: [Mutex<Spans>; QUEUES] = [const {
    Mutex::new(Spans { spans: Vec::new(), reach: 0, last: Cow::Borrowed(""), submission: 0, kind: TitleQueue::Direct })
}; QUEUES];

/// What kind of work a mark's stretch is, for totals that cover every kind and not only the heaviest.
pub(super) use vesuvite_perf_format::card_rows::CardKind as Class;

/// [`Class`]es.
pub(super) const CLASSES: usize = Class::COUNT;

/// Sums by host queue row, the title's queue and class.
pub(super) type ByKind = [[[Sum; CLASSES]; KINDS]; QUEUES];

/// The time on a host queue that no landed list's timestamps cover
/// ([`between`]).
#[derive(Default)]
pub(super) struct Gaps {
    pub(super) all: Sum,
    /// Between two lists of one submission.
    pub(super) inside: Sum,
    /// Before a submission's first list, until the submission was sent:
    /// the queue had nothing to run.
    pub(super) unsent: Sum,
    /// `unsent` where the title's call had not come in yet.
    pub(super) before_call: Sum,
    /// `unsent` from the title's call coming in to its send.
    pub(super) inside_call: Sum,
    /// `unsent` before a released part's send.
    pub(super) held_part: Sum,
    /// `unsent` before a call's send whose entry was not read.
    pub(super) entry_unread: Sum,
    /// Before a submission's first list, from when it was sent; and by the
    /// waits put on the queue ahead of the submission (`WAIT_` bits).
    pub(super) sent: Sum,
    pub(super) sent_behind: [Sum; 8],
    /// Of `sent_behind`, the stretches before a submission sent less than
    /// [`SENT_LATE_MS`] before the list ahead of it ended, or after: what
    /// the queue was told to wait for may still have been running.
    pub(super) sent_late: [Sum; 8],
    /// By the same waits: how long a submission had been sent when the
    /// list ahead of it ended, of those sent before that.
    pub(super) sent_lead: [Sum; 8],
    /// Before a submission's first list, when it was sent not read.
    pub(super) unknown: Sum,
    /// `inside` and `sent`, by the last kind of work before the stretch.
    pub(super) after: std::collections::HashMap<String, Sum>,
    /// `unsent`, by the title's queue of the submission before the stretch and of the one after it: `starved[before][after]`.
    pub(super) starved: [[Sum; KINDS]; KINDS],
    /// `unsent`, by the last kind of work before the stretch.
    pub(super) starved_after: std::collections::HashMap<String, Sum>,
    pub(super) borders: Borders,
    /// `sent`, by what it was: before submissions of `sent_late`, and before the others.
    pub(super) way_late: late::Way,
    pub(super) way_others: late::Way,
}

/// When the first of `marks` that is no barrier began, by their timestamps `t`.
pub(super) fn first_work(marks: &[Mark], t: &[u64]) -> Option<u64> {
    marks.iter().zip(t).find(|(m, _)| !matches!(m.work, Some(vesuvite_gpu_abi::CardWork::Barrier(_)))).map(|(_, &at)| at)
}

/// The borders between the command buffers of one submission: each from the end of one that worked to the first work of the next that does, so a barrier the next opens with is in it, and so are whole lists of barriers alone. Lists that ran together have a border of 0. A list that holds only a state, a query or a reset has no timestamp: it is sent and shows in no border as a list, its time is in that of the lists around it, and in the time between lists.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Borders {
    /// Ticks of those with lists of barriers alone inside.
    pub(super) beside_barriers: Vec<u64>,
    /// How many such lists.
    pub(super) barrier_lists: u64,
    pub(super) others: Vec<u64>,
}

impl Borders {
    /// Of `landed`, one queue's lists by their start.
    pub(super) fn of(landed: &[Span]) -> Self {
        let mut borders = Self::default();
        // The submission, where its last list that worked ended, and the lists of barriers since.
        let (mut submission, mut worked, mut between) = (0, None::<u64>, 0);
        for s in landed {
            if s.sent.submission == 0 || s.sent.submission != submission {
                (submission, worked, between) = (s.sent.submission, None, 0);
            }
            let Some(work) = s.work else {
                between += 1;
                continue;
            };
            if let Some(end) = worked {
                let to = if between > 0 { &mut borders.beside_barriers } else { &mut borders.others };
                to.push(work.saturating_sub(end));
                borders.barrier_lists += between;
            }
            (worked, between) = (Some(worked.map_or(s.end, |end| end.max(s.end))), 0);
        }
        borders
    }

    /// The report's line of a queue at `hz`, over `frames`; none without a border.
    pub(super) fn line(&mut self, tag: &str, hz: u64, frames: f64) -> Option<String> {
        if self.beside_barriers.is_empty() && self.others.is_empty() {
            return None;
        }
        let us = |ticks: u64| ticks as f64 * 1e6 / hz as f64;
        let said = |ticks: &mut Vec<u64>| {
            ticks.sort_unstable();
            let median = ticks.get(ticks.len() / 2).map_or(0.0, |&t| us(t));
            format!("{:.1}, {:.3} ms, median {median:.1} us", ticks.len() as f64 / frames, us(ticks.iter().sum()) / 1e3 / frames)
        };
        let (beside, others) = (said(&mut self.beside_barriers), said(&mut self.others));
        Some(format!(
            "borders between the command buffers of one submission{tag} (VSV_CARD_TIMES), per frame over {frames:.0} frames, from the \
             end of one that worked to the first work of the next, a barrier it opens with included: with {:.1} lists of barriers \
             alone inside {beside}; all others, with the time of lists that hold only a state, a query or a reset, which have no timestamp, {others}",
            self.barrier_lists as f64 / frames
        ))
    }
}

impl Sum {
    pub(super) fn add(&mut self, ticks: u64) {
        if ticks > 0 {
            self.stretches += 1;
            self.ticks += ticks;
            self.longest = self.longest.max(ticks);
        }
    }
}

impl Gaps {
    /// The unsent stretch `[reach, cut)` before a submission sent as `sent`, split by where its send was: exactly one bucket takes each tick.
    pub(super) fn split_unsent(&mut self, sent: &Sending, reach: u64, cut: u64) {
        match sent.origin {
            SendOrigin::ReleasedPart => self.held_part.add(cut - reach),
            SendOrigin::TitleCall if sent.entered == 0 => self.entry_unread.add(cut - reach),
            SendOrigin::TitleCall => {
                let entered = sent.entered.clamp(reach, cut);
                self.before_call.add(entered - reach);
                self.inside_call.add(cut - entered);
            }
        }
    }
}

/// The not-yet-sent time of all queues in ms a frame, by where the next submission was.
#[derive(Default)]
pub(super) struct UnsentMs {
    before_call: f64,
    inside_call: f64,
    held_part: f64,
    entry_unread: f64,
    unsent: f64,
}

impl UnsentMs {
    /// A queue's `gaps`, its clock at `hz`, over `frames`.
    pub(super) fn add(&mut self, gaps: &Gaps, hz: u64, frames: f64) {
        let ms = |s: &Sum| s.ticks as f64 * 1e3 / hz as f64 / frames;
        self.before_call += ms(&gaps.before_call);
        self.inside_call += ms(&gaps.inside_call);
        self.held_part += ms(&gaps.held_part);
        self.entry_unread += ms(&gaps.entry_unread);
        self.unsent += ms(&gaps.unsent);
    }

    /// The report's line of it, with the released batches `held` ([`take_held_for`]); `None` when nothing was unsent or held.
    pub(super) fn line(&self, frames: f64, held: HeldFor) -> Option<String> {
        if self.unsent == 0.0 && held.count == 0 {
            return None;
        }
        let ms = |ns: u64| ns as f64 / 1e6;
        Some(format!(
            "the time queues had nothing to run, by where their next submission was (VSV_CARD_TIMES), per frame over \
             {frames:.0} frames: before the title's call {:.3} ms, inside the call {:.3}, a held part {:.3}, the call's \
             entry not read {:.3} (of not yet sent {:.3}); released batches, held: {:.1} per frame, {:.3} ms on average, \
             {:.3} at most",
            self.before_call,
            self.inside_call,
            self.held_part,
            self.entry_unread,
            self.unsent,
            held.count as f64 / frames,
            ms(held.total_ns) / held.count.max(1) as f64,
            ms(held.max_ns),
        ))
    }
}

/// The name of the card's time between lists before a submission was sent: `frame_report.py` reads its milliseconds by this text.
pub(super) fn unsent_name(tag: &str) -> String {
    format!("{BETWEEN}: a submission not yet sent{tag}")
}

/// A submission sent less than this before the list ahead of it ended is
/// counted apart ([`Gaps`]): the copies and the other queue's work it was
/// put behind are sent just ahead of it, and take about this long or less.
pub(super) const SENT_LATE_MS: u64 = 1;

/// The time on host queue `queue` since the last report that no landed
/// list's timestamps cover: each stretch from the end of one list to the
/// start of the next, in the order of their timestamps, by how the next
/// came to the queue ([`Gaps`]). The clock at a send is read on the
/// sending thread before the call that sends, so what the host's own
/// queueing of the call takes counts as time the queue had the list.
/// `late`: [`SENT_LATE_MS`] in the queue's ticks.
///
/// Lists land on [`SPANS`] meanwhile: it is locked for its spans to be taken, and again to say how far they reached.
pub(super) fn between(queue: usize, late: u64) -> Gaps {
    let of = mode_snapshot().generation;
    let mut spans = {
        let mut spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
        Spans { spans: std::mem::take(&mut spans.spans), last: spans.last.clone(), ..*spans }
    };
    let mut landed = std::mem::take(&mut spans.spans);
    landed.sort_unstable_by_key(|s| s.start);
    let mut gaps = Gaps { borders: Borders::of(&landed), ..Gaps::default() };
    for s in landed {
        if spans.reach != 0 && s.start > spans.reach {
            let gap = s.start - spans.reach;
            gaps.all.add(gap);
            let had = if s.sent.submission != 0 && s.sent.submission == spans.submission {
                gaps.inside.add(gap);
                gap
            } else if s.sent.clock == 0 {
                gaps.unknown.add(gap);
                0
            } else {
                let cut = s.sent.clock.clamp(spans.reach, s.start);
                let starved = cut - spans.reach;
                gaps.unsent.add(starved);
                gaps.split_unsent(&s.sent, spans.reach, cut);
                gaps.starved[spans.kind as usize][s.sent.kind as usize].add(starved);
                if starved > 0 {
                    gaps.starved_after.entry(spans.last.as_ref().to_owned()).or_default().add(starved);
                }
                gaps.sent.add(s.start - cut);
                let behind = usize::from(s.sent.behind & 7);
                gaps.sent_behind[behind].add(s.start - cut);
                let lead = spans.reach.saturating_sub(s.sent.clock);
                gaps.sent_lead[behind].add(lead);
                if lead < late {
                    gaps.sent_late[behind].add(s.start - cut);
                    gaps.way_late.add(&s.sent, cut, s.start);
                } else {
                    gaps.way_others.add(&s.sent, cut, s.start);
                }
                s.start - cut
            };
            if had > 0 {
                match gaps.after.get_mut(spans.last.as_ref()) {
                    Some(sum) => sum.add(had),
                    None => gaps.after.entry(spans.last.as_ref().to_owned()).or_default().add(had),
                }
            }
        }
        if s.end >= spans.reach {
            (spans.reach, spans.last, spans.submission, spans.kind) = (s.end, s.last, s.sent.submission, s.sent.kind);
        }
    }
    reached(queue, spans, of);
    gaps
}

/// The report of generation `of` went as far as `to`; what landed since stays for the next one.
pub(super) fn reached(queue: usize, to: Spans, of: u64) {
    let mut now = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
    // Else all was cleared meanwhile, and the next span is the first.
    if mode_snapshot().generation == of {
        (now.reach, now.last, now.submission, now.kind) = (to.reach, to.last, to.submission, to.kind);
    }
}

/// What a report is of, taken at one moment.
pub(super) struct Taken {
    generation: u64,
    frames: u64,
    sums: [Option<std::collections::HashMap<String, Sum>>; QUEUES],
    read_backs: [Sum; QUEUES],
    tally: work::Tally,
    by_kind: ByKind,
    full: u64,
    skipped: u64,
    held: HeldFor,
}

impl Taken {
    /// Expects: [`DIAG_GATE`] held.
    pub(super) fn now() -> Self {
        fn take<T: Default>(from: &Mutex<T>) -> T {
            std::mem::take(&mut *from.lock().unwrap_or_else(|e| e.into_inner()))
        }
        Self {
            generation: mode_snapshot().generation,
            frames: FRAMES.swap(0, Ordering::Relaxed),
            sums: SUMS.each_ref().map(take),
            read_backs: READ_BACKS.each_ref().map(take),
            tally: take(&work::TALLY),
            by_kind: take(&BY_KIND),
            full: FULL.swap(0, Ordering::Relaxed),
            skipped: SKIPPED.swap(0, Ordering::Relaxed),
            held: take_held_for(),
        }
    }
}

/// With `VSV_CARD_TIMES`, behind the frame line: the card's time since
/// the last report by what ran, over the frames presented since. Per queue the sum of all
/// stretches a frame and the marks full lists did not take; then the
/// heaviest forty kinds of both queues with their milliseconds a frame,
/// stretches a frame and longest stretch, the time between lists
/// ([`between`]) among them but not in the queue's sum (all of it, its
/// parts, what the lists' read-backs took by those measured, and on the
/// graphics queue the three heaviest kinds of work that the time a list
/// was the queue's and not begun followed); then the draws
/// summed over all pipelines by the program of their last stage, the
/// heaviest thirty.
pub(super) fn report(taken: Taken) {
    let Taken { generation, frames, mut sums, read_backs, tally, by_kind, full, skipped, held } = taken;
    let frames = frames.max(1) as f64;
    let mut all: Vec<(f64, f64, f64, String, Option<Class>)> = Vec::new();
    let mut queues = [(0.0, 0); QUEUES];
    let mut hzs = [None; QUEUES];
    // Per queue, the time it had nothing to run, by the submissions around it.
    let mut starved: Vec<String> = Vec::new();
    // The draws again by the program of their last stage: one pixel
    // program is in many pipelines, each too light for the forty.
    let mut last_stage: std::collections::HashMap<String, f64> = Default::default();
    // Per queue, by the waits put on it: how its submissions stood.
    let mut stood: Vec<String> = Vec::new();
    let mut borders: Vec<String> = Vec::new();
    let mut split = UnsentMs::default();
    for queue in 0..QUEUES {
        let hz = queue_clock(queue).map(|(_, hz)| hz).filter(|&hz| hz != 0);
        hzs[queue] = hz;
        let mut gaps = between(queue, hz.map_or(0, |hz| hz * SENT_LATE_MS / 1000));
        let Some(sums) = sums[queue].take() else {
            continue;
        };
        let Some(hz) = hz else {
            continue;
        };
        let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64;
        queues[queue] = (sums.values().map(|s| ms(s.ticks)).sum::<f64>() / frames, sums.len());
        let tag = ["", " (compute queue)", " (copy queue)"][queue];
        for (name, s) in &sums {
            if let Some(programs) = name.strip_prefix(DRAWS) {
                let last = programs.rsplit(" + ").next().unwrap_or(programs);
                *last_stage.entry(last.to_owned()).or_default() += ms(s.ticks) / frames;
            }
        }
        all.extend(sums.into_iter().map(|(name, s)| {
            let class = Class::of(&name);
            (ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), format!("{name}{tag}"), Some(class))
        }));
        let mut gap = |s: Sum, name: String| {
            if s.stretches > 0 {
                all.push((ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), name, None));
            }
        };
        split.add(&gaps, hz, frames);
        borders.extend(gaps.borders.line(tag, hz, frames));
        if queue == crate::queues::GRAPHICS {
            borders.extend(late::line(&gaps.way_late, &gaps.way_others, hz, frames));
        }
        starved.extend(starved_text(tag, &gaps.starved, std::mem::take(&mut gaps.starved_after), hz, frames));
        gap(gaps.all, format!("{BETWEEN}{tag}"));
        gap(gaps.inside, format!("{BETWEEN}: lists of one submission{tag}"));
        gap(gaps.unsent, unsent_name(tag));
        gap(gaps.sent, format!("{BETWEEN}: a submission sent and not begun{tag}"));
        for (behind, s) in gaps.sent_behind.into_iter().enumerate() {
            if s.stretches > 0 {
                let (late, lead) = (gaps.sent_late[behind], gaps.sent_lead[behind]);
                stood.push(format!(
                    "{}{tag} {:.3} ms in {:.1} stretches, of them {:.3} ms in {:.1} before a submission sent under \
                     {SENT_LATE_MS} ms before the list ahead of it ended or after; {:.1} were sent before that, by {:.2} \
                     ms on average and {:.2} at most",
                    behind_name(behind as u8),
                    ms(s.ticks) / frames,
                    s.stretches as f64 / frames,
                    ms(late.ticks) / frames,
                    late.stretches as f64 / frames,
                    lead.stretches as f64 / frames,
                    ms(lead.ticks) / lead.stretches.max(1) as f64,
                    ms(lead.longest),
                ));
            }
            gap(s, format!("{BETWEEN}: a submission sent and not begun, {}{tag}", behind_name(behind as u8)));
        }
        gap(gaps.unknown, format!("{BETWEEN}: when a submission was sent not read{tag}"));
        // What the read-backs of all the lists took, by those measured.
        let mut read = read_backs[queue];
        (read.ticks, read.stretches) = (read.ticks * PROBE_EVERY, read.stretches * PROBE_EVERY);
        gap(read, format!("{BETWEEN}: the lists' read-backs of their timestamps, by one in {PROBE_EVERY} measured{tag}"));
        if queue == crate::queues::GRAPHICS {
            let mut after: Vec<(String, Sum)> = gaps.after.into_iter().collect();
            after.sort_by_key(|(_, s)| std::cmp::Reverse(s.ticks));
            for (name, s) in after.into_iter().take(3) {
                gap(s, format!("{BETWEEN}: a list the queue had and not begun, after {name}"));
            }
        }
    }
    let (graphics_ms, kinds) = queues[crate::queues::GRAPHICS];
    measured_for_gen((kinds > 0).then_some(graphics_ms), generation);
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let heaviest: Vec<String> =
        all.iter().take(40).map(|(ms, n, longest, name, _)| format!("{name} {ms:.3} ({n:.1}, {longest:.3})")).collect();
    let mut listed = [0.0; CLASSES];
    for (ms, _, _, _, class) in all.iter().take(40) {
        if let Some(class) = class {
            listed[*class as usize] += ms;
        }
    }
    let classes = class_text(&by_kind, &hzs, frames, &listed);
    let mut last_stage: Vec<(String, f64)> = last_stage.into_iter().collect();
    last_stage.sort_by(|a, b| b.1.total_cmp(&a.1));
    let draws: Vec<String> = last_stage.iter().take(30).map(|(name, ms)| format!("{name} {ms:.3}")).collect();
    let copy = match queues[COPY] {
        (_, 0) => String::new(),
        (ms, kinds) => format!(", copy queue {ms:.2} ms in {kinds} kinds"),
    };
    tracing::info!(
        "the card's time by what ran (VSV_CARD_TIMES), per frame over {frames:.0} frames: graphics queue {:.2} ms in {} kinds, compute \
         queue {:.2} ms in {} kinds{copy}, {:.1} marks not taken (list full), {:.1} stretches skipped (a timestamp unwritten or backwards); the heaviest as ms a frame (stretches a \
         frame, the longest stretch in ms): {}; the draws of all pipelines by their last stage's program (the pixel \
         program where there is one), the heaviest thirty of {} as ms a frame: {}",
        queues[0].0,
        queues[0].1,
        queues[1].0,
        queues[1].1,
        full as f64 / frames,
        skipped as f64 / frames,
        heaviest.join("; "),
        last_stage.len(),
        draws.join("; ")
    );
    if let Some(classes) = classes {
        tracing::info!(
            "the card's time by the title's queue and class of work (VSV_CARD_TIMES), per frame over {frames:.0} frames, \
             all kinds of work and not only the heaviest forty: {classes}"
        );
    }
    if let Some(line) = tally.line(frames) {
        tracing::info!("{line}");
    }
    borders.iter().for_each(|line| tracing::info!("{line}"));
    if !starved.is_empty() {
        tracing::info!(
            "the time queues had nothing to run (VSV_CARD_TIMES), per frame over {frames:.0} frames, by the title's queue of \
             the submission before it and of the one after, and by the work before it: {}",
            starved.join("; ")
        );
    }
    if let Some(line) = split.line(frames, held) {
        tracing::info!("{line}");
    }
    crate::framewaits::report(frames);
    crate::tablefill::report(frames);
    if !stood.is_empty() {
        tracing::info!(
            "the time submissions stood sent and not begun (VSV_CARD_TIMES), per frame over {frames:.0} frames, by the \
             waits put on their queue ahead of them: {}",
            stood.join("; ")
        );
    }
}

/// The card's time by title queue and class from `cells` at each row's clock `hz` (a row without one is left out), ms a frame over `frames`, with what the heaviest kinds listed (`listed`, ms a frame) leave out; `None` when nothing ran.
pub(super) fn class_text(cells: &ByKind, hz: &[Option<u64>; QUEUES], frames: f64, listed: &[f64; CLASSES]) -> Option<String> {
    let mut ms = [[0.0; CLASSES]; KINDS];
    let mut stretches = [0.0; CLASSES];
    for (row, kinds) in cells.iter().enumerate() {
        let Some(hz) = hz[row] else {
            continue;
        };
        for (kind, classes) in kinds.iter().enumerate() {
            for (class, s) in classes.iter().enumerate() {
                ms[kind][class] += s.ticks as f64 * 1e3 / hz as f64 / frames;
                stretches[class] += s.stretches as f64 / frames;
            }
        }
    }
    let total = |classes: &[f64; CLASSES]| classes.iter().sum::<f64>();
    let by_class = |classes: &[f64; CLASSES]| {
        Class::ALL.iter().map(|c| format!("{} {:.3}", c.name(), classes[*c as usize])).collect::<Vec<_>>().join(", ")
    };
    let mut parts: Vec<String> = Vec::new();
    let mut all = [0.0; CLASSES];
    for kind in TitleQueue::ALL {
        let classes = &ms[kind as usize];
        if total(classes) > 0.0 {
            parts.push(format!("{} queue {:.2} ms ({})", kind.name(), total(classes), by_class(classes)));
        }
        for (sum, ms) in all.iter_mut().zip(classes) {
            *sum += ms;
        }
    }
    if total(&all) == 0.0 {
        return None;
    }
    let tail: [f64; CLASSES] = std::array::from_fn(|c| (all[c] - listed[c]).max(0.0));
    let counts = Class::ALL.iter().map(|c| format!("{} {:.1}", c.name(), stretches[*c as usize])).collect::<Vec<_>>().join(", ");
    parts.push(format!("all queues {:.2} ms ({}), stretches a frame ({counts})", total(&all), by_class(&all)));
    parts.push(format!("outside the heaviest listed {:.2} ms ({})", total(&tail), by_class(&tail)));
    Some(parts.join("; "))
}

/// The time a queue had nothing to run, as ms a frame at `hz`: by the title's queues of the submissions before and after it (`starved`), then the three heaviest kinds of work before it (`after`).
pub(super) fn starved_text(
    tag: &str,
    starved: &[[Sum; KINDS]; KINDS],
    after: std::collections::HashMap<String, Sum>,
    hz: u64,
    frames: f64,
) -> Vec<String> {
    let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64;
    let mut out = Vec::new();
    for (before, row) in TitleQueue::ALL.into_iter().zip(starved) {
        for (next, s) in TitleQueue::ALL.into_iter().zip(row) {
            if s.stretches > 0 {
                out.push(format!(
                    "{} then {}{tag} {:.3} ms in {:.1} stretches, the longest {:.3}",
                    before.name(),
                    next.name(),
                    ms(s.ticks) / frames,
                    s.stretches as f64 / frames,
                    ms(s.longest)
                ));
            }
        }
    }
    let mut after: Vec<(String, Sum)> = after.into_iter().collect();
    after.sort_by_key(|(name, s)| (std::cmp::Reverse(s.ticks), name.clone()));
    out.extend(after.into_iter().take(3).map(|(name, s)| {
        format!("after {name}{tag} {:.3} ms in {:.1} stretches", ms(s.ticks) / frames, s.stretches as f64 / frames)
    }));
    out
}

/// What the name of a graphics pipeline's work starts with ([`pipeline`];
/// [`report`] finds the draws by it).
pub(super) const DRAWS: &str = vesuvite_perf_format::card_rows::DRAWS;

/// What a pipeline's work goes under: its programs, each by [`program`]
/// and joined by " + ". Made once per pipeline and kept.
pub(crate) fn pipeline(p: &crate::pipeline::host::HostPipeline) -> Cow<'static, str> {
    Cow::Borrowed(p.card_name.get_or_init(|| {
        let programs: Vec<Cow<'static, str>> = p.stages.iter().map(|s| program(s.shader.stage, &s.shader.hash)).collect();
        let text = match (p.compute, programs.is_empty()) {
            (true, true) => "dispatches".to_owned(),
            (true, false) => programs.join(" + "),
            (false, true) => "draws".to_owned(),
            (false, false) => format!("{DRAWS}{}", programs.join(" + ")),
        };
        Box::leak(text.into_boxed_str())
    }))
}

/// A program's name in a mark: the name the names file gives its hash
/// (`VSV_SHADER_NAMES`: a file of lines `hash<TAB>name`, read once),
/// else its stage and hash. With the sums on, the stage and hash follow a
/// name: the sums are read to find a program by.
pub(crate) fn program(stage: &str, hash: &str) -> Cow<'static, str> {
    static NAMES: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let text = std::env::var_os("VSV_SHADER_NAMES").and_then(|path| std::fs::read_to_string(path).ok());
        text.iter()
            .flat_map(|t| t.lines())
            .filter_map(|line| {
                let mut columns = line.split('\t');
                let (hash, name) = (columns.next()?, columns.next()?);
                (!name.is_empty()).then(|| (hash.to_owned(), name.to_owned()))
            })
            .collect()
    });
    match names.get(hash) {
        Some(name) if times() => Cow::Owned(format!("{name} [{stage} {hash}]")),
        Some(name) => Cow::Owned(name.clone()),
        None => Cow::Owned(format!("{stage} {hash}")),
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    fn filled() -> UnsentMs {
        let mut gaps = Gaps::default();
        gaps.unsent.add(60);
        gaps.before_call.add(10);
        gaps.inside_call.add(20);
        gaps.held_part.add(25);
        gaps.entry_unread.add(5);
        let mut split = UnsentMs::default();
        split.add(&gaps, 1000, 2.0);
        split
    }

    #[test]
    fn the_card_time_entry_keeps_the_frame_report_unsent_token() {
        assert_eq!(unsent_name(""), "between lists: a submission not yet sent");
        assert_eq!(unsent_name(" (compute queue)"), "between lists: a submission not yet sent (compute queue)");
        let entry = format!("{} {:.3} ({:.1}, {:.3})", unsent_name(""), 0.512, 3.0, 0.2);
        let (_, after) = entry.split_once("a submission not yet sent ").expect("the token frame_report.py matches");
        let number: String = after.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
        assert_eq!(number, "0.512");
    }

    #[test]
    fn the_split_line_never_says_cards_time_by_what_ran() {
        let line = filled().line(2.0, HeldFor { count: 4, total_ns: 600_000_000, max_ns: 300_000_000 }).expect("something was unsent");
        assert!(!line.contains("card's time by what ran"), "{line}");
        assert!(!line.contains("a submission not yet sent"), "{line}");
        assert!(line.starts_with("the time queues had nothing to run, by where their next submission was (VSV_CARD_TIMES)"));
        assert!(
            line.contains(
                "per frame over 2 frames: before the title's call 5.000 ms, inside the call 10.000, a held part 12.500, the \
                 call's entry not read 2.500 (of not yet sent 30.000); released batches, held: 2.0 per frame, 150.000 ms on \
                 average, 300.000 at most"
            ),
            "{line}"
        );
    }

    #[test]
    fn nothing_unsent_and_nothing_held_prints_no_line() {
        assert!(UnsentMs::default().line(1.0, HeldFor::default()).is_none());
        let held_only = UnsentMs::default()
            .line(1.0, HeldFor { count: 1, total_ns: 10_000_000, max_ns: 10_000_000 })
            .expect("a held batch is reported with nothing unsent");
        assert!(held_only.contains("1.0 per frame, 10.000 ms on average, 10.000 at most"), "{held_only}");
    }
}

#[cfg(test)]
pub(super) mod name_tests {
    use super::{AFTER_UPSCALER, Class, START, TitleQueue};
    use crate::ffx::Library;

    #[test]
    fn marks_are_classed_by_their_names_and_queues_by_their_rows() {
        let classes = [
            ("draws: mesh 1 + pixel 2", Class::Draws),
            ("draws", Class::Draws),
            ("dispatches", Class::Compute),
            ("compute 3f", Class::Compute),
            ("drawsomething [compute 3f]", Class::Compute),
            (START, Class::ListStart),
            (AFTER_UPSCALER, Class::ListStart),
            (crate::dlss::CARD_UPSCALING, Class::Layer),
            (crate::hudless::CARD_COPY, Class::Layer),
            (crate::fsr::card_name(Library::Amd), Class::Layer),
        ];
        for (name, class) in classes {
            assert_eq!(Class::of(name), class, "{name}");
        }
        let rows = [crate::queues::GRAPHICS, crate::queues::COMPUTE, super::COPY];
        assert_eq!(rows.map(TitleQueue::of_row), [TitleQueue::Direct, TitleQueue::Compute, TitleQueue::Copy]);
    }

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn the_upscalers_and_the_work_around_them_have_card_names_of_their_own() {
        let names = [
            START,
            crate::dlss::CARD_UPSCALING,
            crate::fsr::card_name(Library::Amd),
            crate::fsr::card_name(Library::Ditto),
            crate::dlssfg::CARD_INPUTS,
            AFTER_UPSCALER,
            crate::hudless::CARD_COPY,
        ];
        let wanted = [
            "list start, before a draw or dispatch",
            "layer: DLSS upscaling",
            "layer: FSR upscaling",
            "layer: DittoSR upscaling",
            "layer: frame generation's copies of depth and motion vectors",
            "the title's work behind its upscaler dispatch",
            "layer: frame generation's copy of the colour without the interface",
        ];
        assert_eq!(names, wanted);
    }
}

#[cfg(test)]
mod tests {
    use super::super::linux_tests as cz;
    use super::*;

    #[test]
    fn what_lands_while_a_report_counts_stays_for_the_next_one() {
        let _g = cz::serial();
        let q = crate::queues::GRAPHICS;
        cz::clear(q);
        cz::land(q, TitleQueue::Direct, &cz::closed_marks(&[300, 400], &["draws: g"]), cz::sent(2, 50), true, false);
        let of = mode_snapshot().generation;
        let to = |reach| Spans { spans: Vec::new(), reach, last: Cow::Borrowed("draws: f"), submission: 1, kind: TitleQueue::Direct };
        reached(q, to(250), of);
        // One that was cleared under it leaves no trace of the time before.
        reached(q, to(290), of + 1);
        let gaps = between(q, 0);
        assert_eq!((gaps.all.ticks, gaps.all.stretches), (50, 1), "from the last report's end to the list that landed meanwhile");
        cz::clear(q);
    }
}
