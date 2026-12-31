//! When the title's own picture goes to the driver behind its generated one, so that all pictures come evenly. Only times and order: no thread, no driver, no clock of its own.
//! After the pacer of PengVIn (GPL-3.0, crates/pengvin-vk/src/vk/dlssg.rs: `Pacer`, `frame_interval`), which also counts from the end of the pair's work on the card.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{PictureGaps, PresentPacing, Shows, Unpaced};

use super::PresentPlan;

/// Pictures shown for one frame of the title, equal parts of its time.
pub(super) const PARTS: u32 = 2;
/// The title's own picture is never held longer behind the first of its frame.
pub(super) const MOST_HELD: Duration = Duration::from_millis(25);
/// A title slower than this is not paced.
pub(super) const MOST_INTERVAL: Duration = Duration::from_millis(100);
/// After this long without a word from the card a picture is not held any longer: it cannot be seen before the card is through anyway.
pub(super) const CARD_PATIENCE: Duration = Duration::from_millis(250);
/// A gap that ends one pace of the title: a pause, a loading.
const BREAK: Duration = Duration::from_secs(1);
const SAMPLES: usize = 8;
const FEWEST: usize = 4;

/// Distances between pictures one after another.
#[derive(Default)]
pub(super) struct GapClock {
    last: Option<(Shows, Instant)>,
    gaps: PictureGaps,
}

impl GapClock {
    /// The distance, where there is one.
    pub(super) fn note(&mut self, shows: Shows, at: Instant) -> Option<Duration> {
        let (before, last) = self.last.replace((shows, at))?;
        let gap = at.saturating_duration_since(last);
        if gap >= BREAK {
            return None;
        }
        match (before, shows) {
            (Shows::Generated, Shows::Real) => self.gaps[0].note(gap),
            (Shows::Real, Shows::Generated) => self.gaps[1].note(gap),
            (Shows::Real, Shows::Real) => self.gaps[2].note(gap),
            _ => return None,
        }
        Some(gap)
    }

    /// The next picture has nothing before it.
    pub(super) fn breaks(&mut self) {
        self.last = None;
    }

    pub(super) fn take(&mut self) -> PictureGaps {
        std::mem::take(&mut self.gaps)
    }

    fn add_to(&mut self, told: &mut PictureGaps) {
        for (told, new) in told.iter_mut().zip(self.take()) {
            told.count += new.count;
            told.sum_us += new.sum_us;
            told.squares_us += new.squares_us;
            told.longest_us = told.longest_us.max(new.longest_us);
        }
    }
}

/// The time from one of the title's own pictures to the next.
#[derive(Default)]
pub(super) struct Interval {
    last: Option<Instant>,
    gaps: VecDeque<Duration>,
}

impl Interval {
    fn forgets(&mut self) {
        self.last = None;
        self.gaps.clear();
    }

    /// A frame begins at `at`: behind a pause nothing of the pace before it holds, also not for this frame.
    fn begins(&mut self, at: Instant) {
        if self.last.is_some_and(|last| at.saturating_duration_since(last) >= BREAK) {
            self.forgets();
        }
    }

    pub(super) fn note(&mut self, at: Instant) {
        self.begins(at);
        let Some(gap) = self.last.replace(at).map(|last| at.saturating_duration_since(last)) else { return };
        if self.gaps.len() == SAMPLES {
            self.gaps.pop_front();
        }
        self.gaps.push_back(gap);
    }

    /// The mean without the lowest and the highest quarter: a single hitch does not move it, a new pace does within eight frames.
    pub(super) fn get(&self) -> Option<Duration> {
        if self.gaps.len() < FEWEST {
            return None;
        }
        let mut gaps: Vec<_> = self.gaps.iter().copied().collect();
        gaps.sort_unstable();
        let out = gaps.len() / 4;
        let kept = &gaps[out..gaps.len() - out];
        Some(kept.iter().sum::<Duration>() / kept.len() as u32)
    }

    fn step(&self) -> Result<Duration, Unpaced> {
        match self.get() {
            None => Err(Unpaced::NoInterval),
            Some(interval) if interval > MOST_INTERVAL => Err(Unpaced::TooLong),
            Some(interval) => Ok(interval / PARTS),
        }
    }
}

/// The pictures of one frame of the title that are not with the driver yet.
struct Frame {
    plans: VecDeque<PresentPlan>,
    /// How many pictures went ahead of the first of `plans`.
    out: u32,
    /// When the last of them went.
    went: Option<Instant>,
    /// Its own picture has come: nothing more joins it.
    whole: bool,
    generated: bool,
    mark: Option<u64>,
    /// When the card was through with its pictures.
    through: Option<Instant>,
    posted: Instant,
    step: Result<Duration, Unpaced>,
}

pub(super) enum Next {
    Go(PresentPlan),
    /// Nothing goes before this time, unless something else happens.
    At(Instant),
    Rest,
}

enum When {
    /// How long it was held, and whether the limit cut that.
    OnTime(Duration, bool),
    Early(Duration),
    AtOnce(Unpaced),
    Later(Instant),
}

/// All that waits, in the order it goes to the driver.
#[derive(Default)]
pub(super) struct Line {
    frames: VecDeque<Frame>,
    interval: Interval,
    mark: u64,
    counts: PresentPacing,
    sent: GapClock,
    ready: GapClock,
    /// How long the picture of the last [`Next::Go`] was to be held, where it went at its time.
    pub(super) planned: Option<Duration>,
}

impl Line {
    pub(super) fn holds(&self) -> bool {
        self.frames.iter().any(|f| !f.plans.is_empty())
    }

    fn joins(&self, shows: Shows) -> bool {
        let full = |f: &Frame| shows == Shows::Generated && f.out + f.plans.len() as u32 >= PARTS - 1;
        self.frames.back().is_some_and(|f| !f.whole && !full(f))
    }

    /// The number the card reports the picture's work by, where that moment will be asked for: rising, never the same twice.
    pub(super) fn mark_for(&mut self, shows: Shows) -> Option<u64> {
        let asked = !self.joins(shows) && (shows == Shows::Generated || self.holds());
        asked.then(|| {
            self.mark += 1;
            self.mark
        })
    }

    /// A number for a picture whose moment is only written down.
    pub(super) fn own_mark(&mut self) -> u64 {
        self.mark += 1;
        self.mark
    }

    /// A picture that was posted at `posted`; its `plan` is `None` when its work could not be sent, and then it is settled already.
    pub(super) fn add(&mut self, shows: Shows, plan: Option<PresentPlan>, mark: Option<u64>, posted: Instant) {
        let own = shows != Shows::Generated;
        let lost = plan.is_none();
        if self.joins(shows) {
            let frame = self.frames.back_mut().expect("the frame it joins");
            frame.plans.extend(plan);
            frame.whole = own;
        } else {
            if let Some(last) = self.frames.back_mut() {
                last.whole = true;
            }
            self.interval.begins(posted);
            let step = if lost { Err(Unpaced::GeneratedRefused) } else { self.interval.step() };
            self.frames.push_back(Frame { plans: plan.into_iter().collect(), out: u32::from(lost), went: None, whole: own, generated: !own, mark, through: None, posted, step });
        }
        if own {
            self.interval.note(posted);
            self.counts.interval = self.interval.get();
        }
    }

    /// False when nothing was known, as at every present while frame generation is off.
    pub(super) fn forgets(&mut self) -> bool {
        if self.interval.last.is_none() {
            return false;
        }
        self.interval.forgets();
        self.counts.interval = None;
        self.sent.breaks();
        self.ready.breaks();
        true
    }

    /// The generated picture that went last was not taken: the title's own has nothing to keep a distance from.
    pub(super) fn refused(&mut self) {
        if let Some(front) = self.frames.front_mut() {
            front.step = Err(Unpaced::GeneratedRefused);
        }
    }

    /// The card is through with all up to `mark` since `at`.
    pub(super) fn through(&mut self, mark: u64, at: Instant) {
        for frame in self.frames.iter_mut().filter(|f| f.mark.is_some_and(|m| m <= mark)) {
            frame.through.get_or_insert(at);
        }
    }

    fn when(&self, front: &Frame, now: Instant) -> When {
        let step = match front.step {
            Err(why) => return When::AtOnce(why),
            Ok(step) => step,
        };
        let next_is_there = self.frames.get(1).is_some_and(|next| next.through.is_some());
        let backlog = self.frames.len() > 2;
        match front.through {
            Some(through) => {
                let part = step * front.out;
                let (due, held) = (through + part.min(MOST_HELD), now.saturating_duration_since(through));
                match () {
                    () if now >= due => When::OnTime(held, part > MOST_HELD),
                    () if next_is_there => When::Early(held),
                    () if backlog => When::AtOnce(Unpaced::Backlog),
                    () => When::Later(due),
                }
            }
            None if backlog => When::AtOnce(Unpaced::Backlog),
            None if now >= front.posted + CARD_PATIENCE => When::AtOnce(Unpaced::CardSilent),
            None => When::Later(front.posted + CARD_PATIENCE),
        }
    }

    /// What goes to the driver now; to be asked again until it is no `Go`.
    pub(super) fn next(&mut self, now: Instant) -> Next {
        self.planned = None;
        while self.frames.front().is_some_and(|f| f.whole && f.plans.is_empty()) {
            self.frames.pop_front();
        }
        let Some(front) = self.frames.front().filter(|f| !f.plans.is_empty()) else { return Next::Rest };
        if front.out > 0 {
            match self.when(front, now) {
                When::Later(at) => return Next::At(at),
                When::AtOnce(why) => {
                    self.counts.unpaced[why as usize] += 1;
                    self.ready.breaks();
                }
                When::OnTime(held, cut) => {
                    self.counts.on_time += 1;
                    self.counts.cut += u64::from(cut);
                    self.planned = self.frames.front().and_then(|f| Some((f.step.ok()? * f.out).min(MOST_HELD)));
                    self.held(held, now);
                }
                When::Early(held) => {
                    self.counts.early += 1;
                    self.held(held, now);
                }
            }
        } else if !front.generated {
            self.ready.breaks();
        }
        self.take_front(now)
    }

    fn held(&mut self, held: Duration, now: Instant) {
        if let Some(Frame { went: Some(went), through: Some(through), .. }) = self.frames.front() {
            self.ready.note(Shows::Generated, *went.max(through));
            self.ready.note(Shows::Real, now);
        }
        self.counts.held += held;
        self.counts.longest = self.counts.longest.max(held);
    }

    fn take_front(&mut self, now: Instant) -> Next {
        let Some(front) = self.frames.front_mut() else { return Next::Rest };
        let Some(plan) = front.plans.pop_front() else { return Next::Rest };
        front.out += 1;
        front.went = Some(now);
        self.sent.note(plan.shows, now);
        Next::Go(plan)
    }

    /// The next of all that waits, whatever its time.
    pub(super) fn drain(&mut self, why: Unpaced, now: Instant) -> Option<PresentPlan> {
        self.ready.breaks();
        self.planned = None;
        while self.frames.front().is_some_and(|f| f.plans.is_empty() && (f.whole || self.frames.len() > 1)) {
            self.frames.pop_front();
        }
        let front = self.frames.front()?;
        if front.generated && front.out > 0 && !front.plans.is_empty() {
            self.counts.unpaced[front.step.err().unwrap_or(why) as usize] += 1;
        }
        match self.take_front(now) {
            Next::Go(plan) => Some(plan),
            Next::At(_) | Next::Rest => None,
        }
    }

    /// Adds what happened since the last call to `told`, whose reader sets back what counts from one question to the next.
    pub(super) fn tell(&mut self, told: &mut PresentPacing) {
        let longest = told.longest.max(std::mem::take(&mut self.counts.longest));
        *told = PresentPacing { longest, sent: told.sent, ready: told.ready, ..self.counts };
        self.sent.add_to(&mut told.sent);
        self.ready.add_to(&mut told.ready);
    }
}
