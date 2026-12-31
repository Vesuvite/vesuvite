//! What became of the title's frames while frame generation is on: each number counts one thing that did happen.

use vesuvite_gpu_abi::{ConfirmedSteps, PictureGaps, PresentPacing, Unpaced};

use super::*;

/// Why a frame of the title has no picture generated ahead of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refused {
    /// A screenshot, a recording or a dump: the frame is shown as it is.
    Bypassed,
    /// No upscaler dispatch of this frame reached the card.
    NoneSent,
    /// Its present passed a submission the title called before it.
    Underway,
    /// Some of its dispatches went before anybody asked.
    Gone,
    /// It had a dispatch, but no copies of its depth and motion vectors.
    NoCopies,
    NoCamera,
    /// The shown picture is not one the generator takes, or ours beside it could not be made.
    NoPicture,
    /// The generator, its feature or our list.
    Failed,
    /// The first after a gap, a cut, a switch or a new feature: what comes out is a copy.
    Anew,
    /// Made, but the swapchain gave no second picture in time.
    NoSecond,
    /// Submitted, and neither picture of the frame could be composed.
    NotShown,
    /// The turn of another present went on for too long: this frame went past it, alone.
    WentPast,
    /// Left out: a later frame was handed over while its turn went on.
    Overtaken,
}

impl Refused {
    const ALL: [(Refused, &'static str); 13] = [
        (Refused::Bypassed, "bypassed"),
        (Refused::NoneSent, "none sent"),
        (Refused::Underway, "underway"),
        (Refused::Gone, "gone"),
        (Refused::NoCopies, "no copies"),
        (Refused::NoCamera, "no camera"),
        (Refused::NoPicture, "no picture"),
        (Refused::Failed, "failed"),
        (Refused::Anew, "anew"),
        (Refused::NoSecond, "no second"),
        (Refused::NotShown, "not shown"),
        (Refused::WentPast, "went past"),
        (Refused::Overtaken, "overtaken"),
    ];
}

/// All since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Presents of the title.
    pub(crate) real: u64,
    /// Generations submitted: lists the card was given, which it need not be through with, those of a frame that starts anew not among them.
    pub(crate) made: u64,
    /// Queued to the present worker, which hands them to the driver later.
    pub(crate) real_queued: u64,
    pub(crate) generated_queued: u64,
    /// Presents the driver accepted, by its own answer to each ([`counts`] asks).
    pub(crate) real_accepted: u64,
    pub(crate) generated_accepted: u64,
    pub(crate) features: u64,
    /// Dispatches whose lists the card never had.
    pub(crate) never_sent: u64,
    /// By [`Refused`].
    pub(crate) refused: [u64; Refused::ALL.len()],
    /// Pictures the driver says are shown or were overtaken by one that is; `None` where it does not say.
    pub(crate) through: Option<[u64; 2]>,
    /// How the present worker spaced the title's own pictures; `None` where it holds none.
    pub(crate) pacing: Option<PresentPacing>,
}

#[cfg(test)]
impl Counts {
    /// By the word the line has for it.
    pub(crate) fn by_name(&self, name: &str) -> u64 {
        let (why, _) = Refused::ALL.into_iter().find(|(_, n)| *n == name).expect("a reason");
        self.refused[why as usize]
    }
}

static COUNTS: Mutex<Counts> = Mutex::new(Counts {
    real: 0,
    made: 0,
    real_queued: 0,
    generated_queued: 0,
    real_accepted: 0,
    generated_accepted: 0,
    features: 0,
    never_sent: 0,
    refused: [0; Refused::ALL.len()],
    through: None,
    pacing: None,
});

pub(super) fn count(what: impl FnOnce(&mut Counts)) {
    what(&mut held(&COUNTS));
}

pub(super) fn refused(why: Refused) {
    count(|c| c.refused[why as usize] += 1);
}

pub(crate) fn counts() -> Counts {
    let counts = *held(&COUNTS);
    let answers = crate::backend::backend().map(|b| b.swapchain_answers()).unwrap_or_default();
    Counts { real_accepted: answers.real, generated_accepted: answers.generated, ..counts }
}

const EVERY: Duration = Duration::from_secs(10);

/// The lines of the last [`EVERY`], if it is time for them: what became of the frames, and how the pictures were spaced.
pub(super) fn line_due(now: Instant, worker: impl FnOnce() -> Option<(PresentPacing, ConfirmedSteps)>) -> Option<[String; 3]> {
    static LAST: Mutex<Option<(Instant, Counts)>> = Mutex::new(None);
    let mut last = held(&LAST);
    let took = last.as_ref().map(|(at, _)| now.saturating_duration_since(*at));
    if took.is_some_and(|took| took < EVERY) {
        return None;
    }
    let (pacing, confirmed) = worker().unzip();
    let confirmed = confirmed.unwrap_or_default();
    count(|c| (c.through, c.pacing) = (confirmed.through, pacing));
    let counts = counts();
    let before = last.replace((now, counts));
    before.zip(took).map(|((_, before), took)| [line(&before, &counts, took), spacing(before.pacing, counts.pacing, &screen::steps_line(&confirmed), took), super::lateness::line(counts.pacing.map(|p| p.lateness), took)])
}

/// How the pictures were spaced since `before`: means, standard deviations and the longest, in ms.
fn spacing(before: Option<PresentPacing>, now: Option<PresentPacing>, steps: &str, took: Duration) -> String {
    let Some(now) = now else { return "frame generation, spacing: none, no present thread".to_owned() };
    let before = before.unwrap_or_default();
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let interval = now.interval.map_or("not known".to_owned(), |i| format!("{:.2}", ms(i)));
    let early = now.early - before.early;
    let held = now.on_time - before.on_time + early;
    let mean = if held == 0 { 0.0 } else { ms(now.held.saturating_sub(before.held)) / held as f64 };
    let unpaced: Vec<String> = Unpaced::ALL
        .iter()
        .map(|&(why, name)| (name, now.unpaced[why as usize] - before.unpaced[why as usize]))
        .filter(|&(_, n)| n != 0)
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    let gaps = |gaps: PictureGaps| {
        let all = ["generated to real", "real to generated", "real to real"].into_iter().zip(gaps);
        let said: Vec<_> = all.filter_map(|(name, gap)| gap.told_ms().map(|[mean, spread, longest]| format!("{name} {mean:.2} +- {spread:.2}, longest {longest:.2} ({} times)", gap.count))).collect();
        if said.is_empty() { "none".to_owned() } else { said.join(", ") }
    };
    format!(
        "frame generation, spacing, last {:.1} s, in ms: confirmed by the driver: {}, left out {} told together with another and {} never told; {steps}; real interval used {interval}; real pictures held {held}, {mean:.2} on average, longest {:.2}, cut by the limit of 25 ms {}, early as the next pair was there {early}, not held: {}; could be seen first by our clock: {}; handed to the driver (a generated one before the card is through with it): {}",
        took.as_secs_f64(),
        gaps(now.confirmed),
        now.confirmed_together,
        now.unconfirmed,
        ms(now.longest),
        now.cut - before.cut,
        if unpaced.is_empty() { "none".to_owned() } else { unpaced.join(", ") },
        gaps(now.ready),
        gaps(now.sent),
    )
}

pub(super) fn line(before: &Counts, now: &Counts, took: Duration) -> String {
    let refused: Vec<String> = Refused::ALL
        .iter()
        .map(|&(why, name)| (name, now.refused[why as usize] - before.refused[why as usize]))
        .filter(|&(_, n)| n != 0)
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    let through = match now.through {
        Some(now) => {
            let before = before.through.unwrap_or_default();
            format!("{} real + {} generated", now[0].saturating_sub(before[0]), now[1].saturating_sub(before[1]))
        }
        None => "not told by the driver".to_owned(),
    };
    format!(
        "frame generation, last {:.1} s: title frames {}; generations submitted {}; queued {} real + {} generated; accepted by the driver {} real + {} generated; known to be shown or overtaken {through}; without a generated picture: {}; dispatches never sent {}; since the start {} features made",
        took.as_secs_f64(),
        now.real - before.real,
        now.made - before.made,
        now.real_queued - before.real_queued,
        now.generated_queued - before.generated_queued,
        now.real_accepted - before.real_accepted,
        now.generated_accepted - before.generated_accepted,
        if refused.is_empty() { "none".to_owned() } else { refused.join(", ") },
        now.never_sent - before.never_sent,
        now.features,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_how_the_pictures_were_spaced_since_the_line_before() {
        let ms = Duration::from_millis;
        let mut unpaced = [0; Unpaced::ALL.len()];
        unpaced[Unpaced::Acquire as usize] = 2;
        let before = PresentPacing { on_time: 100, cut: 1, early: 5, held: ms(1_000), unpaced, ..Default::default() };
        unpaced[Unpaced::Acquire as usize] = 5;
        let mut ready = PictureGaps::default();
        [ms(10), ms(14)].into_iter().for_each(|gap| ready[0].note(gap));
        ready[1].note(ms(13));
        let now = PresentPacing { interval: Some(ms(25)), on_time: 140, cut: 8, early: 15, held: ms(1_600), longest: ms(13), unpaced, ready, confirmed_together: 4, unconfirmed: 1, ..Default::default() };
        let said = spacing(Some(before), Some(now), "STEPS", ms(10_000));
        let wanted = "last 10.0 s, in ms: confirmed by the driver: none, left out 4 told together with another and 1 never told; STEPS; real interval used 25.00; real pictures held 50, 12.00 on average, longest 13.00, cut by the limit of 25 ms 7, early as the next pair was there 10, not held: an acquire needed it 3; could be seen first by our clock: generated to real 12.00 +- 2.00, longest 14.00 (2 times), real to generated 13.00 +- 0.00, longest 13.00 (1 times); ";
        assert!(said.contains(wanted), "{said}");
        assert!(spacing(Some(before), None, "", ms(10_000)).contains("no present thread"));
    }
}
