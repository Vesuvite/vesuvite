//! What the screen can show of the pictures: its refresh against the title's frames.

use super::*;

/// The title's pace is judged over this long at a time.
const LOOK: Duration = Duration::from_secs(3);
/// A gap that is no frame of the title's pace: a pause, a loading.
const PAUSE: Duration = Duration::from_secs(1);

/// The screen's time from one picture to the next, and the time there would have to be.
type TooSlow = (Duration, Duration);

static JUDGE: Mutex<Judge> = Mutex::new(Judge::NEW);

/// `Some` while frame generation is on and the screen shows fewer pictures than two for each frame of the title, judged over some seconds: what the screen shows and what 2x would need, in pictures a second. `None` also where the screen's rate is not known.
pub fn screen_too_slow() -> Option<(u32, u32)> {
    let a_second = |step: Duration| (1.0 / step.as_secs_f64()).round() as u32;
    held(&JUDGE).slow.map(|(refresh, needed)| (a_second(refresh), a_second(needed)))
}

pub(super) fn refresh() -> Option<Duration> {
    #[cfg(target_os = "linux")]
    return vesuvite_win32_linux::wsi_sdl3::screen().map(|screen| screen.refresh);
    #[cfg(not(target_os = "linux"))]
    None
}

struct Judge {
    /// The refresh all below was judged against.
    screen: Option<Duration>,
    since: Option<Instant>,
    last: Option<Instant>,
    frames: u32,
    slow: Option<TooSlow>,
}

impl Judge {
    const NEW: Judge = Judge { screen: None, since: None, last: None, frames: 0, slow: None };

    /// A frame of the title at `now` on a screen of `refresh`; another one is judged from its start. What is to be said when the screen begins to be too slow.
    fn frame(&mut self, now: Instant, refresh: Option<Duration>) -> Option<TooSlow> {
        if self.screen != refresh {
            (self.screen, self.since, self.slow) = (refresh, None, None);
        }
        let paused = self.last.replace(now).is_none_or(|last| now.saturating_duration_since(last) >= PAUSE);
        let Some(since) = self.since.filter(|_| !paused) else {
            (self.since, self.frames) = (Some(now), 0);
            return None;
        };
        self.frames += 1;
        let took = now.saturating_duration_since(since);
        if took < LOOK {
            return None;
        }
        let needed = took / self.frames / 2;
        (self.since, self.frames) = (Some(now), 0);
        let before = self.slow;
        // Once it is too slow it stays so until there is time for both: a title on the border does not switch it to and fro.
        let border = if before.is_some() { needed } else { needed + needed / 20 };
        self.slow = refresh.filter(|&refresh| refresh > border).map(|refresh| (refresh, needed));
        self.slow.filter(|_| before.is_none())
    }
}

pub(super) fn frame(now: Instant) {
    let Some((refresh, needed)) = held(&JUDGE).frame(now, refresh()) else { return };
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    tracing::warn!(
        "frame generation: this screen is set to a picture every {:.2} ms ({:.0} a second), two for each frame of the title at its present pace need one every {:.2} ms: some may never be seen, and motion may look uneven",
        ms(refresh),
        1.0 / refresh.as_secs_f64(),
        ms(needed),
    );
}

pub(super) fn off() {
    *held(&JUDGE) = Judge::NEW;
}

/// The distances between confirmed pictures against the step of the screen they were seen on.
pub(super) fn steps_line(confirmed: &vesuvite_gpu_abi::ConfirmedSteps) -> String {
    let mut line = match &confirmed.screen {
        None => format!("the screen's refresh time is not known, {} distances not sorted", confirmed.steps.len()),
        Some((refresh, name)) => {
            let mut of = [0u32; 5];
            for step in &confirmed.steps {
                of[match step.as_secs_f64() / refresh.as_secs_f64() {
                    0.0 => 4,
                    x if x < 0.25 => 0,
                    x if x < 1.5 => 1,
                    x if x < 2.5 => 2,
                    _ => 3,
                }] += 1;
            }
            let [near, one, two, more, together] = of;
            let step = refresh.as_secs_f64();
            format!(
                "distances in steps of the screen's {:.2} ms ({:.0} Hz, {name}): under a quarter {near}, one {one}, two {two}, more {more}, not known as told together (replaced, or asked late) {together}",
                step * 1e3,
                1.0 / step,
            )
        }
    };
    if confirmed.left_out > 0 {
        line += &format!(", {} more left out as the table was full", confirmed.left_out);
    }
    if confirmed.dropped > 0 {
        line += &format!(", {} of before the screen changed dropped", confirmed.dropped);
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    const HZ60: Duration = Duration::from_nanos(16_666_667);

    /// Frames `gap` apart for `secs`: how often it was said, and what holds at the end.
    fn runs(judge: &mut Judge, now: &mut Instant, gap: impl Fn(u32) -> Duration, secs: u64, refresh: Option<Duration>) -> (usize, Option<TooSlow>) {
        let end = *now + Duration::from_secs(secs);
        let mut said = 0;
        for i in 0.. {
            if *now >= end {
                break;
            }
            *now += gap(i);
            said += usize::from(judge.frame(*now, refresh).is_some());
        }
        (said, judge.slow)
    }

    #[test]
    fn a_screen_too_slow_for_both_pictures_is_said_once_and_not_in_turns() {
        let us = Duration::from_micros;
        let (mut judge, mut now) = (Judge::NEW, Instant::now());
        assert_eq!(runs(&mut judge, &mut now, |_| us(25_000), 2, Some(HZ60)), (0, None), "not judged yet");
        let (said, slow) = runs(&mut judge, &mut now, |_| us(25_000), 20, Some(HZ60));
        assert_eq!((said, slow), (1, Some((HZ60, us(12_500)))));
        // 30 frames a second fit 60 exactly; a title about there does not switch it every time.
        let border = |i: u32| if (i / 100).is_multiple_of(2) { us(33_000) } else { us(32_600) };
        assert_eq!(runs(&mut judge, &mut now, border, 60, Some(HZ60)).0, 0);
        assert_eq!(runs(&mut judge, &mut now, |_| us(40_000), 8, Some(HZ60)), (0, None));
        assert_eq!(runs(&mut judge, &mut now, border, 60, Some(HZ60)), (0, None), "still within a twentieth");
        assert_eq!(runs(&mut judge, &mut now, |_| us(25_000), 20, None), (0, None), "not known is not too slow");
        assert_eq!(runs(&mut judge, &mut now, |_| us(25_000), 20, Some(us(6_944))), (0, None));
        assert_eq!(runs(&mut judge, &mut now, |_| us(1_500_000), 20, Some(HZ60)), (0, None), "pauses are no pace");
    }

    #[test]
    fn another_screen_is_judged_from_its_start_and_no_number_of_the_one_before_stays() {
        let us = Duration::from_micros;
        let (mut judge, mut now) = (Judge::NEW, Instant::now());
        assert_eq!(runs(&mut judge, &mut now, |_| us(25_000), 7, Some(HZ60)).1, Some((HZ60, us(12_500))));
        for (other, slow) in [(Some(us(4_167)), None), (Some(us(20_000)), Some((us(20_000), us(12_500)))), (None, None)] {
            assert_eq!(runs(&mut judge, &mut now, |_| us(25_000), 1, other), (0, None), "{other:?}: not judged yet");
            assert_eq!(runs(&mut judge, &mut now, |_| us(25_000), 7, other), (usize::from(slow.is_some()), slow), "{other:?}");
        }
    }

    #[test]
    fn the_menu_is_told_pictures_a_second() {
        held(&JUDGE).slow = Some((HZ60, Duration::from_micros(12_500)));
        assert_eq!(screen_too_slow(), Some((60, 80)));
        off();
        assert_eq!(screen_too_slow(), None);
    }

    #[test]
    fn confirmed_distances_are_told_in_steps_of_the_screen() {
        let steps = [0, 4_000, 4_300, 16_700, 24_900, 25_100, 33_400, 50_000].map(Duration::from_micros).to_vec();
        let known = vesuvite_gpu_abi::ConfirmedSteps { screen: Some((HZ60, "DP-1".to_owned())), steps, ..Default::default() };
        let line = "distances in steps of the screen's 16.67 ms (60 Hz, DP-1): under a quarter 1, one 3, two 2, more 1, not known as told together (replaced, or asked late) 1";
        assert_eq!(steps_line(&known), line);
        let lost = vesuvite_gpu_abi::ConfirmedSteps { left_out: 3, dropped: 7, ..known.clone() };
        assert_eq!(steps_line(&lost), format!("{line}, 3 more left out as the table was full, 7 of before the screen changed dropped"));
        assert_eq!(steps_line(&vesuvite_gpu_abi::ConfirmedSteps { screen: None, ..known }), "the screen's refresh time is not known, 8 distances not sorted");
    }
}
