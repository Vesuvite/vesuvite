//! The line of held pictures against a title, a card and a clock of the test's.

use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{PresentPacing, Shows, Unpaced};

use super::PresentPlan;
use super::pace::*;
use super::present_thread::tests::plan;

const fn us(n: u64) -> Duration {
    Duration::from_micros(n)
}

fn picture(frame: u32, shows: Shows) -> PresentPlan {
    PresentPlan { shows, ..plan(frame * 2 + u32::from(shows == Shows::Real)) }
}

/// One frame of the title: when it is posted and when the card is through with it.
#[derive(Clone, Copy)]
struct Shown {
    posted: Duration,
    through: Duration,
    pair: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Out {
    frame: u32,
    real: bool,
    /// When it could be seen: handed over, and the card through with it.
    seen: Duration,
}

/// Runs the line as the present thread does, asleep until the next event or the time it names. Every picture must go out once and in order.
fn run(frames: &[Shown]) -> (Vec<Out>, PresentPacing) {
    let start = Instant::now();
    let mut line = Line::default();
    let mut events: Vec<(Duration, u8, usize)> = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        assert!(f.through >= f.posted);
        events.extend([(f.posted, 0, i), (f.through, 1, i)]);
    }
    events.sort_unstable();
    let mut events = events.into_iter().peekable();
    let mut marks = vec![None; frames.len()];
    let (mut out, mut now) = (Vec::new(), Duration::ZERO);
    loop {
        let due = loop {
            match line.next(start + now) {
                Next::Go(plan) => {
                    let frame = plan.image_index / 2;
                    out.push(Out { frame, real: plan.image_index % 2 == 1, seen: now.max(frames[frame as usize].through) });
                }
                Next::At(at) => break Some(at - start),
                Next::Rest => break None,
            }
        };
        let event = events.peek().copied();
        if let Some(due) = due
            && event.is_none_or(|(at, ..)| due <= at)
        {
            assert!(due > now, "it sleeps for a time that is over");
            now = due;
            continue;
        }
        let Some((at, what, i)) = events.next() else { break };
        now = at;
        if what == 1 {
            if let Some(mark) = marks[i] {
                line.through(mark, start + now);
            }
            continue;
        }
        if frames[i].pair {
            marks[i] = line.mark_for(Shows::Generated);
            line.add(Shows::Generated, Some(picture(i as u32, Shows::Generated)), marks[i], start + now);
        }
        let mark = line.mark_for(Shows::Real);
        line.add(Shows::Real, Some(picture(i as u32, Shows::Real)), mark, start + now);
        marks[i] = marks[i].or(mark);
    }
    let wanted: Vec<_> = frames.iter().enumerate().flat_map(|(i, f)| [(i as u32, false), (i as u32, true)].into_iter().skip(usize::from(!f.pair))).collect();
    assert_eq!(out.iter().map(|o| (o.frame, o.real)).collect::<Vec<_>>(), wanted, "every picture once and in order");
    let mut told = PresentPacing::default();
    line.tell(&mut told);
    (out, told)
}

/// Pairs posted at the ends of `gaps`, and the card `late` behind each.
fn title(gaps: impl IntoIterator<Item = Duration>, late: Duration) -> Vec<Shown> {
    let mut at = Duration::ZERO;
    gaps.into_iter()
        .map(|gap| {
            at += gap;
            Shown { posted: at, through: at + late, pair: true }
        })
        .collect()
}

fn gaps(out: &[Out]) -> Vec<Duration> {
    out.windows(2).map(|w| w[1].seen.saturating_sub(w[0].seen)).collect()
}

/// How long each real picture came behind the generated one of its frame.
fn held(out: &[Out]) -> Vec<Duration> {
    out.chunks(2).map(|pair| pair[1].seen - pair[0].seen).collect()
}

#[test]
fn at_40_frames_the_pictures_come_12_5_ms_apart_however_late_the_card_is() {
    // 25 ms late: the next pair is posted at the very moment this one can be seen, as at frame_latency 1 when the card is the limit.
    for late in [us(0), us(3_000), us(12_500), us(20_000), us(25_000), us(32_000)] {
        let (out, told) = run(&title([us(25_000); 40], late));
        assert!(gaps(&out[10..]).iter().all(|&g| g == us(12_500)), "{late:?}: {:?}", gaps(&out[10..]));
        assert_eq!((told.interval, told.early, told.longest), (Some(us(25_000)), 0, us(12_500)));
        assert_eq!(told.unpaced[Unpaced::NoInterval as usize], 5, "{late:?}");
        assert_eq!((told.on_time, told.unpaced.iter().sum::<u64>()), (35, 5), "{late:?}: {told:?}");
        assert_eq!(told.held, us(12_500) * 35);
        let [to_real, to_generated, alone] = told.ready.map(|g| g.told_ms());
        assert_eq!((to_real, to_generated, alone), (Some([12.5, 0.0, 12.5]), Some([12.5, 0.0, 12.5]), None), "{late:?}");
        assert_eq!((told.sent[0].count, told.sent[1].count, told.cut), (40, 39, 0));
    }
}

#[test]
fn jitter_moves_no_picture_out_of_order_and_none_beyond_half_an_interval() {
    let gap = |i: u64| us(25_000 + (i * 7_919) % 4_001 - 2_000);
    let (out, told) = run(&title((0..200).map(gap), us(5_000)));
    let held = &held(&out)[5..];
    assert!(held.iter().all(|&h| h >= us(11_500) && h <= us(13_500)), "{held:?}");
    assert!(gaps(&out[10..]).iter().all(|&g| g >= us(9_500) && g <= us(15_500)));
    assert_eq!(told.early, 0);
}

#[test]
fn one_hitch_changes_nothing_for_the_frames_behind_it() {
    let mut all = [us(25_000); 40];
    all[20] = us(400_000);
    let (out, told) = run(&title(all, us(4_000)));
    assert!(held(&out)[5..].iter().all(|&h| h == us(12_500)), "{:?}", held(&out));
    assert_eq!(told.unpaced.iter().sum::<u64>(), 5);
}

#[test]
fn a_pause_forgets_the_pace_and_a_slow_title_is_not_held() {
    let mut all = vec![us(25_000); 12];
    all.push(Duration::from_secs(3));
    all.extend([us(16_000); 12]);
    let (out, told) = run(&title(all, us(1_000)));
    let held = held(&out);
    assert_eq!(held[11], us(12_500));
    assert!(held[12..17].iter().all(Duration::is_zero), "{held:?}");
    assert!(held[17..].iter().all(|&h| h == us(8_000)), "{held:?}");
    assert_eq!(told.unpaced[Unpaced::NoInterval as usize], 10, "five at the start, five behind the pause, its first frame among them");

    let (out, told) = run(&title([us(130_000); 20], us(1_000)));
    assert!(self::held(&out).iter().all(Duration::is_zero));
    assert_eq!(told.unpaced[Unpaced::TooLong as usize], 15);
}

#[test]
fn no_picture_is_held_longer_than_25_ms() {
    let (out, told) = run(&title([us(90_000); 20], us(1_000)));
    assert!(held(&out)[5..].iter().all(|&h| h == MOST_HELD), "{:?}", held(&out));
    assert_eq!((told.longest, told.cut, told.on_time), (MOST_HELD, 15, 15));
}

#[test]
fn from_40_to_60_frames_the_distance_follows_within_eight_frames() {
    let all = [us(25_000); 20].into_iter().chain([us(16_666); 20]);
    let (out, _) = run(&title(all, us(2_000)));
    let held = held(&out);
    assert!(held[28..].iter().all(|&h| h == us(8_333)), "{held:?}");
    assert!(held[20..28].iter().all(|&h| h <= us(12_500)), "{held:?}");
}

#[test]
fn a_real_picture_goes_at_once_when_the_card_is_through_with_the_next_pair() {
    let mut frames = title([us(25_000); 10], us(4_000));
    let last = frames[9];
    let next = last.through + us(5_000);
    frames.push(Shown { posted: last.posted + us(6_000), through: next, pair: true });
    let (out, told) = run(&frames);
    assert_eq!([out[19].seen, out[20].seen], [next; 2], "with the next pair, the real one ahead");
    assert_eq!((told.early, out.len()), (1, 22));
    let posted_early = title([us(25_000); 10], us(4_000)).into_iter().chain([Shown { posted: last.posted + us(6_000), through: last.through + us(25_000), pair: true }]);
    let (out, told) = run(&posted_early.collect::<Vec<_>>());
    assert_eq!((out[19].seen - out[18].seen, told.early), (us(12_500), 0), "posted is not there yet");
}

#[test]
fn frames_shown_alone_go_at_once_and_end_the_wait_before_them() {
    let alone: Vec<_> = title([us(25_000); 10], us(3_000)).into_iter().map(|f| Shown { pair: false, ..f }).collect();
    let (out, told) = run(&alone);
    assert_eq!(out.iter().map(|o| o.seen).collect::<Vec<_>>(), alone.iter().map(|f| f.through).collect::<Vec<_>>());
    assert_eq!((told.on_time, told.early, told.unpaced), (0, 0, [0; 7]), "nothing to be held behind");

    let mut frames = title([us(25_000); 10], us(4_000));
    let there = frames[9].through + us(2_000);
    frames.push(Shown { posted: frames[9].posted + us(1_000), through: there, pair: false });
    let (out, told) = run(&frames);
    assert_eq!(([out[19].seen, out[20].seen], told.early), ([there; 2], 1));
}

#[test]
fn a_silent_card_and_a_backlog_end_the_wait() {
    let mut frames = title([us(25_000); 10], us(4_000));
    let posted = frames[9].posted;
    frames[9].through = posted + Duration::from_secs(9);
    let (_, told) = run(&frames);
    assert_eq!(told.unpaced[Unpaced::CardSilent as usize], 1);
    frames.extend([1, 2].map(|i| Shown { posted: posted + us(25_000) * i, through: posted + Duration::from_secs(9), pair: true }));
    let (_, told) = run(&frames);
    assert_eq!(told.unpaced[Unpaced::Backlog as usize], 1, "{told:?}");
}

/// A line that knows the pace of 25 ms and has nothing in it.
fn known(start: Instant) -> Line {
    let mut line = Line::default();
    for i in 0..5 {
        line.add(Shows::Real, Some(picture(0, Shows::Real)), None, start + us(25_000) * i);
        assert!(matches!(line.next(start), Next::Go(_)));
    }
    line
}

fn goes(line: &mut Line, now: Instant) -> Option<u32> {
    match line.next(now) {
        Next::Go(plan) => Some(plan.image_index),
        Next::At(_) | Next::Rest => None,
    }
}

#[test]
fn behind_a_generated_picture_that_was_refused_the_real_one_goes_at_once() {
    let start = Instant::now();
    let now = start + us(130_000);
    for unsent in [true, false] {
        let mut line = known(start);
        let mark = line.mark_for(Shows::Generated);
        assert!(mark.is_some());
        line.add(Shows::Generated, (!unsent).then(|| picture(7, Shows::Generated)), mark, now);
        if !unsent {
            assert_eq!(goes(&mut line, now), Some(14));
            line.refused();
        }
        line.add(Shows::Real, Some(picture(7, Shows::Real)), None, now);
        assert_eq!(goes(&mut line, now), Some(15), "unsent {unsent}");
        let mut told = PresentPacing::default();
        line.tell(&mut told);
        assert_eq!(told.unpaced[Unpaced::GeneratedRefused as usize], 1, "unsent {unsent}");
    }
}

#[test]
fn what_is_drained_goes_in_order_and_a_frame_cut_in_two_stays_one() {
    let start = Instant::now();
    let now = start + us(130_000);
    let mut line = known(start);
    for frame in [7, 8] {
        for shows in [Shows::Generated, Shows::Real] {
            let mark = line.mark_for(shows);
            line.add(shows, Some(picture(frame, shows)), mark, now);
        }
    }
    assert_eq!((goes(&mut line, now), goes(&mut line, now)), (Some(14), None));
    let drained: Vec<_> = std::iter::from_fn(|| line.drain(Unpaced::Ended, now)).map(|p| p.image_index).collect();
    assert_eq!(drained, [15, 16, 17]);
    assert!(!line.holds());

    let mark = line.mark_for(Shows::Generated).unwrap();
    line.add(Shows::Generated, Some(picture(9, Shows::Generated)), Some(mark), now);
    assert_eq!(line.drain(Unpaced::Acquire, now).map(|p| p.image_index), Some(18));
    assert!(line.drain(Unpaced::Acquire, now).is_none() && line.drain(Unpaced::Acquire, now).is_none());
    assert_eq!(line.mark_for(Shows::Real), None, "it joins its generated one");
    line.add(Shows::Real, Some(picture(9, Shows::Real)), None, now);
    line.through(mark, now);
    assert_eq!((goes(&mut line, now), goes(&mut line, now + us(12_499)), goes(&mut line, now + us(12_500))), (None, None, Some(19)));
    let mut told = PresentPacing::default();
    line.tell(&mut told);
    assert_eq!((told.unpaced[Unpaced::Ended as usize], told.unpaced[Unpaced::Acquire as usize], told.on_time), (2, 0, 1));
    told.longest = Duration::ZERO;
    line.tell(&mut told);
    assert_eq!(told.longest, Duration::ZERO, "the longest since it was asked last");
}
