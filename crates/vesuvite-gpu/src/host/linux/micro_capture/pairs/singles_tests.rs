use vesuvite_perf_format::v1::PairRole;
use vesuvite_perf_format::{DRAW_LIST_HEADER, DrawList, MeshFamily};

use super::key::{DrawKey, DrawSeen};
use super::planner::{Outcome, PairTicket, Reason};
use super::singles::Singles;

fn singles(pipelines: usize) -> Singles {
    let lines: String = (0..pipelines).map(|i| format!("{i:016x} - line{i}\n")).collect();
    Singles::new("list".into(), &DrawList::parse(&format!("{DRAW_LIST_HEADER}\n{lines}")).expect("a list"))
}

struct Run {
    singles: Singles,
    op: u64,
}

impl Run {
    fn see(&mut self, frame: u64, listed: usize, mesh: u64, size: u64) -> Option<(u64, PairTicket)> {
        self.op += 1;
        let meshes = if mesh == 0 { Vec::new() } else { vec![mesh] };
        let key = DrawKey { meshes, size, ..DrawKey::default() };
        let draw = DrawSeen { op: 0, listed: Some(listed), frame, role: PairRole::Unspecified, family: MeshFamily::Objects, pipeline: 7, needs_probe: true, key };
        self.singles.on_draw(&draw, listed, self.op).map(|t| (self.op, t))
    }
}

#[test]
fn the_largest_mesh_is_learned_and_recorded_once_and_the_list_ends() {
    let mut run = Run { singles: singles(2), op: 0 };
    let mut recorded = Vec::new();
    for frame in 10..30 {
        for (listed, mesh, size) in [(0, 0xa, 100), (0, 0xb, 900), (0, 0xc, 300), (1, 0, 0)] {
            let Some((op, t)) = run.see(frame, listed, mesh, size) else { continue };
            assert!(listed == 1 || size == 900, "the smaller meshes are left alone");
            run.singles.settle(op, if t.learn { Outcome::Learned } else { Outcome::Recorded });
            if !t.learn {
                recorded.push(listed);
            }
        }
    }
    recorded.sort_unstable();
    assert_eq!(recorded, [0, 1], "one draw of each pipeline");
    assert!(run.singles.finished());
    let r = run.singles.report();
    assert!(r.listed.iter().all(|l| l.kept), "{r:?}");
    assert_eq!(r.gbuffer_draws, r.recorded_draws + r.not_recorded.iter().map(|n| n.draws).sum::<u64>());
}

#[test]
fn a_draw_that_fails_or_has_no_work_gives_way_to_another() {
    let mut run = Run { singles: singles(1), op: 0 };
    let mut kept = None;
    for frame in 10..60 {
        for (mesh, size) in [(0xa, 900), (0xb, 500)] {
            let Some((op, t)) = run.see(frame, 0, mesh, size) else { continue };
            let end = match (t.learn, mesh) {
                (true, _) => Outcome::Learned,
                (_, 0xa) => Outcome::Failed(Reason::EmptyWork),
                _ => Outcome::Recorded,
            };
            if end == Outcome::Recorded {
                kept.get_or_insert(mesh);
            }
            run.singles.settle(op, end);
        }
    }
    assert_eq!(kept, Some(0xb));

    // The third of a pass's equal draws is the only one with work.
    let mut run = Run { singles: singles(1), op: 0 };
    let done = (10..400).any(|frame| {
        (0..3).any(|nth| {
            let Some((op, t)) = run.see(frame, 0, 0, 0) else { return false };
            let good = !t.learn && nth == 2;
            run.singles.settle(op, if t.learn { Outcome::Learned } else if good { Outcome::Recorded } else { Outcome::Failed(Reason::EmptyWork) });
            good
        })
    });
    assert!(done, "{:?}", run.singles.report());
}

#[test]
fn a_pipeline_that_always_fails_is_given_up_with_the_reason_and_an_unseen_one_is_named() {
    let mut run = Run { singles: singles(2), op: 0 };
    for frame in 10..600 {
        if let Some((op, t)) = run.see(frame, 0, 0xa, 1) {
            run.singles.note_loss(op, "3 input(s) could not be saved".into());
            run.singles.settle(op, if t.learn { Outcome::Learned } else { Outcome::Failed(Reason::LostGeometry) });
        }
    }
    let r = run.singles.report();
    assert_eq!((r.listed[0].kept, r.listed[0].reason.as_str()), (false, "3 input(s) could not be saved"));
    assert_eq!(r.listed[1].reason, "never drawn");
    assert!(r.not_recorded.iter().any(|n| n.reason == Reason::GivenUp.text()) && !run.singles.finished(), "the other may still come");
}

fn dispatches(run: &mut Run, frame: u64, groups: u64) -> Option<(u64, PairTicket)> {
    run.op += 1;
    let key = DrawKey { size: groups, dispatch: true, ..DrawKey::default() };
    let draw = DrawSeen { op: 0, listed: Some(0), frame, role: PairRole::Unspecified, family: MeshFamily::Objects, pipeline: 7, needs_probe: false, key };
    run.singles.on_draw(&draw, 0, run.op).map(|t| (run.op, t))
}

#[test]
fn a_dispatch_whose_groups_change_every_frame_is_recorded_but_not_a_far_smaller_one() {
    let mut run = Run { singles: singles(1), op: 0 };
    let mut taken = None;
    for frame in 10..30 {
        for groups in [3, 80 + frame % 5] {
            if let Some((op, t)) = dispatches(&mut run, frame, groups) {
                assert!(!t.learn);
                taken.get_or_insert(groups);
                run.singles.settle(op, Outcome::Recorded);
            }
        }
    }
    assert!(taken.is_some_and(|g| g >= 80), "{taken:?}");
    assert!(run.singles.finished());
}

#[test]
fn an_input_no_capture_can_hold_ends_the_pipeline_at_once() {
    let mut run = Run { singles: singles(1), op: 0 };
    let tries = (10..200)
        .filter(|&frame| {
            let Some((op, _)) = dispatches(&mut run, frame, 1) else { return false };
            run.singles.note_loss(op, "1 input(s) could not be saved: a ray structure".into());
            run.singles.settle(op, Outcome::Failed(Reason::CannotBeSaved));
            true
        })
        .count();
    let r = run.singles.report();
    assert_eq!((tries, r.listed[0].kept, r.listed[0].reason.as_str()), (1, false, "1 input(s) could not be saved: a ray structure"));
    assert!(run.singles.finished());
}

#[test]
fn the_size_limit_ends_the_list_and_every_line_says_so() {
    let mut run = Run { singles: singles(3), op: 0 };
    run.singles.limit_for_test(100);
    assert!(run.singles.has_room(60));
    run.singles.note_stored(60);
    let said = crate::workers::tests::Said::default();
    tracing::subscriber::with_default(said.clone(), || assert!(run.singles.has_room(40) && !run.singles.has_room(41)));
    let said = said.0.lock().unwrap().join("\n");
    assert!(said.contains("STOPPED at the size limit") && said.contains("left_out=3") && (0..3).all(|line| said.contains(&format!("{line:016x} - line{line}"))), "the log names each line left out: {said}");
    let r = run.singles.report();
    assert!(r.listed.iter().all(|l| !l.kept && l.reason == Reason::SizeLimit.text()), "{r:?}");
    assert!(run.singles.finished());
}

/// A draw is written on the capture's own threads. Before the first copy nobody knows how large they are, so none is made beside it: the others wait for a later frame of theirs, and are counted.
#[test]
fn draws_that_come_while_one_is_written_wait_and_are_counted() {
    let mut run = Run { singles: singles(3), op: 0 };
    let (mut writing, mut kept) = (None, Vec::new());
    for frame in 10..200 {
        if let Some((op, listed, since)) = writing
            && frame >= since + 20
        {
            run.singles.settle(op, Outcome::Recorded);
            writing = None;
            kept.push(listed);
        }
        for listed in 0..3 {
            let Some((op, t)) = run.see(frame, listed, 0, 0) else { continue };
            if t.learn {
                run.singles.settle(op, Outcome::Learned);
                continue;
            }
            assert!(writing.is_none(), "one at a time");
            writing = Some((op, listed, frame));
        }
    }
    kept.sort_unstable();
    assert_eq!(kept, [0, 1, 2]);
    let r = run.singles.report();
    assert!(r.not_recorded.iter().any(|n| n.reason == Reason::Waiting.text() && n.draws >= 40), "{r:?}");
    assert_eq!(r.gbuffer_draws, r.recorded_draws + r.not_recorded.iter().map(|n| n.draws).sum::<u64>());
}

/// How many lines of ten are copied at once, each of `mib`, while the thread that writes them takes twenty frames for one.
fn at_once(mib: u64) -> (usize, u64) {
    let mut run = Run { singles: singles(10), op: 0 };
    let (mut copies, mut most, mut since): (std::collections::VecDeque<u64>, _, _) = (Default::default(), (0, 0), 0);
    for frame in 10..2000 {
        if frame >= since + 20
            && let Some(op) = copies.pop_front()
        {
            run.singles.settle(op, Outcome::Recorded);
            since = frame;
        }
        for listed in 0..10 {
            let Some((op, t)) = run.see(frame, listed, 0, 0) else { continue };
            if t.learn {
                run.singles.settle(op, Outcome::Learned);
                continue;
            }
            run.singles.note_copied(op, mib << 20);
            copies.push_back(op);
            most = most.max((copies.len(), copies.len() as u64 * mib));
        }
    }
    let r = run.singles.report();
    assert!(run.singles.finished() && r.listed.iter().all(|l| l.kept), "none is lost: {r:?}");
    assert_eq!(r.gbuffer_draws, r.recorded_draws + r.not_recorded.iter().map(|n| n.draws).sum::<u64>());
    most
}

/// A long list has lines that can never be kept. Each of their copies fails three frames later; they must not hold the few places while others could be recorded.
#[test]
fn lines_that_always_fail_leave_their_places_to_others() {
    const HOPELESS: usize = 30;
    let mut run = Run { singles: singles(HOPELESS + 4), op: 0 };
    let mut under_way: Vec<(u64, u64, usize)> = Vec::new();
    let mut kept = Vec::new();
    for frame in 10..1000 {
        under_way.retain(|&(op, since, listed)| {
            let ends = frame >= since + 3;
            if ends {
                let good = listed >= HOPELESS;
                kept.extend(good.then_some(frame));
                run.singles.settle(op, if good { Outcome::Recorded } else { Outcome::Failed(Reason::LostGeometry) });
            }
            !ends
        });
        for listed in 0..HOPELESS + 4 {
            let Some((op, t)) = run.see(frame, listed, 0, 0) else { continue };
            if t.learn {
                run.singles.settle(op, Outcome::Learned);
                continue;
            }
            run.singles.note_copied(op, 1 << 20);
            under_way.push((op, frame, listed));
        }
    }
    assert!(kept.len() == 4 && kept.iter().all(|&at| at < 150), "all four, long before the others are given up: {kept:?}");
    let r = run.singles.report();
    assert!(run.singles.pass_if_done(HOPELESS) && !singles(1).pass_if_done(0), "a line that is through is only counted: {r:?}");
    assert_eq!(run.singles.report().listed[HOPELESS].draws, r.listed[HOPELESS].draws + 1);
}

#[test]
fn copies_wait_side_by_side_up_to_a_gib() {
    assert_eq!(at_once(20), (4, 80), "as many as the writer's queue takes");
    assert_eq!(at_once(330), (3, 990));
    assert_eq!(at_once(600).0, 1);
    assert_eq!(at_once(3000).0, 1, "a larger one alone");
}

#[test]
fn a_dispatch_without_groups_is_only_counted_until_it_has_some_and_never_given_up() {
    let mut run = Run { singles: singles(1), op: 0 };
    let (mut whole, mut counted) = (Vec::new(), 0);
    for frame in 10..2000 {
        let groups = u64::from(frame >= 1500);
        let Some((op, t)) = dispatches(&mut run, frame, 0) else { continue };
        let end = match (t.peek, groups) {
            (true, 0) | (false, 0) => Outcome::Failed(Reason::EmptyWork),
            (true, _) => Outcome::Worked,
            (false, _) => Outcome::Recorded,
        };
        if t.peek {
            counted += 1;
        } else {
            whole.push(frame);
        }
        run.singles.settle(op, end);
    }
    assert!(counted > 100, "{counted}");
    assert!(matches!(whole[..], [first, last] if first < 20 && (1500..1520).contains(&last)), "one whole copy before the first count and one of the dispatch with groups: {whole:?}");
    assert!(run.singles.finished() && run.singles.report().listed[0].kept);
}

/// `pixels[nth]` is what the nth draw of a frame leaves; which draw was kept, and how many whole copies that took.
fn kept_draw(pixels: &[u64], frames: u64) -> (Option<usize>, usize) {
    let mut run = Run { singles: singles(1), op: 0 };
    let mut copies = 0;
    for frame in 10..10 + frames {
        for (nth, &left) in pixels.iter().enumerate() {
            let Some((op, t)) = run.see(frame, 0, 0xa, 100) else { continue };
            if t.learn {
                run.singles.settle(op, Outcome::Learned);
                continue;
            }
            copies += usize::from(!t.peek);
            let end = match (run.singles.shows(op, left), t.peek) {
                (false, _) => Outcome::Failed(Reason::NoPixels),
                (true, true) => Outcome::Worked,
                (true, false) => Outcome::Recorded,
            };
            run.singles.settle(op, end);
            if end == Outcome::Recorded {
                return (Some(nth), copies);
            }
        }
    }
    assert!(!run.singles.finished(), "a pipeline whose draws are hidden now is not given up");
    (None, copies)
}

#[test]
fn a_draw_that_shows_is_kept_and_hidden_ones_are_only_looked_at() {
    assert_eq!(kept_draw(&[5000, 5000], 60).1, 1, "the first one shows");
    assert_eq!(kept_draw(&[0, 3, 0, 9000, 20], 90), (Some(3), 2), "one whole copy of a hidden draw, one of the draw that shows");
    assert_eq!(kept_draw(&[0, 3, 0, 0], 400), (Some(1), 2), "a few pixels do once no draw leaves more");
    assert_eq!(kept_draw(&[0, 0, 0], 400), (None, 1));
}
