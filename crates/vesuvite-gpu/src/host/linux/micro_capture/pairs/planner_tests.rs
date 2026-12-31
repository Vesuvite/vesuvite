use vesuvite_perf_format::MeshFamily;
use vesuvite_perf_format::v1::{PairCaptureReport, PairRole};

use super::key::{DrawKey, DrawSeen, Loose, match_draws};
use super::planner::{Outcome, PairTicket, Planner, Reason, Verdict, WANTED_FROM_LIST, WANTED_MESHES};
use super::targets::MAX_TARGETS;

const DEPTH: usize = 0x500;
const P: PairRole = PairRole::Prepass;
const G: PairRole = PairRole::Gbuffer;

/// A draw of `mesh` with the camera `view`; `instances` tells several draws of one mesh apart.
fn draw(frame: u64, role: PairRole, mesh: u64, view: u64, instances: &[u64]) -> DrawSeen {
    DrawSeen {
        op: 0,
        listed: None,
        frame,
        role,
        family: MeshFamily::Characters,
        pipeline: if role == P { 1 } else { 2 },
        needs_probe: true,
        key: DrawKey { size: 0, dispatch: false, depth_target: DEPTH, meshes: vec![mesh], views: vec![view], instances: instances.to_vec() },
    }
}

/// Distinct operations, as the planner gives them.
fn numbered<const N: usize>(mut draws: [DrawSeen; N]) -> [DrawSeen; N] {
    draws.iter_mut().zip(1..).for_each(|(d, op)| d.op = op);
    draws
}

struct Run {
    planner: Planner,
    op: u64,
}

impl Run {
    fn new() -> Self {
        Self::wanting(WANTED_MESHES)
    }

    fn wanting(meshes: u64) -> Self {
        Self { planner: Planner::new("characters".into(), vec![MeshFamily::Characters], meshes), op: 0 }
    }

    fn see(&mut self, d: DrawSeen) -> Option<(u64, PairTicket)> {
        self.op += 1;
        self.planner.on_draw(d, self.op).map(|t| (self.op, t))
    }

    /// One frame with both draws of each mesh; the camera is the frame number.
    fn frame(&mut self, n: u64, meshes: &[u64]) -> Vec<(u64, PairTicket)> {
        let draws = [P, G].into_iter().flat_map(|role| meshes.iter().map(move |&m| draw(n, role, m, n, &[])));
        draws.filter_map(|d| self.see(d)).collect()
    }

    fn report(&self) -> PairCaptureReport {
        let r = self.planner.report();
        let lost: u64 = r.not_recorded.iter().map(|n| n.draws).sum();
        assert_eq!(r.prepass_draws + r.gbuffer_draws, r.recorded_draws + lost, "every matching draw is counted once: {r:?}");
        r
    }

    fn count(&self, reason: Reason) -> u64 {
        self.report().not_recorded.iter().find(|n| n.reason == reason.text()).map_or(0, |n| n.draws)
    }

    /// Runs frames until a mesh is up for recording and returns its two operations.
    fn until_recording(&mut self, from: u64, meshes: &[u64]) -> (u64, Vec<(u64, PairTicket)>) {
        for n in from..from + 20 {
            let tickets = self.frame(n, meshes);
            let (learn, record): (Vec<_>, Vec<_>) = tickets.into_iter().partition(|(_, t)| t.learn);
            for (op, _) in learn {
                self.planner.settle(op, Outcome::Learned);
            }
            if !record.is_empty() {
                return (n, record);
            }
        }
        panic!("no mesh was recorded: {:?}", self.report());
    }
}

#[test]
fn a_mesh_is_seen_then_learned_then_recorded_from_both_draws() {
    let mut run = Run::new();
    assert!(run.frame(10, &[0xa]).is_empty(), "nothing is known about the first frame");
    assert_eq!(run.count(Reason::FirstSeen), 2);
    let learn = run.frame(11, &[0xa]);
    assert!(learn.len() == 2 && learn.iter().all(|(_, t)| t.learn));
    for (op, _) in learn {
        run.planner.settle(op, Outcome::Learned);
    }
    let record = run.frame(12, &[0xa]);
    let [(p, a), (g, b)] = record.as_slice() else { panic!("{record:?}") };
    assert_eq!((a.role, b.role, a.pair_id, a.learn, a.mesh_gpu_va), (P, G, b.pair_id, false, 0xa));
    assert_eq!(run.planner.verdict(a.pair_id, 12), Verdict::Wait, "another instance may still come in this frame");
    assert_eq!(run.planner.verdict(a.pair_id, 13), Verdict::Good { several: false });
    assert_eq!(run.count(Reason::StillInFlight), 2);
    run.planner.settle(*p, Outcome::Recorded);
    run.planner.settle(*g, Outcome::Recorded);
    let r = run.report();
    assert_eq!((r.pairs, r.meshes, r.recorded_draws), (1, 1, 2));
    assert!(run.frame(13, &[0xa]).is_empty(), "one pair per mesh");
    assert_eq!(run.count(Reason::AlreadyRecorded), 2);
}

#[test]
fn one_failed_draw_fails_the_pair_and_the_mesh_is_tried_again() {
    let mut run = Run::new();
    let (n, record) = run.until_recording(10, &[0xa]);
    run.planner.settle(record[1].0, Outcome::Failed(Reason::LostGeometry));
    assert_eq!(run.planner.verdict(record[0].1.pair_id, n + 1), Verdict::Dead(Reason::PartnerLost), "the saved half must go");
    run.planner.settle(record[0].0, Outcome::Failed(Reason::PartnerLost));
    assert_eq!((run.report().pairs, run.report().recorded_draws), (0, 0));
    assert_eq!((run.count(Reason::LostGeometry), run.count(Reason::PartnerLost)), (1, 1));
    let (_, again) = run.until_recording(n + 1, &[0xa]);
    assert_ne!(again[0].1.pair_id, record[0].1.pair_id);
}

#[test]
fn a_mesh_that_keeps_failing_is_given_up_with_its_reason() {
    let mut run = Run::new();
    let mut n = 10;
    for _ in 0..40 {
        let tickets = run.frame(n, &[0xa]);
        n += 1;
        for (op, t) in tickets {
            run.planner.settle(op, if t.learn { Outcome::Learned } else { Outcome::Failed(Reason::SlotNotSaved) });
        }
    }
    assert!(run.count(Reason::GivenUp) > 0);
    assert!(run.count(Reason::SlotNotSaved) >= 6);
}

#[test]
fn a_busy_probe_does_not_count_as_a_failure() {
    let mut run = Run::new();
    for n in 10..60 {
        for (op, t) in run.frame(n, &[0xa]) {
            assert!(t.learn);
            run.planner.settle(op, Outcome::Failed(Reason::ProbePending));
        }
    }
    assert_eq!(run.count(Reason::GivenUp), 0);
    run.until_recording(60, &[0xa]);
}

#[test]
fn the_second_draw_may_come_after_the_frame_number_changed_but_not_from_another_frame() {
    let mut run = Run::new();
    let (n, _) = run.until_recording(10, &[0xa]);
    let mut run = Run::new();
    let (last, learned) = (n - 1, n);
    for k in 10..=last {
        for (op, _) in run.frame(k, &[0xa]) {
            run.planner.settle(op, Outcome::Learned);
        }
    }
    let (p, t) = run.see(draw(learned, P, 0xa, 77, &[])).expect("the prepass draw is saved");
    assert!(run.see(draw(learned, G, 0xa, 76, &[])).is_none(), "the g-buffer draw of the frame before");
    let (_, partner) = run.see(draw(learned + 1, G, 0xa, 77, &[])).expect("same camera, next frame number");
    assert_eq!(partner.pair_id, t.pair_id);
    run.planner.settle(p, Outcome::Recorded);
}

#[test]
fn a_draw_whose_partner_never_comes_is_dropped() {
    let mut run = Run::new();
    for k in 10..12 {
        for (op, _) in run.frame(k, &[0xa]) {
            run.planner.settle(op, Outcome::Learned);
        }
    }
    let (op, t) = run.see(draw(12, P, 0xa, 12, &[])).expect("saved");
    run.see(draw(13, P, 0xb, 13, &[]));
    assert_eq!(run.planner.verdict(t.pair_id, 13), Verdict::Wait);
    run.see(draw(14, P, 0xb, 14, &[]));
    assert_eq!(run.planner.verdict(t.pair_id, 14), Verdict::Dead(Reason::PartnerMissing));
    run.planner.settle(op, Outcome::Failed(Reason::PartnerMissing));
    assert_eq!(run.count(Reason::PartnerMissing), 1);
}

#[test]
fn instances_of_one_mesh_are_told_apart_by_their_data_or_not_at_all() {
    // 7 is data every instance has.
    let told = numbered([draw(1, P, 0xa, 9, &[1, 7]), draw(1, P, 0xa, 9, &[2, 7]), draw(1, G, 0xa, 9, &[2, 7]), draw(1, G, 0xa, 9, &[1, 7])]);
    let (matches, loose) = match_draws(&told, true);
    let found: Vec<_> = matches.iter().map(|m| (m.prepass, m.gbuffer)).collect();
    assert_eq!(found, [(0, 3), (1, 2)]);
    assert!(loose.is_empty());

    let same = told.map(|mut d| {
        d.key.instances = vec![7];
        d
    });
    let (matches, loose) = match_draws(&same, true);
    assert!(matches.is_empty());
    assert!(loose.len() == 4 && loose.iter().all(|&(_, why)| why == Loose::Ambiguous));
}

#[test]
fn a_shadow_draw_and_a_shared_bone_buffer_make_no_pair() {
    let mut shadow = draw(1, P, 0xa, 9, &[]);
    shadow.key.depth_target = 0x600;
    let (matches, loose) = match_draws(&numbered([shadow, draw(1, G, 0xa, 9, &[])]), true);
    assert!(matches.is_empty() && loose.iter().all(|&(_, why)| why == Loose::NoPartner));

    // Body and head share 0xb0, the bones; only the meshlet buffers 0xa and 0xc tell them apart.
    let with_bones = |mut d: DrawSeen| {
        d.key.meshes.push(0xb0);
        d
    };
    let draws = numbered([(P, 0xa), (P, 0xc), (G, 0xc), (G, 0xa)].map(|(role, m)| with_bones(draw(1, role, m, 9, &[5]))));
    let (matches, _) = match_draws(&draws, true);
    let found: Vec<_> = matches.iter().map(|m| (m.prepass, m.gbuffer, m.meshes.clone())).collect();
    assert_eq!(found, [(0, 3, vec![0xa]), (1, 2, vec![0xc])]);
    let (matches, _) = match_draws(&[draws[0].clone(), draws[2].clone(), draws[3].clone()], true);
    assert_eq!(matches.len(), 1, "a head without a prepass draw does not take the body's");
}

#[test]
fn unreadable_cameras_fall_back_to_the_frame_number_after_a_while() {
    let mut run = Run::new();
    let mut recorded = None;
    for n in 0..80 {
        let mut tickets = Vec::new();
        for role in [P, G] {
            let mut d = draw(100 + n, role, 0xa, 0, &[]);
            d.key.views.clear();
            tickets.extend(run.see(d));
        }
        for (op, t) in tickets {
            if t.learn {
                run.planner.settle(op, Outcome::Learned);
            } else {
                recorded.get_or_insert(n);
            }
        }
    }
    assert!(recorded.is_some_and(|n| n >= 30), "{recorded:?}");
}

#[test]
fn several_meshes_are_recorded_once_each_and_then_the_capture_is_complete() {
    for wanted in [WANTED_MESHES, WANTED_FROM_LIST] {
        complete_after(wanted);
    }
}

fn complete_after(wanted: u64) {
    let mut run = Run::wanting(wanted);
    let meshes: Vec<u64> = (1..=wanted + 3).map(|m| m * 0x1000).collect();
    let mut shown = std::collections::BTreeSet::new();
    for n in 0..25 * wanted {
        for (op, t) in run.frame(10 + n, &meshes) {
            if !t.learn {
                shown.insert(t.mesh_gpu_va);
            }
            run.planner.settle(op, if t.learn { Outcome::Learned } else { Outcome::Recorded });
        }
        if run.planner.finished() {
            break;
        }
    }
    let r = run.report();
    assert!(run.planner.finished(), "{r:?}");
    assert_eq!((r.pairs, r.meshes, r.recorded_draws, shown.len() as u64, r.wanted_meshes), (wanted, wanted, 2 * wanted, wanted, wanted));
}

#[test]
fn a_camera_at_rest_does_not_make_the_frames_look_like_instances() {
    let mut run = Run::new();
    for n in 10..14 {
        let tickets: Vec<_> = [P, G].into_iter().filter_map(|role| run.see(draw(n, role, 0xa, 1, &[]))).collect();
        for (op, t) in tickets {
            run.planner.settle(op, if t.learn { Outcome::Learned } else { Outcome::Recorded });
        }
    }
    let r = run.report();
    assert_eq!((r.pairs, run.count(Reason::Ambiguous)), (1, 0), "{r:?}");
}

/// A planner whose next frame, the number returned, records mesh 0xa.
fn armed(instances: &[u64]) -> (Run, u64) {
    let mut run = Run::new();
    for n in 10..12 {
        for role in [P, G] {
            if let Some((op, _)) = run.see(draw(n, role, 0xa, 1, instances)) {
                run.planner.settle(op, Outcome::Learned);
            }
        }
    }
    (run, 12)
}

#[test]
fn a_second_instance_that_first_appears_in_the_recorded_frame_is_not_mixed_in() {
    // A's g-buffer draw is missing, B's comes.
    let (mut run, n) = armed(&[1, 7]);
    let (_, p) = run.see(draw(n, P, 0xa, 1, &[1, 7])).expect("A's prepass draw");
    assert!(run.see(draw(n, G, 0xa, 1, &[2])).is_none(), "B's data is not A's");
    assert!(run.see(draw(n, P, 0xa, 1, &[2, 7])).is_none());
    assert!(run.see(draw(n, G, 0xa, 1, &[2, 7])).is_none(), "7 is B's as well, so it proves nothing");
    let (_, g) = run.see(draw(n, G, 0xa, 1, &[1, 7])).expect("A's g-buffer draw");
    assert_eq!(p.pair_id, g.pair_id);
    assert_eq!(run.planner.verdict(p.pair_id, n + 1), Verdict::Good { several: true });

    // The draw that makes the pair ambiguous comes after both were taken.
    let (mut run, n) = armed(&[7]);
    let (_, p) = run.see(draw(n, P, 0xa, 1, &[7])).expect("a prepass draw");
    run.see(draw(n, G, 0xa, 1, &[7])).expect("the only g-buffer draw so far");
    assert_eq!(run.planner.verdict(p.pair_id, n), Verdict::Wait);
    run.see(draw(n, G, 0xa, 1, &[7]));
    assert_eq!(run.planner.verdict(p.pair_id, n + 1), Verdict::Dead(Reason::Ambiguous));
}

#[test]
fn with_a_camera_at_rest_a_draw_two_frame_numbers_away_is_no_partner() {
    let (mut run, n) = armed(&[1]);
    run.see(draw(n, P, 0xa, 1, &[1])).expect("the prepass draw");
    assert!(run.see(draw(n + 2, G, 0xa, 1, &[1])).is_none());
}

#[test]
fn the_memory_of_a_frame_is_bounded() {
    // Every draw binds one shared buffer and moves its own: the worst case for matching and for remembering.
    let mut run = Run::new();
    let draws = 8192u64;
    for n in 0..6u64 {
        for role in [P, G] {
            for i in 0..draws {
                let mut d = draw(100 + n, role, 0x1000_0000 * (n + 1) + i, 1, &[i]);
                d.key.meshes.push(0xb0);
                run.see(d);
            }
        }
    }
    run.see(draw(106, P, 0xa, 1, &[]));
    let (targets, keys) = run.planner.sizes_for_test();
    assert!(targets == MAX_TARGETS && keys <= 4 * MAX_TARGETS, "{targets} meshes, {keys} buffers");
    assert!(run.count(Reason::TooMany) > 0);
    // Later the title shows other meshes.
    for role in [P, G].repeat(2) {
        run.see(draw(300, role, 0xc, 1, &[]));
    }
    run.see(draw(301, P, 0xc, 1, &[]));
    assert!(run.planner.sizes_for_test().0 < 8, "those out of sight made room");
}

#[test]
fn a_mesh_whose_buffer_moves_every_frame_leaves_nothing_behind() {
    let mut run = Run::new();
    for n in 0..500 {
        for role in [P, G] {
            let mut d = draw(100 + n, role, 0xa, n, &[]);
            d.key.meshes.push(0x9000 + n);
            run.see(d);
        }
    }
    assert_eq!(run.planner.sizes_for_test(), (1, 2), "one mesh, its buffer under both pipelines");
}
