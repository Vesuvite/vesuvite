use std::ops::Range;

use serde::Serialize;
use vesuvite_perf_format::v1::{FramePhase, FrameSample};

use crate::window::FrameWindow;

/// Which part of the capture a ranking was sorted by.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub enum RankScope {
    #[default]
    #[serde(rename = "all")]
    All,
    #[serde(rename = "3d")]
    ThreeD,
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    start_ns: u64,
    end_ns: u64,
    index: u64,
    in_flight: u32,
    is_3d: bool,
}

/// Fewest frames before a GPU block that must also be 3D; presents drain at most 2 frames back.
const MIN_GPU_LEAD_IN: u64 = 3;

/// Captured frames in one order, so a block can be matched to the frames it spans.
pub(crate) struct FrameSlots(Vec<Slot>);

/// The frames one timing block spans, as positions in its `FrameSlots`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Cover {
    frames: Range<usize>,
    all_3d: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Selection3d {
    pub in_3d: Vec<bool>,
    pub blocks: usize,
    pub frames: u64,
    pub approx: bool,
}

impl FrameSlots {
    pub fn by_index(frames: &[FrameSample]) -> Self {
        let mut slots: Vec<Slot> = frames.iter().map(slot).collect();
        slots.sort_by_key(|s| s.index);
        slots.dedup_by(|b, a| {
            let same = a.index == b.index;
            if same {
                a.is_3d &= b.is_3d;
                a.in_flight = a.in_flight.max(b.in_flight);
            }
            same
        });
        Self(slots)
    }

    pub fn by_time(frames: &[FrameSample]) -> Self {
        let mut slots: Vec<Slot> = frames
            .iter()
            .filter(|f| f.timestamp_ns > 0)
            .map(slot)
            .collect();
        slots.sort_by_key(|s| s.end_ns);
        for i in 1..slots.len() {
            let prev = slots[i - 1];
            slots[i].start_ns = if slots[i].index == prev.index.saturating_add(1) {
                prev.end_ns
            } else {
                slots[i].start_ns.max(prev.end_ns)
            };
        }
        Self(slots)
    }

    fn positions(&self, first: u64, last: u64) -> Range<usize> {
        let lo = self.0.partition_point(|s| s.index < first);
        let hi = self.0.partition_point(|s| s.index <= last);
        lo..hi.max(lo)
    }

    fn proven_3d(&self, first: u64, last: u64) -> bool {
        let at = self.positions(first, last);
        first <= last
            && at.len() as u64 == (last - first).saturating_add(1)
            && self.0[at].iter().all(|s| s.is_3d)
    }

    /// Frames a GPU block collected results in; `all_3d` also needs the frames that could have sent that work.
    pub fn cover_collected(&self, first: u64, last: u64) -> Cover {
        if last < first {
            return Cover::default();
        }
        let around = self.positions(first.saturating_sub(MIN_GPU_LEAD_IN), last);
        let in_flight = self.0[around].iter().map(|s| s.in_flight).max();
        let lead_in = u64::from(in_flight.unwrap_or(0)).max(MIN_GPU_LEAD_IN);
        Cover {
            all_3d: first
                .checked_sub(lead_in)
                .is_some_and(|from| self.proven_3d(from, last)),
            frames: self.positions(first, last),
        }
    }

    /// Frames that end inside the block; `all_3d` needs unbroken 3D frames over its whole span.
    pub fn cover_time(&self, start_ns: u64, end_ns: u64) -> Cover {
        let slots = &self.0;
        let lo = slots.partition_point(|s| s.end_ns <= start_ns);
        let hi = slots.partition_point(|s| s.end_ns <= end_ns).max(lo);
        let touched = match slots.get(hi) {
            Some(next) if next.start_ns < end_ns => &slots[lo..=hi],
            _ => &slots[lo..hi],
        };
        let spans_block = end_ns > start_ns
            && touched.first().is_some_and(|s| s.start_ns <= start_ns)
            && touched.last().is_some_and(|s| s.end_ns >= end_ns);
        let gapless = touched
            .windows(2)
            .all(|w| w[1].index == w[0].index.saturating_add(1));
        Cover {
            all_3d: spans_block && gapless && touched.iter().all(|s| s.is_3d),
            frames: lo..hi,
        }
    }

    /// Distinct captured frames in the covers, so a frame two blocks share counts once.
    pub fn count<'a>(&self, covers: impl IntoIterator<Item = &'a Cover>) -> u64 {
        self.count_if(covers, |_| true)
    }

    fn count_3d<'a>(&self, covers: impl IntoIterator<Item = &'a Cover>) -> u64 {
        self.count_if(covers, |s| s.is_3d)
    }

    fn count_if<'a>(
        &self,
        covers: impl IntoIterator<Item = &'a Cover>,
        keep: impl Fn(&Slot) -> bool,
    ) -> u64 {
        let mut ranges: Vec<Range<usize>> = covers.into_iter().map(|c| c.frames.clone()).collect();
        ranges.sort_by_key(|r| r.start);
        let mut next = 0;
        let mut total = 0;
        for r in ranges {
            let from = r.start.max(next);
            if from < r.end {
                total += self.0[from..r.end].iter().filter(|s| keep(s)).count() as u64;
                next = r.end;
            }
        }
        total
    }

    /// Proven 3D blocks, or, when they hold no whole frame, every block with a 3D frame.
    pub fn select_3d(&self, covers: &[Cover]) -> Selection3d {
        let pure = self.selection(covers, |c| c.all_3d, false);
        if pure.frames > 0 {
            return pure;
        }
        let mixed = self.selection(
            covers,
            |c| self.0[c.frames.clone()].iter().any(|s| s.is_3d),
            true,
        );
        if mixed.frames > 0 {
            return mixed;
        }
        Selection3d {
            in_3d: vec![false; covers.len()],
            ..Selection3d::default()
        }
    }

    fn selection(
        &self,
        covers: &[Cover],
        keep: impl Fn(&Cover) -> bool,
        approx: bool,
    ) -> Selection3d {
        let in_3d: Vec<bool> = covers.iter().map(keep).collect();
        let kept = || covers.iter().zip(&in_3d).filter(|(_, k)| **k).map(|(c, _)| c);
        Selection3d {
            blocks: kept().count(),
            frames: self.count_3d(kept()),
            approx,
            in_3d,
        }
    }
}

fn slot(f: &FrameSample) -> Slot {
    Slot {
        start_ns: frame_start_ns(f),
        end_ns: f.timestamp_ns,
        index: f.frame_index,
        in_flight: f.in_flight,
        is_3d: f.phase() == FramePhase::FramePhase3d,
    }
}

pub(crate) fn frame_start_ns(f: &FrameSample) -> u64 {
    f.timestamp_ns
        .saturating_sub(f.frame_us.saturating_mul(1_000))
}

pub(crate) fn per_frame(ms: f64, frames: u64) -> f64 {
    if frames == 0 { 0.0 } else { ms / frames as f64 }
}

/// A 3D ms/frame cell: `n/a` without 3D frames, `~` when only mixed blocks exist.
pub(crate) fn fmt_3d(ms: f64, frames_3d: u64, approx: bool) -> String {
    match (frames_3d, approx) {
        (0, _) => "n/a".to_string(),
        (_, true) => format!("~{ms:.3}"),
        (_, false) => format!("{ms:.3}"),
    }
}

pub(crate) fn window_note(window: Option<&FrameWindow>) -> Option<String> {
    window.map(|w| format!("Window {w}: every block that overlaps it is counted whole."))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames 1..=n of 1 ms each, 3D from `first_3d` on.
    fn run(n: u64, first_3d: u64) -> Vec<FrameSample> {
        (1..=n)
            .map(|index| FrameSample {
                frame_index: index,
                timestamp_ns: index * 1_000_000,
                frame_us: 1_000,
                phase: if index >= first_3d {
                    FramePhase::FramePhase3d
                } else {
                    FramePhase::Menu
                } as i32,
                ..FrameSample::default()
            })
            .collect()
    }

    #[test]
    fn proven_blocks_win_and_shared_frames_count_once() {
        let slots = FrameSlots::by_index(&run(20, 6));
        let covers = [
            slots.cover_collected(1, 9),
            slots.cover_collected(9, 14),
            slots.cover_collected(14, 20),
        ];
        let sel = slots.select_3d(&covers);
        assert_eq!(sel.in_3d, [false, true, true]);
        assert_eq!((sel.blocks, sel.frames, sel.approx), (2, 12, false));
        assert_eq!(slots.count(&covers), 20);
    }

    #[test]
    fn a_gpu_block_needs_its_lead_in_to_be_3d_too() {
        let mut frames = run(40, 6);
        let slots = FrameSlots::by_index(&frames);
        assert!(!slots.cover_collected(8, 20).all_3d, "frame 5 may have sent it");
        assert!(slots.cover_collected(9, 20).all_3d);

        frames[14].in_flight = 7;
        let slots = FrameSlots::by_index(&frames);
        assert!(!slots.cover_collected(12, 20).all_3d);
        assert!(slots.cover_collected(13, 20).all_3d);
        assert!(slots.cover_collected(19, 30).all_3d, "7 back from 19 is still 3D");

        frames.remove(9);
        let slots = FrameSlots::by_index(&frames);
        assert!(!slots.cover_collected(12, 14).all_3d, "frame 10 has no sample");
        assert!(!FrameSlots::by_index(&run(9, 1)).cover_collected(3, 9).all_3d);
    }

    #[test]
    fn mixed_blocks_are_the_marked_fallback() {
        let slots = FrameSlots::by_index(&run(10, 6));
        let covers = [
            slots.cover_collected(1, 5),
            slots.cover_collected(5, 7),
            slots.cover_collected(7, 10),
        ];
        let sel = slots.select_3d(&covers);
        assert_eq!(sel.in_3d, [false, true, true]);
        assert_eq!((sel.blocks, sel.frames, sel.approx), (2, 5, true));

        let none = slots.select_3d(&covers[..1]);
        assert_eq!((none.blocks, none.frames, none.approx), (0, 0, false));
        assert_eq!(none.in_3d, [false]);
    }

    #[test]
    fn odd_frame_bounds_are_never_proof() {
        let slots = FrameSlots::by_index(&run(10, 1));
        assert!(slots.cover_collected(4, 10).all_3d);
        assert!(!slots.cover_collected(4, u64::MAX).all_3d);
        assert!(!slots.cover_collected(0, u64::MAX).all_3d);
        assert!(!slots.cover_collected(20, 30).all_3d);
        assert_eq!(slots.cover_collected(9, 8), Cover::default());
        assert!(!FrameSlots::by_index(&[]).cover_collected(4, 5).all_3d);
    }

    #[test]
    fn time_around_a_missing_frame_sample_is_unknown() {
        // Frame 5 ends at 5 ms and frame 8 runs from 7 ms to 8 ms; 5..7 ms is unknown.
        let mut gap = run(12, 6);
        gap.drain(5..7);
        let slots = FrameSlots::by_time(&gap);
        assert!(!slots.cover_time(5_500_000, 9_000_000).all_3d);
        assert!(!slots.cover_time(5_000_000, 6_500_000).all_3d);
        assert!(slots.cover_time(7_000_000, 9_000_000).all_3d);

        let mut gap = run(12, 1);
        gap.remove(6);
        let slots = FrameSlots::by_time(&gap);
        assert!(slots.cover_time(3_000_000, 6_000_000).all_3d);
        assert!(!slots.cover_time(3_000_000, 6_500_000).all_3d, "ends in the gap");
        assert!(!slots.cover_time(3_000_000, 8_000_000).all_3d, "spans the gap");
        assert!(slots.cover_time(7_000_000, 9_000_000).all_3d);
    }

    #[test]
    fn time_before_the_first_frame_is_unknown() {
        let slots = FrameSlots::by_time(&run(12, 1)[3..]);
        assert!(!slots.cover_time(2_900_000, 6_000_000).all_3d);
        assert!(slots.cover_time(3_000_000, 6_000_000).all_3d);
    }

    #[test]
    fn time_cover_sees_the_frame_a_block_stops_in() {
        let slots = FrameSlots::by_time(&run(10, 6));
        assert_eq!(slots.cover_time(5_000_000, 7_500_000).frames, 5..7);
        assert!(slots.cover_time(5_000_000, 7_500_000).all_3d);
        assert!(!slots.cover_time(4_900_000, 7_500_000).all_3d);
        assert!(!slots.cover_time(3_000_000, 5_100_000).all_3d);
        assert!(!slots.cover_time(9_000_000, 11_000_000).all_3d);
        assert!(!slots.cover_time(7_000_000, 7_000_000).all_3d);

        let inside = slots.cover_time(6_100_000, 6_900_000);
        assert!(inside.all_3d);
        assert!(inside.frames.is_empty());
        let sel = slots.select_3d(&[inside, slots.cover_time(6_900_000, 9_000_000)]);
        assert_eq!((sel.blocks, sel.frames, sel.approx), (2, 3, false));

        let empty = FrameSlots::by_time(&[]);
        assert!(!empty.cover_time(0, 10).all_3d);
    }
}
