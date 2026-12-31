//! How a batch of builds is cut into runs that need no order among themselves, and the barriers before, between and after them.

use super::*;

pub(super) fn prep_compute_barrier_masks() -> (u32, u32, u32, u32) {
    (
        BarrierSync::COPY.0
            | BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0
            | BarrierSync::ALL_SHADING.0,
        BarrierAccess::COPY_DEST.0 | BarrierAccess::UNORDERED_ACCESS.0,
        BarrierSync::COMPUTE_SHADING.0,
        BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0,
    )
}

pub(super) fn prep_build_barrier_masks() -> (u32, u32, u32, u32) {
    (
        BarrierSync::COPY.0
            | BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0
            | BarrierSync::ALL_SHADING.0
            | BarrierSync::BUILD_RTAS.0,
        BarrierAccess::COPY_DEST.0
            | BarrierAccess::UNORDERED_ACCESS.0
            | BarrierAccess::RTAS_WRITE.0,
        BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
        BarrierAccess::RTAS_READ.0
            | BarrierAccess::RTAS_WRITE.0
            | BarrierAccess::SHADER_RESOURCE.0
            | BarrierAccess::UNORDERED_ACCESS.0,
    )
}

pub(super) fn batch_post_barrier_masks(ran_compute: bool) -> (u32, u32, u32, u32) {
    let mut src_sync = BarrierSync::BUILD_RTAS.0;
    let mut src_access = BarrierAccess::RTAS_WRITE.0;
    let dst_sync = BarrierSync::BUILD_RTAS.0 | BarrierSync::ALL_SHADING.0;
    let mut dst_access = BarrierAccess::RTAS_READ.0 | BarrierAccess::RTAS_WRITE.0;
    if ran_compute {
        src_sync |= BarrierSync::COMPUTE_SHADING.0;
        src_access |= BarrierAccess::UNORDERED_ACCESS.0;
        dst_access |= BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0;
    }
    (src_sync, src_access, dst_sync, dst_access)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RunBarrier {
    None,
    BlasToTlas,
    Conflict,
}

pub(super) fn run_barrier_masks(barrier: RunBarrier) -> Option<(u32, u32, u32, u32)> {
    match barrier {
        RunBarrier::None => None,
        RunBarrier::BlasToTlas | RunBarrier::Conflict => Some((
            BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
            BarrierAccess::RTAS_WRITE.0 | BarrierAccess::UNORDERED_ACCESS.0,
            BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
            BarrierAccess::RTAS_READ.0
                | BarrierAccess::RTAS_WRITE.0
                | BarrierAccess::SHADER_RESOURCE.0
                | BarrierAccess::UNORDERED_ACCESS.0,
        )),
    }
}

// keys are (dest, source with 0 = none, top) in build order; returns each independent run and the barrier emitted before it.
pub(super) fn plan_build_runs(keys: &[(u64, u64, bool)]) -> Vec<(std::ops::Range<usize>, RunBarrier)> {
    let mut runs = Vec::new();
    let mut start = 0usize;
    let mut barrier = RunBarrier::None;
    let mut seen_blas = false;
    let mut tlas_barrier_done = false;
    let mut written = BTreeSet::new();
    let mut read = BTreeSet::new();
    for (j, &(dest, source, top)) in keys.iter().enumerate() {
        let cut = if top && seen_blas && !tlas_barrier_done {
            // The first TLAS reads every BLAS recorded so far.
            tlas_barrier_done = true;
            Some(RunBarrier::BlasToTlas)
        } else if written.contains(&dest) || (source != 0 && written.contains(&source)) || read.contains(&dest) {
            // WAW on dest, RAW on source, or WAR when dest is a source an earlier build of this run still reads.
            Some(RunBarrier::Conflict)
        } else {
            None
        };
        if let Some(next) = cut {
            runs.push((start..j, barrier));
            start = j;
            barrier = next;
            written.clear();
            read.clear();
        }
        written.insert(dest);
        // An in-place update (source == dest) reads and writes one structure inside a single build.
        if source != 0 && source != dest {
            read.insert(source);
        }
        seen_blas |= !top;
    }
    if start < keys.len() {
        runs.push((start..keys.len(), barrier));
    }
    runs
}

// Splits ascending readback slots into maximal consecutive segments, as index ranges into `slots`.
pub(super) fn slot_segments(slots: &[u32]) -> Vec<std::ops::Range<usize>> {
    let mut segments = Vec::new();
    let mut start = 0usize;
    for i in 1..=slots.len() {
        if i == slots.len() || slots[i] != slots[i - 1] + 1 {
            if start < i {
                segments.push(start..i);
            }
            start = i;
        }
    }
    segments
}

#[cfg(test)]
mod plan_tests {
    use super::{
        batch_post_barrier_masks, plan_build_runs, prep_build_barrier_masks,
        prep_compute_barrier_masks, run_barrier_masks, slot_segments, BarrierAccess, BarrierSync,
        RunBarrier,
    };

    #[test]
    fn independent_blases_form_one_run() {
        let keys = [(1, 0, false), (2, 0, false), (3, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..3, RunBarrier::None)]);
    }

    #[test]
    fn blas_then_tlas_splits_with_blas_to_tlas_barrier() {
        let keys = [(1, 0, false), (2, 0, false), (10, 0, true), (11, 0, true)];
        assert_eq!(plan_build_runs(&keys), vec![(0..2, RunBarrier::None), (2..4, RunBarrier::BlasToTlas)]);
    }

    #[test]
    fn tlas_only_batch_is_one_run() {
        let keys = [(10, 0, true), (11, 0, true)];
        assert_eq!(plan_build_runs(&keys), vec![(0..2, RunBarrier::None)]);
    }

    #[test]
    fn duplicate_dest_splits() {
        let keys = [(1, 0, false), (2, 0, false), (1, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..2, RunBarrier::None), (2..3, RunBarrier::Conflict)]);
    }

    #[test]
    fn source_written_earlier_splits() {
        let keys = [(1, 0, false), (2, 1, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..2, RunBarrier::Conflict)]);
    }

    #[test]
    fn dest_equal_to_earlier_source_splits() {
        let keys = [(2, 1, false), (1, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..2, RunBarrier::Conflict)]);
    }

    #[test]
    fn in_place_update_stays_in_one_run() {
        let keys = [(1, 1, false), (2, 2, false), (3, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..3, RunBarrier::None)]);
    }

    #[test]
    fn conflict_barrier_resets_hazard_tracking() {
        let keys = [(1, 0, false), (1, 0, false), (2, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..3, RunBarrier::Conflict)]);
    }

    #[test]
    fn tlas_barrier_is_emitted_once() {
        let keys = [(1, 0, false), (10, 0, true), (11, 0, true)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..3, RunBarrier::BlasToTlas)]);
    }

    #[test]
    fn empty_plan() {
        assert!(plan_build_runs(&[]).is_empty());
    }

    #[test]
    fn slot_segments_split_on_gaps() {
        assert_eq!(slot_segments(&[3, 4, 5]), vec![0..3]);
        assert_eq!(slot_segments(&[0, 1, 3, 4, 7]), vec![0..2, 2..4, 4..5]);
        assert_eq!(slot_segments(&[2]), vec![0..1]);
        assert!(slot_segments(&[]).is_empty());
    }

    #[test]
    fn duplicate_tlas_dest_splits_with_conflict_barrier() {
        let keys = [(10, 0, true), (11, 0, true), (10, 0, true)];
        assert_eq!(plan_build_runs(&keys), vec![(0..2, RunBarrier::None), (2..3, RunBarrier::Conflict)]);
        let with_blas = [(1, 0, false), (10, 0, true), (10, 0, true)];
        assert_eq!(
            plan_build_runs(&with_blas),
            vec![(0..1, RunBarrier::None), (1..2, RunBarrier::BlasToTlas), (2..3, RunBarrier::Conflict)]
        );
    }

    #[test]
    fn run_barrier_masks_include_compute_and_uav_for_metadata_ordering() {
        assert_eq!(run_barrier_masks(RunBarrier::None), None);
        let expected = Some((
            BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
            BarrierAccess::RTAS_WRITE.0 | BarrierAccess::UNORDERED_ACCESS.0,
            BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
            BarrierAccess::RTAS_READ.0
                | BarrierAccess::RTAS_WRITE.0
                | BarrierAccess::SHADER_RESOURCE.0
                | BarrierAccess::UNORDERED_ACCESS.0,
        ));
        assert_eq!(run_barrier_masks(RunBarrier::Conflict), expected);
        assert_eq!(run_barrier_masks(RunBarrier::BlasToTlas), expected);
    }

    #[test]
    fn batch_prep_and_post_barriers_avoid_all_and_keep_title_producers_and_graphics_consumers() {
        let (pc_ss, pc_sa, pc_ds, pc_da) = prep_compute_barrier_masks();
        assert_eq!(pc_ss & BarrierSync::ALL.0, 0);
        assert_ne!(pc_ss & BarrierSync::COPY.0, 0);
        assert_ne!(pc_ss & BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0, 0);
        assert_ne!(pc_ss & BarrierSync::ALL_SHADING.0, 0);
        assert_ne!(pc_sa, BarrierAccess::COMMON.0);
        assert_eq!(pc_ds, BarrierSync::COMPUTE_SHADING.0);
        assert_eq!(pc_da, BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0);

        let (pb_ss, pb_sa, pb_ds, pb_da) = prep_build_barrier_masks();
        assert_eq!(pb_ss & BarrierSync::ALL.0, 0);
        assert_eq!(pb_ss & BarrierSync::COPY_RTAS.0, 0);
        assert_ne!(pb_ss & BarrierSync::COPY.0, 0);
        assert_ne!(pb_ss & BarrierSync::ALL_SHADING.0, 0);
        assert_ne!(pb_ss & BarrierSync::BUILD_RTAS.0, 0);
        assert_ne!(pb_sa, BarrierAccess::COMMON.0);
        assert_eq!(pb_ds, BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0);
        assert_ne!(pb_da & BarrierAccess::SHADER_RESOURCE.0, 0);
        assert_ne!(pb_da & BarrierAccess::RTAS_READ.0, 0);
        assert_ne!(pb_da & BarrierAccess::RTAS_WRITE.0, 0);

        for ran_compute in [false, true] {
            let (post_ss, post_sa, post_ds, post_da) = batch_post_barrier_masks(ran_compute);
            assert_eq!(post_ss & BarrierSync::ALL.0, 0);
            assert_eq!(post_ss & BarrierSync::COPY_RTAS.0, 0);
            assert_ne!(post_ss & BarrierSync::BUILD_RTAS.0, 0);
            assert_eq!((post_ss & BarrierSync::COMPUTE_SHADING.0) != 0, ran_compute);
            assert_eq!((post_sa & BarrierAccess::UNORDERED_ACCESS.0) != 0, ran_compute);
            assert_eq!(post_ds & BarrierSync::ALL.0, 0);
            assert_eq!(post_ds & BarrierSync::COPY_RTAS.0, 0);
            assert_ne!(post_ds & BarrierSync::BUILD_RTAS.0, 0);
            assert_ne!(post_ds & BarrierSync::ALL_SHADING.0, 0);
            assert_eq!((post_da & BarrierAccess::SHADER_RESOURCE.0) != 0, ran_compute);
        }
    }
}
