//! A dispatch with a single writer at a time: one workgroup, then the next.

use super::*;

/// More groups than this would take a command buffer of hundreds of megabytes.
const MOST: u64 = 1 << 17;

/// The groups of every dispatch the plan issues; an error for draws, and where there are too many to run one by one.
pub fn whole_dispatches(plan: &ReplayPlan) -> Result<Vec<[u32; 3]>, String> {
    let all = match &plan.dispatch {
        ReplayDispatch::ComputeDirect { groups } => vec![*groups],
        ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride, count } => {
            let args = plan.buffers.get(*args_buf_idx).ok_or("indirect arguments name a missing buffer")?;
            (0..*count).map(|i| indirect_record_words(&args.bytes, *stride, i).ok_or("short indirect arguments")).collect::<Result<_, _>>()?
        }
        ReplayDispatch::ComputeSplit { .. } | ReplayDispatch::ComputeIndirectSplit { .. } => return Err("a dispatch split by a group base cannot run group by group".into()),
        other => return Err(format!("{other:?} has no groups that could run one by one")),
    };
    let total = all.iter().try_fold(0u64, |sum, g| g.iter().try_fold(1u64, |n, &x| n.checked_mul(x.into()))?.checked_add(sum));
    match total {
        Some(n) if n <= MOST => Ok(all),
        _ => Err(format!("{all:?} is more than {MOST} groups to run one by one")),
    }
}

pub fn groups([x, y, z]: [u32; 3]) -> impl Iterator<Item = [u32; 3]> {
    (0..z).flat_map(move |z| (0..y).flat_map(move |y| (0..x).map(move |x| [x, y, z])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::veprof_replay::executor::tests::plan;

    #[test]
    fn every_group_runs_once_and_draws_have_none() {
        assert_eq!(groups([2, 1, 2]).collect::<Vec<_>>(), [[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]]);
        assert_eq!(groups([5, 0, 1]).count(), 0);
        let of = |combo, dispatch| whole_dispatches(&plan(combo, dispatch, Vec::new()));
        assert_eq!(of(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [3, 2, 1] }), Ok(vec![[3, 2, 1]]));
        assert!(of(StageCombo::MeshOnly, ReplayDispatch::Mesh { groups: [1; 3] }).is_err());
        assert!(of(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1 << 16, 4, 1] }).unwrap_err().contains("one by one"));
        assert!(of(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [u32::MAX; 3] }).is_err());
    }
}
