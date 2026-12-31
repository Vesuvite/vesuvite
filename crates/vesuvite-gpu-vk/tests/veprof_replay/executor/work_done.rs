//! What shows that a piece of work did something, so that an empty result does not pass for an equal one.
//!
//! The old form counts shader invocations. The game's device has no such queries and is taken as it is: there a draw counts the samples that pass its depth test, and a dispatch the workgroups its arguments ask for.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counted {
    Invocations,
    Samples,
    Workgroups,
}

impl Counted {
    pub fn name(self) -> &'static str {
        match self {
            Self::Invocations => "invocations of the last stage",
            Self::Samples => "samples that passed",
            Self::Workgroups => "workgroups asked for",
        }
    }

    /// How work on a device is counted.
    pub fn on(dev: &TargetDevice, plan: &ReplayPlan) -> Self {
        match (dev.game.is_some(), plan.stage_combo) {
            (false, _) => Self::Invocations,
            (true, StageCombo::Compute) => Self::Workgroups,
            (true, _) => Self::Samples,
        }
    }
}

/// The workgroups a plan's dispatches ask for, indirect ones by their recorded arguments.
pub(super) fn workgroups(plan: &ReplayPlan) -> Result<u64, String> {
    let product = |g: [u32; 3]| g.iter().map(|&n| u64::from(n)).product::<u64>();
    let at = |idx: usize, byte: u64| -> Result<[u32; 3], String> {
        let bytes = &plan.buffers.get(idx).ok_or_else(|| format!("arguments in missing buffer {idx}"))?.bytes;
        let from = usize::try_from(byte).map_err(|_| "arguments far behind their buffer")?;
        let all = bytes.get(from..from + 12).ok_or_else(|| format!("arguments at byte {byte} of buffer {idx}, which has {}", bytes.len()))?;
        Ok(std::array::from_fn(|i| u32::from_le_bytes(all[4 * i..4 * i + 4].try_into().expect("4 bytes"))))
    };
    match &plan.dispatch {
        ReplayDispatch::ComputeDirect { groups } => Ok(product(*groups)),
        ReplayDispatch::ComputeSplit { parts } => Ok(parts.iter().map(|p| product(p.groups)).sum()),
        ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride, count } => (0..u64::from(*count)).map(|i| at(*args_buf_idx, i * u64::from(*stride)).map(product)).sum(),
        ReplayDispatch::ComputeIndirectSplit { precomputed_args_buf_idx, parts } => (0..parts.len() as u64).map(|i| at(*precomputed_args_buf_idx, 12 * i).map(product)).sum(),
        other => Err(format!("{other:?} has no workgroups to count")),
    }
}

/// A query for the samples of a draw on the game's device.
pub(super) fn sample_query(scope: &mut Scope<'_>) -> Result<vk::QueryPool, String> {
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::OCCLUSION).query_count(1);
    let pool = unsafe { scope.dev.device.create_query_pool(&info, None) }.map_err(|e| format!("occlusion query pool: {e:?}"))?;
    scope.owned.query_pools.push(pool);
    Ok(pool)
}

/// The engine switches exact counts on where the card has them; without, a count above 0 still says that something passed.
pub(super) const EXACT: vk::QueryControlFlags = vk::QueryControlFlags::PRECISE;

pub(super) fn read_one(d: &ash::Device, pool: vk::QueryPool) -> Result<u64, String> {
    let mut count = [0u64];
    unsafe { d.get_query_pool_results(pool, 0, &mut count, vk::QueryResultFlags::TYPE_64) }.map_err(|e| format!("the count of the work: {e:?}"))?;
    Ok(count[0])
}
