//! Limits on the pair and raster-area messages, checked before they are decoded.

use std::mem::size_of;

use super::{
    DecodeBudget, ReadError, StrictReadLimits, WireValue, bytes_vec_alloc, precheck_varint_only_message, require_bytes, require_fixed32,
    require_varint, vec_push_delta_bytes, walk_message_strict,
};
use crate::v1;

/// D3D12 allows 16 viewports and scissor rectangles.
const MAX_RASTER_RECTS: usize = 16;
const MAX_PAIR_REASONS: usize = 64;
const MAX_LISTED: usize = crate::draw_list::MAX_LISTED;

fn count_one(n: &mut usize, limit: usize, kind: &'static str) -> Result<usize, ReadError> {
    if *n >= limit {
        return Err(ReadError::LimitExceeded { kind, limit: limit as u64 });
    }
    *n += 1;
    Ok(*n - 1)
}

pub(super) fn precheck_raster_area(val: WireValue<'_>, limits: &StrictReadLimits, budget: &mut DecodeBudget) -> Result<(), ReadError> {
    let (mut viewports, mut scissors) = (0, 0);
    walk_message_strict(require_bytes(val, "PipelineInputSample.raster_area")?, |field, val| match field {
        1 => {
            let at = count_one(&mut viewports, MAX_RASTER_RECTS, "viewports_per_sample")?;
            budget.charge_mem(vec_push_delta_bytes(at, size_of::<v1::ViewportSnapshot>()), limits)?;
            walk_message_strict(require_bytes(val, "RasterAreaSnapshot.viewports")?, |f, v| match f {
                1..=6 => require_fixed32(v, "ViewportSnapshot float"),
                _ => Ok(()),
            })
        }
        2 => {
            let at = count_one(&mut scissors, MAX_RASTER_RECTS, "scissors_per_sample")?;
            budget.charge_mem(vec_push_delta_bytes(at, size_of::<v1::ScissorSnapshot>()), limits)?;
            precheck_varint_only_message(require_bytes(val, "RasterAreaSnapshot.scissors")?, 4, "ScissorSnapshot")
        }
        _ => Ok(()),
    })
}

pub(super) fn precheck_pair_link(val: WireValue<'_>) -> Result<(), ReadError> {
    precheck_varint_only_message(require_bytes(val, "PipelineInputSample.pair")?, 6, "PairLink")
}

pub(super) fn precheck_pair_report(val: WireValue<'_>, limits: &StrictReadLimits, budget: &mut DecodeBudget) -> Result<(), ReadError> {
    let (mut reasons, mut listed) = (0, 0);
    walk_message_strict(require_bytes(val, "RunFooter.pairs")?, |field, val| match field {
        1 => budget.charge_mem(bytes_vec_alloc(require_bytes(val, "PairCaptureReport.selection")?.len()), limits),
        5 => {
            let at = count_one(&mut reasons, MAX_PAIR_REASONS, "pair_reasons")?;
            budget.charge_mem(vec_push_delta_bytes(at, size_of::<v1::PairReasonCount>()), limits)?;
            walk_message_strict(require_bytes(val, "PairCaptureReport.not_recorded")?, |f, v| match f {
                1 => budget.charge_mem(bytes_vec_alloc(require_bytes(v, "PairReasonCount.reason")?.len()), limits),
                2 => require_varint(v, "PairReasonCount.draws"),
                _ => Ok(()),
            })
        }
        10 => {
            let at = count_one(&mut listed, MAX_LISTED, "listed_draws")?;
            budget.charge_mem(vec_push_delta_bytes(at, size_of::<v1::ListedDraw>()), limits)?;
            walk_message_strict(require_bytes(val, "PairCaptureReport.listed")?, |f, v| match f {
                1 | 4 => budget.charge_mem(bytes_vec_alloc(require_bytes(v, "ListedDraw text")?.len()), limits),
                2 | 3 | 5 => require_varint(v, "ListedDraw scalar"),
                _ => Ok(()),
            })
        }
        2..=4 | 6..=9 => require_varint(val, "PairCaptureReport scalar"),
        _ => Ok(()),
    })
}
