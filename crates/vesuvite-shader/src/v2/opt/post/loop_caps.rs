use super::PostCtx;
use crate::v2::cfg::{BlockId, Dominance, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{DEFAULT_LOOP_LIMIT, LoopCapGuard, LoopPolicy, Phase, V2Error};
use crate::v2::host::{BlockImage, BlockRemap, HostModule, HostRemap, PostRemap};
use crate::v2::ir::{Args, CmpOp, FxMap, IntOp, Module, Op, Ty, Value, ValueId};
use crate::v2::pass::PassSpec;

pub(in crate::v2) mod counted;
mod finite;
mod plan;
pub(in crate::v2) mod rendezvous;
mod rewrite;
mod verify;

pub(in crate::v2) use finite::proven_passes;
pub(super) use verify::mark_pinned_cap_values;
pub(in crate::v2) use verify::verify_loop_caps;

mod detail {
    pub(super) use super::plan::*;
    pub(super) use super::rewrite::*;
    pub(super) use super::verify::*;
}

const PASS_NAME: &str = "post::loop_caps";

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required(PASS_NAME, Phase::Wave);

/// Under `LoopPolicy::DEFAULT`, statically proven finite loops counting up to 4096 skip smaller per-stage dynamic caps (such as `HwStage::Ps`'s 128-pass cap for unproven loops).
pub(in crate::v2) const PROVEN_COUNTED_LOOP_LIMIT: u32 = 1 << 12;

#[cfg(test)]
pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    run_with_policy(host, ctx, LoopPolicy::DEFAULT)
}

pub(in crate::v2) fn run_with_policy(
    host: &mut HostModule,
    _ctx: &PostCtx<'_>,
    policy: LoopPolicy,
) -> Result<HostRemap, V2Error> {
    let (old_values, old_blocks) = (host.module.values.len(), host.module.blocks.len());
    host.lowering_meta.loop_cap_guards.clear();
    let limit = policy.stage_limit(host.module.stage);
    if limit == 0 {
        host.lowering_meta.loop_caps_lowered = true;
        verify_loop_caps(host)?;
        return Ok(HostRemap::identity(old_values, old_blocks));
    }
    // A top-tested `i < n` runs its header once more than `n`.
    let counted_limit = if policy.limit == DEFAULT_LOOP_LIMIT {
        limit.max(PROVEN_COUNTED_LOOP_LIMIT) + 1
    } else {
        limit
    };
    let planned = detail::plan_caps(host, limit, counted_limit)?;
    if policy.report_slot.is_some() && !planned.is_empty() {
        if detail::entry_effect(&host.module, host.module.entry).is_none() {
            return Err(detail::refuse_at(planned[0].offset, "loop report requires an effect chain"));
        }
        for cap in &planned {
            if !matches!(host.module.blocks[cap.header.0].terminator, Terminator::Jump(_) | Terminator::If { .. }) {
                return Err(detail::refuse_at(cap.offset, "unsupported loop header terminator for loop report"));
            }
        }
    }
    let (mut consts, mut split_headers, mut split_exit) = (FxMap::default(), Vec::new(), FxMap::default());
    // Where a reported header's terminator, and so its outgoing edges, now sit.
    let mut moved: FxMap<BlockId, BlockId> = FxMap::default();
    let mut placed = Vec::with_capacity(planned.len());
    for cap in planned {
        let zero = detail::ensure_u32_const(host, &mut consts, 0);
        let one = detail::ensure_u32_const(host, &mut consts, 1);
        let lim = detail::ensure_u32_const(host, &mut consts, u64::from(cap.limit));
        let off = cap.offset as usize;
        let count = detail::push_val(host, off, Ty::U32, Op::Phi(Vec::new()));
        let next = detail::push_val(host, off, Ty::U32, Op::Int(IntOp::Add, Args::new(&[count, one])));
        let hit = detail::push_val(host, off, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[next, lim])));
        let arms = cap.incoming.iter().map(|&(edge, back)| {
            let from = moved.get(&edge.from).copied().unwrap_or(edge.from);
            (EdgeId { from, ..edge }, if back { next } else { zero })
        }).collect();
        host.module.values[count.index()].op = Op::Phi(arms);
        let phi_end = detail::leading_phi_count(&host.module, cap.header);
        host.module.blocks[cap.header.0].instructions.splice(phi_end..phi_end, [count, next, hit]);
        for &(steer_blk, leave_yes) in &cap.steer {
            let target = split_exit.get(&steer_blk).copied().unwrap_or(steer_blk);
            detail::steer_exit(host, target, leave_yes, hit, off);
        }
        if let Some(brk) = cap.capture_break {
            let target_brk = split_exit.get(&brk).copied().unwrap_or(brk);
            rendezvous::steer_break_capture(host, cap.header, target_brk, hit, cap.offset)?;
        }
        if let Some(slot) = policy.report_slot {
            let (tail, split) = detail::insert_report_diamond(host, cap.header, hit, slot, cap.offset, phi_end + 3)?;
            moved.insert(cap.header, tail);
            if split {
                split_headers.push((cap.header, tail));
                split_exit.insert(cap.header, tail);
            }
        }
        placed.push((cap.header, hit, cap.limit));
        host.lowering_meta.loop_cap_guards.push(LoopCapGuard { offset: cap.offset, limit: cap.limit, has_report: policy.report_slot.is_some() });
    }
    let new_blocks = host.module.blocks.len();
    let block_remap = if new_blocks == old_blocks {
        BlockRemap::identity(old_blocks)
    } else if split_headers.is_empty() {
        BlockRemap::grown(old_blocks, new_blocks)
    } else {
        let mut images: Vec<BlockImage> = (0..old_blocks).map(|i| BlockImage::Kept(BlockId(i))).collect();
        for &(hdr, merge) in &split_headers { images[hdr.0] = BlockImage::Split { entry: hdr, exit: merge }; }
        split_headers.iter().fold(BlockRemap::from_images(images, new_blocks), |r, &(hdr, _)| r.with_loop_header(hdr, hdr))
    };
    if !block_remap.is_identity() { host.apply_block_remap(&block_remap)?; }
    host.lowering_meta.loop_caps_lowered = true;
    verify_loop_caps(host)?;
    detail::verify_placed_caps(host, &placed)?;
    Ok(HostRemap { values: PostRemap::grown(old_values, host.module.values.len()), blocks: block_remap })
}

pub(in crate::v2) fn leaves(m: &Module, b: BlockId, merge: BlockId) -> Option<bool> {
    let breaks = |t: BlockId| matches!(m.blocks[t.0].terminator, Terminator::Break(e) if e.to == merge);
    match &m.blocks[b.0].terminator {
        Terminator::If { yes, .. } if breaks(yes.to) => Some(true),
        Terminator::If { no, .. } if breaks(no.to) => Some(false),
        _ => None,
    }
}

pub(in crate::v2) fn single_backedge(
    dom: &Dominance,
    header: BlockId,
    continuing: BlockId,
    incoming: impl IntoIterator<Item = BlockId>,
) -> bool {
    let mut backedges = incoming.into_iter().filter(|from| dom.dominates(header.0, from.0));
    backedges.next() == Some(continuing) && backedges.next().is_none()
}

pub(in crate::v2) fn dominating_exit_ifs<'a>(
    dom: &'a Dominance,
    body: &'a [StructuredNode],
    header: BlockId,
    continuing: BlockId,
) -> impl Iterator<Item = BlockId> + 'a {
    body.iter().filter_map(move |node| match node {
        StructuredNode::If { header: test, .. }
            if dom.dominates(header.0, test.0) && dom.dominates(test.0, continuing.0) => Some(*test),
        _ => None,
    })
}

pub(in crate::v2) fn unguarded_value(m: &Module, id: ValueId) -> Option<&Value> {
    let val = &m.values[id.index()];
    val.guard.is_none().then_some(val)
}
#[cfg(test)]
pub(in crate::v2) mod tests;
#[cfg(test)]
mod cap_tests;
#[cfg(test)]
mod finite_tests;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod steer_tests;
