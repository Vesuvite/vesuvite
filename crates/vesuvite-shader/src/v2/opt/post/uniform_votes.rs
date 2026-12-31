//! `post::uniform_votes`: a split half branches on `OpGroupNonUniformAny` of a word its whole subgroup read back alike, so NVIDIA's compiler takes the branch for uniform.
#[cfg(test)]
mod tests;

use super::cse_hoist::uniformity::{Sameness, SubgroupWords};
use super::remat::CfgAnalysis;
use super::{PostCtx, alloc_value};
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::contracts::{Phase, WaveModel};
use crate::v2::host::{HostModule, PostRemap, SliceOwner};
use crate::v2::ir::{HostOp, Module, Op, Ty, Value, ValueId};
use crate::HwStage;
use crate::v2::pass::PassSpec;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::optional("post::uniform_votes", Phase::Wave);

/// Only the terminator reads the new op: NVVM sinks a subgroup op into an `if (lane == 0)` shared-memory write that consumes it, which hangs the workgroup.
pub(in crate::v2) fn run_with_dom(host: &mut HostModule, ctx: &PostCtx<'_>, dom: &Dominance) -> PostRemap {
    let before = host.module.values.len();
    for (block, pred) in readback_branches(host, ctx, dom) {
        let offset = host.module.values[pred.index()].offset;
        let vote = Value { offset, ty: Ty::BOOL, op: Op::Host(HostOp::SubgroupAnyBool { pred }), guard: None };
        let any = alloc_value(host, vote, SliceOwner::Shared);
        let block = &mut host.module.blocks[block];
        block.instructions.push(any);
        if let Terminator::If { condition, .. } = &mut block.terminator {
            *condition = any;
        }
    }
    PostRemap::grown(before, host.module.values.len())
}

/// The branches every lane of a subgroup takes alike on a shared-memory readback, each with its condition. Compute only: a mesh shader's replay time did not move.
fn readback_branches(host: &HostModule, ctx: &PostCtx<'_>, dom: &Dominance) -> Vec<(usize, ValueId)> {
    if host.model != WaveModel::SplitExchange || !host.converges || host.module.stage != HwStage::Cs {
        return Vec::new();
    }
    let m = &host.module;
    let cfg = CfgAnalysis::compute_base(m, dom);
    let words = SubgroupWords::proven(host, ctx, &cfg.rpo_blocks, cfg.ensure_loops(m, dom));
    let mut whole = None;
    let mut out = Vec::new();
    for (pos, &b) in cfg.rpo_blocks.iter().enumerate() {
        let Terminator::If { condition, .. } = m.blocks[b].terminator else { continue };
        let Sameness::Readback { at } = words.at(condition, pos) else { continue };
        let read = cfg.rpo_blocks[at as usize];
        // Every lane that waited for the readback reaches the branch, so the vote adds no wait of its own.
        if b == read || dom.dominates(whole.get_or_insert_with(|| whole_since(m, dom, &cfg, &words))[b], read) {
            out.push((b, condition));
        }
    }
    out
}

/// Per block, its farthest dominator whose lanes all reach it, in one loop pass: only joins and branches proven uniform lie between.
fn whole_since(m: &Module, dom: &Dominance, cfg: &CfgAnalysis, words: &SubgroupWords<'_>) -> Vec<usize> {
    let loops = cfg.loops();
    let post = Dominance::post(m);
    let mut pos_of = vec![0; m.blocks.len()];
    let mut since: Vec<usize> = (0..m.blocks.len()).collect();
    for (pos, &b) in cfg.rpo_blocks.iter().enumerate() {
        pos_of[b] = pos;
        let mut from = dom.idom(b);
        // `b` follows a loop: judge it from what entered that loop.
        while let Some(p) = from.filter(|&p| loops.loop_depth[p] > loops.loop_depth[b]) {
            from = loops.inner_loop[p].and_then(|header| dom.idom(header));
        }
        let Some(p) = from.filter(|&p| p != b && loops.inner_loop[p] == loops.inner_loop[b]) else { continue };
        let taken_alike = || match m.blocks[p].terminator {
            Terminator::If { condition, yes, no } => {
                yes.to != no.to
                    && (yes.to.0 == b || no.to.0 == b)
                    && cfg.preds[b] == [p]
                    && words.at(condition, pos_of[p]).is_proven()
            }
            _ => false,
        };
        if post.dominates(b, p) || taken_alike() {
            since[b] = since[p];
        }
    }
    since
}
