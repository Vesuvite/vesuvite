//! E: exact folding and lane-masked select elision.
use super::super::cfg::{BlockId, Dominance, Edge, EdgeId, StructuredNode, Terminator};
use super::super::contracts::V2Error;
use super::super::ir::{
    Address, Args, CmpOp, DescWord, DescriptorArm, DppCtrl, EffectId, ExecMask, Fx, FxMap, FxSet, Input, IntOp, IoOp, LaneOp, MaskOp, MemAccess, MemOp, MemSpace, Module, Op,
    ResourceProvenance, Scalar, SysValue, Ty, Value, ValueId, Width,
};
use super::super::schedule::{lanes_implied, own_lane_set, whole_waves};
use super::super::wave::dependence::{address_operands, bits_of, compute, lane_set, zero_where_unlaunched};
use super::super::wave::guards::{arrived_nonempty, sole_entries};
use super::{Consts, Dirty, Forward, Placement, Tree, Users, UsersScratch, ones, value_dirty_domain};
use crate::HwStage;
use super::super::certify::block_execs;
use super::post::loop_caps::leaves as loop_leaves;
use std::cell::{OnceCell, RefCell};
use std::rc::Rc;

const ROUNDS: usize = 8;

mod arm_spec;
mod branch_reads;
mod diamonds;
mod implies;
mod int_eval;
mod lane_bound;
mod local;
mod loops;
mod loops_cover;
mod loops_reach;
mod loops_scc;
mod mask_logic;
mod masked_select;
mod nonempty;
mod nonempty_proof;
mod settle_state;
mod side;
mod simplify;
mod skip_cost;
mod skips;
mod split_masks;
mod stale;
mod stale_fresh;
mod uniform;
mod uniform_wave;
mod within;
mod within_graph;
mod within_walk;

#[cfg(test)]
mod tests;

use arm_spec::*;
use branch_reads::*;
use implies::*;
use int_eval::*;
use lane_bound::*;
use local::*;
use loops::*;
use loops_cover::*;
use loops_reach::*;
use loops_scc::*;
use mask_logic::*;
use nonempty::*;
use settle_state::*;
use side::*;
use simplify::*;
use skips::*;
use split_masks::*;
use stale::*;
use stale_fresh::*;
use uniform::*;
use uniform_wave::*;
use within::*;
use within_graph::*;
use within_walk::*;

#[cfg(test)]
pub(in crate::v2) use implies::implies;
pub(in crate::v2) use implies::implies_in;
pub(in crate::v2) use int_eval::{compare, eval_int};
pub(in crate::v2) use loops::Loops;
pub(in crate::v2) use side::{SkipEdges, ballot_within_where, lane_reads, quad_reads, skip_mask};
pub(in crate::v2) use stale::stale_web_obstacles;
pub(in crate::v2) use uniform_wave::{BufferWrites, WaveUniform, stable_load};
pub(super) use arm_spec::is_fetch_inactive_source;
pub(super) use diamonds::{
    Pruned, elide_skip_branches_with_state, if_convert_diamonds_with_state, prune_empty_skips_with_tree,
};
#[cfg(test)]
use diamonds::{fold_branch_paths, regions_have_if};
#[cfg(test)]
pub(super) use diamonds::{elide_skip_branches, if_convert_diamonds, prune_empty_skips};
pub(super) use lane_bound::CfgReach;
pub(super) use local::fast_local_fold;
pub(super) use mask_logic::empty_masks;
pub(super) use masked_select::{Rule4Result, elide_masked_selects_tracked};
#[cfg(test)]
pub(super) use masked_select::{
    elide_masked_selects, elide_masked_selects_with_state, elide_masked_selects_with_tree,
};
pub(super) use settle_state::SettleState;
pub(super) use stale::{stale_roots, stale_seed};

const IMPLY_DEPTH: u32 = 6;
const READER_BUDGET: usize = 256;
/// Values the wide-root searches of one reader snapshot enter, per module value (fail-closed past it).
const WIDE_STEPS_PER_VALUE: usize = 16;
/// Most extra masks one route's cover keeps; masks past it are dropped, which only narrows the cover.
const EXTRA_CAP: usize = 32;
/// Mask algebra depth of a Rule 4 reader-cover proof: a waterfall loop's EXEC phi needs two levels past `IMPLY_DEPTH`.
const COVER_DEPTH: u32 = IMPLY_DEPTH + 2;
/// Absorption folds run on every mask op each round, so their proof search stays shallow.
const ABSORB_DEPTH: u32 = 3;

pub(super) fn pass_reconstruct_split_masks(m: &mut Module, state: &mut SettleState) -> Dirty {
    let d = reconstruct_split_masks_with_state(m, state);
    if !d.is_empty() {
        state.note_dirty(d, false);
    }
    d
}

pub(super) fn pass_algebraic_fold(m: &mut Module, tree: &Tree, state: &mut SettleState) -> (Dirty, bool) {
    local_with_state(m, tree, state)
}

pub(super) fn pass_fold_predicated_mask_any(m: &mut Module, tree: &Tree, state: &mut SettleState) -> Dirty {
    fold_predicated_mask_any_in(m, tree, state)
}

pub(super) fn pass_specialize_select_arms(m: &mut Module, state: &mut SettleState) -> Dirty {
    let (d, seeds) = specialize_select_arms(m, state.has_rule4_settled());
    if !d.is_empty() {
        state.note_dirty_with_seeds(m, d, false, &seeds);
    }
    d
}

pub(super) fn pass_specialize_lane_bounded_arms(m: &mut Module, tree: &Tree, state: &mut SettleState) -> Dirty {
    let (d, seeds) = specialize_lane_bounded_arms(m, tree, state);
    if !d.is_empty() {
        state.note_dirty_with_seeds(m, d, false, &seeds);
    }
    d
}

/// The per-instruction folds; Rule 4 select elision is the separate `elide_masked_selects`.
#[cfg(test)]
pub(super) fn run(m: &mut Module, tree: &Tree) -> Result<bool, V2Error> {
    super::pipeline::run_fold_group_for_test(m, tree)
}
