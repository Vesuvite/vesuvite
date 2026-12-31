//! F: cross-lane dependence.
use super::super::cfg::{BlockId, Dominance, EdgeId, Terminator};
use super::super::contracts::{Phase, V2Error, WaveModel, refuse};
use super::super::ir::{
    Address, AtomicOp, CmpOp, DescKind, DppCtrl, FpMode, FpOp, FxMap, FxSet, HostOp, ImageOp, Input, IntOp, IoOp,
    LaneOp, MaskOp, MemAccess, MemOp, MemSpace, Module, Op, Precision, QuadPerm, Scale, SysValue, Ty, ValueId, Width,
};
use super::barriers::{Fenceless, distinct_bindings, positions, resource_kind};
use super::super::certify::Reached;
use super::super::opt::fold::{BufferWrites, compare, eval_int, stable_load};
use super::super::schedule::{own_lane_set, pure_read, whole_waves};
use crate::{HwStage, ResourceType};

mod half_classes;
mod hazards;
mod lane_affine;
mod lane_keys;
mod mask_eq;
mod own_lane;
mod path_proof;
mod pinned;
mod record_fields;
mod reductions;
#[cfg(test)]
mod reductions_fixtures;
mod skip_exec;
#[cfg(test)]
mod tests;
mod unlaunched;

pub(in crate::v2) use half_classes::{HalfClasses, pinned};
#[cfg(test)]
pub(in crate::v2) use half_classes::pinned_reach;
pub(in crate::v2) use hazards::{
    VisitFacts, hazard_pairs_under, hazard_pairs_with, lane_private_across_visits,
    lanes_unordered_atomic, lanes_unordered_store, lds_atomics_commute, order_free,
};
#[cfg(test)]
pub(in crate::v2) use hazards::{accesses, hazard_pairs, lane_private, lane_private_with};
pub(in crate::v2) use lane_affine::decided_compare;
pub(in crate::v2) use lane_keys::{CoordAxis, LaneKey, lane_keys_with, lds_span};
#[cfg(test)]
pub(in crate::v2) use lane_keys::lane_key;
pub(in crate::v2) use mask_eq::mask_sub;
pub(in crate::v2) use own_lane::{observed, own_lane};
pub(in crate::v2) use path_proof::{HostLaneCache, lane_set, never_empty};
#[cfg(test)]
pub(in crate::v2) use path_proof::wave_nonempty;
pub(in crate::v2) use pinned::{
    Demotions, LaneSet, PIN_DEPTH, Pin, PinnedRead, PinnedReads, Pins, ReachTable,
    bits_of, dead_when_empty_guards, index_lanes, pin, pinned_read,
};
#[cfg(test)]
pub(in crate::v2) use pinned::{
    covered_read, dead_when_empty, first_or_launched_first, helper_only_when_empty, reaches,
};
pub(in crate::v2) use reductions::{
    PixelReduction, aligned_cluster, fetch_op_sources_run,
    launched_mask, reduce_identity, reductions, zero_where_unlaunched,
};
#[cfg(test)]
pub(in crate::v2) use reductions::{
    PixelCluster, fetch_sources_run, lane_read_reduction, pixel_reductions, quad_local, quad_packed, quad_select,
};
#[cfg(test)]
pub(in crate::v2) use reductions_fixtures::*;
pub(in crate::v2) use unlaunched::{
    UnlaunchedSource, host_may_lack, hosted_whole, later_waves_launch,
    never_launched, unlaunched, unlaunched_from,
    unlaunched_read, unlaunched_reads, unlaunched_source, unlaunched_unspecified,
};
#[cfg(test)]
pub(in crate::v2) use unlaunched::unlaunched_lane_const;

use half_classes::int_value;
#[cfg(test)]
use half_classes::{HALF, HALF_NODES, OP_INLINE, OpArgs};
use hazards::{filter_hazards, hazard_pairs_in, hazards_with, is_image_texture, packed_items, writes};
use lane_affine::{is_wave_uniform, linear, one_descriptor, texel_coord, value_range};
use lane_keys::keys_disjoint;
use mask_eq::{
    collect_region_blocks, const_bool_along_path, empty_skip_pred, lane_bit_of,
    mask_within_entry, negated_bool_of, only_observed_under_mask, phi_use_dead_along_path,
    resolve_along_path, val_eq_outside_mask,
};
use own_lane::{
    HostReadKind, host_wave, own_lane_under, own_reach, own_reach_cached,
    own_varying, row_local_address,
};
use path_proof::{any_mask_operand, block_of, runs_every_launched_lane, value_blocks, word_mask};
#[cfg(test)]
use path_proof::{Path, PathProof, SUBSET_DEPTH, View, wqm_source};
use pinned::{
    covered_lanes, covered_read_with, dead_when_empty_with, entry_exec,
    first_or_launched_first_parts, helper_region_with, unbits, uniform_load,
};
#[cfg(test)]
use pinned::HELPER_NODES;
use reductions::{
    LAUNCHED_DEPTH, LaneConsts, LaneSrc, ReductionProof, WAVE, dpp_group, dpp_lane,
    dpp_valid, lane_read_reduction_with, lane_sources, permlane_source, swizzle_group,
    writes_every_lane,
};
#[cfg(test)]
use reductions::{LaunchProof, dpp_source, launched_within};
use skip_exec::pure_exec_skip_candidates;
use unlaunched::group_threads;


/// Which lanes a lane's copy of a value reads, relative to its own guest wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reach {
    /// No lane data: equal in every lane that can share a host subgroup or guest wave.
    Uniform,
    Lane,
    Quad,
    /// Aligned 16-lane row.
    Row,
    /// Aligned 32-lane group.
    Half,
    /// Both halves of a guest Wave64.
    Wave,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Guest Wave64 runs as two independent Wave32 subgroups (`IndependentHalves`).
    Halves,
    /// Unpinned: the module must mean the same at any host width (`WidthIndependent`).
    Agnostic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cross {
    /// A wave-level branch whose condition is not uniform across the lanes sharing it.
    Control,
    /// `ToBits`/`Half` of a lane-varying mask.
    MaskAsData,
    /// `Any`/`Count`/`FindLsb` of a lane-varying mask.
    Reduction,
    Mbcnt,
    ReadFirstLane,
    ReadLane,
    WriteLane,
    /// `ds_bpermute`/`ds_permute`.
    Permute,
    /// DPP rows, `ds_swizzle`, `v_permlane(x)16` beyond the stage's lane grouping.
    Shuffle,
    /// Any other lane-crossing value.
    Data,
    /// Memory accessed by lanes whose guest order the split loses.
    Alias,
    /// A wave-level effect the route would duplicate.
    Workgroup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    Value(ValueId),
    Branch(BlockId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Obstacle {
    pub site: Site,
    pub kind: Cross,
}

#[derive(Debug)]
pub struct Dependence {
    pub mode: Mode,
    pub reach: Vec<Reach>,
    /// Differs between lanes of one guest wave (duplicated per `LanePairs` half).
    pub varying: Vec<bool>,
    /// Transitively read by a side effect or a branch.
    pub observed: Vec<bool>,
    pub obstacles: Vec<Obstacle>,
    /// Pure `EXEC`-skip `Mask(Any)` branches proven safe for per-half subgroup evaluation without workgroup barriers.
    pub pure_skip_anys: Vec<ValueId>,
    /// Whether the analyzed module writes buffer memory.
    pub(in crate::v2) writes: BufferWrites,
}

pub(in crate::v2) fn compute(stage: HwStage) -> bool {
    matches!(stage, HwStage::Cs | HwStage::Ms)
}

/// A compute Wave64 guest whose whole workgroup fits in lanes `0..32`: one guest wave whose high half never launches.
pub(in crate::v2) fn low_half_only(m: &Module) -> bool {
    m.guest == Width::W64
        && compute(m.stage)
        && m.workgroup_size
            .and_then(|d| d.into_iter().try_fold(1u32, u32::checked_mul))
            .is_some_and(|n| n > 0 && n <= 32)
}

/// Data operands of an access, excluding its effect token and lane mask.
pub(in crate::v2) fn addressing(a: &MemAccess) -> Vec<ValueId> {
    let mut out = address_operands(a);
    out.extend(a.data.as_slice());
    out.extend(a.guard);
    out
}

pub(in crate::v2) fn for_each_addressing(a: &MemAccess, mut visit: impl FnMut(ValueId)) {
    if let Some(v) = a.descriptor {
        visit(v);
    }
    if let Some(v) = a.sampler {
        visit(v);
    }
    match &a.address {
        Address::None => {}
        Address::Offset { index, offset, soffset, .. } => {
            for v in [index, offset, soffset].into_iter().flatten() {
                visit(*v);
            }
        }
        Address::BufferSlot { slot, byte } => {
            visit(*slot);
            visit(*byte);
        }
        Address::Pointer { address, offset, .. } => {
            visit(*address);
            if let Some(o) = offset {
                visit(*o);
            }
        }
        Address::Lds { address, .. } => visit(*address),
        Address::Image { coords, offset, bias, compare, lod, gradients } => {
            for &v in coords {
                visit(v);
            }
            for v in [offset, bias, compare, lod].into_iter().flatten() {
                visit(*v);
            }
            for &v in gradients {
                visit(v);
            }
        }
        Address::Ray(parts) => {
            for &v in parts {
                visit(v);
            }
        }
    }
    for &v in a.data.as_slice() {
        visit(v);
    }
    if let Some(g) = a.guard {
        visit(g);
    }
}

/// Operands that select where an access goes: descriptor, sampler and address, never the data or guard.
pub(in crate::v2) fn address_operands(a: &MemAccess) -> Vec<ValueId> {
    let mut out: Vec<ValueId> = a.descriptor.into_iter().chain(a.sampler).collect();
    match &a.address {
        Address::None => {}
        Address::Offset {
            index,
            offset,
            soffset,
            ..
        } => out.extend([index, offset, soffset].into_iter().flatten()),
        Address::BufferSlot { slot, byte } => out.extend([*slot, *byte]),
        Address::Pointer {
            address, offset, ..
        } => out.extend(std::iter::once(*address).chain(*offset)),
        Address::Lds { address, .. } => out.push(*address),
        Address::Image {
            coords,
            offset,
            bias,
            compare,
            lod,
            gradients,
        } => {
            out.extend(coords);
            out.extend([offset, bias, compare, lod].into_iter().flatten());
            out.extend(gradients);
        }
        Address::Ray(parts) => out.extend(parts),
    }
    out
}

fn append_data_operands(op: &Op, out: &mut Reached) {
    match op {
        Op::Mem(a) => for_each_addressing(a, |v| out.push(v)),
        Op::Io(io) => match &io.op {
            IoOp::Export { data, .. } => out.extend(data.iter().copied()),
            IoOp::Kill { condition } => out.extend(*condition),
            IoOp::GsAllocReq {
                vertices,
                primitives,
            } => out.extend([*vertices, *primitives]),
            _ => {}
        },
        _ => op.for_each_operand(|v| out.push(v)),
    }
}

impl Dependence {
    pub fn analyze(m: &Module, mode: Mode) -> Self {
        Self::analyze_with(m, mode, &FxSet::default())
    }

    /// `exchanged` origins are made pair-agreed by a scratch exchange (`SplitExchange`).
    pub(in crate::v2) fn analyze_with(m: &Module, mode: Mode, exchanged: &FxSet<ValueId>) -> Self {
        let n = m.values.len();
        let mut swapped = vec![false; n];
        for x in exchanged {
            if let Some(s) = swapped.get_mut(x.index()) {
                *s = true;
            }
        }
        let observed = observed(m);
        let writes = BufferWrites::default();
        let kills = Demotions::new(m);
        let first = first_active_reads_with(m, mode, &kills);
        let candidates = pure_exec_skip_candidates(m, mode, &swapped, &observed);
        let mut pure_skip = vec![false; n];
        for &(any_id, _) in &candidates {
            pure_skip[any_id.index()] = true;
        }
        let mut facts = (!candidates.is_empty()).then(|| VisitFacts::new(m));
        let mut dep_edges: Vec<(u32, u32)> = Vec::with_capacity(n * 2);
        for (i, v) in m.values.iter().enumerate() {
            v.op.for_each_operand(|u| {
                if u.index() < n {
                    dep_edges.push((u.0, i as u32));
                }
            });
            if let Some(g) = v.guard
                && g.0.index() < n
            {
                dep_edges.push((g.0.0, i as u32));
            }
        }
        let mut users_off = vec![0u32; n + 1];
        for &(u, _) in &dep_edges {
            users_off[u as usize + 1] += 1;
        }
        for i in 0..n {
            users_off[i + 1] += users_off[i];
        }
        let mut write_pos = users_off[..n].to_vec();
        let mut users_val = vec![0u32; dep_edges.len()];
        for &(u, w) in &dep_edges {
            let slot = &mut write_pos[u as usize];
            users_val[*slot as usize] = w;
            *slot += 1;
        }
        let mut varying = vec![false; n];
        let mut work: Vec<usize> = Vec::new();
        for i in 0..n {
            if own_varying(m, mode, &varying, &writes, ValueId(i as u32)) {
                varying[i] = true;
                work.push(i);
            }
        }
        while let Some(u) = work.pop() {
            let start = users_off[u] as usize;
            let end = users_off[u + 1] as usize;
            for &w in &users_val[start..end] {
                let wi = w as usize;
                if !varying[wi] && own_varying(m, mode, &varying, &writes, ValueId(w)) {
                    varying[wi] = true;
                    work.push(wi);
                }
            }
        }
        let is_host_wave = host_wave(m, mode);
        let mut read_info: FxMap<usize, HostReadKind> = FxMap::default();
        let mut pinned_read_ids: Vec<(usize, PinnedRead)> = Vec::new();
        let mut is_pinned: Vec<bool> = Vec::new();
        if is_host_wave {
            for (i, v) in m.values.iter().enumerate() {
                if swapped[i] || first[i] || !matches!(v.op, Op::Lane(LaneOp::Read, _)) {
                    continue;
                }
                let id = ValueId(i as u32);
                if unlaunched_read(m, id).is_some() {
                    read_info.insert(i, HostReadKind::Unlaunched);
                } else if let Some(p) = pinned_read(m, id) {
                    let covered = covered_read_with(m, id, p, &kills);
                    read_info.insert(i, HostReadKind::Pinned { pin: p, covered });
                    pinned_read_ids.push((i, p));
                    if is_pinned.is_empty() {
                        is_pinned.resize(n, false);
                    }
                    is_pinned[i] = true;
                }
            }
        }
        let eval_non_pinned = |i: usize, reach: &[Reach], pure_skip: &[bool]| -> Reach {
            if swapped[i] {
                let one_word = match &m.values[i].op {
                    Op::Lane(LaneOp::Read, _) => !varying[i],
                    op => wave_scalar(op),
                };
                return if one_word { Reach::Uniform } else { Reach::Lane };
            }
            own_reach_cached(m, mode, reach, &first, pure_skip, &read_info, &writes, None, ValueId(i as u32))
        };
        let mut reach = vec![Reach::Uniform; n];
        work.clear();
        for i in 0..n {
            if !is_pinned.is_empty() && is_pinned[i] {
                continue;
            }
            let r = eval_non_pinned(i, &reach, &pure_skip).max(reach[i]);
            if r != reach[i] {
                reach[i] = r;
                work.push(i);
            }
        }
        let drain = |reach: &mut [Reach], pure_skip: &[bool], work: &mut Vec<usize>| {
            loop {
                while let Some(u) = work.pop() {
                    let start = users_off[u] as usize;
                    let end = users_off[u + 1] as usize;
                    for &w in &users_val[start..end] {
                        let wi = w as usize;
                        if !is_pinned.is_empty() && is_pinned[wi] {
                            continue;
                        }
                        let r = eval_non_pinned(wi, reach, pure_skip).max(reach[wi]);
                        if r != reach[wi] {
                            reach[wi] = r;
                            work.push(wi);
                        }
                    }
                }
                if pinned_read_ids.is_empty() {
                    break;
                }
                let snapshot = reach.to_vec();
                let mut halves = HalfClasses::new(m, &snapshot, &writes);
                let mut any_changed = false;
                for &(i, _) in &pinned_read_ids {
                    let r = own_reach_cached(m, mode, reach, &first, pure_skip, &read_info, &writes, Some(&mut halves), ValueId(i as u32))
                        .max(reach[i]);
                    if r != reach[i] {
                        reach[i] = r;
                        work.push(i);
                        any_changed = true;
                    }
                }
                if !any_changed {
                    break;
                }
            }
        };
        drain(&mut reach, &pure_skip, &mut work);
        let mut cached_hazard_pairs: Option<Vec<(ValueId, ValueId)>> = None;
        if let Some(facts) = facts.as_mut() {
            let limit = Self::limit(m, mode);
            let mut bad_blocks = vec![false; m.blocks.len()];
            loop {
                bad_blocks.fill(false);
                let pairs = hazard_pairs_in(facts, &observed, &reach, Some(&varying));
                for &(a, b) in &pairs {
                    if a == b {
                        if let Some(blk) = facts.block_of(a) {
                            bad_blocks[blk] = true;
                        }
                    } else {
                        for (first, then) in [(a, b), (b, a)] {
                            if facts.can_follow(first, then)
                                && let Some(blk) = facts.block_of(then)
                            {
                                bad_blocks[blk] = true;
                            }
                        }
                    }
                }
                let mut dropped = false;
                for (any_id, taken) in &candidates {
                    if !pure_skip[any_id.index()] {
                        continue;
                    }
                    let unsafe_taken = taken.iter().any(|&blk| {
                        bad_blocks[blk]
                            || m.blocks[blk].instructions.iter().any(|&v| {
                                swapped[v.index()]
                                    || (observed[v.index()] && reach[v.index()] > limit && !pure_skip[v.index()])
                            })
                    });
                    if unsafe_taken {
                        pure_skip[any_id.index()] = false;
                        dropped = true;
                        let i = any_id.index();
                        let r = eval_non_pinned(i, &reach, &pure_skip).max(reach[i]);
                        if r != reach[i] {
                            reach[i] = r;
                            work.push(i);
                        }
                    }
                }
                if !dropped {
                    cached_hazard_pairs = Some(pairs);
                    break;
                }
                if !work.is_empty() {
                    drain(&mut reach, &pure_skip, &mut work);
                }
            }
        }
        let pure_skip_anys = candidates
            .into_iter()
            .filter_map(|(id, _)| pure_skip[id.index()].then_some(id))
            .collect();
        let mut dep = Self {
            mode,
            reach,
            varying,
            observed,
            obstacles: Vec::new(),
            pure_skip_anys,
            writes,
        };
        dep.collect(m, &swapped, &first, &pure_skip, &kills, cached_hazard_pairs);
        dep
    }

    /// Wide values that cross lanes themselves: still wide with every operand capped at `limit`, so a loop that feeds a cross-lane read back into its own source still names it.
    fn origins(&self, m: &Module, exchanged: &[bool], first: &[bool], pure_skip: &[bool], kills: &Demotions) -> Vec<bool> {
        let limit = Self::limit(m, self.mode);
        if !(0..m.values.len()).any(|i| self.observed[i] && self.reach[i] > limit && !exchanged[i]) {
            return vec![false; m.values.len()];
        }
        let capped: Vec<Reach> = self.reach.iter().map(|&r| r.min(limit)).collect();
        let snapshot = if host_wave(m, self.mode) { self.reach.clone() } else { Vec::new() };
        let mut halves = HalfClasses::new(m, &snapshot, &self.writes);
        (0..m.values.len())
            .map(|i| {
                let id = ValueId(i as u32);
                self.observed[i]
                    && self.reach[i] > limit
                    && !exchanged[i]
                    && own_reach(m, self.mode, &capped, first, pure_skip, kills, &mut halves, id) > limit
            })
            .collect()
    }

    /// Widest lane grouping the route reproduces: a graphics Wave64 half is its own 32-lane wave (quads, helpers included, never straddle it).
    pub fn limit(m: &Module, mode: Mode) -> Reach {
        match (compute(m.stage), mode) {
            (false, Mode::Halves) if m.guest == Width::W64 => Reach::Half,
            (false, _) => Reach::Quad,
            (true, Mode::Halves) => Reach::Half,
            (true, Mode::Agnostic) => Reach::Row,
        }
    }

    /// Graphics-halves `ReadLane`s that collapse to their source's value in the lanes the index names, with no collective.
    pub(in crate::v2) fn pinned_reads(&self, m: &Module) -> PinnedReads {
        let mut h = HalfClasses::new(m, &self.reach, &self.writes);
        let settled = (0..m.values.len()).map(|i| h.settled(ValueId(i as u32))).collect();
        let mut out = PinnedReads { settled, ..PinnedReads::default() };
        if self.mode != Mode::Halves {
            return out;
        }
        for id in (0..m.values.len()).map(|i| ValueId(i as u32)) {
            if let Some(k) = unlaunched_read(m, id) {
                out.constants.insert(id, k);
            } else if let Some(p) = pinned_read(m, id).filter(|p| pinned(&mut h, *p) == Reach::Uniform) {
                out.reads.insert(id, p);
            }
        }
        out
    }

    pub fn independent(&self) -> bool {
        self.obstacles.is_empty()
    }

    fn collect(
        &mut self,
        m: &Module,
        exchanged: &[bool],
        first: &[bool],
        pure_skip: &[bool],
        kills: &Demotions,
        cached_hazard_pairs: Option<Vec<(ValueId, ValueId)>>,
    ) {
        let origins = self.origins(m, exchanged, first, pure_skip, kills);
        let mut found = FxSet::default();
        let mut push = |site, kind| {
            let o = Obstacle { site, kind };
            if found.insert(o) {
                self.obstacles.push(o);
            }
        };
        for (i, v) in m.values.iter().enumerate() {
            if !self.observed[i] {
                continue;
            }
            let id = ValueId(i as u32);
            if origins[i] {
                push(Site::Value(id), cross_kind(&v.op));
            }
            if let Op::Io(io) = &v.op
                && matches!(io.op, IoOp::GsAllocReq { .. })
            {
                push(Site::Value(id), Cross::Workgroup)
            }
        }
        for (b, block) in m.blocks.iter().enumerate() {
            let condition = match block.terminator {
                Terminator::If { condition, .. } => condition,
                Terminator::Switch { selector, .. } => selector,
                _ => continue,
            };
            if self.reach[condition.index()] > Reach::Uniform {
                push(Site::Branch(BlockId(b)), Cross::Control);
            }
        }
        let one_subgroup = self.mode == Mode::Halves && low_half_only(m);
        if (self.mode == Mode::Halves || m.guest == Width::W64) && !one_subgroup {
            let waves_unordered = self.mode == Mode::Halves && packed_items(m);
            let sites = match cached_hazard_pairs {
                Some(pairs) => filter_hazards(m, pairs, waves_unordered),
                None => hazards_with(m, &self.observed, &self.reach, Some(&self.varying), waves_unordered),
            };
            for site in sites {
                push(Site::Value(site), Cross::Alias);
            }
        }
    }
}

/// A lane-crossing result that is the same for every lane of the guest wave, whatever goes into it; a lane read is so only if its lane is.
pub(in crate::v2) fn wave_scalar(op: &Op) -> bool {
    matches!(
        op,
        Op::Mask(
            MaskOp::Any | MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::Half { .. },
            _
        ) | Op::Lane(LaneOp::ReadFirst, _)
    )
}

pub(super) fn lane_bit_mask_of(op: &Op) -> Option<ValueId> {
    match op {
        Op::Mask(MaskOp::LaneBit, a) => match *a.as_slice() {
            [mask] => Some(mask),
            _ => None,
        },
        Op::Host(HostOp::LaneBit { mask, half: 0 }) => Some(*mask),
        _ => None,
    }
}

fn cross_kind(op: &Op) -> Cross {
    match op {
        Op::Mask(MaskOp::ToBits | MaskOp::Half { .. }, _) => Cross::MaskAsData,
        Op::Mask(MaskOp::Any | MaskOp::Count | MaskOp::FindLsb, _) => Cross::Reduction,
        Op::Mask(MaskOp::Mbcnt { .. }, _) => Cross::Mbcnt,
        Op::Lane(LaneOp::ReadFirst, _) => Cross::ReadFirstLane,
        Op::Lane(LaneOp::Read, _) => Cross::ReadLane,
        Op::Lane(LaneOp::Write, _) => Cross::WriteLane,
        Op::Lane(LaneOp::Bpermute | LaneOp::Permute, _) => Cross::Permute,
        Op::Lane(..) | Op::Mask(MaskOp::Wqm, _) => Cross::Shuffle,
        _ => Cross::Data,
    }
}

/// Graphics-halves `ReadLane`s whose lane is the first of a subset of the reader's block EXEC, which no kill can have demoted before the read.
#[cfg(test)]
fn first_active_reads(m: &Module, mode: Mode) -> Vec<bool> {
    first_active_reads_with(m, mode, &Demotions::new(m))
}

fn first_active_reads_with(m: &Module, mode: Mode, kills: &Demotions) -> Vec<bool> {
    let mut out = vec![false; m.values.len()];
    if mode != Mode::Halves || compute(m.stage) || m.guest != Width::W64 {
        return out;
    }
    for block in &m.blocks {
        for &id in &block.instructions {
            if let Some(Op::Lane(LaneOp::Read, a)) = m.values.get(id.index()).map(|v| &v.op)
                && let [_, index] = a.as_slice()
            {
                out[id.index()] = first_active_index(m, block.exec.0, *index) && !kills.before(id);
            }
        }
    }
    out
}

/// `FindLsb(exec)` or `Any(exec) ? FindLsb(exec) : c` of the reader's own block EXEC: never empty where it runs, so no unproven fallback lane.
fn first_active_index(m: &Module, exec: ValueId, index: ValueId) -> bool {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let of_exec = |x: ValueId, mop: MaskOp| matches!(op(x), Some(Op::Mask(o, a)) if *o == mop && a.as_slice() == [exec]);
    match op(index) {
        Some(Op::Select { condition, yes, .. }) => of_exec(*yes, MaskOp::FindLsb) && of_exec(*condition, MaskOp::Any),
        _ => of_exec(index, MaskOp::FindLsb),
    }
}
