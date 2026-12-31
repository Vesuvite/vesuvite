use super::super::cfg::{BlockId, Terminator};
use super::super::contracts::{Phase, TargetCaps, V2Error, WaveModel, refuse};
use super::super::driver::Observer;
use super::super::host::{BlockImage, BlockRemap, HostModule, HostRemap, PostRemap};
use super::super::ir::{ExecMask, FxMap, FxSet, HostOp, MemSpace, Module, Op, ValueId};
use super::super::opt::post::{self, PostCtx};
use super::super::pass::PassRunner;
use super::super::schedule::WaveSchedule;
use super::super::wave::barriers::{BarrierPlan, Uniformity, Visit, schedule_order};
use super::super::wave::dependence::{LaneSet, PinnedRead};
use super::super::wave::exchange::{
    ExchangePlan, ExchangeSite, broadcast_bytes, mesh_alloc_frame_bytes,
};
use super::super::wave::guards::Witness;
use super::super::wave::{RoutePlan, lower, threads};
use super::{BarrierTrace, Execution, Remap, require};
use crate::HwStage;

/// Where a backward liveness walk starts; every walk also roots each branch condition and switch selector of its blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct Roots {
    /// Only blocks reachable from the entry, else every block.
    pub reachable: bool,
    /// Each block's exec mask and each edge's exec mask are observed.
    pub execs: bool,
    pub effects: Effects,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum Effects {
    /// Every `Mem`/`Io` placed in a root block, loads included.
    Placed,
    /// Every volatile value of the module, placed or not.
    Volatile,
}

impl Roots {
    /// What the entry can observe: reachable effects and branch conditions.
    pub(in crate::v2) const ENTRY: Self = Self { reachable: true, execs: false, effects: Effects::Placed };

    pub(in crate::v2) fn of(self, m: &Module) -> Vec<ValueId> {
        let mut out = Vec::new();
        if self.effects == Effects::Volatile {
            out.extend((0..m.values.len()).map(|i| ValueId(i as u32)).filter(|v| m.values[v.index()].op.traits().volatile));
        }
        let mut visit_block = |b: usize| {
            let block = &m.blocks[b];
            if self.execs {
                out.push(block.exec.0);
                out.extend(block.terminator.edges().map(|e| e.exec.0));
            }
            match block.terminator {
                Terminator::If { condition, .. } => out.push(condition),
                Terminator::Switch { selector, .. } => out.push(selector),
                _ => {}
            }
            if self.effects == Effects::Placed {
                out.extend(block.instructions.iter().copied().filter(|id| {
                    matches!(
                        m.values[id.index()].op,
                        Op::Mem(_)
                            | Op::Io(_)
                            | Op::Host(
                                HostOp::WorkgroupBarrier { .. }
                                    | HostOp::LeaderBroadcastStore { .. }
                                    | HostOp::LoopReport { .. }
                            )
                    )
                }));
            }
        };
        if self.reachable {
            for b in schedule_order(m) {
                visit_block(b);
            }
        } else {
            for b in 0..m.blocks.len() {
                visit_block(b);
            }
        }
        out
    }
}

/// The nodes a backward liveness walk has reached, and those whose reads it has yet to follow.
pub(in crate::v2) struct Reached {
    live: Vec<bool>,
    work: Vec<ValueId>,
}

impl Reached {
    #[inline]
    pub(in crate::v2) fn push(&mut self, v: ValueId) {
        if let Some(live) = self.live.get_mut(v.index())
            && !std::mem::replace(live, true)
        {
            self.work.push(v);
        }
    }

    #[inline]
    pub(in crate::v2) fn extend(&mut self, values: impl IntoIterator<Item = ValueId>) {
        values.into_iter().for_each(|v| self.push(v));
    }
}

/// The one backward-liveness closure: every node of `0..nodes` reachable from `roots` through `reads`, which pushes
/// what node `v` reads. Ids past `nodes` are ignored, so a walk may index side nodes after the module's values.
pub(in crate::v2) fn live_values(
    nodes: usize,
    roots: impl IntoIterator<Item = ValueId>,
    mut reads: impl FnMut(ValueId, &mut Reached),
) -> Vec<bool> {
    let mut reached = Reached { live: vec![false; nodes], work: Vec::new() };
    reached.extend(roots);
    while let Some(v) = reached.work.pop() {
        reads(v, &mut reached);
    }
    reached.live
}

/// The default edge set: every operand and the guard.
pub(in crate::v2) fn operands_and_guard(m: &Module, v: ValueId, out: &mut Reached) {
    m.values[v.index()].for_each_input(|x| out.push(x));
}

/// The exec mask of the block placing each value; lane ops read it implicitly without naming it as an operand.
pub(in crate::v2) fn block_execs(m: &Module) -> Vec<Option<ValueId>> {
    let mut out = vec![None; m.values.len()];
    for b in &m.blocks {
        for &id in &b.instructions {
            if let Some(slot) = out.get_mut(id.index()) {
                *slot = Some(b.exec.0);
            }
        }
    }
    out
}

/// Values the entry can observe, closed over their operands and guards.
pub(super) fn live(m: &Module) -> Vec<bool> {
    live_values(m.values.len(), Roots::ENTRY.of(m), |v, out| operands_and_guard(m, v, out))
}

/// A launch whose `DerivativeGroupLinearKHR` groups of four invocations are all complete.
pub(super) fn linear_quads_complete(dims: Option<[u32; 3]>) -> bool {
    dims.and_then(|d| d.iter().try_fold(1u32, |n, &x| n.checked_mul(x))).is_some_and(|n| n > 0 && n % 4 == 0)
}

/// Pixel quads need quad control; compute quads are LocalInvocationIndex groups of four, the guest hardware's linear layout.
pub(in crate::v2) fn quad_mode_supported(
    m: &Module,
    target: &TargetCaps,
    model: WaveModel,
    physical: Option<[u32; 3]>,
) -> bool {
    match m.stage {
        HwStage::Ps => target.profile.quad_control(),
        HwStage::Cs => {
            // LanePairs and SplitExchange map physical 4j..4j+3 onto an aligned linear guest quad, so logical quads must be whole too.
            let physical_ok = match model {
                WaveModel::LanePairs => true,
                WaveModel::SplitExchange => {
                    physical == m.workgroup_size
                        || m.workgroup_size
                            .and_then(|d| d.iter().try_fold(1u32, |n, &x| n.checked_mul(x)))
                            .is_some_and(|n| physical == Some([n, 1, 1]))
                }
                WaveModel::Native(_)
                | WaveModel::WidthIndependent
                | WaveModel::IndependentHalves
                | WaveModel::LowHalfLaunched => physical == m.workgroup_size,
                WaveModel::Threads => false,
            };
            target.compute_derivative_group_linear
                && physical_ok
                && linear_quads_complete(m.workgroup_size)
                && linear_quads_complete(physical)
        }
        _ => false,
    }
}

/// F541: `opt::post` runs between lowering and sealing; nothing the route proved about the pre-opt ids survives un-keyed.
pub(super) struct Post<'a> {
    pub(super) stage_shared_bytes: u32,
    pub(super) uniformity: &'a Uniformity,
    pub(super) guest_values: usize,
    /// `!V2Options::disable_opt`: without it `opt::post` is skipped, never `HostModule::verify` or the fresh schedule.
    pub(super) optimize: bool,
    pub(super) options: &'a super::super::contracts::V2Options,
}

impl Post<'_> {
    /// Runs `opt::post` (always executing `Required` passes), re-keys `execution` and `route`, and schedules the final host module.
    pub(super) fn seal_observed<O: Observer>(
        &self,
        host: &mut HostModule,
        execution: &mut Execution,
        route: &mut RoutePlan,
        shader_hash: u64,
        obs: &mut O,
    ) -> Result<WaveSchedule, V2Error> {
        let ctx = PostCtx::new(execution, route, self.stage_shared_bytes, self.uniformity, self.guest_values)
            .with_options(self.options)
            .for_program(shader_hash);
        let mut runner = PassRunner::new(obs, shader_hash, host.module.stage);
        let remap = post::run_observed(host, &ctx, &mut runner, self.optimize)?;
        require(host.mem_meta.sealed, "post seal_mem_meta required")?;
        require(host.lowering_meta.desc_lowered, "post lower_desc required")?;
        require(host.lowering_meta.fp.canonicalized, "post fp canonicalization required")?;
        require(host.lowering_meta.predicates_lowered, "post lower_predicates required")?;
        require(host.lowering_meta.loop_caps_lowered, "post loop_caps required")?;
        require(host.lowering_meta.single_owner_values, "host single-owner lowering required")?;
        execution.barriers = rekey_barriers(&execution.barriers, &remap.values)?;
        rekey_route_host(route, &remap, !host.half_origin.is_empty())?;
        lower::wave_ops::lower_post_seal_reductions(host)?;
        propagate_settled(&host.module, &mut route.pinned.settled);
        let super::lane_seal::SealOutcome { changed: _changed, has_live_refusal } =
            super::lane_seal::seal_lane_ops(host, route)?;
        require(host.lowering_meta.lanes_sealed, "post lane sealing required")?;
        lower::wave_ops::lower_post_seal_vote_any(host)?;
        if has_live_refusal {
            host.module.verify()?;
            host.verify_host_only()?;
        } else {
            host.verify()?;
        }
        if execution.model == WaveModel::Threads {
            let agree = host.model == WaveModel::Threads && route.model == WaveModel::Threads && execution.remap == Remap::Identity
                && route.remap == Remap::Identity && execution.pinned == route.pin && execution.physical == host.module.workgroup_size;
            require(agree, "thread route, pin and remap disagree")?;
            let mut known = vec![false; host.module.values.len()];
            for (guest, _) in self.uniformity.value.iter().enumerate().filter(|&(_, &uniform)| uniform) {
                if let Some(now) = remap.values.get(ValueId(guest as u32)) {
                    known[now.index()] = true;
                }
            }
            threads::certify(&host.module, &BarrierPlan::certify_visits(&host.module, &route.barriers, &known)?)?;
        }
        route.native_lds.verify_placed(&host.module)?;
        require(route.barriers.trace() == execution.barriers, "barrier order or participation")?;
        seal_exchange(host, execution, route, self.stage_shared_bytes)?;
        Ok(WaveSchedule::lower_host(host, &route.barriers, route.pairs.as_ref()))
    }
}

/// Resizes the exchange under the host cap and enforces the stage shared-memory budget across every wave route.
pub(in crate::v2) fn seal_exchange(
    host: &mut HostModule,
    execution: &mut Execution,
    route: &mut RoutePlan,
    stage_shared_bytes: u32,
) -> Result<(), V2Error> {
    let bar_bcast = broadcast_bytes(&host.module, &route.barriers)
        .ok_or_else(|| refuse(Phase::Wave, "broadcast slot without a width"))?;
    let host_bcast = lowered_broadcast_bytes(&host.module)
        .ok_or_else(|| refuse(Phase::Wave, "broadcast slot without a width"))?;
    let bcast = bar_bcast.max(host_bcast);
    let mesh_frame = mesh_alloc_frame_bytes(&host.module);
    let Some(x) = route.exchange.as_mut() else {
        let has_lds = host.module.values.iter().any(|v| {
            matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Lds)
        });
        let guest_lds = if has_lds { host.module.lds_bytes } else { 0 };
        if guest_lds > 0 || bcast > 0 || mesh_frame > 0 {
            let fits = guest_lds
                .checked_add(bcast)
                .and_then(|e| e.checked_add(mesh_frame))
                .is_some_and(|e| e <= stage_shared_bytes);
            require(fits, "workgroup shared memory exceeds limit")?;
        }
        return Ok(());
    };
    let Remap::SplitScratch { bytes: certified } = execution.remap else {
        return Err(refuse(Phase::Wave, "exchange scratch mismatch"));
    };
    let cap = host.scratch.map_or(certified, |b| b.cap);
    resize_exchange(x, &host.module, Remap::SplitScratch { bytes: cap }, stage_shared_bytes)?;
    let fits = x
        .base
        .checked_add(x.bytes)
        .and_then(|e| e.checked_add(x.vote_bytes))
        .and_then(|e| e.checked_add(bcast))
        .and_then(|e| e.checked_add(mesh_frame))
        .is_some_and(|e| e <= stage_shared_bytes);
    require(fits, "exchange scratch exceeds shared memory")?;
    execution.remap = Remap::SplitScratch { bytes: x.bytes };
    route.remap = execution.remap;
    if let Some(b) = host.scratch.as_mut() {
        b.cap = x.bytes;
    }
    Ok(())
}

fn lowered_broadcast_bytes(m: &Module) -> Option<u32> {
    let mut slots: FxMap<u32, u32> = FxMap::default();
    for v in &m.values {
        if let Op::Host(HostOp::LeaderBroadcastStore { slot, value, .. }) = v.op {
            let bytes = u32::from(m.values.get(value.index())?.ty.dwords()?).checked_mul(4)?;
            let entry = slots.entry(slot).or_insert(0);
            *entry = (*entry).max(bytes);
        }
    }
    slots.into_values().try_fold(0u32, u32::checked_add)
}

/// F3: each certified barrier keeps exactly one image; a dropped, replaced or merged barrier refuses.
pub(in crate::v2) fn rekey_barriers(trace: &BarrierTrace, remap: &PostRemap) -> Result<BarrierTrace, V2Error> {
    let mut seen = FxSet::default();
    let mut out = Vec::with_capacity(trace.0.len());
    for &b in &trace.0 {
        let n = remap.kept(b).filter(|&n| seen.insert(n));
        out.push(n.ok_or_else(|| refuse(Phase::Wave, "barrier order or participation"))?);
    }
    Ok(BarrierTrace(out))
}

pub(in crate::v2) fn rekey_route_host(
    route: &mut RoutePlan,
    remap: &HostRemap,
    guest_keyed_pairs: bool,
) -> Result<(), V2Error> {
    rekey_route(route, &remap.values, guest_keyed_pairs)?;
    rekey_route_blocks(route, &remap.blocks)
}

pub(in crate::v2) fn rekey_route_blocks(route: &mut RoutePlan, blocks: &BlockRemap) -> Result<(), V2Error> {
    if blocks.is_identity() {
        return Ok(());
    }
    let remap_visit = |v: Visit| -> Result<Visit, V2Error> {
        match v {
            Visit::Once => Ok(Visit::Once),
            Visit::Loop { header, trip } => {
                let header = blocks
                    .loop_header(header)
                    .ok_or_else(|| refuse(Phase::Wave, "block remap dropped a loop header"))?;
                Ok(Visit::Loop { header, trip })
            }
        }
    };
    for (_, visit) in &mut route.barriers.visits {
        *visit = remap_visit(*visit)?;
    }
    if let Some(x) = route.exchange.as_mut() {
        for site in &mut x.sites {
            site.block = blocks
                .entry(site.block)
                .ok_or_else(|| refuse(Phase::Wave, "block remap dropped an exchange site block"))?;
            site.visit = remap_visit(site.visit)?;
        }
        let rv_entry = |b: BlockId| {
            blocks.entry(b).ok_or_else(|| refuse(Phase::Wave, "block remap dropped a rendezvous block"))
        };
        let rv_exit = |b: BlockId| {
            blocks.exit(b).ok_or_else(|| refuse(Phase::Wave, "block remap dropped a rendezvous block"))
        };
        let rv_header = |b: BlockId| {
            blocks.loop_header(b).ok_or_else(|| refuse(Phase::Wave, "block remap dropped a loop header"))
        };
        let expand = |list: &mut Vec<BlockId>| -> Result<(), V2Error> {
            let mut out = Vec::with_capacity(list.len());
            for &b in list.iter() {
                match blocks.image(b) {
                    BlockImage::Kept(n) => out.push(n),
                    BlockImage::Split { entry: e, exit: x } => {
                        out.push(e);
                        if x != e {
                            out.push(x);
                        }
                    }
                    BlockImage::Dropped => {
                        return Err(refuse(Phase::Wave, "block remap dropped a rendezvous block"));
                    }
                }
            }
            *list = out;
            Ok(())
        };
        for r in &mut x.rendezvous {
            r.header = rv_exit(r.header)?;
            r.yes_entry = rv_entry(r.yes_entry)?;
            r.no_entry = rv_entry(r.no_entry)?;
            r.merge = rv_entry(r.merge)?;
            expand(&mut r.yes_blocks)?;
            expand(&mut r.no_blocks)?;
        }
        for rl in &mut x.rendezvous_loops {
            rl.header = rv_header(rl.header)?;
            rl.continuing = rv_exit(rl.continuing)?;
            rl.merge = rv_entry(rl.merge)?;
            expand(&mut rl.blocks)?;
            for (brk, tgt) in &mut rl.breaks {
                *brk = rv_exit(*brk)?;
                *tgt = rv_entry(*tgt)?;
            }
            for (hdr, merge) in &mut rl.merge_overrides {
                *hdr = rv_exit(*hdr)?;
                *merge = rv_entry(*merge)?;
            }
        }
    }
    route.dead.retain_mut(|w| {
        let edge = match w {
            Witness::Constant { edge, .. }
            | Witness::EmptyAny { edge, .. }
            | Witness::DeadAccess { edge, .. } => edge,
        };
        match blocks.edge(*edge) {
            Some(mapped) => {
                *edge = mapped;
                true
            }
            None => false,
        }
    });
    Ok(())
}

/// Re-keys every host-keyed `RoutePlan` table; `pairs` stays guest-keyed under lowered pairs (read via `HalfOrigin.guest`).
pub(in crate::v2) fn rekey_route(route: &mut RoutePlan, remap: &PostRemap, guest_keyed_pairs: bool) -> Result<(), V2Error> {
    if remap.is_identity() {
        return Ok(());
    }
    let lost = || refuse(Phase::Wave, "barrier order or participation");
    let visit = |v: Visit| match v {
        Visit::Once => Some(Visit::Once),
        Visit::Loop { header, trip } => remap.get(trip).map(|trip| Visit::Loop { header, trip }),
    };
    let plan = &mut route.barriers;
    plan.visits = std::mem::take(&mut plan.visits)
        .into_iter()
        .map(|(id, v)| Some((remap.kept(id)?, visit(v)?)))
        .collect::<Option<_>>()
        .ok_or_else(lost)?;
    plan.elided = std::mem::take(&mut plan.elided).into_iter().map(|id| remap.kept(id)).collect::<Option<_>>().ok_or_else(lost)?;
    route.dead.retain_mut(|w| {
        let moved = match w {
            Witness::Constant { condition: v, .. } | Witness::EmptyAny { mask: v, .. } => remap.get(*v).map(|n| *v = n),
            Witness::DeadAccess { phi, .. } => remap.kept(*phi).map(|n| *phi = n),
        };
        moved.is_some()
    });
    route.fp32.sites.retain_mut(|s| remap.kept(s.value).map(|n| s.value = n).is_some());
    route.fp32.software.retain_mut(|v| remap.kept(*v).map(|n| *v = n).is_some());
    let pinned = &mut route.pinned;
    let lanes = |l: LaneSet| match l {
        LaneSet::First(v) => remap.get(v).map(LaneSet::First),
        LaneSet::Bit(v) => remap.get(v).map(LaneSet::Bit),
        LaneSet::At(k) => Some(LaneSet::At(k)),
    };
    let mut reads = FxMap::default();
    for (k, r) in std::mem::take(&mut pinned.reads) {
        let Some(new_k) = remap.kept(k) else {
            continue;
        };
        let (Some(source), Some(lanes)) = (remap.get(r.source), lanes(r.lanes)) else {
            return Err(refuse(Phase::Wave, "pinned read payload dropped"));
        };
        reads.insert(new_k, PinnedRead { source, lanes, ..r });
    }
    pinned.reads = reads;
    pinned.constants = std::mem::take(&mut pinned.constants).into_iter().filter_map(|(k, c)| Some((remap.kept(k)?, c))).collect();
    pinned.settled = rekey_settled(&pinned.settled, remap);
    if let Some(x) = route.exchange.as_mut() {
        let mut sites = Vec::with_capacity(x.sites.len());
        for s in std::mem::take(&mut x.sites) {
            let Some(value) = remap.kept(s.value) else {
                continue;
            };
            let (Some(exec), Some(visit)) = (remap.get(s.exec.0), visit(s.visit)) else {
                return Err(refuse(Phase::Wave, "exchange site payload dropped"));
            };
            sites.push(ExchangeSite { value, exec: ExecMask(exec), visit, ..s });
        }
        sites.sort_by_key(|s| s.value);
        x.sites = sites;
        x.ordered_lds.retain_mut(|v| remap.kept(*v).map(|n| *v = n).is_some());
        x.ordered_lds.sort_unstable();
    }
    route.native_lds.rekey(remap)?;
    if !guest_keyed_pairs && let Some(p) = route.pairs.as_mut() {
        p.shared = rekey_flags(&p.shared, remap);
        for list in [&mut p.ordered, &mut p.coalesced, &mut p.serial, &mut p.stores] {
            list.retain_mut(|v| remap.kept(*v).map(|n| *v = n).is_some());
        }
    }
    Ok(())
}

/// A per-value flag table carried to the surviving values' new ids.
fn rekey_flags(flags: &[bool], remap: &PostRemap) -> Vec<bool> {
    if flags.is_empty() {
        return Vec::new();
    }
    let mut out = vec![false; remap.new_len()];
    for (i, &f) in flags.iter().enumerate() {
        if let Some(n) = remap.kept(ValueId(i as u32)) {
            out[n.index()] = f;
        }
    }
    out
}

fn rekey_settled(flags: &[bool], remap: &PostRemap) -> Vec<bool> {
    if flags.is_empty() {
        return Vec::new();
    }
    let mut out = vec![false; remap.new_len()];
    for (i, &f) in flags.iter().enumerate() {
        if f && let Some(n) = remap.get(ValueId(i as u32)) {
            out[n.index()] = true;
        }
    }
    out
}

fn propagate_settled(m: &Module, settled: &mut Vec<bool>) {
    let has_reduce = m
        .values
        .iter()
        .any(|v| v.guard.is_none() && matches!(v.op, Op::Host(HostOp::SubgroupReduce { .. })));
    if settled.is_empty() && !has_reduce {
        return;
    }
    let n = m.values.len();
    if settled.len() < n {
        settled.resize(n, false);
    }
    if has_reduce {
        for (i, v) in m.values.iter().enumerate() {
            if v.guard.is_none() && matches!(v.op, Op::Host(HostOp::SubgroupReduce { .. })) {
                settled[i] = true;
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (i, v) in m.values.iter().enumerate() {
            if settled[i]
                && v.guard.is_none()
                && let Op::Bitcast(src) = v.op
                && v.ty.bits().is_some()
                && m.values.get(src.index()).is_some_and(|sv| sv.guard.is_none() && sv.ty.bits() == v.ty.bits())
                && !settled[src.index()]
            {
                settled[src.index()] = true;
                changed = true;
            }
        }
    }
    let mut cand = vec![false; n];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut work = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        let pure = v.guard.is_none()
            && matches!(
                &v.op,
                Op::Bits(_)
                    | Op::Bitcast(_)
                    | Op::Select { .. }
                    | Op::Compose(_)
                    | Op::Extract { .. }
                    | Op::Int(..)
                    | Op::Fp(..)
                    | Op::Cvt(..)
                    | Op::Phi(_)
                    | Op::Host(
                        HostOp::Ftz32 { .. }
                            | HostOp::FpSignMod { .. }
                            | HostOp::Clamp01 { .. }
                            | HostOp::FpHelper { .. }
                            | HostOp::Dot2Helper { .. }
                            | HostOp::BoolLogic { .. }
                            | HostOp::BufferLen { .. }
                            | HostOp::PushWord { .. }
                            | HostOp::HostBlockAddress { .. }
                            | HostOp::TableWord { .. }
                            | HostOp::HeapWord { .. }
                    )
            );
        let empty_phi = matches!(&v.op, Op::Phi(arms) if arms.is_empty());
        if settled[i] || (pure && !empty_phi && v.op.operands().all(|op| op.index() < n)) {
            cand[i] = true;
            if !settled[i] {
                v.op.for_each_operand(|op| users[op.index()].push(i));
            }
        } else {
            work.push(i);
        }
    }
    while let Some(bad) = work.pop() {
        for &u in &users[bad] {
            if cand[u] && !settled[u] {
                cand[u] = false;
                work.push(u);
            }
        }
    }
    for (s, c) in settled.iter_mut().zip(cand) {
        *s |= c;
    }
}

/// Scratch sizes recomputed from the surviving `ScratchStore`s: never above the certified `SplitScratch` budget or the stage's shared memory.
pub(in crate::v2) fn resize_exchange(x: &mut ExchangePlan, m: &Module, remap: Remap, stage_shared_bytes: u32) -> Result<(), V2Error> {
    let Remap::SplitScratch { bytes: cap } = remap else {
        return Err(refuse(Phase::Wave, "exchange scratch mismatch"));
    };
    let g = x.geometry;
    let slot_bytes = lower::scratch_slot_bytes(m, g).ok_or_else(|| refuse(Phase::Wave, "exchange scratch overflow"))?;
    let per_wave = g.per_wave_bytes(slot_bytes).ok_or_else(|| refuse(Phase::Wave, "exchange scratch overflow"))?;
    let bytes = g
        .total_scratch_bytes(slot_bytes)
        .filter(|&b| b <= cap)
        .filter(|&b| x.base.checked_add(b).and_then(|e| e.checked_add(x.vote_bytes)).is_some_and(|e| e <= stage_shared_bytes))
        .ok_or_else(|| refuse(Phase::Wave, "exchange scratch exceeds shared memory"))?;
    (x.slot_bytes, x.per_wave, x.bytes) = (slot_bytes, per_wave, bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::contracts::{Convergence, EntryFp32Mode};
    use crate::v2::ir::{HostField, IntOp, PushKey, SysValue, Ty, Width};
    use crate::v2::wave::Fp32Plan;
    use crate::v2::wave::barriers::BarrierPlan;
    use crate::v2::wave::build::{Build, args};
    use crate::v2::wave::dependence::PinnedReads;
    use crate::v2::wave::exchange::{ChunkGeometry, Exchange};

    fn empty_route() -> RoutePlan {
        RoutePlan {
            model: WaveModel::SplitExchange,
            pin: None,
            remap: Remap::Identity,
            physical: None,
            convergence: Convergence::Maximal,
            quad_derivatives: false,
            barriers: BarrierPlan::default(),
            dead: Vec::new(),
            fp32: Fp32Plan { mode: EntryFp32Mode::Unconstrained, sites: Vec::new(), software: Vec::new() },
            pairs: None,
            exchange: None,
            native_lds: Default::default(),
            refused_first: None,
            choice: None,
            zero_init_workgroup_memory: false,
            pinned: PinnedReads::default(), threads: Default::default(),
        }
    }

    fn exchange_plan(sites: Vec<ExchangeSite>) -> ExchangePlan {
        ExchangePlan {
            physical: [64, 1, 1],
            geometry: ChunkGeometry::new(64, 32, 64).unwrap(),
            base: 0,
            slot_bytes: 8,
            bytes: 16,
            per_wave: 16,
            vote_bytes: 0,
            sites,
            rendezvous: Vec::new(),
            rendezvous_loops: Vec::new(),
            ordered_lds: Vec::new(),
            lane_proofs: Vec::new(),
        }
    }

    fn make_site(value: ValueId, exec: ValueId, visit: Visit) -> ExchangeSite {
        ExchangeSite {
            value,
            block: BlockId(0),
            exchange: Exchange::MaskWords,
            exec: ExecMask(exec),
            offset: 0,
            bytes: 8,
            visit,
            trailing: false,
        }
    }

    #[test]
    fn propagate_settled_handles_buffer_len() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let slot_ok = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
        let slot_bad = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let len_ro = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot: slot_ok, ro: true }));
        let len_rw = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot: slot_ok, ro: false }));
        let downstream = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[len_ro, len_rw])));
        let len_unsettled = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot: slot_bad, ro: true }));
        let len_guarded = b.value(0, Ty::U32, Op::Host(HostOp::BufferLen { slot: slot_ok, ro: true }));
        b.m.values[len_guarded.index()].guard = Some(ExecMask(ValueId(0)));
        b.close_effect_phis();
        b.m.verify().unwrap();

        let mut settled = vec![false; b.m.values.len()];
        settled[slot_ok.index()] = true;
        propagate_settled(&b.m, &mut settled);

        assert!(settled[len_ro.index()], "unguarded BufferLen(ro) of settled slot is settled");
        assert!(settled[len_rw.index()], "unguarded BufferLen(rw) of settled slot is settled");
        assert!(settled[downstream.index()], "pure user of settled BufferLen is settled");
        assert!(!settled[len_unsettled.index()], "BufferLen of unsettled slot stays unsettled");
        assert!(!settled[len_guarded.index()], "guarded BufferLen stays unsettled");
    }

    #[test]
    fn reads_of_records_are_settled_and_a_pick_is_if_its_index_is() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let group = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let mut read = |ty, op| b.value(0, ty, Op::Host(op));
        let base = read(Ty::U64, HostOp::HostBlockAddress { field: HostField::ViewHeap });
        let push = read(Ty::U32, HostOp::PushWord { key: PushKey::Root { slot: 1, dword: 0 } });
        let table = read(Ty::U32, HostOp::TableWord { slot: 0, entry: 3, word: 4 });
        let steady = read(Ty::U32, HostOp::HeapWord { base, index: group, word: 4 });
        let varying = read(Ty::U32, HostOp::HeapWord { base, index: lane, word: 4 });
        let guarded = read(Ty::U32, HostOp::TableWord { slot: 0, entry: 3, word: 4 });
        b.m.values[guarded.index()].guard = Some(ExecMask(ValueId(0)));
        b.close_effect_phis();
        b.m.verify().unwrap();

        let mut settled = vec![false; b.m.values.len()];
        settled[group.index()] = true;
        propagate_settled(&b.m, &mut settled);
        for x in [base, push, table, steady] {
            assert!(settled[x.index()], "{:?}", b.m.values[x.index()].op);
        }
        assert!(!settled[varying.index()] && !settled[guarded.index()]);
    }

    #[test]
    fn rekey_route_fails_closed_on_dropped_pinned_read_payload() {
        // v0 -> Kept(0), v1 -> Dropped, v2 -> Kept(1), v3 -> Replaced(1).
        let remap = PostRemap::from_compaction(&[0, u32::MAX, 1, u32::MAX], &[None, None, None, Some(ValueId(2))]);
        let refused = |r: Result<(), V2Error>| {
            matches!(r, Err(V2Error::Refused(x)) if x.phase == Phase::Wave && x.obligation == "pinned read payload dropped")
        };

        for (label, read) in [
            ("dropped source", PinnedRead { source: ValueId(1), lanes: LaneSet::First(ValueId(0)), empty: None }),
            ("dropped First lanes", PinnedRead { source: ValueId(0), lanes: LaneSet::First(ValueId(1)), empty: None }),
            ("dropped Bit lanes", PinnedRead { source: ValueId(0), lanes: LaneSet::Bit(ValueId(1)), empty: None }),
        ] {
            let mut route = empty_route();
            route.pinned.reads.insert(ValueId(2), read);
            assert!(refused(rekey_route(&mut route, &remap, true)), "live key with {label} must refuse");
        }

        let mut dead_keys = empty_route();
        let dropped_payload = PinnedRead { source: ValueId(1), lanes: LaneSet::First(ValueId(1)), empty: None };
        dead_keys.pinned.reads.insert(ValueId(1), dropped_payload);
        dead_keys.pinned.reads.insert(ValueId(3), dropped_payload);
        rekey_route(&mut dead_keys, &remap, true).unwrap();
        assert!(dead_keys.pinned.reads.is_empty(), "dead/replaced pinned read keys drop cleanly");
    }

    #[test]
    fn rekey_route_fails_closed_on_dropped_exchange_site_payload() {
        // v0 -> Kept(0), v1 -> Dropped, v2 -> Kept(1), v3 -> Replaced(1).
        let remap = PostRemap::from_compaction(&[0, u32::MAX, 1, u32::MAX], &[None, None, None, Some(ValueId(2))]);
        let refused = |r: Result<(), V2Error>| {
            matches!(r, Err(V2Error::Refused(x)) if x.phase == Phase::Wave && x.obligation == "exchange site payload dropped")
        };
        let bad_loop = Visit::Loop { header: BlockId(0), trip: ValueId(1) };

        for (label, site) in [
            ("dropped exec", make_site(ValueId(2), ValueId(1), Visit::Once)),
            ("dropped loop trip", make_site(ValueId(2), ValueId(0), bad_loop)),
        ] {
            let mut route = empty_route();
            route.exchange = Some(exchange_plan(vec![site]));
            assert!(refused(rekey_route(&mut route, &remap, true)), "live site with {label} must refuse");
        }

        let mut dead_sites = empty_route();
        dead_sites.exchange = Some(exchange_plan(vec![
            make_site(ValueId(1), ValueId(1), bad_loop),
            make_site(ValueId(3), ValueId(1), bad_loop),
        ]));
        rekey_route(&mut dead_sites, &remap, true).unwrap();
        assert!(dead_sites.exchange.unwrap().sites.is_empty(), "dead/replaced exchange sites drop cleanly");
    }
}
