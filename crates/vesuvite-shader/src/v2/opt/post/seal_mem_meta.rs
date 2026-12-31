use super::PostCtx;
use crate::v2::contracts::{Phase, Refusal, V2Error, WaveModel};
use crate::v2::host::{
    DescFlags, DescRepr, HostLivenessOpts, HostMemMeta, HostModule, HostRemap, SliceOwner, mem_writes_buffer,
    unshifted_load,
};
use crate::v2::ir::{
    AccessRole, DescKind, DescriptorArm, FxSet, HostOp, ImageOp, Input, LaneOp, MemAccess, MemOp,
    MemSpace, Module, Op, OriginKey, ResourceProvenance, Scalar, SysValue, TableBounds, Ty, Value,
    ValueId,
};
use crate::v2::pass::PassSpec;
use crate::v2::schedule::every_descriptor_leaf;
use crate::v2::wave::barriers::{DrawInvariant, Uniformity};
use crate::v2::wave::pairs::pair_uniformity;
use crate::{HwStage, ResourceType};

mod plan;
mod provenance;
mod relaxed;
mod views;
#[cfg(test)]
pub(in crate::v2::opt::post) mod tests;
#[cfg(test)]
mod tests_control;
#[cfg(test)]
mod tests_early;
#[cfg(test)]
mod tests_pixel;
#[cfg(test)]
mod tests_provenance;
#[cfg(test)]
mod tests_relaxed;
#[cfg(test)]
mod tests_rows;
#[cfg(test)]
mod tests_unsynced;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::seal_mem_meta", Phase::Wave);

#[cfg(test)]
pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    run_with_robust(host, ctx, ctx.options.is_some_and(|o| o.robust_ssbo_loads))
}

pub(in crate::v2) fn run_with_robust(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    robust_ssbo_loads: bool,
) -> Result<HostRemap, V2Error> {
    let m = &host.module;
    let live = host.entry_liveness(HostLivenessOpts::SEAL_MEM_META, None);
    let pair_uniform = compute_pair_uniform(host, ctx);
    let read_only_buffers = !m
        .values
        .iter()
        .any(|v| matches!(&v.op, Op::Mem(a) if mem_writes_buffer(m, a)));
    let desc_repr = solve_desc_repr(m, &live)?;
    let desc_flags = compute_desc_flags(host, ctx, &live, &pair_uniform, &desc_repr)?;
    let plan_ctx = plan::MemPlanCtx {
        host,
        ctx,
        live: &live,
        read_only_buffers,
        robust_ssbo_loads,
        desc_repr: &desc_repr,
        desc_flags: &desc_flags,
    };
    let mem_plan = plan::compute_mem_plan(&plan_ctx);
    let (view_texels, half_views) = views::compute_view_texels(m, &live);
    let constant_reads = views::compute_constant_reads(m, &live);
    let access_provenance = provenance::collect_access_provenance(
        m,
        &live,
        &desc_repr,
        &desc_flags,
        &view_texels,
        &half_views,
    )?;

    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers,
        desc_repr,
        desc_flags,
        mem_plan,
        view_texels,
        half_views,
        constant_reads,
        push_plan: None,
    };
    host.lowering_meta.access_provenance = access_provenance;
    Ok(HostRemap::identity(host.module.values.len(), host.module.blocks.len()))
}

pub(super) fn refresh_live_word_masks(host: &mut HostModule) {
    if !host.mem_meta.mem_plan.values().any(|p| p.live_word_mask != 0) {
        return;
    }
    let live = host.entry_liveness(HostLivenessOpts::SEAL_MEM_META, None);
    plan::refresh_live_word_masks(&host.module, &live, &mut host.mem_meta.mem_plan);
}

pub(super) fn refuse_at(offset: usize, obligation: &'static str) -> V2Error {
    V2Error::Refused(Refusal {
        phase: Phase::Wave,
        pass: Some(SPEC.name),
        offset: Some(offset),
        obligation,
    })
}

pub(super) fn const_entry(m: &Module, d: ValueId) -> Option<u32> {
    match &m.values[d.index()].op {
        Op::Descriptor(
            ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. },
        ) => match m.values[index.index()].op {
            Op::Bits(k) => u32::try_from(k).ok(),
            _ => None,
        },
        _ => None,
    }
}

fn compute_pair_uniform(host: &HostModule, ctx: &PostCtx<'_>) -> Vec<bool> {
    if host.model != WaveModel::LanePairs {
        return Vec::new();
    }
    let m = &host.module;
    if !host.half_origin.is_empty() {
        let shared = ctx.pairs().map(|p| p.shared.as_slice()).unwrap_or_default();
        let mut uniform = vec![false; m.values.len()];
        let single_owner = host.lowering_meta.single_owner_values;
        for (i, o) in host.half_origin.iter().enumerate() {
            let vid = ValueId(i as u32);
            uniform[i] = if m.values[i].ty == Ty::Effect {
                (single_owner && o.owner == SliceOwner::Shared)
                    || host.is_lowered_serial_effect(vid)
                    || matches!(m.values[i].op, Op::Host(HostOp::WorkgroupBarrier { .. }))
                    || o.guest.is_some_and(|g| shared.get(g.index()).copied().unwrap_or(false))
            } else {
                o.owner == SliceOwner::Shared
            };
        }
        return uniform;
    }
    ctx.pairs().map_or_else(Vec::new, |pairs| pair_uniformity(m, pairs))
}

pub(super) fn is_static_table_cbv(m: &Module, d: ValueId) -> bool {
    d.index() < m.values.len()
        && every_descriptor_leaf(m, d, |p| {
            matches!(p, ResourceProvenance::Table { bounds: TableBounds::Static(_), kind: ResourceType::Cbv, .. })
        })
}

fn for_each_join_operand(v: &Value, mut f: impl FnMut(ValueId)) {
    match &v.op {
        Op::DescriptorPhi(arms) => {
            for (_, a) in arms {
                if let DescriptorArm::Bound(b) = a {
                    f(*b);
                }
            }
        }
        Op::Select { yes, no, .. } if matches!(v.ty, Ty::Desc(_)) => {
            f(*yes);
            f(*no);
        }
        _ => {}
    }
}

fn solve_desc_repr(m: &Module, live: &[bool]) -> Result<Vec<Option<DescRepr>>, V2Error> {
    let mut desc = vec![None; m.values.len()];
    let mut joins = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if !matches!(v.ty, Ty::Desc(_)) {
            continue;
        }
        match &v.op {
            Op::Descriptor(ResourceProvenance::Root { .. }) => {
                if v.ty != Ty::Desc(DescKind::Buffer) {
                    return Err(refuse_at(v.offset, "root descriptor that is not a raw buffer"));
                }
                desc[i] = Some(DescRepr::Bda);
            }
            Op::Descriptor(_) | Op::Host(HostOp::BindHandle { .. }) => {
                desc[i] = Some(DescRepr::Slot);
            }
            Op::DescriptorPhi(_) | Op::Select { .. } => joins.push(i),
            _ => return Err(refuse_at(v.offset, "descriptor op")),
        }
    }
    if !joins.is_empty() {
        loop {
            let mut changed = false;
            for &i in &joins {
                if desc[i].is_some() {
                    continue;
                }
                let mut found = None;
                for_each_join_operand(&m.values[i], |a| {
                    if found.is_none() {
                        found = desc[a.index()];
                    }
                });
                if found.is_some() {
                    desc[i] = found;
                    changed = true;
                }
            }
            if changed {
                continue;
            }
            for &i in &joins {
                let Some(repr) = desc[i] else { continue };
                for_each_join_operand(&m.values[i], |a| {
                    if desc[a.index()].is_none() {
                        desc[a.index()] = Some(repr);
                        changed = true;
                    }
                });
            }
            if !changed {
                break;
            }
        }
        for &i in &joins {
            if desc[i].is_none() {
                desc[i] = Some(DescRepr::Slot);
            }
        }
        for i in joins {
            if !live[i] {
                continue;
            }
            if let Op::DescriptorPhi(arms) = &m.values[i].op
                && arms.iter().any(|(_, a)| matches!(a, DescriptorArm::Pending(_)))
            {
                return Err(refuse_at(m.values[i].offset, "pending descriptor arm"));
            }
            let want = desc[i];
            let mut mismatch = false;
            for_each_join_operand(&m.values[i], |a| {
                if desc[a.index()] != want {
                    mismatch = true;
                }
            });
            if mismatch {
                return Err(refuse_at(
                    m.values[i].offset,
                    "root and bindless descriptors meet at one join",
                ));
            }
        }
    }
    Ok(desc)
}

fn view_origin_key(m: &Module, d: ValueId) -> Option<(OriginKey, u32)> {
    match &m.values[d.index()].op {
        Op::Descriptor(ResourceProvenance::Table { slot, .. }) => {
            const_entry(m, d).map(|e| (OriginKey::Table { slot: *slot }, e))
        }
        Op::Descriptor(ResourceProvenance::Heap { .. }) => {
            const_entry(m, d).map(|e| (OriginKey::Heap, e))
        }
        _ => None,
    }
}

fn mem_data_ty(m: &Module, a: &MemAccess) -> Option<Ty> {
    a.data.as_slice().first().map(|&d| m.values[d.index()].ty)
}

fn mem_resource_of(m: &Module, v: ValueId) -> Option<ResourceType> {
    let mut seen: FxSet<ValueId> = FxSet::default();
    seen.insert(v);
    let mut work = vec![v];
    while let Some(d) = work.pop() {
        match &m.values[d.index()].op {
            Op::Descriptor(
                ResourceProvenance::Root { kind, .. }
                | ResourceProvenance::Table { kind, .. }
                | ResourceProvenance::Heap { kind, .. },
            ) => return Some(*kind),
            Op::Descriptor(ResourceProvenance::ImmediateSampler(_)) => {
                return Some(ResourceType::Sampler);
            }
            Op::Select { yes, no, .. } => {
                for b in [*yes, *no] {
                    if seen.insert(b) {
                        work.push(b);
                    }
                }
            }
            Op::DescriptorPhi(arms) => {
                for (_, a) in arms {
                    if let DescriptorArm::Bound(b) = a
                        && seen.insert(*b)
                    {
                        work.push(*b);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn mem_storage_view(m: &Module, a: &MemAccess, d: ValueId) -> bool {
    let writes = matches!(
        a.op,
        MemOp::Atomic { .. } | MemOp::Store | MemOp::Image(ImageOp::Store { .. })
    );
    writes
        || a.view.is_some_and(|k| matches!(k.role, AccessRole::Write | AccessRole::Atomic))
        || mem_resource_of(m, d) == Some(ResourceType::Uav)
}

fn mem_is_wide_image_atomic(m: &Module, a: &MemAccess) -> bool {
    a.space == MemSpace::Image
        && matches!(a.op, MemOp::Atomic { .. })
        && mem_data_ty(m, a).and_then(Ty::bits) == Some(64)
}

fn mem_is_wide_image_rw(m: &Module, a: &MemAccess, d: ValueId) -> bool {
    if a.space != MemSpace::Image
        || !mem_storage_view(m, a, d)
        || a.dmask != 0x3
        || a.flags.d16
        || a.flags.tfe
        || a.flags.lwe
    {
        return false;
    }
    let is_64 = |ty: Ty| {
        matches!(ty, Ty::S(Scalar::U64 | Scalar::F64) | Ty::V(Scalar::U32 | Scalar::F32, 2))
    };
    match a.op {
        MemOp::Image(ImageOp::Load { mip: false }) => a.result.is_some_and(is_64),
        MemOp::Image(ImageOp::Store { mip: false }) => {
            a.data.as_slice().len() == 1 && is_64(m.values[a.data.as_slice()[0].index()].ty)
        }
        _ => false,
    }
}

fn mem_subgroup_uniform(
    m: &Module,
    d: ValueId,
    wg_uniform: &Uniformity,
    pair_uniform: &[bool],
    lane_pairs: bool,
) -> bool {
    fn go(
        m: &Module,
        v: ValueId,
        wg_uniform: &Uniformity,
        pair_uniform: &[bool],
        lane_pairs: bool,
        depth: u8,
    ) -> bool {
        let idx = v.index();
        if wg_uniform.value.get(idx).copied().unwrap_or(false) {
            return true;
        }
        if depth == 0 || (lane_pairs && !pair_uniform.get(idx).copied().unwrap_or(false)) {
            return false;
        }
        let Some(val) = m.values.get(idx) else { return false };
        if val.guard.is_some() {
            return false;
        }
        let rec = |x: ValueId| go(m, x, wg_uniform, pair_uniform, lane_pairs, depth - 1);
        match &val.op {
            Op::Bits(_)
            | Op::Input(Input::UserSgpr(_))
            | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_))
            | Op::Descriptor(
                ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_),
            )
            | Op::Lane(LaneOp::ReadFirst, _)
            | Op::Host(
                HostOp::SubgroupBroadcastFirst { .. }
                | HostOp::SubgroupAny { .. }
                | HostOp::SubgroupAnyBool { .. }
                | HostOp::SubgroupBallot { .. }
                | HostOp::PairBallot { .. }
                | HostOp::PairRead { lane: None, exec: Some(_), .. },
            ) => true,
            Op::Lane(LaneOp::Read, a) => a.as_slice().get(1).is_some_and(|&l| rec(l)),
            Op::Host(
                HostOp::SubgroupBroadcast { lane, .. }
                | HostOp::PairRead { lane: Some(lane), exec: None, .. },
            ) => rec(*lane),
            Op::Host(HostOp::BallotFindLsb { ballot } | HostOp::BallotFindMsb { ballot }) => {
                rec(*ballot)
            }
            Op::Descriptor(
                ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. },
            ) => rec(*index),
            Op::Select { .. }
            | Op::Compose(_)
            | Op::Extract { .. }
            | Op::Bitcast(_)
            | Op::DescWord { .. }
            | Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..) => val.op.operands().all(rec),
            _ => false,
        }
    }
    go(m, d, wg_uniform, pair_uniform, lane_pairs, 16)
}

fn compute_desc_flags(
    host: &HostModule,
    ctx: &PostCtx<'_>,
    live: &[bool],
    pair_uniform: &[bool],
    desc_repr: &[Option<DescRepr>],
) -> Result<Vec<DescFlags>, V2Error> {
    let m = &host.module;
    let mut atomic64_descs: FxSet<ValueId> = FxSet::default();
    let mut atomic64_origins: FxSet<(OriginKey, u32)> = FxSet::default();
    for (i, v) in m.values.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let Op::Mem(a) = &v.op else { continue };
        if mem_is_wide_image_atomic(m, a)
            && let Some(other) = a.descriptor
        {
            atomic64_descs.insert(other);
            if let Some(key) = view_origin_key(m, other) {
                atomic64_origins.insert(key);
            }
        }
    }
    if !atomic64_descs.is_empty() {
        for (i, v) in m.values.iter().enumerate() {
            if !live[i] {
                continue;
            }
            let Op::Mem(a) = &v.op else { continue };
            let Some(other) = a.descriptor else { continue };
            let same = atomic64_descs.contains(&other)
                || view_origin_key(m, other).is_some_and(|k| atomic64_origins.contains(&k));
            if same && !mem_is_wide_image_atomic(m, a) && !mem_is_wide_image_rw(m, a, other) {
                return Err(refuse_at(
                    v.offset,
                    "64-bit image atomic on a view also accessed at 32 bits",
                ));
            }
        }
    }
    let loads = m.values.iter().zip(live).filter(|&(_, &live)| live);
    let unshifted: FxSet<ValueId> = loads
        .filter_map(|(v, _)| match &v.op {
            Op::Mem(a) if unshifted_load(m, a) => a.descriptor,
            _ => None,
        })
        .collect();
    let single_subgroup = ctx.execution.physical.zip(ctx.execution.pinned).is_some_and(|([x, y, z], w)| {
        let wg = u64::from(x) * u64::from(y) * u64::from(z);
        wg > 0 && wg <= u64::from(w.lanes())
    });
    let lane_pairs = host.model == WaveModel::LanePairs;
    let mut wg_uniform: Option<Uniformity> = None;
    let mut draw_invariant: Option<DrawInvariant> = None;
    let mut desc_flags = vec![DescFlags::NONE; m.values.len()];
    for (i, v) in m.values.iter().enumerate() {
        if !matches!(v.ty, Ty::Desc(_)) {
            continue;
        }
        let d = ValueId(i as u32);
        let mut flags = DescFlags::NONE;
        if desc_repr[i] == Some(DescRepr::Slot) {
            let uniform = const_entry(m, d).is_some()
                || (matches!(m.stage, HwStage::Cs | HwStage::Ms) && {
                    let u = wg_uniform.get_or_insert_with(|| Uniformity::analyze(m));
                    u.value.get(i).copied().unwrap_or(false)
                        || (single_subgroup
                            && mem_subgroup_uniform(m, d, u, pair_uniform, lane_pairs))
                })
                || (m.stage == HwStage::Ps && draw_invariant.get_or_insert_with(|| DrawInvariant::solve(m)).holds(d));
            if uniform {
                flags.insert(DescFlags::UNIFORM_SLOT);
            }
        }
        if every_descriptor_leaf(m, d, |p| {
            matches!(
                p,
                ResourceProvenance::Root { kind: ResourceType::Cbv | ResourceType::Srv, .. }
                    | ResourceProvenance::Table { kind: ResourceType::Cbv | ResourceType::Srv, .. }
                    | ResourceProvenance::Heap { kind: ResourceType::Cbv | ResourceType::Srv, .. }
            )
        }) {
            flags.insert(DescFlags::READ_ONLY);
        }
        if is_static_table_cbv(m, d) {
            flags.insert(DescFlags::IMMUTABLE_CBV);
        }
        if unshifted.contains(&d) {
            flags.insert(DescFlags::SHIFT_ZERO);
        }
        if atomic64_descs.contains(&d)
            || view_origin_key(m, d).is_some_and(|k| atomic64_origins.contains(&k))
        {
            flags.insert(DescFlags::ATOMIC64_IMG);
        }
        desc_flags[i] = flags;
    }
    Ok(desc_flags)
}
