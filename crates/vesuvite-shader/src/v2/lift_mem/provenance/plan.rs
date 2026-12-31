use super::super::super::cfg::BlockId;
use super::super::super::contracts::{Phase, V2Error};
use super::super::super::ir::{
    DescKind, DescriptorArm, FxMap, FxSet, Module, Op, ResourceProvenance, Ty, ValueId,
};
use super::super::super::lift_cfg::{Operand, SiteCx, SiteId};
use super::super::{Facts, role};
use super::address::ray_memory;
use super::lattice::{
    Constant, DISTINCT_SAMPLERS, MIXED_JOIN, data_fetches, data_kind, entry_key, immediate, ray_resource, stale_arm,
    zero_arms_only,
};
use super::tracer::{Tracer, writes_memory};
use super::*;
use crate::gfx10::Encoding;
use crate::{NativeProgram, ResourceType};

impl Plan {
    pub fn needs_placed(m: &Module, facts: &[Facts]) -> bool {
        for f in facts {
            if f.inst.encoding == Encoding::Ds {
                continue;
            }
            for &(operand, dwords, _) in resource_uses(f).as_slice() {
                let Some(v) = f.used(operand) else { continue };
                for d in 0..dwords {
                    let (s, k) = dword_source(m, v, d);
                    match &m.values[s.index()].op {
                        Op::Select { .. } | Op::Phi(_) => return true,
                        Op::Lane(
                            super::super::super::ir::LaneOp::Read
                            | super::super::super::ir::LaneOp::ReadFirst,
                            a,
                        ) if k == 0 => {
                            if let Some(&src) = a.as_slice().first() {
                                let (r, _) = dword_source(m, src, 0);
                                if matches!(m.values[r.index()].op, Op::Select { .. } | Op::Phi(_)) {
                                    return true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        false
    }

    pub fn new(
        m: &Module,
        native: &NativeProgram,
        fetches: FxMap<ValueId, Fetch>,
        facts: &[Facts],
    ) -> Result<Self, V2Error> {
        let mut base_origins = Vec::with_capacity(facts.len());
        let mut sampler_origins = Vec::new();
        let mut needs: FxMap<ValueId, Vec<(DescKind, ResourceType)>> = FxMap::default();
        let mut data: FxMap<ValueId, (DescKind, ResourceType)> = FxMap::default();
        let mut ray = FxSet::default();
        {
            let mut t = Tracer::new_lazy(m, native, &fetches, facts);
            let mut seen = FxSet::default();
            for f in facts {
                if f.inst.encoding == Encoding::Ds {
                    continue;
                }
                for &(operand, dwords, access) in resource_uses(f).as_slice() {
                    let Some(v) = f.used(operand) else { continue };
                    let memory = ray_memory(m, v, access, dwords);
                    if memory.is_some() {
                        ray.insert(dword_source(m, v, 0).0);
                    }
                    let origin = memory.unwrap_or_else(|| t.origin(v, dwords, f.exec.0));
                    record_need(&mut needs, &origin, access, &fetches, &mut seen);
                    if operand == role::BASE {
                        base_origins.push((f.site, (origin, access)));
                    } else if operand == role::SAMPLER {
                        sampler_origins.push((f.site, (origin, access)));
                    }
                }
                let pointer = f.inst.encoding == Encoding::Global
                    || f.inst.encoding == Encoding::Smem && f.name().starts_with("s_load_dword");
                if pointer
                    && let Some(base) = f.used(role::BASE)
                    && let Some(origin) = root_pointer(m, native, base)
                {
                    let scalar = f.inst.encoding == Encoding::Smem;
                    let access = AccessUse {
                        kind: DescKind::Buffer,
                        writes: writes_memory(f.name()),
                        scalar,
                    };
                    base_origins.push((f.site, (origin, access)));
                }
            }
        }
        if !base_origins.windows(2).all(|w| w[0].0 < w[1].0) {
            base_origins.sort_by_key(|x| x.0);
        }
        if !sampler_origins.windows(2).all(|w| w[0].0 < w[1].0) {
            sampler_origins.sort_by_key(|x| x.0);
        }
        if !fetches.is_empty() {
            let data_defs = data_fetches(m, &fetches, facts);
            if !data_defs.is_empty() {
                let mut entries: FxMap<_, Vec<ValueId>> = FxMap::default();
                for (&d, f) in &fetches {
                    entries.entry(entry_key(m, f)).or_default().push(d);
                }
                entries.values_mut().for_each(|kin| kin.sort());
                for def in data_defs {
                    let kin = &entries[&entry_key(m, &fetches[&def])];
                    let siblings: Vec<(DescKind, ResourceType)> = (kin.iter().filter(|&&d| d != def))
                        .flat_map(|d| needs.get(d).into_iter().flatten().copied())
                        .collect();
                    let entry = needs.entry(def).or_default();
                    let fetch = &fetches[&def];
                    let kind = if ray.contains(&def) {
                        (DescKind::Buffer, ray_resource(fetch))
                    } else {
                        data_kind(entry, &siblings, fetch)
                    };
                    if !entry.contains(&kind) {
                        entry.push(kind);
                    }
                    data.insert(def, kind);
                }
            }
        }
        Ok(Plan {
            fetches,
            base_origins,
            sampler_origins,
            needs,
            data,
        })
    }

    pub fn fetches(&self) -> &FxMap<ValueId, Fetch> {
        &self.fetches
    }

    /// The declared element stride every fetched leaf of `origin` agrees on; `None` for any other leaf.
    pub fn declared_stride(&self, origin: &Origin) -> Option<u32> {
        stride(origin, &self.fetches)
    }

    pub fn origin(&self, site: SiteId, operand: Operand) -> Option<&(Origin, AccessUse)> {
        let list = if operand == role::BASE {
            &self.base_origins
        } else if operand == role::SAMPLER {
            &self.sampler_origins
        } else {
            return None;
        };
        list.binary_search_by_key(&site, |x| x.0)
            .ok()
            .map(|i| &list[i].1)
    }
}

fn record_need(
    needs: &mut FxMap<ValueId, Vec<(DescKind, ResourceType)>>,
    o: &Origin,
    access: AccessUse,
    fetches: &FxMap<ValueId, Fetch>,
    seen: &mut FxSet<(OriginId, AccessUse)>,
) {
    match o {
        Origin::Fetch { def, .. } => {
            let r = access.resource(fetches.get(def).and_then(|f| f.kind));
            let list = needs.entry(*def).or_default();
            if !list.contains(&(access.kind, r)) {
                list.push((access.kind, r));
            }
        }
        Origin::Join(j) if seen.insert((j.id, access)) => match &j.shape {
            Shape::Select { yes, no, .. } => {
                record_need(needs, yes, access, fetches, seen);
                record_need(needs, no, access, fetches, seen);
            }
            Shape::Phi { arms, .. } => {
                for (_, a) in arms {
                    record_need(needs, a, access, fetches, seen);
                }
            }
        },
        Origin::Join(_)
        | Origin::Root { .. }
        | Origin::RayMemory { .. }
        | Origin::Immediate(_)
        | Origin::Pending(_) => {}
    }
}

/// Descriptor values materialized at fetch sites, keyed by `(fetch def, kind, resource type)`.
pub(crate) type Fetched = FxMap<(ValueId, DescKind, ResourceType), ValueId>;

/// Build the descriptor value for an origin; phis go to their block head with exact edges, selects right after
/// their guest select.
pub(crate) fn materialize(
    cx: &mut SiteCx<'_>,
    origin: &Origin,
    access: AccessUse,
    fetches: &FxMap<ValueId, Fetch>,
    fetched: &Fetched,
    nested: bool,
) -> Result<ValueId, V2Error> {
    let at = Place { nested, early: nested };
    build(cx, origin, access, fetches, fetched, at, &mut FxMap::default())
}

/// A displaced root only a raw buffer access can address: its offset must join the access's byte offset.
pub(crate) const DISPLACED_ROOT: &str = "root buffer address displaced by a constant";

/// The site's own root descriptor and the bytes its V# displaces the root address by; the caller adds them.
pub(crate) fn materialize_root(cx: &mut SiteCx<'_>, origin: &Origin, access: AccessUse) -> Result<(ValueId, i64), V2Error> {
    let Origin::Root { slot, kind, offset, .. } = origin else {
        return Err(cx.refuse(Phase::Lift, "root buffer origin expected"));
    };
    Ok((root_descriptor(cx, *slot, access, *kind, false), *offset))
}

fn root_descriptor(cx: &mut SiteCx<'_>, slot: u8, access: AccessUse, kind: Option<ResourceType>, early: bool) -> ValueId {
    let ty = Ty::Desc(access.kind);
    let op = Op::Descriptor(ResourceProvenance::Root { slot, kind: access.resource(kind) });
    if early { cx.push_at_head(BlockId(0), ty, op) } else { cx.push(ty, op) }
}

/// Where a descriptor value is read: `nested` under a descriptor phi; `early` by a value placed ahead of the site.
#[derive(Clone, Copy)]
struct Place {
    nested: bool,
    early: bool,
}

/// `materialize` with each shared join built once per access and nesting.
fn build(
    cx: &mut SiteCx<'_>,
    origin: &Origin,
    access: AccessUse,
    fetches: &FxMap<ValueId, Fetch>,
    fetched: &Fetched,
    at: Place,
    built: &mut FxMap<(OriginId, bool), ValueId>,
) -> Result<ValueId, V2Error> {
    let ty = Ty::Desc(access.kind);
    match immediate(origin) {
        Constant::None => {}
        Constant::One(words) if access.kind == DescKind::Sampler => {
            let op = Op::Descriptor(ResourceProvenance::ImmediateSampler(words));
            // An operand placed ahead of the site must dominate it: the skeleton's entry block (lift_cfg) dominates every value.
            return Ok(if at.early { cx.push_at_head(BlockId(0), ty, op) } else { cx.push(ty, op) });
        }
        Constant::One(_) => return Err(cx.refuse(Phase::Lift, "descriptor register holds data")),
        Constant::Mixed | Constant::Distinct if zero_arms_only(origin) => {}
        Constant::Distinct => return Err(cx.refuse(Phase::Lift, DISTINCT_SAMPLERS)),
        Constant::Mixed => return Err(cx.refuse(Phase::Lift, MIXED_JOIN)),
    }
    match origin {
        Origin::Fetch { def, dword } => {
            if *dword != 0 {
                return Err(cx.refuse(Phase::Lift, "descriptor at a sub-entry offset"));
            }
            let fetch = fetches
                .get(def)
                .ok_or_else(|| cx.refuse(Phase::Lift, "descriptor fetch not classified"))?;
            if crosses_tables(fetch, access) {
                return Err(cx.refuse(Phase::Lift, "sampler and view tables are different arrays"));
            }
            let r = access.resource(fetch.kind);
            if access.writes && fetch.kind.is_some_and(|k| k != ResourceType::Uav) {
                return Err(cx.refuse(Phase::Lift, "write through a read-only view range"));
            }
            fetched
                .get(&(*def, access.kind, r))
                .copied()
                .ok_or_else(|| cx.refuse(Phase::Lift, "descriptor fetch not materialized"))
        }
        Origin::Root { offset, .. } if *offset != 0 => Err(cx.refuse(Phase::Lift, DISPLACED_ROOT)),
        Origin::Root { slot, kind, .. } => {
            if at.nested {
                return Err(cx.refuse(Phase::Lift, "root descriptor under a descriptor phi"));
            }
            Ok(root_descriptor(cx, *slot, access, *kind, at.early))
        }
        Origin::Join(j) => {
            if let Some(reason) = j.pending {
                return Err(cx.refuse(Phase::Lift, reason));
            }
            if let Some(&v) = built.get(&(j.id, at.nested)) {
                return Ok(v);
            }
            let v = match &j.shape {
                Shape::Select {
                    condition,
                    anchor,
                    yes,
                    no,
                } => {
                    let arm_at = Place { early: true, ..at };
                    let mut operand = |cx: &mut SiteCx<'_>, arm: &Origin| match stale_arm(j, arm) {
                        // A stale lane: opt elides the select where every reader runs inside its condition, else certify refuses it.
                        Some(reason) => Ok(cx.push_at_head(BlockId(0), ty, Op::Refused(reason))),
                        None => build(cx, arm, access, fetches, fetched, arm_at, built),
                    };
                    let y = operand(cx, yes)?;
                    let n = operand(cx, no)?;
                    cx.push_after(
                        *anchor,
                        ty,
                        Op::Select {
                            condition: *condition,
                            yes: y,
                            no: n,
                        },
                    )
                }
                Shape::Phi { block, arms, .. } => {
                    let arm_at = Place {
                        nested: true,
                        early: true,
                    };
                    let mut out = Vec::with_capacity(arms.len());
                    for (edge, arm) in arms {
                        let arm = match stale_arm(j, arm) {
                            Some(reason) => DescriptorArm::Pending(reason),
                            None => DescriptorArm::Bound(build(cx, arm, access, fetches, fetched, arm_at, built)?),
                        };
                        out.push((*edge, arm));
                    }
                    cx.push_at_head(*block, ty, Op::DescriptorPhi(out))
                }
            };
            built.insert((j.id, at.nested), v);
            Ok(v)
        }
        Origin::RayMemory { .. } => Err(cx.refuse(
            Phase::Lift,
            "ray structure over title memory is not a bound resource",
        )),
        Origin::Immediate(_) => Err(cx.refuse(Phase::Lift, "descriptor register holds data")),
        Origin::Pending(reason) => Err(cx.refuse(Phase::Lift, reason)),
    }
}
