use super::refuse_at;
use crate::ResourceType;
use crate::v2::contracts::{AccessProvenance, AccessTexel, ProvenanceArm, V2Error};
use crate::v2::host::{DescFlags, DescRepr, ViewGroup};
use crate::v2::ir::{
    AccessRole, Address, AtomicOp, CompType, DescKind, DescriptorArm, FxMap, FxSet, HostTexel,
    ImageOp, MemAccess, MemOp, MemSpace, Module, Op, OriginKey, ResourceProvenance, SampleKind,
    TableBounds, Ty, ValueId,
};

pub(super) fn collect_access_provenance(
    m: &Module,
    live: &[bool],
    desc_repr: &[Option<DescRepr>],
    desc_flags: &[DescFlags],
    view_texels: &FxMap<ViewGroup, HostTexel>,
    half_views: &FxSet<ViewGroup>,
) -> Result<Vec<AccessProvenance>, V2Error> {
    let mut entries: Vec<(u32, ValueId, u8, AccessProvenance)> = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let vid = ValueId(i as u32);
        match &v.op {
            Op::Mem(a) => {
                let role = access_role(a.op);
                if let Some(d) = a.descriptor {
                    let kind = effective_mem_kind(m, a, d, v.offset)?;
                    let view = mem_view_props(m, a, d, kind, &view_texels, &half_views);
                    let ap = build_provenance(
                        m,
                        desc_repr,
                        desc_flags,
                        v.offset,
                        d,
                        kind,
                        role,
                        a.flags.non_uniform,
                        view,
                    );
                    entries.push((ap.offset, vid, 0, ap));
                }
                if let Some(s) = a.sampler {
                    let kind = desc_kind_at(m, s, v.offset)?;
                    let ap = build_provenance(
                        m,
                        desc_repr,
                        desc_flags,
                        v.offset,
                        s,
                        kind,
                        role,
                        false,
                        ViewProps::default(),
                    );
                    entries.push((ap.offset, vid, 1, ap));
                }
            }
            Op::DescWord { desc, .. } => {
                let kind = desc_kind_at(m, *desc, v.offset)?;
                let view = desc_word_view_props(m, *desc, kind, &view_texels, &half_views);
                let ap = build_provenance(
                    m,
                    desc_repr,
                    desc_flags,
                    v.offset,
                    *desc,
                    kind,
                    AccessRole::Query,
                    false,
                    view,
                );
                entries.push((ap.offset, vid, 0, ap));
            }
            _ => {}
        }
    }
    entries.sort_unstable_by_key(|e| (e.0, e.1.0, e.2));
    Ok(entries.into_iter().map(|(_, _, _, ap)| ap).collect())
}

#[derive(Clone, Copy, Default)]
struct ViewProps {
    storage: bool,
    texel: Option<AccessTexel>,
    depth: bool,
}

fn desc_kind_at(m: &Module, d: ValueId, site_offset: usize) -> Result<DescKind, V2Error> {
    match m.values.get(d.index()).map(|v| v.ty) {
        Some(Ty::Desc(kind)) => Ok(kind),
        _ => Err(refuse_at(site_offset, "descriptor op")),
    }
}

fn effective_mem_kind(
    m: &Module,
    a: &MemAccess,
    d: ValueId,
    site_offset: usize,
) -> Result<DescKind, V2Error> {
    let raw = desc_kind_at(m, d, site_offset)?;
    if matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
        && raw == DescKind::Buffer
        && a.format.is_some()
    {
        Ok(DescKind::TypedBuffer)
    } else {
        Ok(raw)
    }
}

fn mem_view_props(
    m: &Module,
    a: &MemAccess,
    d: ValueId,
    kind: DescKind,
    view_texels: &FxMap<ViewGroup, HostTexel>,
    half_views: &FxSet<ViewGroup>,
) -> ViewProps {
    if !matches!(kind, DescKind::Image(_) | DescKind::TypedBuffer) {
        return ViewProps::default();
    }
    let storage = match a.op {
        MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. }) => false,
        MemOp::Atomic { .. } => true,
        _ => {
            let writes = matches!(a.op, MemOp::Store | MemOp::Image(ImageOp::Store { .. }));
            writes
                || a.view.is_some_and(|k| matches!(k.role, AccessRole::Write | AccessRole::Atomic))
                || desc_resource_kind(m, d) == Some(ResourceType::Uav)
        }
    };
    let texel = match a.op {
        MemOp::Atomic { op, .. } => {
            let wide = a
                .data
                .as_slice()
                .first()
                .is_some_and(|&x| m.values[x.index()].ty.bits() == Some(64));
            let signed = matches!(op, AtomicOp::SMin | AtomicOp::SMax) && !wide;
            Some(if signed { AccessTexel::Sint } else { AccessTexel::Uint })
        }
        _ => Some(mem_texel_for_access(m, a, d, view_texels, half_views)),
    };
    let depth = matches!(kind, DescKind::Image(_))
        && (matches!(
            a.op,
            MemOp::Image(
                ImageOp::Sample { kind: SampleKind::Compare, .. }
                    | ImageOp::Gather4 { kind: SampleKind::Compare, .. }
            )
        ) || (matches!(
            a.op,
            MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. })
        ) && matches!(a.address, Address::Image { compare: Some(_), .. })));
    ViewProps { storage, texel, depth }
}

fn desc_word_view_props(
    m: &Module,
    desc: ValueId,
    kind: DescKind,
    view_texels: &FxMap<ViewGroup, HostTexel>,
    half_views: &FxSet<ViewGroup>,
) -> ViewProps {
    if !matches!(kind, DescKind::Image(_) | DescKind::TypedBuffer) {
        return ViewProps::default();
    }
    ViewProps {
        storage: desc_resource_kind(m, desc) == Some(ResourceType::Uav),
        texel: Some(mem_texel_for_desc(m, desc, view_texels, half_views)),
        depth: false,
    }
}

fn access_texel_of_comp(comp: CompType) -> AccessTexel {
    match comp {
        CompType::Uint => AccessTexel::Uint,
        CompType::Sint => AccessTexel::Sint,
        CompType::Float | CompType::Unorm | CompType::Snorm => AccessTexel::Float,
    }
}

fn access_texel_of_host(t: HostTexel) -> AccessTexel {
    match t {
        HostTexel::Float => AccessTexel::Float,
        HostTexel::Uint => AccessTexel::Uint,
        HostTexel::Sint => AccessTexel::Sint,
    }
}

fn access_texel_join(a: AccessTexel, b: AccessTexel) -> AccessTexel {
    let rank = |t: AccessTexel| match t {
        AccessTexel::Uint => 0,
        AccessTexel::Sint => 1,
        AccessTexel::Float => 2,
    };
    if rank(b) > rank(a) { b } else { a }
}

fn mem_texel_for_access(
    m: &Module,
    a: &MemAccess,
    d: ValueId,
    view_texels: &FxMap<ViewGroup, HostTexel>,
    half_views: &FxSet<ViewGroup>,
) -> AccessTexel {
    let own = if a.op == MemOp::Image(ImageOp::GetResinfo) {
        None
    } else {
        a.view.map(|v| access_texel_of_comp(v.comp))
    };
    let group = if matches!(a.op, MemOp::Atomic { .. } | MemOp::Bvh)
        || !matches!(a.space, MemSpace::Image | MemSpace::Buffer)
    {
        None
    } else {
        a.view.map(|v| (v.origin, super::const_entry(m, d)))
    };
    let Some(g) = group else {
        return own.unwrap_or(AccessTexel::Float);
    };
    if half_views.contains(&g) {
        return AccessTexel::Uint;
    }
    match (view_texels.get(&g).copied().map(access_texel_of_host), own) {
        (Some(gv), Some(ov)) => access_texel_join(gv, ov),
        (Some(gv), None) => gv,
        (None, Some(ov)) => ov,
        (None, None) => AccessTexel::Float,
    }
}

fn mem_texel_for_desc(
    m: &Module,
    desc: ValueId,
    view_texels: &FxMap<ViewGroup, HostTexel>,
    half_views: &FxSet<ViewGroup>,
) -> AccessTexel {
    let origin = match &m.values[desc.index()].op {
        Op::Descriptor(ResourceProvenance::Table { slot, .. }) => OriginKey::Table { slot: *slot },
        Op::Descriptor(ResourceProvenance::Heap { .. }) => OriginKey::Heap,
        _ => return AccessTexel::Float,
    };
    let group = (origin, super::const_entry(m, desc));
    if half_views.contains(&group) {
        AccessTexel::Uint
    } else {
        view_texels
            .get(&group)
            .copied()
            .map_or(AccessTexel::Float, access_texel_of_host)
    }
}

fn desc_resource_kind(m: &Module, v: ValueId) -> Option<ResourceType> {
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

fn access_role(op: MemOp) -> AccessRole {
    match op {
        MemOp::Load | MemOp::Bvh | MemOp::Image(ImageOp::Load { .. }) => AccessRole::Read,
        MemOp::Store | MemOp::Image(ImageOp::Store { .. }) => AccessRole::Write,
        MemOp::Atomic { .. } => AccessRole::Atomic,
        MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. }) => AccessRole::Sample,
        MemOp::Image(ImageOp::GetResinfo | ImageOp::GetLod) => AccessRole::Query,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_provenance(
    m: &Module,
    desc_repr: &[Option<DescRepr>],
    desc_flags: &[DescFlags],
    site_offset: usize,
    d: ValueId,
    kind: DescKind,
    role: AccessRole,
    mem_nu_flag: bool,
    view: ViewProps,
) -> AccessProvenance {
    let mut arms = Vec::new();
    let mut bounds_verified = true;
    let mut seen: FxSet<ValueId> = FxSet::default();
    let mut work = vec![d];
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        match &m.values[cur.index()].op {
            Op::Descriptor(prov) => match prov {
                ResourceProvenance::Root { slot, .. } => {
                    arms.push(ProvenanceArm::Root { slot: *slot });
                }
                ResourceProvenance::Table { slot, index, bounds, .. } => {
                    if *bounds == TableBounds::Unknown {
                        bounds_verified = false;
                    }
                    match const_index_entries(m, *index) {
                        Some(entries) => {
                            for entry in entries {
                                arms.push(ProvenanceArm::Table { slot: *slot, entry });
                            }
                        }
                        None => arms.push(ProvenanceArm::TableDynamic { slot: *slot }),
                    }
                }
                ResourceProvenance::Heap { index, .. } => match const_index_entries(m, *index) {
                    Some(entries) => {
                        for entry in entries {
                            arms.push(ProvenanceArm::Heap { entry });
                        }
                    }
                    None => arms.push(ProvenanceArm::HeapDynamic),
                },
                ResourceProvenance::ImmediateSampler(_) => {
                    arms.push(ProvenanceArm::ImmediateSampler);
                }
            },
            Op::Select { yes, no, .. } => {
                work.push(*yes);
                work.push(*no);
            }
            Op::DescriptorPhi(phi_arms) => {
                for (_, arm) in phi_arms {
                    match arm {
                        DescriptorArm::Bound(b) => work.push(*b),
                        DescriptorArm::Dead(_) => {}
                        DescriptorArm::Pending(_) => bounds_verified = false,
                    }
                }
            }
            _ => bounds_verified = false,
        }
    }
    arms.sort_unstable_by_key(|&a| arm_sort_key(a));
    arms.dedup();
    let non_uniform = if is_static_immediate_sampler(m, d)
        || desc_repr.get(d.index()).copied().flatten() != Some(DescRepr::Slot)
    {
        false
    } else {
        mem_nu_flag
            || !desc_flags
                .get(d.index())
                .copied()
                .unwrap_or(DescFlags::NONE)
                .contains(DescFlags::UNIFORM_SLOT)
    };
    AccessProvenance {
        offset: u32::try_from(site_offset).unwrap_or(u32::MAX),
        kind,
        role,
        arms,
        bounds_verified,
        non_uniform,
        storage: view.storage,
        texel: view.texel,
        depth: view.depth,
        title_limit: None,
    }
}

fn const_index_entries(m: &Module, index: ValueId) -> Option<Vec<u32>> {
    if let Op::Bits(k) = m.values[index.index()].op {
        return u32::try_from(k).ok().map(|entry| vec![entry]);
    }
    let mut entries = Vec::new();
    let mut seen: FxSet<ValueId> = FxSet::default();
    let mut work = vec![index];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        match &m.values[v.index()].op {
            Op::Phi(arms) => work.extend(arms.iter().map(|&(_, a)| a)),
            Op::Select { yes, no, .. } => work.extend([*yes, *no]),
            Op::Bits(k) => entries.push(u32::try_from(*k).ok()?),
            _ => return None,
        }
    }
    if entries.is_empty() {
        return None;
    }
    entries.sort_unstable();
    entries.dedup();
    Some(entries)
}

fn is_static_immediate_sampler(m: &Module, v: ValueId) -> bool {
    let mut words: Option<[u32; 4]> = None;
    let mut seen: FxSet<ValueId> = FxSet::default();
    let mut work = vec![v];
    while let Some(d) = work.pop() {
        if !seen.insert(d) {
            continue;
        }
        match &m.values[d.index()].op {
            Op::Descriptor(ResourceProvenance::ImmediateSampler(w)) => {
                if words.replace(*w).is_some_and(|old| old != *w) {
                    return false;
                }
            }
            Op::DescriptorPhi(arms) => {
                for (_, a) in arms {
                    match a {
                        DescriptorArm::Bound(b) => work.push(*b),
                        DescriptorArm::Dead(_) => {}
                        DescriptorArm::Pending(_) => return false,
                    }
                }
            }
            Op::Select { yes, no, .. } => {
                work.push(*yes);
                work.push(*no);
            }
            _ => return false,
        }
    }
    words.is_some()
}

fn arm_sort_key(arm: ProvenanceArm) -> (u8, u8, u32) {
    match arm {
        ProvenanceArm::Direct(n) => (0, 0, n),
        ProvenanceArm::Root { slot } => (1, slot, 0),
        ProvenanceArm::Table { slot, entry } => (2, slot, entry),
        ProvenanceArm::TableDynamic { slot } => (3, slot, 0),
        ProvenanceArm::Heap { entry } => (4, 0, entry),
        ProvenanceArm::HeapDynamic => (5, 0, 0),
        ProvenanceArm::ImmediateSampler => (6, 0, 0),
    }
}
