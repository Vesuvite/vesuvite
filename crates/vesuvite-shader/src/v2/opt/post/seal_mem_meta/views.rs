use super::const_entry;
use crate::ResourceType;
use crate::v2::host::ViewGroup;
use crate::v2::ir::{
    Address, CompType, CvtOp, DescKind, FpHelperKind, FpOp, FxMap, FxSet, HostOp, HostTexel,
    ImageOp, MemAccess, MemOp, MemSpace, MixSrc, Module, Op, OriginKey, ResourceProvenance, Ty,
    Value, ValueId,
};
use crate::v2::schedule::access_extent;
use std::cell::OnceCell;

const TABLE_ENTRY_DWORDS: u32 = vesuvite_gpu_abi::view_record::VIEW_WORDS as u32;

pub(super) fn compute_constant_reads(m: &Module, live: &[bool]) -> Vec<(u8, u32, u32, u32)> {
    let mut reads: FxMap<(u8, u32), (u32, u32)> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Mem(a) = &v.op else { continue };
        let (true, MemOp::Load, Some(d), &Address::Offset { index, offset, soffset, constant }) =
            (live[i], a.op, a.descriptor, &a.address)
        else {
            continue;
        };
        let Op::Descriptor(ResourceProvenance::Table { slot, kind, .. }) = m.values[d.index()].op
        else {
            continue;
        };
        let typed = a.format.is_some() || m.values[d.index()].ty == Ty::Desc(DescKind::TypedBuffer);
        let constant_view = match a.space {
            MemSpace::Scalar => kind != ResourceType::Srv,
            MemSpace::Buffer => kind == ResourceType::Cbv && !typed,
            _ => false,
        };
        let Some(dword) = const_entry(m, d).and_then(|e| e.checked_mul(TABLE_ENTRY_DWORDS)) else {
            continue;
        };
        if !constant_view {
            continue;
        }
        let start = [offset, soffset].into_iter().flatten().try_fold(
            u32::try_from(constant).ok(),
            |sum, x| match m.values[x.index()].op {
                Op::Bits(k) => Some(sum.and_then(|s| s.checked_add(u32::try_from(k).ok()?))),
                _ => None,
            },
        );
        let e = reads.entry((slot, dword)).or_insert((0, 0));
        match start.flatten().filter(|_| index.is_none() && a.space == MemSpace::Scalar) {
            Some(start) => e.0 = e.0.max(start.saturating_add(access_extent(a, None).0)),
            None => e.1 += 1,
        }
    }
    let mut out: Vec<_> = reads
        .into_iter()
        .map(|((slot, dword), (end, computed))| (slot, dword, end, computed))
        .collect();
    out.sort_unstable_by_key(|&(slot, dword, ..)| (slot, dword));
    out
}

pub(super) fn compute_view_texels(
    m: &Module,
    live: &[bool],
) -> (FxMap<ViewGroup, HostTexel>, FxSet<ViewGroup>) {
    let mut view_texels: FxMap<ViewGroup, HostTexel> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Mem(a) = &v.op else { continue };
        let (true, Some(t), Some(g)) = (live[i], access_texel(a), view_group(m, a)) else {
            continue;
        };
        view_texels
            .entry(g)
            .and_modify(|e| *e = texel_join(*e, t))
            .or_insert(t);
    }
    let half_views = collect_half_views(m, live);
    for &g in &half_views {
        view_texels.insert(g, HostTexel::Uint);
    }
    (view_texels, half_views)
}

fn texel_of(comp: CompType) -> HostTexel {
    match comp {
        CompType::Uint => HostTexel::Uint,
        CompType::Sint => HostTexel::Sint,
        CompType::Float | CompType::Unorm | CompType::Snorm => HostTexel::Float,
    }
}

fn access_texel(a: &MemAccess) -> Option<HostTexel> {
    if a.op == MemOp::Image(ImageOp::GetResinfo) {
        return None;
    }
    Some(texel_of(a.view?.comp))
}

fn texel_join(a: HostTexel, b: HostTexel) -> HostTexel {
    let rank = |t: HostTexel| match t {
        HostTexel::Uint => 0,
        HostTexel::Sint => 1,
        HostTexel::Float => 2,
    };
    if rank(b) > rank(a) { b } else { a }
}

fn view_group(m: &Module, a: &MemAccess) -> Option<ViewGroup> {
    if matches!(a.op, MemOp::Atomic { .. } | MemOp::Bvh)
        || !matches!(a.space, MemSpace::Image | MemSpace::Buffer)
    {
        return None;
    }
    let view = a.view?;
    Some((view.origin, a.descriptor.and_then(|d| const_entry(m, d))))
}

fn moves_halves<'m>(
    values: &[Value],
    users: &impl Fn() -> &'m FxMap<ValueId, Vec<ValueId>>,
    at: ValueId,
    a: &MemAccess,
    typed_buffer: bool,
) -> bool {
    if !typed_buffer || a.space != MemSpace::Buffer {
        return false;
    }
    match a.op {
        MemOp::Load | MemOp::Store if a.flags.d16 => true,
        MemOp::Load if a.format.is_none() => {
            let users = users();
            let loaded = users
                .get(&at)
                .into_iter()
                .flatten()
                .filter(|u| matches!(values[u.index()].op, Op::Loaded(_)));
            read_only_as_halves(values, users, loaded.copied())
        }
        _ => false,
    }
}

fn read_only_as_halves(
    values: &[Value],
    users: &FxMap<ValueId, Vec<ValueId>>,
    roots: impl Iterator<Item = ValueId>,
) -> bool {
    let mut used = false;
    let mut seen: FxSet<ValueId> = FxSet::default();
    let mut work: Vec<ValueId> = roots.collect();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        let word = values[v.index()].ty.bits() == Some(32) && values[v.index()].ty.dwords() == Some(1);
        for &u in users.get(&v).into_iter().flatten() {
            let user = &values[u.index()];
            match &user.op {
                Op::Phi(_) => work.push(u),
                Op::Extract { index: 0, .. } if word && user.ty == Ty::F16 => {
                    let cvt = |c: &ValueId| {
                        values[c.index()].ty == Ty::F32
                            && matches!(
                                values[c.index()].op,
                                Op::Cvt(CvtOp::Float, _, _)
                                    | Op::Host(HostOp::FpHelper {
                                        kind: FpHelperKind::H2F | FpHelperKind::HalfBitsToF32,
                                        ..
                                    })
                            )
                    };
                    let readers = users.get(&u).map_or(&[][..], Vec::as_slice);
                    if readers.is_empty() || !readers.iter().all(cvt) {
                        return false;
                    }
                    used = true;
                }
                Op::Extract { .. } if !word => work.push(u),
                Op::Fp(FpOp::FmaMix(sel), args, _) if word => {
                    if args
                        .as_slice()
                        .iter()
                        .zip(sel.src)
                        .any(|(&a, src)| a == v && src == MixSrc::F32)
                    {
                        return false;
                    }
                    used = true;
                }
                Op::Host(HostOp::FpHelper { kind: FpHelperKind::FmaMix { sel, .. }, args })
                    if word =>
                {
                    if args
                        .as_slice()
                        .iter()
                        .zip(sel.src)
                        .any(|(&a, src)| a == v && src == MixSrc::F32)
                    {
                        return false;
                    }
                    used = true;
                }
                Op::Bitcast(_) if word && user.ty == Ty::U32 => {
                    let readers = users.get(&u).map_or(&[][..], Vec::as_slice);
                    let mix_half_only = |r: &ValueId| match &values[r.index()].op {
                        Op::Host(HostOp::FpHelper {
                            kind: FpHelperKind::FmaMix { sel, .. },
                            args,
                        }) => !args
                            .as_slice()
                            .iter()
                            .zip(sel.src)
                            .any(|(&a, src)| a == u && src == MixSrc::F32),
                        _ => false,
                    };
                    if readers.is_empty() || !readers.iter().all(mix_half_only) {
                        return false;
                    }
                    used = true;
                }
                _ => return false,
            }
        }
    }
    used
}

fn collect_half_views(m: &Module, live: &[bool]) -> FxSet<ViewGroup> {
    let mut places: FxMap<ViewGroup, bool> = FxMap::default();
    let mut varying_slots: FxSet<u8> = FxSet::default();
    let users = OnceCell::new();
    let users = || {
        users.get_or_init(|| {
            let mut users: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
            for (i, v) in m.values.iter().enumerate().filter(|&(i, _)| live[i]) {
                v.op.for_each_operand(|x| users.entry(x).or_default().push(ValueId(i as u32)));
            }
            users
        })
    };
    for (i, v) in m.values.iter().enumerate() {
        let Op::Mem(a) = &v.op else { continue };
        let Some(d) = a.descriptor.filter(|_| live[i]) else { continue };
        let Op::Descriptor(ResourceProvenance::Table { slot, kind, .. }) = m.values[d.index()].op
        else {
            continue;
        };
        if kind == ResourceType::Sampler {
            continue;
        }
        let Some(entry) = const_entry(m, d) else {
            varying_slots.insert(slot);
            continue;
        };
        let typed = a.format.is_some() || m.values[d.index()].ty == Ty::Desc(DescKind::TypedBuffer);
        let half = moves_halves(&m.values, &users, ValueId(i as u32), a, typed);
        places
            .entry((OriginKey::Table { slot }, Some(entry)))
            .and_modify(|h| *h &= half)
            .or_insert(half);
    }
    places
        .into_iter()
        .filter(|&((origin, _), half)| {
            half && !matches!(origin, OriginKey::Table { slot } if varying_slots.contains(&slot))
        })
        .map(|(g, _)| g)
        .collect()
}
