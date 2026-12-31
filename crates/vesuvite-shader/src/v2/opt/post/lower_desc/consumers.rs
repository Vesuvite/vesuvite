use super::leaves::{Carrier, Carriers, SlotOf};
use super::places::{LeafCx, Places};
use super::raw_buffer::{RawState, lower_constants, lower_raw_buffer_mem};
use super::record_leaves::RecordLeaves;
use super::refused::ROOT_SPACE;
use super::{owner_of, pair_if_twins, refuse_at, resource_of};
use crate::ResourceType;
use crate::v2::contracts::V2Error;
use crate::v2::host::{DescFlags, DescRepr, HostModule, ViewGroup};
use crate::v2::ir::{
    AccessRole, CompType, DescKind, DescWord, EffectId, FxMap, HandleKey, HostOp, HostTexel,
    ImageOp, ImageShape, MemAccess, MemOp, MemSpace, Module, Op, OriginKey, ResourceProvenance,
    SampleKind, Ty, ValueId,
};

/// What the readers of descriptors are lowered with.
pub(super) struct Lowering<'a> {
    pub(super) carriers: &'a Carriers,
    pub(super) leaves: &'a mut RecordLeaves,
    pub(super) places: &'a mut Places,
    pub(super) raw: RawState,
}

struct MemInfo {
    space: MemSpace,
    op: MemOp,
    descriptor: Option<ValueId>,
    sampler: Option<ValueId>,
    has_format: bool,
    desc_ty: Option<Ty>,
    texel: HostTexel,
    storage: bool,
    sampler_immediate: bool,
}

/// Lowers every live reader; returns the values that take the place of masked loads.
pub(super) fn lower_consumers(
    host: &mut HostModule,
    live: &[bool],
    carriers: &Carriers,
    leaves: &mut RecordLeaves,
    places: &mut Places,
) -> Result<FxMap<ValueId, ValueId>, V2Error> {
    let mut loaded_of: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    for (i, v) in host.module.values.iter().enumerate() {
        if live.get(i).copied().unwrap_or(false)
            && let Op::Loaded(EffectId(eff)) = v.op
        {
            loaded_of.entry(eff).or_default().push(ValueId(i as u32));
        }
    }
    let raw = RawState::new(loaded_of);
    let mut low = Lowering { carriers, leaves, places, raw };
    for bi in 0..host.module.blocks.len() {
        low.places.start_block(bi);
        low.raw.start_block();
        let insts: Vec<ValueId> = host.module.blocks[bi].instructions.clone();
        for id in insts {
            if !live.get(id.index()).copied().unwrap_or(false) {
                continue;
            }
            match &host.module.values[id.index()].op {
                Op::Mem(a) => {
                    let info = extract_mem_info(host, a);
                    lower_mem_consumer(host, id, &info, &mut low)?;
                }
                Op::DescWord { desc, word } => {
                    let (desc, word) = (*desc, *word);
                    lower_desc_word_consumer(host, id, desc, word, &mut low)?;
                }
                _ => {}
            }
        }
    }
    Ok(low.raw.loaded_replacements)
}

fn extract_mem_info(host: &HostModule, a: &MemAccess) -> MemInfo {
    let m = &host.module;
    let desc_ty = a.descriptor.map(|d| m.values[d.index()].ty);
    let storage = a.descriptor.is_some_and(|d| is_storage_view(m, a, d));
    let texel = resolve_mem_texel(host, a);
    let sampler_immediate = a.sampler.is_some_and(|s| m.immediate_sampler_words(s).is_some());
    MemInfo {
        space: a.space,
        op: a.op,
        descriptor: a.descriptor,
        sampler: a.sampler,
        has_format: a.format.is_some(),
        desc_ty,
        texel,
        storage,
        sampler_immediate,
    }
}

fn lower_mem_consumer(
    host: &mut HostModule,
    id: ValueId,
    info: &MemInfo,
    low: &mut Lowering<'_>,
) -> Result<(), V2Error> {
    if host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.by_address) {
        return lower_constants(host, id, low);
    }
    let mut new_desc: Option<ValueId> = None;
    let mut new_samp: Option<ValueId> = None;

    if matches!(info.space, MemSpace::Buffer | MemSpace::Scalar) && info.op != MemOp::Bvh {
        if let Some(d) = info.descriptor
            && let Some(c) = low.carriers.of[d.index()]
        {
            match host.mem_meta.desc_repr[d.index()] {
                Some(DescRepr::Slot)
                    if info.has_format || info.desc_ty == Some(Ty::Desc(DescKind::TypedBuffer)) =>
                {
                    let key =
                        HandleKey::TypedBuffer { texel: info.texel, storage: info.storage };
                    let of = slot_of(host, view_group_of(host, id));
                    new_desc = Some(emit_bind_handle_pair(host, low, id, d, c, key, of));
                }
                Some(DescRepr::Slot | DescRepr::Bda)
                    if !info.has_format && info.desc_ty == Some(Ty::Desc(DescKind::Buffer)) =>
                {
                    lower_raw_buffer_mem(host, id, d, c, low)?;
                }
                _ => {}
            }
        }
    } else if info.space == MemSpace::Image
        && info.op != MemOp::Bvh
        && let Some(d) = info.descriptor
        && host.mem_meta.desc_repr[d.index()] == Some(DescRepr::Slot)
        && let Some(c) = low.carriers.of[d.index()]
    {
        let atomic64 = host.mem_meta.desc_flags[d.index()].contains(DescFlags::ATOMIC64_IMG);
        if matches!(info.op, MemOp::Atomic { .. }) || (info.storage && atomic64) {
            if let Some(Ty::Desc(kind)) = info.desc_ty {
                new_desc = Some(emit_slot_desc_pair(host, low, id, d, c, kind));
            }
        } else {
            let depth = matches!(
                info.op,
                MemOp::Image(
                    ImageOp::Sample { kind: SampleKind::Compare, .. }
                        | ImageOp::Gather4 { kind: SampleKind::Compare, .. }
                )
            );
            let key = match info.desc_ty {
                Some(Ty::Desc(DescKind::Image(shape))) => Some(HandleKey::Image {
                    dim: shape.dim,
                    arrayed: shape.arrayed,
                    msaa: shape.msaa,
                    depth,
                    texel: info.texel,
                    storage: info.storage,
                }),
                Some(Ty::Desc(DescKind::TypedBuffer)) => {
                    Some(HandleKey::TypedBuffer { texel: info.texel, storage: info.storage })
                }
                _ => None,
            };
            if let Some(key) = key {
                let of = slot_of(host, view_group_of(host, id));
                new_desc = Some(emit_bind_handle_pair(host, low, id, d, c, key, of));
            }
        }
    }

    let leftover_desc = if new_desc.is_none() {
        match &host.module.values[id.index()].op {
            Op::Mem(a) => a.descriptor,
            _ => None,
        }
    } else {
        None
    };
    if let Some(d) = leftover_desc
        && let Some(c) = low.carriers.of[d.index()]
    {
        match host.mem_meta.desc_repr[d.index()] {
            Some(DescRepr::Bda) => return Err(refuse_at(host.module.values[id.index()].offset, ROOT_SPACE)),
            Some(DescRepr::Slot) => {
                let desc_ty = host.module.values[d.index()].ty;
                if let Ty::Desc(kind) = desc_ty {
                    new_desc = Some(emit_slot_desc_pair(host, low, id, d, c, kind));
                }
            }
            None => {}
        }
    }

    if let Some(s) = info.sampler
        && !info.sampler_immediate
        && host.mem_meta.desc_repr[s.index()] == Some(DescRepr::Slot)
        && let Some(c) = low.carriers.of[s.index()]
    {
        let sh = emit_bind_handle_pair(host, low, id, s, c, HandleKey::Sampler, SlotOf::Sampler);
        new_samp = Some(sh);
    }

    if (new_desc.is_some() || new_samp.is_some())
        && let Op::Mem(a) = &mut host.module.values[id.index()].op
    {
        if let Some(bh) = new_desc {
            a.descriptor = Some(bh);
        }
        if let Some(sh) = new_samp {
            a.sampler = Some(sh);
        }
    }
    Ok(())
}

fn lower_desc_word_consumer(host: &mut HostModule, id: ValueId, desc: ValueId, word: DescWord, low: &mut Lowering<'_>) -> Result<(), V2Error> {
    let Some(c) = low.carriers.of[desc.index()] else { return Ok(()) };
    let Some(repr) = host.mem_meta.desc_repr[desc.index()] else { return Ok(()) };
    let Ty::Desc(kind) = host.module.values[desc.index()].ty else { return Ok(()) };
    let op = match (word, repr, kind) {
        (DescWord::BufferRecords, DescRepr::Bda, _) | (DescWord::BufferRecords, DescRepr::Slot, DescKind::Buffer) => {
            low.leaves.records(&mut LeafCx::at(host, low.places, id), c)?
        }
        (DescWord::BufferRecords, DescRepr::Slot, DescKind::TypedBuffer) => {
            let texel = resolve_desc_texel(host, desc);
            let storage = resource_of(&host.module, desc) == Some(ResourceType::Uav);
            let key = HandleKey::TypedBuffer { texel, storage };
            let of = slot_of(host, desc_group(host, desc));
            Op::DescWord { desc: emit_bind_handle_pair(host, low, id, desc, c, key, of), word }
        }
        (DescWord::Image(1..=4), DescRepr::Slot, DescKind::Image(shape)) => {
            let texel = resolve_desc_texel(host, desc);
            let storage = resource_of(&host.module, desc) == Some(ResourceType::Uav);
            let ImageShape { dim, arrayed, msaa } = shape;
            let key = HandleKey::Image { dim, arrayed, msaa, depth: false, texel, storage };
            let of = slot_of(host, desc_group(host, desc));
            Op::DescWord { desc: emit_bind_handle_pair(host, low, id, desc, c, key, of), word }
        }
        (DescWord::BufferAddress(half @ (0 | 1)), _, _) => {
            low.leaves.title_address(&mut LeafCx::at(host, low.places, id), c, half)?
        }
        _ => return Ok(()),
    };
    host.module.values[id.index()].op = op;
    Ok(())
}

fn emit_bind_handle_pair(host: &mut HostModule, low: &mut Lowering<'_>, anchor: ValueId, desc: ValueId, c: Carrier, key: HandleKey, of: SlotOf) -> ValueId {
    emit_stand_in_pair(host, low, anchor, (desc, c), of, handle_ty(key), |slot| HostOp::BindHandle { slot, key })
}

fn emit_slot_desc_pair(host: &mut HostModule, low: &mut Lowering<'_>, anchor: ValueId, desc: ValueId, c: Carrier, kind: DescKind) -> ValueId {
    emit_stand_in_pair(host, low, anchor, (desc, c), SlotOf::View, Ty::Desc(kind), |slot| HostOp::SlotDesc { slot, kind })
}

/// The descriptor value `make` gives for `desc`'s slot, and the one of its high half.
fn emit_stand_in_pair(
    host: &mut HostModule,
    low: &mut Lowering<'_>,
    anchor: ValueId,
    (desc, c): (ValueId, Carrier),
    of: SlotOf,
    ty: Ty,
    make: impl Fn(ValueId) -> HostOp,
) -> ValueId {
    let mut cx = LeafCx::at(host, low.places, anchor);
    let mut stand_in = |desc: ValueId, c: Carrier| {
        let slot = low.leaves.slot(&mut cx, c, of);
        // A typed or image view of a constant buffer is no raw view without a shift.
        let flags = cx.flags(desc).without(DescFlags::SHIFT_ZERO);
        let owner = owner_of(cx.host, slot);
        let id = cx.cached(ty, make(slot), owner, flags);
        cx.host.mem_meta.desc_repr[id.index()] = Some(DescRepr::Slot);
        cx.add_flags(id, flags);
        id
    };
    let made = stand_in(desc, c);
    if let Some((desc_hi, hi)) = low.carriers.twin(desc, c) {
        let made_hi = stand_in(desc_hi, hi);
        pair_if_twins(host, made, made_hi);
    }
    made
}

fn handle_ty(key: HandleKey) -> Ty {
    match key {
        HandleKey::Image { dim, arrayed, msaa, .. } => {
            Ty::Desc(DescKind::Image(ImageShape { dim, arrayed, msaa }))
        }
        HandleKey::TypedBuffer { .. } => Ty::Desc(DescKind::TypedBuffer),
        HandleKey::Sampler => Ty::Desc(DescKind::Sampler),
    }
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

pub(super) fn const_entry(m: &Module, d: ValueId) -> Option<u32> {
    match &m.values[d.index()].op {
        Op::Descriptor(
            ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. },
        ) => match &m.values[index.index()].op {
            Op::Bits(k) => u32::try_from(*k).ok(),
            _ => None,
        },
        _ => None,
    }
}

fn view_group_for_mem(m: &Module, a: &MemAccess) -> Option<ViewGroup> {
    if matches!(a.op, MemOp::Atomic { .. } | MemOp::Bvh)
        || !matches!(a.space, MemSpace::Image | MemSpace::Buffer)
    {
        return None;
    }
    let view = a.view?;
    Some((view.origin, a.descriptor.and_then(|d| const_entry(m, d))))
}

fn view_group_of(host: &HostModule, access: ValueId) -> Option<ViewGroup> {
    match &host.module.values[access.index()].op {
        Op::Mem(a) => view_group_for_mem(&host.module, a),
        _ => None,
    }
}

fn slot_of(host: &HostModule, group: Option<ViewGroup>) -> SlotOf {
    if group.is_some_and(|group| host.mem_meta.half_views.contains(&group)) { SlotOf::Halves } else { SlotOf::View }
}

fn resolve_mem_texel(host: &HostModule, a: &MemAccess) -> HostTexel {
    let own = access_texel(a);
    match (view_group_for_mem(&host.module, a), own) {
        (Some(group), Some(own)) => {
            if host.mem_meta.half_views.contains(&group) {
                HostTexel::Uint
            } else {
                host.mem_meta
                    .view_texels
                    .get(&group)
                    .copied()
                    .map_or(own, |g| texel_join(g, own))
            }
        }
        (Some(group), None) => {
            if host.mem_meta.half_views.contains(&group) {
                HostTexel::Uint
            } else {
                host.mem_meta.view_texels.get(&group).copied().unwrap_or(HostTexel::Float)
            }
        }
        (None, own) => own.unwrap_or(HostTexel::Float),
    }
}

fn desc_group(host: &HostModule, desc: ValueId) -> Option<ViewGroup> {
    let origin = match &host.module.values[desc.index()].op {
        Op::Descriptor(ResourceProvenance::Table { slot, .. }) => OriginKey::Table { slot: *slot },
        Op::Descriptor(ResourceProvenance::Heap { .. }) => OriginKey::Heap,
        _ => return None,
    };
    Some((origin, const_entry(&host.module, desc)))
}

fn resolve_desc_texel(host: &HostModule, desc: ValueId) -> HostTexel {
    let Some(group) = desc_group(host, desc) else { return HostTexel::Float };
    if host.mem_meta.half_views.contains(&group) {
        HostTexel::Uint
    } else {
        host.mem_meta.view_texels.get(&group).copied().unwrap_or(HostTexel::Float)
    }
}

fn is_storage_view(m: &Module, a: &MemAccess, d: ValueId) -> bool {
    let writes =
        matches!(a.op, MemOp::Atomic { .. } | MemOp::Store | MemOp::Image(ImageOp::Store { .. }));
    writes
        || a.view.is_some_and(|k| matches!(k.role, AccessRole::Write | AccessRole::Atomic))
        || resource_of(m, d) == Some(ResourceType::Uav)
}
