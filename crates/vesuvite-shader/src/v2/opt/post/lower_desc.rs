mod consumers;
mod leaves;
mod places;
mod range;
pub(in crate::v2) use range::{u32_range, u32_range_far};
mod raw_buffer;
mod record_facts;
mod record_leaves;
mod refused;
#[cfg(test)]
mod eval_tests;
#[cfg(test)]
mod join_and_h11_tests;
#[cfg(test)]
mod raw_buffer_tests;
#[cfg(test)]
mod raw_load_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod w20_tests;
#[cfg(test)]
mod w21_tests;

use self::leaves::{Carrier, Carriers, Part};
use self::places::{LeafCx, Places};
use self::record_leaves::RecordLeaves;

use super::{PostCtx, alloc_value};
use crate::ResourceType;
use crate::v2::contracts::{Phase, Refusal, V2Error, refuse_in_pass};
use crate::v2::host::{DescFlags, DescRepr, HostLivenessOpts, HostModule, HostRemap, SliceOwner};
use crate::v2::ir::{
    DescKind, DescriptorArm, FxMap, Module, Op, ResourceProvenance, TableBounds, Ty, UseSite,
    Value, ValueId,
};
use crate::v2::pass::PassSpec;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::lower_desc", Phase::Wave);

pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    if !host.mem_meta.sealed {
        return Err(refuse_in_pass(Phase::Wave, SPEC.name, "lower_desc requires sealed HostMemMeta"));
    }
    let old_v = host.module.values.len();
    let blocks = host.module.blocks.len();
    if host.mem_meta.desc_repr.len() != old_v || host.mem_meta.desc_flags.len() != old_v {
        return Err(refuse_in_pass(Phase::Wave, SPEC.name, "host mem_meta table length mismatch"));
    }
    if old_v == 0 || blocks == 0 {
        host.lowering_meta.desc_lowered = true;
        return Ok(HostRemap::identity(old_v, blocks));
    }

    let live = host.entry_liveness(HostLivenessOpts::LOWER_DESC, None);
    let block_of = value_blocks(&host.module);
    let orig_high_twin = host.high_twin.clone();

    validate_live_descriptors(host, &live, &block_of)?;
    let lowerable = compute_lowerable(host, &live, &block_of, &orig_high_twin);

    let k_high = ctx.options.ok_or_else(|| refuse_in_pass(Phase::Wave, SPEC.name, "lower_desc without the options"))?.k_high;
    refused::check(host, &live)?;
    let mut leaves = RecordLeaves::new(host, &live, k_high)?;
    let mut places = Places::default();
    let mut carriers = Carriers { of: vec![None; old_v], high: orig_high_twin };
    let mut block_phis: Vec<Vec<ValueId>> = vec![Vec::new(); blocks];

    // Pass 1: pre-allocate placeholder Op::Phi carriers for lowerable DescriptorPhi joins.
    let mut lowered_phis: Vec<ValueId> = Vec::new();
    for bi in 0..blocks {
        let insts: Vec<ValueId> = host.module.blocks[bi].instructions.clone();
        for id in insts {
            if !lowerable[id.index()] {
                continue;
            }
            let (offset, guard) = {
                let v = &host.module.values[id.index()];
                if !matches!(v.op, Op::DescriptorPhi(_)) {
                    continue;
                }
                (v.offset, v.guard)
            };
            let repr = host.mem_meta.desc_repr[id.index()].expect("lowerable phi has desc_repr");
            let ty = leaves.word_ty(repr);
            let owner = owner_of(host, id);
            let orig_flags = host.mem_meta.desc_flags[id.index()];
            let phi_id = alloc_value(
                host,
                Value { offset, ty, op: Op::Phi(Vec::new()), guard },
                owner,
            );
            propagate_slot_flags(host, phi_id, ty, orig_flags);
            block_phis[bi].push(phi_id);
            let parts = Part::ALL.map(|part| {
                leaves.carries(id, part).then(|| {
                    let made = alloc_value(host, Value { offset, ty: Ty::U32, op: Op::Phi(Vec::new()), guard }, owner);
                    block_phis[bi].push(made);
                    made
                })
            });
            carriers.of[id.index()] = Some(Carrier { word: phi_id, parts });
            lowered_phis.push(id);
        }
    }

    // Pass 2a: leaf descriptor carriers.
    let mut pending_selects: Vec<ValueId> = Vec::new();
    for bi in 0..blocks {
        let insts: Vec<ValueId> = host.module.blocks[bi].instructions.clone();
        for id in insts {
            if !lowerable[id.index()] || leaves.only_by_address(id) {
                continue;
            }
            let op = host.module.values[id.index()].op.clone();
            let mut cx = LeafCx::at(host, &mut places, id);
            let made = match op {
                Op::Descriptor(ResourceProvenance::Root { slot, .. }) => leaves.root(&mut cx, slot),
                Op::Descriptor(ResourceProvenance::Table { slot, index, kind, bounds }) => {
                    leaves.table(&mut cx, slot, bounds, index, kind)?
                }
                Op::Descriptor(ResourceProvenance::Heap { index, kind }) => leaves.pick(&mut cx, index, kind)?,
                Op::Select { .. } => {
                    pending_selects.push(id);
                    continue;
                }
                _ => continue,
            };
            carriers.of[id.index()] = Some(made);
        }
    }

    // Pass 2b: emit parallel Op::Select carriers in dependency order (block IDs need not be RPO).
    while !pending_selects.is_empty() {
        let mut next_pending = Vec::new();
        let mut progressed = false;
        for id in pending_selects {
            let (offset, guard, condition, yes, no) = match &host.module.values[id.index()] {
                Value { offset, guard, op: Op::Select { condition, yes, no }, .. } => {
                    (*offset, *guard, *condition, *yes, *no)
                }
                _ => continue,
            };
            let (Some(c_yes), Some(c_no)) = (carriers.of[yes.index()], carriers.of[no.index()]) else {
                next_pending.push(id);
                continue;
            };
            let repr = host.mem_meta.desc_repr[id.index()].expect("lowerable select has desc_repr");
            let ty = leaves.word_ty(repr);
            let owner = owner_of(host, id);
            let orig_flags = host.mem_meta.desc_flags[id.index()];
            let sel_id = alloc_value(
                host,
                Value { offset, ty, op: Op::Select { condition, yes: c_yes.word, no: c_no.word }, guard },
                owner,
            );
            propagate_slot_flags(host, sel_id, ty, orig_flags);
            places.put_before(id, sel_id);
            let parts = Part::ALL.map(|part| {
                let (yes, no) = c_yes.part(part).zip(c_no.part(part)).filter(|_| leaves.carries(id, part))?;
                let made = alloc_value(host, Value { offset, ty: Ty::U32, op: Op::Select { condition, yes, no }, guard }, owner);
                places.put_before(id, made);
                Some(made)
            });
            carriers.of[id.index()] = Some(Carrier { word: sel_id, parts });
            progressed = true;
        }
        if !progressed {
            break;
        }
        pending_selects = next_pending;
    }

    // Pass 3: populate placeholder Op::Phi arms with resolved carriers or entry-hoisted null constants.
    for id in lowered_phis {
        let Carrier { word: phi_id, parts } = carriers.of[id.index()].expect("phi carrier pre-allocated");
        let repr = host.mem_meta.desc_repr[id.index()].expect("lowerable phi has desc_repr");
        let desc_arms = match &host.module.values[id.index()].op {
            Op::DescriptorPhi(arms) => arms.clone(),
            _ => continue,
        };
        let mut phi_arms = Vec::with_capacity(desc_arms.len());
        let mut part_arms = parts.map(|_| Vec::new());
        for (edge, arm) in desc_arms {
            let val = match arm {
                DescriptorArm::Bound(b) => carriers.of[b.index()].expect("lowerable arm has carrier"),
                DescriptorArm::Dead(_) => leaves.dead(&mut LeafCx::at(host, &mut places, id), repr),
                DescriptorArm::Pending(_) => unreachable!("live pending arm refused before lowering"),
            };
            phi_arms.push((edge, val.word));
            for (part, arms) in Part::ALL.into_iter().zip(&mut part_arms).filter(|(part, _)| parts[*part as usize].is_some()) {
                let lost = || refuse_at(host.module.values[id.index()].offset, "an arm of a join without what its readers ask");
                arms.push((edge, val.part(part).ok_or_else(lost)?));
            }
        }
        host.module.values[phi_id.index()].op = Op::Phi(phi_arms);
        for (made, arms) in parts.into_iter().zip(part_arms) {
            if let Some(made) = made {
                host.module.values[made.index()].op = Op::Phi(arms);
            }
        }
    }

    for (&d_lo, &d_hi) in &carriers.high {
        if let (Some(c_lo), Some(c_hi)) = (carriers.of[d_lo.index()], carriers.of[d_hi.index()]) {
            pair_if_twins(host, c_lo.word, c_hi.word);
            for (lo, hi) in c_lo.parts.into_iter().zip(c_hi.parts).filter_map(|(lo, hi)| lo.zip(hi)) {
                pair_if_twins(host, lo, hi);
            }
        }
    }

    let loaded_replacements = consumers::lower_consumers(host, &live, &carriers, &mut leaves, &mut places)?;
    places.materialize(host, &block_phis);
    if !loaded_replacements.is_empty() {
        replace_loaded(host, &loaded_replacements);
    }

    host.lowering_meta.desc_lowered = true;
    Ok(HostRemap::grown(old_v, host.module.values.len(), blocks, blocks))
}

fn refuse_at(offset: usize, obligation: &'static str) -> V2Error {
    V2Error::Refused(Refusal {
        phase: Phase::Wave,
        pass: Some(SPEC.name),
        offset: Some(offset),
        obligation,
    })
}

fn owner_of(host: &HostModule, v: ValueId) -> SliceOwner {
    host.origin_of(v).map_or(SliceOwner::Shared, |o| o.owner)
}

fn pair_if_twins(host: &mut HostModule, lo: ValueId, hi: ValueId) {
    if lo != hi
        && !host.half_origin.is_empty()
        && owner_of(host, lo) == SliceOwner::Slice(0)
        && owner_of(host, hi) == SliceOwner::Slice(1)
        && host.origin_of(lo).map(|o| o.guest) == host.origin_of(hi).map(|o| o.guest)
    {
        host.high_twin.insert(lo, hi);
    }
}

fn propagate_slot_flags(host: &mut HostModule, id: ValueId, ty: Ty, orig_flags: DescFlags) {
    if ty == Ty::U32 {
        host.mem_meta.desc_flags[id.index()].insert(orig_flags);
    }
}

/// Everyone who reads a value of `replacements` reads its stand-in from now on, but the stand-in itself.
pub(super) fn replace_loaded(host: &mut HostModule, replacements: &FxMap<ValueId, ValueId>) {
    host.module.for_each_use_mut(|site, v| {
        if let Some(&masked) = replacements.get(v)
            && !matches!(site, UseSite::Operand(owner, _) if owner == masked)
        {
            *v = masked;
        }
    });
    for (&old, &new) in replacements {
        host.replace_metadata_uses(old, new);
    }
}

fn value_blocks(m: &Module) -> Vec<Option<usize>> {
    let mut out = vec![None; m.values.len()];
    for (bi, b) in m.blocks.iter().enumerate() {
        for &id in &b.instructions {
            if let Some(slot) = out.get_mut(id.index()) {
                *slot = Some(bi);
            }
        }
    }
    out
}

fn resource_of(m: &Module, v: ValueId) -> Option<ResourceType> {
    let mut seen = vec![v];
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
                    if !seen.contains(&b) {
                        seen.push(b);
                        work.push(b);
                    }
                }
            }
            Op::DescriptorPhi(arms) => {
                for (_, a) in arms {
                    if let DescriptorArm::Bound(b) = a
                        && !seen.contains(b)
                    {
                        seen.push(*b);
                        work.push(*b);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn validate_live_descriptors(
    host: &HostModule,
    live: &[bool],
    block_of: &[Option<usize>],
) -> Result<(), V2Error> {
    let m = &host.module;
    let desc_repr = &host.mem_meta.desc_repr;
    for (i, v) in m.values.iter().enumerate() {
        if !live[i] || block_of[i].is_none() || !matches!(v.ty, Ty::Desc(_)) {
            continue;
        }
        match &v.op {
            Op::Descriptor(ResourceProvenance::Root { .. }) => {
                if v.ty != Ty::Desc(DescKind::Buffer) {
                    return Err(refuse_at(v.offset, "root descriptor that is not a raw buffer"));
                }
            }
            Op::Descriptor(ResourceProvenance::Table { bounds: TableBounds::Unknown, .. }) => {
                return Err(refuse_at(v.offset, "descriptor table without bounds"));
            }
            Op::DescriptorPhi(arms) => {
                let mut seen_repr = desc_repr[i];
                for (_, arm) in arms {
                    match arm {
                        DescriptorArm::Pending(_) => {
                            return Err(refuse_at(v.offset, "pending descriptor arm"));
                        }
                        DescriptorArm::Bound(b) => {
                            if let Some(r) = desc_repr[b.index()] {
                                if seen_repr.replace(r).is_some_and(|old| old != r) {
                                    return Err(refuse_at(
                                        v.offset,
                                        "root and bindless descriptors meet at one join",
                                    ));
                                }
                            }
                        }
                        DescriptorArm::Dead(_) => {}
                    }
                }
            }
            Op::Select { yes, no, .. } => {
                let mut seen_repr = desc_repr[i];
                for b in [*yes, *no] {
                    if let Some(r) = desc_repr[b.index()] {
                        if seen_repr.replace(r).is_some_and(|old| old != r) {
                            return Err(refuse_at(
                                v.offset,
                                "root and bindless descriptors meet at one join",
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn compute_lowerable(
    host: &HostModule,
    live: &[bool],
    block_of: &[Option<usize>],
    orig_high_twin: &FxMap<ValueId, ValueId>,
) -> Vec<bool> {
    let m = &host.module;
    let desc_repr = &host.mem_meta.desc_repr;
    let mut lowerable = vec![false; m.values.len()];
    let mut joins = Vec::new();

    for (i, v) in m.values.iter().enumerate() {
        if !live[i] || block_of[i].is_none() || !matches!(v.ty, Ty::Desc(_)) {
            continue;
        }
        let id = ValueId(i as u32);
        let Some(repr) = desc_repr[i] else { continue };
        match &v.op {
            Op::Descriptor(ResourceProvenance::Root { .. }) => {
                lowerable[i] = repr == DescRepr::Bda && v.ty == Ty::Desc(DescKind::Buffer);
            }
            Op::Descriptor(ResourceProvenance::Table { bounds, .. }) => {
                lowerable[i] = repr == DescRepr::Slot && *bounds != TableBounds::Unknown;
            }
            Op::Descriptor(ResourceProvenance::Heap { .. }) => {
                lowerable[i] = repr == DescRepr::Slot;
            }
            Op::Descriptor(ResourceProvenance::ImmediateSampler(_)) => {}
            Op::Select { yes, no, .. } => {
                if m.immediate_sampler_words(id).is_none()
                    && desc_repr[yes.index()] == Some(repr)
                    && desc_repr[no.index()] == Some(repr)
                {
                    lowerable[i] = true;
                    joins.push(id);
                }
            }
            Op::DescriptorPhi(arms) => {
                if m.immediate_sampler_words(id).is_some() {
                    continue;
                }
                let arms_ok = arms.iter().all(|(_, a)| match a {
                    DescriptorArm::Bound(b) => desc_repr[b.index()] == Some(repr),
                    DescriptorArm::Dead(_) => true,
                    DescriptorArm::Pending(_) => false,
                });
                if arms_ok {
                    lowerable[i] = true;
                    joins.push(id);
                }
            }
            _ => {}
        }
    }

    // Greatest fixpoint so cyclic loop-header DescriptorPhis stay lowerable when all inputs are.
    loop {
        let mut changed = false;
        for &id in &joins {
            if !lowerable[id.index()] {
                continue;
            }
            let ok = match &m.values[id.index()].op {
                Op::Select { yes, no, .. } => lowerable[yes.index()] && lowerable[no.index()],
                Op::DescriptorPhi(arms) => arms.iter().all(|(_, a)| match a {
                    DescriptorArm::Bound(b) => lowerable[b.index()],
                    DescriptorArm::Dead(_) => true,
                    DescriptorArm::Pending(_) => false,
                }),
                _ => false,
            };
            if !ok {
                lowerable[id.index()] = false;
                changed = true;
            }
        }
        for (&lo, &hi) in orig_high_twin {
            if lowerable[lo.index()] != lowerable[hi.index()] {
                lowerable[lo.index()] = false;
                lowerable[hi.index()] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    lowerable
}
