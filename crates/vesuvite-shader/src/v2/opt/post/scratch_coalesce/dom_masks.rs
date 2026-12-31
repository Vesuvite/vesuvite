use super::super::alloc_value;
use super::store_site;
use crate::v2::cfg::Dominance;
use crate::v2::ir::{Args, CmpOp, FxMap, FxSet, HostOp, IntOp, MaskOp, Module, Op, Scalar, ScratchLoadKind, Ty, Value, ValueId};
use crate::v2::wave::lower::{HostModule, SliceOwner};

/// A `MaskWords` publication whose one publish barrier follows it in its block.
#[derive(Clone, Copy)]
pub(super) struct DomMask {
    pub(super) block: usize,
    pub(super) store: ValueId,
    pub(super) barrier: ValueId,
}

/// A dominated re-publication of `dom`'s mask: its loads, rebuilt from `dom`'s words as SSA.
pub(super) struct Reuse {
    pub(super) dom: DomMask,
    /// `dom`'s unguarded `MaskWords` loads with no extra operand.
    pub(super) dom_loads: Vec<(ValueId, MaskOp)>,
    pub(super) loads: Vec<(ValueId, MaskOp)>,
}

/// A `MaskWords` load op rebuilt from the mask's `(lo, hi)` words without `Int64`.
pub(super) fn rebuildable(op: MaskOp) -> bool {
    matches!(op, MaskOp::Any | MaskOp::ToBits | MaskOp::FindLsb | MaskOp::Count | MaskOp::Half { .. })
}

/// Rewrites every planned dominated `MaskWords` re-publication from the dominating one's words in O(|block|); returns whether `host` mutated.
pub(super) fn apply_dominating_masks(
    host: &mut HostModule,
    plan: Vec<Reuse>,
    kept: &[bool],
    at: &[Option<(usize, usize)>],
    gone: &mut Vec<(ValueId, ValueId)>,
) -> bool {
    let mut halves: FxMap<ValueId, (ValueId, ValueId)> = FxMap::default();
    let mut insert_before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut insert_after: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut dirty = vec![false; host.module.blocks.len()];
    let mut mutated = false;
    for r in plan {
        let (lo, hi) = *halves.entry(r.dom.store).or_insert_with(|| {
            mask_halves(host, r.dom, &r.dom_loads, &mut insert_after, &mut dirty, &mut mutated)
        });
        for (l, op) in r.loads {
            let same = r.dom_loads.iter().find(|&&(_, o)| o == op).map(|&(d, _)| d).or(match op {
                MaskOp::Half { high } => Some(if high { hi } else { lo }),
                _ => None,
            });
            match same {
                Some(t) if !kept.get(l.index()).copied().unwrap_or(false) => gone.push((l, t)),
                _ => {
                    let block = at[l.index()].expect("load in a block").0;
                    rebuild_mask_load(host, block, l, op, lo, hi, &mut insert_before, &mut dirty);
                    mutated = true;
                }
            }
        }
    }
    for (b, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty {
            continue;
        }
        let orig = std::mem::take(&mut host.module.blocks[b].instructions);
        let mut next = Vec::with_capacity(orig.len());
        for id in orig {
            if let Some(ins) = insert_before.remove(&id) {
                next.extend(ins);
            }
            next.push(id);
            if let Some(ins) = insert_after.remove(&id) {
                next.extend(ins);
            }
        }
        host.module.blocks[b].instructions = next;
    }
    mutated
}

/// `dom`'s mask as two `u32` words: its existing halves, its `ToBits` load split, or fresh `Half` loads right after its barrier.
fn mask_halves(
    host: &mut HostModule,
    dom: DomMask,
    dom_loads: &[(ValueId, MaskOp)],
    insert_after: &mut FxMap<ValueId, Vec<ValueId>>,
    dirty: &mut [bool],
    mutated: &mut bool,
) -> (ValueId, ValueId) {
    let find = |op: MaskOp| dom_loads.iter().find(|&&(_, o)| o == op).map(|&(l, _)| l);
    let (lo, hi, bits) = (find(MaskOp::Half { high: false }), find(MaskOp::Half { high: true }), find(MaskOp::ToBits));
    let offset = host.module.values[dom.store.index()].offset;
    if let (Some(lo), Some(hi)) = (lo, hi) {
        return (lo, hi);
    }
    if let Some(w) = bits {
        let lo = alloc_value(host, Value { offset, ty: Ty::U32, op: Op::Extract { value: w, index: 0 }, guard: None }, SliceOwner::Shared);
        let hi = alloc_value(host, Value { offset, ty: Ty::U32, op: Op::Extract { value: w, index: 1 }, guard: None }, SliceOwner::Shared);
        insert_after.entry(w).or_default().extend([lo, hi]);
        dirty[dom.block] = true;
        *mutated = true;
        return (lo, hi);
    }
    let site = store_site(&host.module.values[dom.store.index()]).unwrap_or_default();
    let mut new_hi = None;
    let hi = hi.unwrap_or_else(|| {
        let kind = ScratchLoadKind::MaskWords { op: MaskOp::Half { high: true }, extra: None };
        let id = alloc_value(
            host,
            Value { offset, ty: Ty::U32, op: Op::Host(HostOp::ScratchLoad { site, slot: dom.store, kind }), guard: None },
            SliceOwner::Shared,
        );
        new_hi = Some(id);
        id
    });
    let mut new_lo = None;
    let lo = lo.unwrap_or_else(|| {
        let kind = ScratchLoadKind::MaskWords { op: MaskOp::Half { high: false }, extra: None };
        let id = alloc_value(
            host,
            Value { offset, ty: Ty::U32, op: Op::Host(HostOp::ScratchLoad { site, slot: dom.store, kind }), guard: None },
            SliceOwner::Shared,
        );
        new_lo = Some(id);
        id
    });
    if new_lo.is_some() || new_hi.is_some() {
        let list = insert_after.entry(dom.barrier).or_default();
        if let Some(id) = new_lo {
            list.push(id);
        }
        if let Some(id) = new_hi {
            list.push(id);
        }
        dirty[dom.block] = true;
        *mutated = true;
    }
    (lo, hi)
}

/// Rewrites load `l` in place as `op` over the mask words `(lo, hi)`, matching the emitter's 64-bit mask lowering.
#[allow(clippy::too_many_arguments)]
fn rebuild_mask_load(
    host: &mut HostModule,
    block: usize,
    l: ValueId,
    op: MaskOp,
    lo: ValueId,
    hi: ValueId,
    insert_before: &mut FxMap<ValueId, Vec<ValueId>>,
    dirty: &mut [bool],
) {
    let offset = host.module.values[l.index()].offset;
    let mut added = Vec::new();
    let mut add = |host: &mut HostModule, ty: Ty, op: Op| {
        let id = alloc_value(host, Value { offset, ty, op, guard: None }, SliceOwner::Shared);
        added.push(id);
        id
    };
    let int = |op: IntOp, a: &[ValueId]| Op::Int(op, Args::new(a));
    let eq = |a: ValueId, b: ValueId| Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[a, b]));
    let new = match op {
        MaskOp::Half { high } => Op::Bitcast(if high { hi } else { lo }),
        MaskOp::ToBits => Op::Bitcast(add(host, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]))),
        MaskOp::Any => {
            let or = add(host, Ty::U32, int(IntOp::Or, &[lo, hi]));
            let zero = add(host, Ty::U32, Op::Bits(0));
            Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[or, zero]))
        }
        MaskOp::Count => {
            let c_lo = add(host, Ty::U32, int(IntOp::PopCount, &[lo]));
            let c_hi = add(host, Ty::U32, int(IntOp::PopCount, &[hi]));
            int(IntOp::Add, &[c_lo, c_hi])
        }
        MaskOp::FindLsb => {
            let lo_lsb = add(host, Ty::U32, int(IntOp::FindLsb, &[lo]));
            let hi_lsb = add(host, Ty::U32, int(IntOp::FindLsb, &[hi]));
            let c32 = add(host, Ty::U32, Op::Bits(32));
            let zero = add(host, Ty::U32, Op::Bits(0));
            let none = add(host, Ty::U32, Op::Bits(u64::from(u32::MAX)));
            let hi32 = add(host, Ty::U32, int(IntOp::Add, &[hi_lsb, c32]));
            let lo_z = add(host, Ty::BOOL, eq(lo, zero));
            let hi_z = add(host, Ty::BOOL, eq(hi, zero));
            let hi_r = add(host, Ty::U32, Op::Select { condition: hi_z, yes: none, no: hi32 });
            Op::Select { condition: lo_z, yes: hi_r, no: lo_lsb }
        }
        other => unreachable!("not a rebuildable mask op: {other:?}"),
    };
    host.module.values[l.index()].op = new;
    if !added.is_empty() {
        insert_before.insert(l, added);
        dirty[block] = true;
    }
}

/// Each block's natural-loop headers: a value read after leaving one of `P`'s loops may come from an older iteration.
pub(super) fn loop_headers(m: &Module, dom: &Dominance) -> Vec<Vec<usize>> {
    let n = m.blocks.len();
    let mut back_edges = Vec::new();
    for (latch, blk) in m.blocks.iter().enumerate() {
        if !dom.reachable(latch) {
            continue;
        }
        for e in blk.terminator.edges() {
            let header = e.to.0;
            if dom.dominates(header, latch) {
                back_edges.push((latch, header));
            }
        }
    }
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); n];
    if back_edges.is_empty() {
        return out;
    }
    let mut preds = vec![Vec::new(); n];
    for (b, blk) in m.blocks.iter().enumerate() {
        for e in blk.terminator.edges() {
            preds[e.to.0].push(b);
        }
    }
    let mut work = Vec::new();
    for (latch, header) in back_edges {
        let mut body: FxSet<usize> = [header].into_iter().collect();
        work.clear();
        work.push(latch);
        while let Some(b) = work.pop() {
            if body.insert(b) {
                work.extend(preds[b].iter().copied());
            }
        }
        for b in body {
            if !out[b].contains(&header) {
                out[b].push(header);
            }
        }
    }
    out
}
