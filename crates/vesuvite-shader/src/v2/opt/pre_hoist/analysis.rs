use super::super::super::cfg::Dominance;
use super::super::super::contracts::{D3_MAX_LOAD_WORDS, D3_OOB_SENTINEL_DWORD};
use super::super::super::ir::{
    Address, DescKind, FxMap, FxSet, MemAccess, MemOp, MemSpace, Module, Op, Ty, ValueId,
};
use super::super::gvn::{DescVn, Domain, IndexVn, WriteSummary, desc_vn};
use super::super::{Consts, Tree};
use super::{DescKey, DescPlan, LoadKey, Site};

/// Cached CFG predecessor list and natural loop map for `Tree`, valid across all rounds inside `settle`.
pub(in super::super) struct CfgCache {
    pub(in super::super) preds: Vec<Vec<usize>>,
    pub(in super::super) loops: LoopInfo,
}

impl CfgCache {
    pub(in super::super) fn compute(m: &Module, tree: &Tree) -> Self {
        let n_blocks = m.blocks.len();
        let mut preds = vec![Vec::new(); n_blocks];
        for (b, blk) in m.blocks.iter().enumerate() {
            if !tree.dom.reachable(b) {
                continue;
            }
            for e in blk.terminator.edges() {
                preds[e.to.0].push(b);
            }
        }
        let loops = LoopInfo::compute(m, &tree.dom, &preds);
        Self { preds, loops }
    }
}

/// Natural loop map for reachable blocks: each loop header's body, innermost loop per block, and nesting depth.
pub(in super::super) struct LoopInfo {
    pub(in super::super) bodies: FxMap<usize, FxSet<usize>>,
    pub(in super::super) inner: Vec<Option<usize>>,
    pub(in super::super) depth: Vec<usize>,
}

impl LoopInfo {
    fn compute(m: &Module, dom: &Dominance, preds: &[Vec<usize>]) -> Self {
        let n = m.blocks.len();
        let mut bodies: FxMap<usize, FxSet<usize>> = FxMap::default();
        let mut work = Vec::new();
        for (s, block) in m.blocks.iter().enumerate() {
            if !dom.reachable(s) {
                continue;
            }
            for e in block.terminator.edges() {
                let h = e.to.0;
                if !dom.dominates(h, s) {
                    continue;
                }
                let body = bodies.entry(h).or_insert_with(|| [h].into_iter().collect());
                work.clear();
                work.push(s);
                while let Some(x) = work.pop() {
                    if body.insert(x) {
                        work.extend(preds[x].iter().copied().filter(|&p| dom.reachable(p)));
                    }
                }
            }
        }
        let mut best: Vec<Option<(usize, usize)>> = vec![None; n];
        let mut depth = vec![0usize; n];
        for (&h, body) in &bodies {
            let rank = (body.len(), h);
            for &b in body {
                depth[b] += 1;
                if best[b].is_none_or(|cur| rank < cur) {
                    best[b] = Some(rank);
                }
            }
        }
        let inner = best.into_iter().map(|b| b.map(|(_, h)| h)).collect();
        Self { bodies, inner, depth }
    }

    /// True when `outer` strictly encloses `inner` (`None` encloses any `Some`, and `Some(o)` encloses `Some(i)` when `i` lies inside `o`).
    pub(super) fn strictly_encloses(&self, outer: Option<usize>, inner: Option<usize>) -> bool {
        match (outer, inner) {
            (None, Some(_)) => true,
            (Some(o), Some(i)) => o != i && self.bodies.get(&o).is_some_and(|b| b.contains(&i)),
            _ => false,
        }
    }
}

/// Lowest common dominator of reachable blocks `a` and `b`.
pub(super) fn lowest_common_dominator(dom: &Dominance, a: usize, b: usize) -> Option<usize> {
    let mut x = a;
    while !dom.dominates(x, b) {
        x = dom.idom(x)?;
    }
    Some(x)
}

/// Byte extent matching `emit_spirv::memory::mem_extent` for a load access.
fn load_bytes(a: &MemAccess) -> Option<u32> {
    if a.flags.byte {
        return Some(1);
    }
    let bits = a.result?.bits()?;
    Some(bits.div_ceil(8).max(2))
}

/// True when `v` is defined in a block dominating `target` (safe at the tail of `target`).
pub(super) fn dominates_tail(dom: &Dominance, def_block: &[usize], v: ValueId, target: usize) -> bool {
    def_block
        .get(v.index())
        .is_some_and(|&b| b != usize::MAX && dom.dominates(b, target))
}

/// Collects all blocks on paths from `target` to `sites` (and across `loop_body` for LICM) where the hoisted value is live,
/// or returns `false` as soon as `fits(block, span length so far)` refuses one.
#[allow(clippy::too_many_arguments)]
pub(super) fn hoisted_span(
    preds: &[Vec<usize>],
    dom: &Dominance,
    target: usize,
    sites: &[Site],
    loop_body: Option<&FxSet<usize>>,
    stamp: &mut [u32],
    mark: &mut u32,
    span: &mut Vec<usize>,
    work: &mut Vec<usize>,
    fits: impl Fn(usize, usize) -> bool,
) -> bool {
    *mark += 1;
    let m = *mark;
    span.clear();
    work.clear();
    let mut visit = |b: usize, span: &mut Vec<usize>, work: &mut Vec<usize>| {
        if stamp[b] != m {
            stamp[b] = m;
            span.push(b);
            work.push(b);
            return fits(b, span.len());
        }
        true
    };
    if let Some(body) = loop_body {
        for &b in body {
            if dom.dominates(target, b) && !visit(b, span, work) {
                return false;
            }
        }
    }
    for s in sites {
        if dom.dominates(target, s.block) && !visit(s.block, span, work) {
            return false;
        }
    }
    while let Some(b) = work.pop() {
        if b == target {
            continue;
        }
        for &p in &preds[b] {
            if dom.dominates(target, p) && !visit(p, span, work) {
                return false;
            }
        }
    }
    visit(target, span, work)
}

/// Plans how `desc_key` is available at `target`: reuse a dominating descriptor, or hoist an unguarded host-immutable `Op::Descriptor`.
pub(super) fn plan_descriptor(
    m: &Module,
    dom: &Dominance,
    def_block: &[usize],
    existing_descs: &FxMap<DescVn, Vec<ValueId>>,
    target: usize,
    desc_key: DescKey,
    sites: &[Site],
) -> Option<DescPlan> {
    match desc_key {
        DescKey::CodeConst => Some(DescPlan::None),
        DescKey::Value(d) => dominates_tail(dom, def_block, d, target).then_some(DescPlan::Existing(d)),
        DescKey::Prov(dvn) => {
            if let Some(d) = sites
                .iter()
                .filter_map(|s| s.desc)
                .find(|&d| dominates_tail(dom, def_block, d, target))
            {
                return Some(DescPlan::Existing(d));
            }
            if let Some(candidates) = existing_descs.get(&dvn)
                && let Some(&d) = candidates.iter().find(|&&d| dominates_tail(dom, def_block, d, target))
            {
                return Some(DescPlan::Existing(d));
            }
            match dvn {
                DescVn::Root { .. } => Some(DescPlan::Hoist(dvn)),
                DescVn::Table { index, .. } | DescVn::Heap { index, .. } => match index {
                    IndexVn::Const(Ty::U32, _) => Some(DescPlan::Hoist(dvn)),
                    IndexVn::Value(idx)
                        if m.values[idx.index()].guard.is_none() && dominates_tail(dom, def_block, idx, target) =>
                    {
                        Some(DescPlan::Hoist(dvn))
                    }
                    _ => None,
                },
                DescVn::Immediate(_) => None,
            }
        }
    }
}

/// Checks all fault-free, immutability, guard, and D3 sentinel preconditions and returns `(LoadKey, dwords)` if eligible.
pub(super) fn classify_load(
    m: &Module,
    writes: &WriteSummary,
    has_global_write: bool,
    id: ValueId,
) -> Option<(LoadKey, u32)> {
    let v = &m.values[id.index()];
    if v.guard.is_some() {
        return None;
    }
    let Op::Mem(a) = &v.op else {
        return None;
    };
    if a.op != MemOp::Load
        || (has_global_write && a.space != MemSpace::CodeConst)
        || a.guard.is_some()
        || a.sampler.is_some()
        || !a.data.as_slice().is_empty()
    {
        return None;
    }
    let t = v.op.traits();
    if t.volatile || t.derivative || t.helper_sensitive || t.collective {
        return None;
    }
    if a.flags.glc || a.flags.dlc || a.flags.tfe || a.flags.lwe || a.flags.non_uniform {
        return None;
    }
    let res_ty = a.result?;
    let bytes = load_bytes(a)?;
    let dwords = bytes.div_ceil(4);
    if dwords > D3_MAX_LOAD_WORDS {
        return None;
    }
    let Address::Offset {
        index: None,
        offset: None,
        soffset,
        constant,
    } = a.address
    else {
        return None;
    };
    if let Some(s) = soffset
        && (!matches!(a.space, MemSpace::Buffer | MemSpace::Scalar) || m.values[s.index()].guard.is_some())
    {
        return None;
    }
    let (desc, const_offset) = match a.space {
        MemSpace::Buffer | MemSpace::Scalar => {
            let desc_id = a.descriptor?;
            if a.format.is_some() || m.values[desc_id.index()].ty != Ty::Desc(DescKind::Buffer) {
                return None;
            }
            if writes.load_domain(m, None, a) != Domain::Immutable {
                return None;
            }
            let dv = &m.values[desc_id.index()];
            let dk = match (&dv.op, dv.guard) {
                (Op::Descriptor(prov), None) => DescKey::Prov(desc_vn(m, None, prov)),
                _ => DescKey::Value(desc_id),
            };
            (dk, u64::from(constant as u32))
        }
        MemSpace::CodeConst => {
            if a.descriptor.is_some() || constant < 0 {
                return None;
            }
            if writes.load_domain(m, None, a) != Domain::Immutable {
                return None;
            }
            (DescKey::CodeConst, constant as u64)
        }
        _ => return None,
    };
    let sentinel_bytes = u64::from(D3_OOB_SENTINEL_DWORD) << 2;
    if const_offset + 12 + u64::from(bytes) > sentinel_bytes {
        return None;
    }
    if ((const_offset + 12) >> 2) + u64::from(dwords) > u64::from(D3_OOB_SENTINEL_DWORD) {
        return None;
    }
    let lanes = if a.space == MemSpace::Scalar { None } else { Some(a.lanes) };
    Some((
        LoadKey {
            space: a.space,
            desc,
            constant,
            soffset,
            result: res_ty,
            dmask: a.dmask,
            flags: a.flags.identity(),
            lanes,
        },
        dwords,
    ))
}

pub(super) fn materialize_index(m: &mut Module, consts: &mut Consts, index: IndexVn) -> ValueId {
    match index {
        IndexVn::Const(ty, bits) => consts.get(m, ty, bits),
        IndexVn::Value(id) => id,
    }
}
