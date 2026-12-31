use super::record_fields::RecordField;
use super::*;
use crate::v2::contracts::FloatContract;
use crate::v2::ir::ResourceProvenance;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Class {
    Lds,
    Gds,
    Global,
    Flat,
}

fn class(space: MemSpace) -> Option<Class> {
    match space {
        MemSpace::Private | MemSpace::CodeConst => None,
        MemSpace::Lds => Some(Class::Lds),
        MemSpace::Gds => Some(Class::Gds),
        MemSpace::Flat => Some(Class::Flat),
        MemSpace::Buffer | MemSpace::Global | MemSpace::Image | MemSpace::Scalar => {
            Some(Class::Global)
        }
    }
}

fn overlap(a: Class, b: Class) -> bool {
    a == b || a == Class::Flat || b == Class::Flat
}

/// Proven non-buffer image texture (never `TypedBuffer`, never `Buffer`, never descriptor-less): matches `gvn.rs:371`.
pub(super) fn is_image_texture(m: &Module, a: &MemAccess) -> bool {
    a.space == MemSpace::Image
        && a.descriptor.is_some_and(|d| {
            matches!(m.values.get(d.index()).map(|v| v.ty), Some(Ty::Desc(DescKind::Image(_))))
        })
}

/// Proven buffer/scalar/global memory view (never `DescKind::Image`, never unknown).
fn is_buffer_view(m: &Module, a: &MemAccess) -> bool {
    match a.space {
        MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global => true,
        MemSpace::Image => a.descriptor.is_some_and(|d| {
            matches!(
                m.values.get(d.index()).map(|v| v.ty),
                Some(Ty::Desc(DescKind::Buffer | DescKind::TypedBuffer))
            )
        }),
        _ => false,
    }
}

struct AccessInfo {
    is_write: bool,
    lds_span: Option<(u64, u64)>,
    is_img: bool,
    is_buf: bool,
    res_kind: Option<ResourceType>,
    cyclic: bool,
    single_lane: bool,
    mask_stable: bool,
    key_stable: bool,
    field: Option<RecordField>,
}

fn accesses_overlap_info(
    m: &Module,
    a: &Access,
    ia: &AccessInfo,
    b: &Access,
    ib: &AccessInfo,
    has_flat_write: bool,
) -> bool {
    if !overlap(a.class, b.class) {
        return false;
    }
    if !has_flat_write
        && let (Some((lo_a, hi_a)), Some((lo_b, hi_b))) = (ia.lds_span, ib.lds_span)
        && (hi_a <= lo_b || hi_b <= lo_a)
    {
        return false;
    }
    if !has_flat_write && a.class == Class::Global && b.class == Class::Global {
        if (ia.is_img && ib.is_buf) || (ib.is_img && ia.is_buf) {
            return false;
        }
        if ia.is_img
            && ib.is_img
            && let (Some(da), Some(db)) = (a.access.descriptor, b.access.descriptor)
        {
            let srv_read_of_uav = (!ia.is_write
                && ia.res_kind == Some(ResourceType::Srv)
                && ib.res_kind == Some(ResourceType::Uav))
                || (!ib.is_write
                    && ib.res_kind == Some(ResourceType::Srv)
                    && ia.res_kind == Some(ResourceType::Uav));
            if srv_read_of_uav && distinct_bindings(m, da, db) {
                return false;
            }
        }
        if let (Some(fa), Some(fb)) = (&ia.field, &ib.field)
            && fa.disjoint(fb)
        {
            return false;
        }
    }
    true
}

/// True when at most one lane of any guest wave can be active in `mask`.
fn single_active_lane(m: &Module, mask: ValueId, varying: Option<&[bool]>) -> bool {
    fn walk(m: &Module, root: ValueId, id: ValueId, varying: Option<&[bool]>, depth: u8, seen: &mut FxSet<ValueId>) -> bool {
        if depth == 0 || !seen.insert(id) {
            return false;
        }
        let Some(v) = m.values.get(id.index()) else {
            return false;
        };
        match &v.op {
            Op::Bits(b) => b.count_ones() <= 1,
            Op::Mask(MaskOp::And, a) => a.as_slice().iter().any(|&x| walk(m, root, x, varying, depth - 1, seen)),
            Op::Mask(MaskOp::AndN2, a) => a.as_slice().first().is_some_and(|&x| walk(m, root, x, varying, depth - 1, seen)),
            Op::Mask(MaskOp::Ballot, a) => {
                let &[cond] = a.as_slice() else { return false };
                let Some(cv) = m.values.get(cond.index()) else { return false };
                let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) = &cv.op else { return false };
                let &[x, y] = args.as_slice() else { return false };
                let is_uni = |z: ValueId| is_wave_uniform(m, z, varying);
                let lane_unique = |z: ValueId| {
                    if own_lane_under(m, z, Some(root)) {
                        return true;
                    }
                    matches!(m.values.get(z.index()).map(|v| &v.op), Some(Op::Sys(SysValue::LocalId(0))))
                        && m.workgroup_size.is_some_and(|[dx, dy, dz]| {
                            (dy == 1 && dz == 1)
                                || (dx >= u32::from(m.guest.lanes()) && dx % u32::from(m.guest.lanes()) == 0)
                        })
                };
                (lane_unique(x) && is_uni(y)) || (lane_unique(y) && is_uni(x))
            }
            _ => false,
        }
    }
    walk(m, mask, mask, varying, 12, &mut FxSet::default())
}

/// Each lane touches only bytes no other lane of the same access touches.
#[cfg(test)]
pub(in crate::v2) fn lane_private(m: &Module, a: &MemAccess) -> bool {
    lane_private_with(m, a, None)
}

#[cfg(test)]
pub(in crate::v2) fn lane_private_with(m: &Module, a: &MemAccess, varying: Option<&[bool]>) -> bool {
    single_active_lane(m, a.lanes.0, varying)
        || lane_keys_with(m, a, varying).is_some_and(|ks| keys_disjoint(&ks, &ks))
}

pub(super) fn writes(a: &MemAccess) -> bool {
    matches!(
        a.op,
        MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. })
    )
}

/// A device-memory atomic: hardware gives its lanes no order, so a split need not keep one (LDS, GDS and flat, which may hit LDS, keep F387).
pub(in crate::v2) fn lanes_unordered_atomic(a: &MemAccess) -> bool {
    matches!(a.op, MemOp::Atomic { .. }) && class(a.space) == Some(Class::Global)
}

/// A device-memory store (`Class::Global`, never LDS/GDS/Flat): VMEM gives lanes within one instruction no order.
pub(in crate::v2) fn lanes_unordered_store(a: &MemAccess) -> bool {
    matches!(a.op, MemOp::Store | MemOp::Image(ImageOp::Store { .. })) && class(a.space) == Some(Class::Global)
}

/// Same-instruction lane order cannot change the result.
pub(in crate::v2) fn order_free(a: &MemAccess) -> bool {
    lanes_unordered_atomic(a) || matches!(
        a.op,
        MemOp::Atomic {
            returns: false,
            op: AtomicOp::Add
                | AtomicOp::Sub
                | AtomicOp::And
                | AtomicOp::Or
                | AtomicOp::Xor
                | AtomicOp::SMin
                | AtomicOp::UMin
                | AtomicOp::SMax
                | AtomicOp::UMax
        }
    ) || !writes(a)
}

/// Two LDS dword atomics whose order nothing observes: one commutative op, neither returning its old value.
pub(in crate::v2) fn lds_atomics_commute(m: &Module, a: &MemAccess, b: &MemAccess) -> bool {
    let dword_atomic = |x: &MemAccess| {
        x.space == MemSpace::Lds
            && matches!(x.op, MemOp::Atomic { .. })
            && order_free(x)
            && x.data.as_slice().first().and_then(|d| m.values.get(d.index())).and_then(|v| v.ty.bits()) == Some(32)
    };
    a.op == b.op && dword_atomic(a) && dword_atomic(b)
}

pub(in crate::v2) struct Access<'a> {
    pub id: ValueId,
    pub access: &'a MemAccess,
    class: Class,
    keys: Option<([LaneKey; 2], usize)>,
}

pub(in crate::v2) fn accesses<'a>(m: &'a Module, observed: &[bool], varying: Option<&[bool]>) -> Vec<Access<'a>> {
    m.values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| match &v.op {
            Op::Mem(a) if observed[i] => Some(Access {
                id: ValueId(i as u32),
                access: a,
                class: class(a.space)?,
                keys: lane_keys_with(m, a, varying),
            }),
            _ => None,
        })
        .collect()
}

/// CFG facts the per-access proofs share: placements, strict block reachability, and barrier-free reach.
pub(in crate::v2) struct VisitFacts<'m> {
    m: &'m Module,
    at: Vec<Option<(usize, usize)>>,
    reach: ReachTable,
    fenceless: Fenceless,
}

impl<'m> VisitFacts<'m> {
    pub(in crate::v2) fn new(m: &'m Module) -> Self {
        Self { m, at: positions(m), reach: ReachTable::new(m), fenceless: Fenceless::new(m) }
    }

    pub(super) fn module(&self) -> &'m Module {
        self.m
    }

    pub(in crate::v2) fn block_of(&self, id: ValueId) -> Option<usize> {
        self.at.get(id.index()).copied().flatten().map(|(b, _)| b)
    }

    /// Some path of at least one edge leads from `from` to `to`.
    pub(in crate::v2) fn reaches(&self, from: usize, to: usize) -> bool {
        self.reach.reaches(from, to)
    }

    /// Both placed accesses can run after each other.
    pub(in crate::v2) fn recur(&self, a: ValueId, b: ValueId) -> bool {
        self.block_of(a).zip(self.block_of(b)).is_some_and(|(a, b)| self.reaches(a, b) && self.reaches(b, a))
    }

    /// `block` can run again after itself, so one access may execute more than once per lane.
    pub(in crate::v2) fn cyclic(&self, block: usize) -> bool {
        self.reach.reaches(block, block)
    }

    fn cyclic_at(&self, id: ValueId) -> bool {
        self.block_of(id).is_some_and(|b| self.cyclic(b))
    }

    /// `then` may run after `first` in one invocation; an unplaced value may run anywhere.
    pub(super) fn can_follow(&self, first: ValueId, then: ValueId) -> bool {
        let place = |x: ValueId| self.at.get(x.index()).copied().flatten();
        let (Some((fb, fi)), Some((tb, ti))) = (place(first), place(then)) else {
            return true;
        };
        if fb == tb { fi < ti || self.cyclic(fb) } else { self.reach.reaches(fb, tb) }
    }

    /// Every path from just after `from` to `to` crosses a workgroup barrier.
    pub(in crate::v2) fn separated(&self, from: ValueId, to: ValueId) -> bool {
        let place = |x: ValueId| self.at.get(x.index()).copied().flatten();
        !place(from).zip(place(to)).is_some_and(|(f, t)| self.fenceless.reaches(self.m, f, t))
    }

    /// `id` evaluates to one fixed value across every visit of `access_block` (outside all enclosing cycles and never defined in a cycle).
    pub(in crate::v2) fn loop_invariant(&self, access_block: usize, id: ValueId) -> bool {
        self.invariant(access_block, id, 12)
    }

    fn invariant(&self, access_block: usize, id: ValueId, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        let Some(v) = self.m.values.get(id.index()) else {
            return false;
        };
        if v.guard.is_some() {
            return false;
        }
        if let Some(bb) = self.block_of(id)
            && !self.reach.reaches(access_block, bb)
            && !self.cyclic(bb)
        {
            return true;
        }
        let inv = |x: ValueId| self.invariant(access_block, x, depth - 1);
        match &v.op {
            Op::Bits(_)
            | Op::Input(Input::UserSgpr(_))
            | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::WaveInGroup) => true,
            Op::Bitcast(x) => inv(*x),
            Op::Int(_, args) => args.as_slice().iter().all(|&x| inv(x)),
            Op::Select { condition, yes, no } => inv(*condition) && inv(*yes) && inv(*no),
            Op::Extract { value, .. } => inv(*value),
            Op::Compose(args) => args.iter().all(|&x| inv(x)),
            // The guest cannot rewrite its descriptor tables, so one index names one view.
            Op::Descriptor(ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_)) => true,
            Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) => inv(*index),
            _ => false,
        }
    }

    /// Each of `values` keeps one value across every visit of access `id`.
    pub(super) fn stable(&self, id: ValueId, values: impl IntoIterator<Item = ValueId>) -> bool {
        let block = self.block_of(id);
        values.into_iter().all(|x| block.is_some_and(|b| self.loop_invariant(b, x)))
    }

    fn mask_stable(&self, id: ValueId, mask: ValueId) -> bool {
        self.block_of(id).is_some_and(|ab| !self.cyclic(ab) || self.loop_invariant(ab, mask))
    }

    fn private_with(&mut self, a: &Access, single_lane: bool, mask_stable: bool, key_stable: bool) -> bool {
        let lds = a.class == Class::Lds;
        if single_lane && (mask_stable || (lds && self.separated(a.id, a.id))) {
            return true;
        }
        let Some(ks) = a.keys.as_ref() else {
            return false;
        };
        keys_disjoint(ks, ks)
            && (key_stable
                || self.block_of(a.id).is_some_and(|b| !self.cyclic(b))
                || (lds && self.separated(a.id, a.id)))
    }

    fn private(&mut self, a: &Access, varying: Option<&[bool]>) -> bool {
        let single_lane = single_active_lane(self.m, a.access.lanes.0, varying);
        let mask_stable = single_lane && self.mask_stable(a.id, a.access.lanes.0);
        let key_stable = a.keys.as_ref().is_some_and(|ks| self.stable(a.id, ks.0[0].visit_values()));
        self.private_with(a, single_lane, mask_stable, key_stable)
    }
}

/// A plain store run once per lane whose address and data are wave-uniform: every lane writes the same bytes to the same place.
fn uniform_once(facts: &VisitFacts, reach: &[Reach], a: &Access) -> bool {
    if !matches!(a.access.op, MemOp::Store | MemOp::Image(ImageOp::Store { .. }))
        || !facts.block_of(a.id).is_some_and(|b| !facts.cyclic(b))
    {
        return false;
    }
    let mut all_uniform = true;
    for_each_addressing(a.access, |x| {
        all_uniform &= reach.get(x.index()) == Some(&Reach::Uniform);
    });
    all_uniform
}

/// A pair of accesses one split half may reorder against the other: `(earlier-or-equal, later)`.
#[cfg(test)]
pub(in crate::v2) fn hazard_pairs(
    m: &Module,
    observed: &[bool],
    reach: &[Reach],
) -> Vec<(ValueId, ValueId)> {
    hazard_pairs_with(m, observed, reach, None)
}

/// True when a store or atomic is provably lane-private across every execution visit (never races across loop visits without a barrier).
pub(in crate::v2) fn lane_private_across_visits(
    m: &Module,
    observed: &[bool],
    varying: Option<&[bool]>,
) -> Vec<bool> {
    let mut out = vec![false; m.values.len()];
    let mut facts = VisitFacts::new(m);
    for a in &accesses(m, observed, varying) {
        out[a.id.index()] = facts.private(a, varying);
    }
    out
}

pub(in crate::v2) fn hazard_pairs_with(
    m: &Module,
    observed: &[bool],
    reach: &[Reach],
    varying: Option<&[bool]>,
) -> Vec<(ValueId, ValueId)> {
    hazard_pairs_under(m, observed, reach, varying, FloatContract::Exact)
}

/// `hazard_pairs_with`, and under `NvObservation` also without pairs that touch different fields of one record array.
pub(in crate::v2) fn hazard_pairs_under(
    m: &Module,
    observed: &[bool],
    reach: &[Reach],
    varying: Option<&[bool]>,
    float: FloatContract,
) -> Vec<(ValueId, ValueId)> {
    pairs_in(&mut VisitFacts::new(m), observed, reach, varying, float == FloatContract::NvObservation)
}

pub(super) fn hazard_pairs_in(
    facts: &mut VisitFacts,
    observed: &[bool],
    reach: &[Reach],
    varying: Option<&[bool]>,
) -> Vec<(ValueId, ValueId)> {
    pairs_in(facts, observed, reach, varying, false)
}

fn pairs_in(
    facts: &mut VisitFacts,
    observed: &[bool],
    reach: &[Reach],
    varying: Option<&[bool]>,
    record_fields: bool,
) -> Vec<(ValueId, ValueId)> {
    let m = facts.m;
    let has_observed_write = m.values.iter().enumerate().any(|(i, v)| {
        observed[i] && matches!(&v.op, Op::Mem(a) if class(a.space).is_some() && writes(a))
    });
    if !has_observed_write {
        return Vec::new();
    }
    let list = accesses(m, observed, varying);
    let has_flat_write = m
        .values
        .iter()
        .any(|v| matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Flat && writes(a)));
    let mut single_cache: FxMap<ValueId, bool> = FxMap::default();
    let mut info = Vec::with_capacity(list.len());
    let mut writer_indices = Vec::new();
    for (i, a) in list.iter().enumerate() {
        let is_write = writes(a.access);
        if is_write {
            writer_indices.push(i);
        }
        let lds_span = if !has_flat_write && a.access.space == MemSpace::Lds {
            lds_span(m, a.access)
        } else {
            None
        };
        let is_img = !has_flat_write && a.class == Class::Global && is_image_texture(m, a.access);
        let is_buf = !has_flat_write && a.class == Class::Global && is_buffer_view(m, a.access);
        let res_kind = if is_img {
            a.access.descriptor.and_then(|d| resource_kind(m, d))
        } else {
            None
        };
        let cyclic = facts.cyclic_at(a.id);
        let single_lane = *single_cache
            .entry(a.access.lanes.0)
            .or_insert_with(|| single_active_lane(m, a.access.lanes.0, varying));
        let mask_stable = single_lane && facts.mask_stable(a.id, a.access.lanes.0);
        let key_stable = a.keys.as_ref().is_some_and(|ks| facts.stable(a.id, ks.0[0].visit_values()));
        let field = if record_fields { RecordField::of(facts, a.id, a.access, varying) } else { None };
        info.push(AccessInfo {
            is_write,
            lds_span,
            is_img,
            is_buf,
            res_kind,
            cyclic,
            single_lane,
            mask_stable,
            key_stable,
            field,
        });
    }
    if writer_indices.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..list.len() {
        let a = &list[i];
        let ia = &info[i];
        let check_pair = |facts: &mut VisitFacts, out: &mut Vec<(ValueId, ValueId)>, j: usize| {
            let b = &list[j];
            let ib = &info[j];
            if !accesses_overlap_info(m, a, ia, b, ib, has_flat_write) {
                return;
            }
            if ia.single_lane
                && a.access.lanes == b.access.lanes
                && ia.mask_stable
                && ib.mask_stable
            {
                return;
            }
            if let (Some(x), Some(y)) = (&a.keys, &b.keys)
                && keys_disjoint(x, y)
                && ia.key_stable
                && ib.key_stable
            {
                return;
            }
            let fenced = a.class == Class::Lds
                && b.class == Class::Lds
                && facts.separated(a.id, b.id)
                && facts.separated(b.id, a.id);
            if !fenced {
                out.push((a.id, b.id));
            }
        };
        if ia.is_write {
            if !facts.private_with(a, ia.single_lane, ia.mask_stable, ia.key_stable)
                && !order_free(a.access)
                && !(lanes_unordered_store(a.access) && !ia.cyclic)
                && !uniform_once(facts, reach, a)
            {
                out.push((a.id, a.id));
            }
            for j in (i + 1)..list.len() {
                check_pair(facts, &mut out, j);
            }
        } else {
            let start = writer_indices.partition_point(|&w| w <= i);
            for &j in &writer_indices[start..] {
                check_pair(facts, &mut out, j);
            }
        }
    }
    out
}

/// A Wave64 guest whose lanes are independent pixels or vertices the hardware may pack into any waves, so global memory never orders one half against the other.
pub(super) fn packed_items(m: &Module) -> bool {
    m.guest == Width::W64 && matches!(m.stage, HwStage::Ps | HwStage::Vs)
}

fn global(m: &Module, id: ValueId) -> bool {
    matches!(m.values.get(id.index()).map(|v| &v.op), Some(Op::Mem(a)) if class(a.space) == Some(Class::Global))
}

pub(super) fn filter_hazards(
    m: &Module,
    pairs: Vec<(ValueId, ValueId)>,
    waves_unordered: bool,
) -> Vec<ValueId> {
    let mut out: Vec<ValueId> = pairs
        .into_iter()
        .filter(|&(a, b)| !(waves_unordered && global(m, a) && global(m, b)))
        .map(|(_, b)| b)
        .collect();
    out.dedup();
    out
}

/// Later accesses of hazard pairs; `waves_unordered` drops global-only pairs, which guest waves never order either.
pub(super) fn hazards_with(
    m: &Module,
    observed: &[bool],
    reach: &[Reach],
    varying: Option<&[bool]>,
    waves_unordered: bool,
) -> Vec<ValueId> {
    filter_hazards(m, hazard_pairs_with(m, observed, reach, varying), waves_unordered)
}

