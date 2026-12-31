use super::{Action, Lanes, Step, pure_read};
use crate::HwStage;
use crate::v2::contracts::D3_MAX_LOAD_WORDS;
use crate::v2::ir::{
    Address, DescKind, DescriptorArm, FxSet, HostOp, ImageOp, IoOp, MaskOp, MemAccess, MemOp, MemSpace, Module,
    Op, ResourceProvenance, Ty, ValueId, Width,
};
use crate::v2::wave::dependence::compute;
use crate::v2::wave::lower::{HalfOrigin, SliceOwner, guest_key};
use crate::v2::wave::pairs::PairPlan;

/// Pure, non-coherent image read eligible for same-predicate guard coalescing.
pub(in crate::v2) fn pure_image_read_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Mem(m)
            if m.space == MemSpace::Image
                && matches!(
                    m.op,
                    MemOp::Image(
                        ImageOp::Sample { .. }
                            | ImageOp::Gather4 { .. }
                            | ImageOp::Load { .. }
                            | ImageOp::GetLod
                            | ImageOp::GetResinfo
                    )
                )
                && !m.flags.glc
                && !m.flags.dlc
                && !m.flags.tfe
                && !m.flags.lwe
    )
}

/// `PairPlan.shared` of the guest value host value `v` computes; host-only `SliceOwner::Shared` values are pair-shared.
pub(in crate::v2) fn pair_shared(pairs: &PairPlan, half_origin: &[HalfOrigin], v: ValueId) -> bool {
    if !half_origin.is_empty()
        && let Some(origin) = half_origin.get(v.index())
        && origin.guest.is_none()
    {
        return origin.owner == SliceOwner::Shared;
    }
    guest_key(half_origin, v).is_some_and(|g| pairs.shared.get(g.index()).copied().unwrap_or(false))
}

/// A guest-keyed `PairPlan` list test of the guest value host value `v` computes; `PairPlan` stays guest-keyed after `opt::post`.
pub(super) fn guest_in(pairs: &PairPlan, half_origin: &[HalfOrigin], v: ValueId, test: impl Fn(&PairPlan, ValueId) -> bool) -> bool {
    guest_key(half_origin, v).is_some_and(|g| test(pairs, g))
}

/// Every guest lane's own bit is set in `mask`, absent lanes of a partial compute wave included (a `LanePairs` half evaluates them).
pub(in crate::v2) fn own_lane_set(m: &Module, mask: ValueId) -> bool {
    own_lane_set_if_present(m, mask) && (!compute(m.stage) || whole_waves(m))
}

/// A compute group that fills every guest wave: no lane of any wave is absent.
pub(in crate::v2) fn whole_waves(m: &Module) -> bool {
    m.workgroup_size
        .and_then(|d| d.into_iter().try_fold(1u32, u32::checked_mul))
        .is_some_and(|n| n > 0 && n % m.guest.lanes() == 0)
}

/// Every running invocation's own lane bit is set in `mask` (pixel helpers exist only in quads with a live lane); absent lanes need not be.
fn own_lane_set_if_present(m: &Module, mask: ValueId) -> bool {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    match op(mask) {
        Some(Op::Mask(MaskOp::Launch, _)) => true,
        Some(Op::EntryExec) => m.stage != HwStage::Ps,
        Some(Op::Mask(MaskOp::Wqm, args)) => {
            m.stage == HwStage::Ps
                && args.as_slice().first().is_some_and(|&x| matches!(op(x), Some(Op::EntryExec)))
        }
        _ => false,
    }
}

/// How an effect predicate reads `LaneBit(mask)` as this lane's bool, without materializing the wave mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum LaneBool<'a> {
    Const(bool),
    /// `Ballot(c)`: this lane's `c`.
    Lane(ValueId),
    /// `PairBallot { lo, hi }`: low half's `lo`, high half's `hi`.
    PairLane(ValueId, ValueId),
    /// `And`, `Or`, `AndN2`, `OrN2`, `Xor` of two masks or `Not` of one, over their lane bools.
    Node(MaskOp, &'a [ValueId]),
    /// A mask phi: a bool phi of its arms' lane bools.
    Join,
    /// A mask select: a bool select over its arms' lane bools.
    Select(ValueId, ValueId, ValueId),
    /// Any other mask: test its bit in the wave mask.
    Word,
}

fn subgroup_ballot_pred(m: &Module, id: ValueId) -> Option<ValueId> {
    let Op::Extract { value, index: 0 } = &m.values.get(id.index())?.op else {
        return None;
    };
    match &m.values.get(value.index())?.op {
        Op::Host(HostOp::SubgroupBallot { pred }) => Some(*pred),
        _ => None,
    }
}

fn lowered_pair_ballot(m: &Module, args: &[ValueId]) -> Option<(ValueId, ValueId)> {
    let &[u64_v] = args else { return None };
    let Op::Compose(parts) = &m.values.get(u64_v.index())?.op else {
        return None;
    };
    let &[bl, bh] = parts.as_slice() else { return None };
    Some((subgroup_ballot_pred(m, bl)?, subgroup_ballot_pred(m, bh)?))
}

/// `None` in pixel shaders, whose host ballots may leave helper lanes out.
pub(in crate::v2) fn lane_bool(m: &Module, mask: ValueId) -> Option<LaneBool<'_>> {
    if m.stage == HwStage::Ps {
        return None;
    }
    let full = match m.guest {
        Width::W32 => u64::from(u32::MAX),
        Width::W64 => u64::MAX,
    };
    let v = &m.values[mask.index()];
    Some(match &v.op {
        _ if own_lane_set(m, mask) => LaneBool::Const(true),
        Op::Bits(0) => LaneBool::Const(false),
        Op::Bits(k) if *k == full => LaneBool::Const(true),
        Op::Mask(MaskOp::Ballot, args)
            if args.as_slice().len() == 1 && m.values[args.as_slice()[0].index()].ty == Ty::BOOL =>
        {
            LaneBool::Lane(args.as_slice()[0])
        }
        Op::Host(HostOp::PairBallot { lo, hi }) => LaneBool::PairLane(*lo, *hi),
        Op::Mask(MaskOp::FromBits, args) => match lowered_pair_ballot(m, args.as_slice()) {
            Some((lo_ok, hi_ok)) => LaneBool::PairLane(lo_ok, hi_ok),
            None => LaneBool::Word,
        },
        Op::Mask(op @ (MaskOp::And | MaskOp::Or | MaskOp::AndN2 | MaskOp::OrN2 | MaskOp::Xor), args)
            if args.as_slice().len() == 2 =>
        {
            LaneBool::Node(*op, args.as_slice())
        }
        Op::Mask(MaskOp::Not, args) if args.as_slice().len() == 1 => LaneBool::Node(MaskOp::Not, args.as_slice()),
        Op::Phi(_) if v.ty == Ty::Mask => LaneBool::Join,
        Op::Select { condition, yes, no } if v.ty == Ty::Mask => LaneBool::Select(*condition, *yes, *no),
        _ => LaneBool::Word,
    })
}

/// `LaneBit(mask)` is equal in both halves: its lane bools bottom out only in constants and shared conditions.
pub(super) fn lane_bool_shared(m: &Module, mask: ValueId, shared: impl Fn(ValueId) -> bool) -> bool {
    let mut seen = FxSet::default();
    let mut work = vec![mask];
    while let Some(x) = work.pop() {
        if !seen.insert(x) {
            continue;
        }
        match lane_bool(m, x) {
            Some(LaneBool::Const(_)) => {}
            Some(LaneBool::Lane(c)) if shared(c) => {}
            Some(LaneBool::PairLane(lo, hi)) if lo == hi && shared(lo) => {}
            Some(LaneBool::Node(_, args)) => work.extend_from_slice(args),
            Some(LaneBool::Select(c, y, n)) if shared(c) => work.extend([y, n]),
            _ => return false,
        }
    }
    true
}

/// `mask` removes at most helper lanes: pixel `EntryExec`, or `AndN2(x, Helpers)` over a mask holding every own lane.
fn helpers_only_removed(m: &Module, mask: ValueId) -> bool {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    match op(mask) {
        Some(Op::EntryExec) => true,
        Some(Op::Mask(MaskOp::AndN2, args)) => match *args.as_slice() {
            [x, h] => {
                matches!(op(h), Some(Op::Mask(MaskOp::Helpers, _)))
                    && (own_lane_set_if_present(m, x) || matches!(op(x), Some(Op::EntryExec)))
            }
            _ => false,
        },
        _ => false,
    }
}

/// A lane mask of `effect` that its predicate need not test; the emitter and trace both ask.
pub(in crate::v2) fn lanes_implied(m: &Module, effect: &Op, mask: ValueId) -> bool {
    if pure_read(effect) || own_lane_set_if_present(m, mask) {
        return true;
    }
    // Vulkan discards helper-invocation outputs, and helpers must run image reads that derive quad derivatives.
    (pixel_export(effect) || image_read(effect)) && m.stage == HwStage::Ps && helpers_only_removed(m, mask)
}

fn pixel_export(effect: &Op) -> bool {
    matches!(effect, Op::Io(io) if matches!(io.op, IoOp::Export { .. }))
}

/// A descriptor-bound image access that writes nothing.
fn image_read(effect: &Op) -> bool {
    matches!(
        effect,
        Op::Mem(a) if matches!(
            a.op,
            MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::GetLod | ImageOp::GetResinfo)
        )
    )
}

/// Lane masks and the value guard an effect's predicate must AND; wave-level effects ignore lane masks.
pub(in crate::v2) fn predicate_parts(m: &Module, value: ValueId) -> (Vec<ValueId>, Option<ValueId>) {
    let v = &m.values[value.index()];
    let (lanes, guard) = match &v.op {
        Op::Mem(a) => (a.lanes.0, a.guard),
        Op::Io(io) => (io.lanes.0, io.guard),
        _ => return (Vec::new(), None),
    };
    let mut masks = Vec::new();
    if !v.op.traits().wave_level {
        masks.extend([Some(lanes), v.guard.map(|g| g.0)].into_iter().flatten());
        masks.retain(|&x| !lanes_implied(m, &v.op, x));
    }
    (masks, guard)
}

pub(super) fn lowered_guard(m: &Module, guard: ValueId) -> Option<ValueId> {
    if matches!(m.values.get(guard.index()).map(|v| &v.op), Some(Op::Bits(b)) if *b != 0) {
        None
    } else {
        Some(guard)
    }
}

/// `name`, an `OpExtInstImport` literal string, is `GLSL.std.450`.
pub(super) fn glsl_import(name: &[u32]) -> bool {
    let bytes: Vec<u8> = name.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.split(|&b| b == 0).next() == Some(b"GLSL.std.450".as_slice()) && bytes.contains(&0)
}

/// Bytes an access touches (`data_ty` sizes stores and atomics), and the field mask of a sub-dword (8- or 16-bit) access.
pub(in crate::v2) fn access_extent(a: &MemAccess, data_ty: Option<Ty>) -> (u32, Option<u32>) {
    if a.flags.byte {
        return (1, Some(0xff));
    }
    let ty = match a.op {
        MemOp::Store | MemOp::Atomic { .. } => data_ty,
        _ => a.result,
    };
    let bits = ty.and_then(Ty::bits).unwrap_or(32);
    (bits.div_ceil(8).max(2), (bits == 16).then_some(0xffff))
}

/// Every descriptor `d` can be, through selects and descriptor phis (dead arms skipped, pending arms refused), satisfies `leaf`.
pub(in crate::v2) fn every_descriptor_leaf(m: &Module, d: ValueId, leaf: impl Fn(&ResourceProvenance) -> bool) -> bool {
    let mut seen = vec![d];
    let mut work = vec![d];
    while let Some(x) = work.pop() {
        let arms: Vec<ValueId> = match &m.values[x.index()].op {
            Op::Descriptor(p) if leaf(p) => continue,
            Op::Select { yes, no, .. } => vec![*yes, *no],
            Op::DescriptorPhi(arms) => {
                let mut bound = Vec::new();
                for (_, a) in arms {
                    match a {
                        DescriptorArm::Bound(b) => bound.push(*b),
                        DescriptorArm::Dead(_) => {}
                        DescriptorArm::Pending(_) => return false,
                    }
                }
                bound
            }
            _ => return false,
        };
        for a in arms {
            if !seen.contains(&a) {
                seen.push(a);
                work.push(a);
            }
        }
    }
    true
}

/// D3: a set-0 SSBO load `robustBufferAccess2` bounds without a guard diamond: unpaired, unformatted, at most
/// `D3_MAX_LOAD_WORDS` dwords, through a table or heap view (never a root buffer address); the emitter folds its predicate
/// into the sentinel select.
pub(in crate::v2) fn branchless_d3_load(m: &Module, robust_ssbo_loads: bool, step: &Step) -> bool {
    if !robust_ssbo_loads || step.lanes != Lanes::Native || step.action != Action::Load {
        return false;
    }
    let Op::Mem(a) = &m.values[step.value.index()].op else { return false };
    if a.op != MemOp::Load
        || !matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
        || a.flags.tfe
        || a.flags.lwe
        || a.flags.non_uniform
        || a.format.is_some()
        || !matches!(a.address, Address::Offset { .. })
    {
        return false;
    }
    let Some(d) = a.descriptor else { return false };
    m.values[d.index()].ty == Ty::Desc(DescKind::Buffer)
        && access_extent(a, None).0.div_ceil(4) <= D3_MAX_LOAD_WORDS
        && every_descriptor_leaf(m, d, |p| matches!(p, ResourceProvenance::Table { .. } | ResourceProvenance::Heap { .. }))
}

// Host-aware D3 check: accepts post-`lower_desc` `Address::BufferSlot` loads when `mem_plan` marks them `branchless_d3`.
pub(super) fn is_branchless_d3(
    m: &Module,
    robust_ssbo_loads: bool,
    branchless_d3: &FxSet<ValueId>,
    step: &Step,
) -> bool {
    if !robust_ssbo_loads || step.lanes != Lanes::Native || step.action != Action::Load {
        return false;
    }
    let Op::Mem(a) = &m.values[step.value.index()].op else { return false };
    if matches!(a.address, Address::BufferSlot { .. }) {
        return branchless_d3.contains(&step.value)
            && a.op == MemOp::Load
            && matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
            && !a.flags.tfe
            && !a.flags.lwe
            && !a.flags.non_uniform
            && a.format.is_none()
            && access_extent(a, None).0.div_ceil(4) <= D3_MAX_LOAD_WORDS;
    }
    branchless_d3_load(m, robust_ssbo_loads, step)
}
