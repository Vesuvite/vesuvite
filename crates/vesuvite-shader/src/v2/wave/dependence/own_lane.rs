use super::*;

/// A graphics half is a legal RDNA2 wave whose lanes 32..63 never launched (quads land in waves arbitrarily), so mask reads stay local.
pub(super) fn host_wave(m: &Module, mode: Mode) -> bool {
    mode == Mode::Halves && !compute(m.stage) && m.guest == Width::W64
}

#[derive(Clone, Copy)]
pub(super) enum HostReadKind {
    Unlaunched,
    Pinned { pin: PinnedRead, covered: bool },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn own_reach_cached(
    m: &Module,
    mode: Mode,
    reach: &[Reach],
    first: &[bool],
    pure_skip: &[bool],
    read_info: &FxMap<usize, HostReadKind>,
    writes: &BufferWrites,
    halves: Option<&mut HalfClasses>,
    id: ValueId,
) -> Reach {
    use Reach::*;
    let v = &m.values[id.index()];
    let r = |x: &ValueId| reach.get(x.index()).copied().unwrap_or(Wave);
    let join = |xs: &[ValueId]| xs.iter().map(r).max().unwrap_or(Uniform);
    let lane = |x: Reach| x.max(Lane);
    let whole = if m.guest == Width::W64 { Wave } else { Half };
    let collapse = |x: Reach| if x == Uniform { Uniform } else { whole };
    let host_wave = host_wave(m, mode);
    let one_subgroup = mode == Mode::Halves && low_half_only(m);
    let local = |x: Reach| host_wave && x <= Half;
    let reduce = |x: Reach| {
        if one_subgroup || local(x) {
            Uniform
        } else {
            collapse(x)
        }
    };
    let at_least = |x: Reach, group: Reach| if x == Uniform { Lane } else { x.max(group) };
    let guard = v.guard.map_or(Uniform, |g| r(&g.0));
    let own = match &v.op {
        Op::EntryEffect | Op::Bits(_) => Uniform,
        Op::Slot(_) | Op::Refused(_) => Wave,
        Op::EntryExec => Lane,
        Op::Input(Input::UserSgpr(_)) => Uniform,
        Op::Input(Input::Attribute { .. }) => Lane,
        Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_)) => Uniform,
        Op::Sys(SysValue::WaveInGroup) if mode == Mode::Halves => Uniform,
        Op::Sys(_) => Lane,
        Op::Phi(_)
        | Op::DescriptorPhi(_)
        | Op::Select { .. }
        | Op::Compose(_)
        | Op::Extract { .. }
        | Op::Bitcast(_)
        | Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..)
        | Op::DescWord { .. }
        | Op::Descriptor(_) => {
            let mut joined = Uniform;
            v.op.for_each_operand(|x| joined = joined.max(r(&x)));
            joined
        }
        Op::Loaded(e) => r(&e.0),
        Op::Mask(op, a) => {
            let a = a.as_slice();
            match op {
                MaskOp::Launch | MaskOp::Helpers => Lane,
                MaskOp::LaneBit | MaskOp::Ballot | MaskOp::FromBits => lane(join(a)),
                MaskOp::Wqm => {
                    let x = join(a);
                    if x == Uniform { Uniform } else { x.max(Quad) }
                }
                MaskOp::Any if pure_skip.get(id.index()).copied().unwrap_or(false) => Uniform,
                MaskOp::Any
                | MaskOp::Count
                | MaskOp::FindLsb
                | MaskOp::ToBits
                | MaskOp::Half { .. } => reduce(join(a)),
                MaskOp::Mbcnt { high } => {
                    let mask = a.first().map_or(Wave, r);
                    let rest = lane(join(a.get(1..).unwrap_or(&[])));
                    if mask == Uniform || one_subgroup || local(mask) {
                        rest
                    } else if *high && m.guest == Width::W64 && mode == Mode::Halves {
                        rest.max(mask).max(Half)
                    } else {
                        rest.max(whole)
                    }
                }
                _ => join(a),
            }
        }
        Op::Lane(op, a) => {
            let a = a.as_slice();
            // One collective hands out one lane's value; an index that differs by lane still picks a value for each.
            let picked = |x: Reach| if a.get(1).map_or(Wave, r) == Uniform { x } else { lane(x) };
            match op {
                LaneOp::ReadFirst => reduce(join(a)),
                LaneOp::Read if first[id.index()] => picked(reduce(join(a))),
                LaneOp::Read if host_wave => match read_info.get(&id.index()).copied() {
                    Some(HostReadKind::Unlaunched) => Uniform,
                    Some(HostReadKind::Pinned { pin, covered }) => {
                        if halves.is_some_and(|h| pinned(h, pin) == Uniform) {
                            join(a.get(1..).unwrap_or(&[]))
                        } else if covered {
                            picked(reduce(join(a)))
                        } else if m.stage != HwStage::Ps && v.guard.is_none() && a.get(1).map_or(Wave, r) == Uniform {
                            reduce(join(a))
                        } else {
                            let value = a.first().map_or(Wave, r);
                            if value == Uniform {
                                join(a)
                            } else if one_subgroup {
                                join(a.get(1..).unwrap_or(&[]))
                            } else {
                                whole
                            }
                        }
                    }
                    None => {
                        if m.stage != HwStage::Ps && v.guard.is_none() && a.get(1).map_or(Wave, r) == Uniform {
                            reduce(join(a))
                        } else {
                            let value = a.first().map_or(Wave, r);
                            if value == Uniform {
                                join(a)
                            } else if one_subgroup {
                                join(a.get(1..).unwrap_or(&[]))
                            } else {
                                whole
                            }
                        }
                    }
                },
                LaneOp::Read => {
                    let value = a.first().map_or(Wave, r);
                    if value == Uniform {
                        join(a)
                    } else if one_subgroup {
                        join(a.get(1..).unwrap_or(&[]))
                    } else {
                        whole
                    }
                }
                LaneOp::Write => lane(join(a)),
                LaneOp::Dpp { ctrl, .. } => {
                    let group = if matches!(ctrl, DppCtrl::Quad(_)) { Quad } else { Row };
                    at_least(join(a), group)
                }
                LaneOp::Swizzle(pattern) => {
                    let group = if pattern & 0x8000 != 0 { Quad } else { Half };
                    at_least(join(a), group)
                }
                LaneOp::Permlane16 { cross, .. } => at_least(join(a), if *cross { Half } else { Row }),
                LaneOp::Bpermute if a.first().is_some_and(|&x| row_local_address(m, x)) => at_least(join(a), Row),
                LaneOp::Bpermute | LaneOp::Permute => whole,
            }
        }
        Op::Mem(a) => {
            let mut x = Uniform;
            for_each_addressing(a, |u| x = x.max(r(&u)));
            let one_word = a.op != MemOp::Load || stable_load(m, a, writes);
            if matches!(a.space, MemSpace::Scalar | MemSpace::CodeConst) && one_word {
                x
            } else {
                lane(x)
            }
        }
        Op::Io(io) => match io.op {
            IoOp::VertexFetch { .. } => Lane,
            _ => Uniform,
        },
        Op::Host(HostOp::SubgroupAny { exec }) => {
            if pure_skip.get(id.index()).copied().unwrap_or(false) {
                Uniform
            } else {
                reduce(r(exec))
            }
        }
        Op::Host(HostOp::WorkgroupBarrier { .. }) => Uniform,
        Op::Host(_) => whole,
    };
    own.max(if guard == Uniform { Uniform } else { guard.max(Lane) })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn own_reach(
    m: &Module,
    mode: Mode,
    reach: &[Reach],
    first: &[bool],
    pure_skip: &[bool],
    kills: &Demotions,
    halves: &mut HalfClasses,
    id: ValueId,
) -> Reach {
    let mut read_info = FxMap::default();
    if host_wave(m, mode) && !first[id.index()] && matches!(m.values[id.index()].op, Op::Lane(LaneOp::Read, _)) {
        if unlaunched_read(m, id).is_some() {
            read_info.insert(id.index(), HostReadKind::Unlaunched);
        } else if let Some(pin) = pinned_read(m, id) {
            let covered = covered_read_with(m, id, pin, kills);
            read_info.insert(id.index(), HostReadKind::Pinned { pin, covered });
        }
    }
    own_reach_cached(m, mode, reach, first, pure_skip, &read_info, halves.writes, Some(halves), id)
}

/// The guest's own lane index: `mbcnt` of every lane, as the lifter builds it.
pub(in crate::v2) fn own_lane(m: &Module, id: ValueId) -> bool {
    own_lane_under(m, id, None)
}

pub(super) fn own_lane_under(m: &Module, id: ValueId, access_lanes: Option<ValueId>) -> bool {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let peel = |mut x: ValueId| -> ValueId {
        for _ in 0..8 {
            match op(x) {
                Some(Op::Bitcast(inner)) => x = *inner,
                Some(Op::Select { condition, yes, no }) if access_lanes.is_some() => {
                    let root = access_lanes.unwrap();
                    match op(*condition) {
                        Some(Op::Mask(MaskOp::LaneBit, a))
                            if a.as_slice().first().is_some_and(|&mk| mask_sub(m, root, mk)) =>
                        {
                            x = *yes;
                        }
                        Some(Op::Int(IntOp::Not, a))
                            if m.values[condition.index()].ty == Ty::BOOL
                                && a.as_slice().first().is_some_and(|&c| {
                                    matches!(op(c), Some(Op::Mask(MaskOp::LaneBit, b))
                                        if b.as_slice().first().is_some_and(|&mk| mask_sub(m, root, mk)))
                                }) =>
                        {
                            x = *no;
                        }
                        _ => break,
                    }
                }
                _ => break,
            }
        }
        x
    };
    let lo_mask = u64::from(u32::MAX);
    let hi_mask = u64::from(u32::MAX) << 32;
    let is_bits = |x: ValueId, need: u64| matches!(op(x), Some(Op::Bits(k)) if (*k & need) == need);
    let lo = |x: ValueId| {
        let x = peel(x);
        matches!(op(x), Some(Op::Mask(MaskOp::Mbcnt { high: false }, a))
            if matches!(a.as_slice(), [k, z] if is_bits(*k, lo_mask) && op(*z) == Some(&Op::Bits(0))))
    };
    let id = peel(id);
    match (m.guest, op(id)) {
        (Width::W64, Some(Op::Mask(MaskOp::Mbcnt { high: true }, a))) => {
            matches!(a.as_slice(), [k, l] if is_bits(*k, hi_mask) && lo(*l))
        }
        (Width::W32, _) => lo(id),
        _ => false,
    }
}

/// A `ds_bpermute` byte address `((lane & !7) | (x & 7)) << 2`: every lane reads inside its own 8-lane group.
pub(super) fn row_local_address(m: &Module, addr: ValueId) -> bool {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let bits = |x: ValueId| match op(x) {
        Some(Op::Bits(c)) => Some(*c),
        _ => None,
    };
    let pair = |x: ValueId, int: IntOp| match op(x) {
        Some(Op::Int(o, a)) if *o == int => match *a.as_slice() {
            [p, q] => Some((p, q)),
            _ => None,
        },
        _ => None,
    };
    let masked = |x: ValueId, keep: u64| {
        pair(x, IntOp::And).and_then(|(p, q)| match (bits(p), bits(q)) {
            (_, Some(k)) if k == keep => Some(p),
            (Some(k), _) if k == keep => Some(q),
            _ => None,
        })
    };
    let Some((from, two)) = pair(addr, IntOp::Shl) else {
        return false;
    };
    let Some((x, y)) = pair(from, IntOp::Or) else {
        return false;
    };
    let base = |b: ValueId| masked(b, u64::from(!7u32)).is_some_and(|l| own_lane(m, l));
    bits(two) == Some(2)
        && ((base(x) && masked(y, 7).is_some()) || (base(y) && masked(x, 7).is_some()))
}

pub(super) fn own_varying(m: &Module, mode: Mode, varying: &[bool], writes: &BufferWrites, id: ValueId) -> bool {
    let v = &m.values[id.index()];
    let varies = |x: ValueId| varying.get(x.index()).copied().unwrap_or(true);
    v.guard.is_some()
        || match &v.op {
            Op::EntryEffect | Op::Bits(_) | Op::Input(Input::UserSgpr(_)) => false,
            Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_)) => false,
            Op::Sys(SysValue::WaveInGroup) => mode == Mode::Agnostic,
            Op::Mem(a) if a.space == MemSpace::Scalar || pure_read(&v.op) => {
                let mut any = a.op == MemOp::Load && !stable_load(m, a, writes);
                for_each_addressing(a, |u| any |= varies(u));
                any
            }
            Op::Io(io) => !matches!(io.op, IoOp::Barrier { .. } | IoOp::GsAllocReq { .. }),
            Op::Loaded(e) => varies(e.0),
            // Every lane reads at its own copy of the lane index.
            Op::Lane(LaneOp::Read, a) => a.as_slice().get(1).is_none_or(|&at| varies(at)),
            op if wave_scalar(op) => false,
            Op::Mask(..) | Op::Lane(..) | Op::Mem(_) | Op::Sys(_) | Op::Input(_) => true,
            Op::EntryExec | Op::Slot(_) => true,
            op => op.operands().any(varies),
        }
}

/// Values a side effect or branch reads, transitively.
pub(in crate::v2) fn observed(m: &Module) -> Vec<bool> {
    use crate::v2::certify::{Effects, Roots, live_values};
    let roots = Roots { reachable: false, execs: false, effects: Effects::Volatile };
    // Effects read their lane set and data, never their `after` chain or pass-through operands.
    live_values(m.values.len(), roots.of(m), |id, out| {
        let v = &m.values[id.index()];
        match &v.op {
            Op::Mem(a) => out.push(a.lanes.0),
            Op::Io(io) => out.push(io.lanes.0),
            _ => {}
        }
        append_data_operands(&v.op, out);
        out.extend(v.guard.map(|g| g.0));
    })
}

