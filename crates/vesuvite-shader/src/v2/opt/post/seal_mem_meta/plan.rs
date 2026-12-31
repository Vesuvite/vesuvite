use super::super::PostCtx;
use super::relaxed::RelaxedLoads;
use crate::v2::cfg::Terminator;
use crate::v2::contracts::{D3_MAX_LOAD_WORDS, WaveModel};
use crate::v2::host::{
    DescFlags, DescRepr, HostModule, MemEmitPlan, addressable_constants, fixed_byte, live_dwords, unshifted_load,
};
use crate::v2::ir::{
    Address, DescKind, EffectId, FxMap, FxSet, IntOp, MemAccess, MemOp, MemSpace, Module, Op,
    ResourceProvenance, Scalar, Ty, ValueId,
};
use crate::v2::schedule::{access_extent, every_descriptor_leaf, pair_shared};

pub(super) struct MemPlanCtx<'a> {
    pub host: &'a HostModule,
    pub ctx: &'a PostCtx<'a>,
    pub live: &'a [bool],
    pub read_only_buffers: bool,
    pub robust_ssbo_loads: bool,
    pub desc_repr: &'a [Option<DescRepr>],
    pub desc_flags: &'a [DescFlags],
}

pub(super) fn compute_mem_plan(p: &MemPlanCtx<'_>) -> FxMap<ValueId, MemEmitPlan> {
    let m = &p.host.module;
    let broadcast_loads = if p.ctx.route.barriers.visits.is_empty() {
        FxSet::default()
    } else {
        p.ctx.route.barriers.broadcast_loads(m)
    };
    let raw_word_masks = load_word_masks(m, p.live);
    let mut relaxed = RelaxedLoads::new(p.host, p.live);
    let rows_used = constant_rows_used(m, p.live, &raw_word_masks);
    let mut mem_plan = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Mem(a) = &v.op else { continue };
        let vid = ValueId(i as u32);
        let is_broadcast = broadcast_loads.contains(&vid);
        let is_native_lanes = p.host.model != WaveModel::LanePairs
            || is_broadcast
            || (v.op.traits().wave_level
                && p.ctx
                    .pairs()
                    .is_none_or(|pairs| pair_shared(pairs, &p.host.half_origin, vid)));
        let (bytes, sub) = access_extent(a, None);
        let dwords = bytes.div_ceil(4);
        let raw_mask = if is_native_lanes && !is_broadcast && a.op == MemOp::Load {
            raw_word_masks.get(&vid).copied()
        } else {
            None
        };
        let live_word_mask = raw_mask.unwrap_or(0);
        let raw_buf_load = a.op == MemOp::Load
            && matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
            && a.format.is_none();
        // The halves of a pair keep the descriptor: their loads are matched dword for dword. So does an elected lane's load.
        let one_load = if p.host.model == WaveModel::LanePairs {
            is_native_lanes && v.op.traits().wave_level && a.guard.is_none()
        } else {
            true
        };
        let by_address = one_load && !is_broadcast && raw_buf_load && addressable_constants(m, a);
        let ssbo_ro = raw_buf_load
            && !by_address
            && a.descriptor.is_some_and(|d| {
                m.values[d.index()].ty == Ty::Desc(DescKind::Buffer)
                    && p.desc_repr[d.index()] == Some(DescRepr::Slot)
                    && (p.read_only_buffers
                        || p.desc_flags[d.index()].contains(DescFlags::IMMUTABLE_CBV))
            });
        let relaxed_view = a
            .descriptor
            .filter(|d| !ssbo_ro && !by_address && p.desc_repr[d.index()] == Some(DescRepr::Slot))
            .and_then(|d| relaxed.admits(vid, a, d, p.desc_flags[d.index()]));
        let rba2_load = p.robust_ssbo_loads
            && !by_address
            && raw_buf_load
            && matches!(a.address, Address::Offset { .. })
            && dwords <= D3_MAX_LOAD_WORDS
            && a.descriptor.is_some_and(|d| {
                m.values[d.index()].ty == Ty::Desc(DescKind::Buffer)
                    && p.desc_repr[d.index()] == Some(DescRepr::Slot)
            });
        let branchless_d3 = rba2_load
            && is_native_lanes
            && !is_broadcast
            && !a.flags.tfe
            && !a.flags.lwe
            && !a.flags.non_uniform
            && a.descriptor.is_some_and(|d| {
                p.desc_flags[d.index()].contains(DescFlags::UNIFORM_SLOT)
                    && every_descriptor_leaf(m, d, |prov| {
                        matches!(
                            prov,
                            ResourceProvenance::Table { .. } | ResourceProvenance::Heap { .. }
                        )
                    })
            });
        // Relies on `cbv_ssbo_range` (vesuvite-gpu-vk) refusing views off 16 bytes: NVIDIA zeroes all of a `vec4` that crosses a view's end.
        let rows = (rba2_load || by_address)
            && is_native_lanes
            && !a.flags.tfe
            && !a.flags.lwe
            && fixed_dwords(m, a, live_word_mask).is_some_and(|dwords| {
                dwords.iter().any(|d| rows_used.get(&(a.descriptor, d >> 2)).is_some_and(|used| used.count_ones() >= 2))
            });
        let wide_width = if raw_buf_load
            && !by_address
            && is_native_lanes
            && sub.is_none()
            && dwords >= 2
            && raw_mask.is_none()
            && let Address::Offset { index, offset, soffset, constant } = a.address
            && let Some(d) = a.descriptor
            && m.values[d.index()].ty == Ty::Desc(DescKind::Buffer)
        {
            let aligned_ok = match p.desc_repr[d.index()] {
                Some(DescRepr::Bda) => index.is_none(),
                Some(DescRepr::Slot) => {
                    p.robust_ssbo_loads
                        && dwords <= D3_MAX_LOAD_WORDS
                        && index.is_none()
                        && !a.flags.tfe
                        && !a.flags.lwe
                        && unshifted_load(m, a)
                }
                None => false,
            };
            if aligned_ok {
                let align = byte_offset_align(m, offset, soffset, constant);
                [4u8, 2]
                    .into_iter()
                    .find(|&w| dwords % u32::from(w) == 0 && align >= 4 * u32::from(w))
                    .unwrap_or(0)
            } else {
                0
            }
        } else {
            0
        };
        let already_guarded = p
            .host
            .mem_meta
            .mem_plan
            .get(&vid)
            .is_some_and(|plan| plan.already_guarded);
        mem_plan.insert(
            vid,
            MemEmitPlan {
                ssbo_ro,
                relaxed_view,
                rba2_load,
                branchless_d3,
                wide_width,
                rows,
                live_word_mask,
                already_guarded,
                by_address,
            },
        );
    }
    mem_plan
}

pub(super) fn refresh_live_word_masks(
    m: &Module,
    live: &[bool],
    mem_plan: &mut FxMap<ValueId, MemEmitPlan>,
) {
    if !mem_plan.values().any(|p| p.live_word_mask != 0) {
        return;
    }
    let raw_word_masks = load_word_masks(m, live);
    for (&vid, plan) in mem_plan.iter_mut() {
        if plan.live_word_mask != 0 {
            plan.live_word_mask = raw_word_masks.get(&vid).copied().unwrap_or(0);
        }
    }
}

/// The dwords of its view a constant-buffer load at a fixed offset uses.
fn fixed_dwords(m: &Module, a: &MemAccess, live_word_mask: u32) -> Option<Vec<u32>> {
    fixed_byte(m, a).map(|byte| live_dwords(a, live_word_mask, byte).collect())
}

/// The dwords of each constant buffer's `vec4`s the live loads use together: fetching a whole one for a single dword costs more than the dword.
fn constant_rows_used(m: &Module, live: &[bool], masks: &FxMap<ValueId, u32>) -> FxMap<(Option<ValueId>, u32), u8> {
    let mut used = FxMap::default();
    for (i, v) in m.values.iter().enumerate().filter(|&(i, _)| live[i]) {
        let Op::Mem(a) = &v.op else { continue };
        let mask = masks.get(&ValueId(i as u32)).copied().unwrap_or(0);
        for d in fixed_dwords(m, a, mask).into_iter().flatten() {
            *used.entry((a.descriptor, d >> 2)).or_default() |= 1u8 << (d & 3);
        }
    }
    used
}

fn load_word_masks(m: &Module, live: &[bool]) -> FxMap<ValueId, u32> {
    let mut words: FxMap<ValueId, (Scalar, u8, u32, u32)> = FxMap::default();
    for (i, x) in m.values.iter().enumerate() {
        let Op::Mem(a) = &x.op else { continue };
        let Some(Ty::V(s, n)) = a.result else { continue };
        let f = &a.flags;
        if a.op != MemOp::Load
            || f.byte
            || f.glc
            || f.dlc
            || f.tfe
            || f.lwe
            || !matches!(s.bits(), 16 | 32 | 64)
        {
            continue;
        }
        let dwords = (s.bits() * u32::from(n)).div_ceil(32);
        if (2..=32).contains(&dwords) {
            words.insert(ValueId(i as u32), (s, n, dwords, 0));
        }
    }
    if words.is_empty() {
        return FxMap::default();
    }
    // The candidate load each live projection reads, by projection, and the loads some other use reads whole.
    let mut loaded: Vec<Option<ValueId>> = vec![None; m.values.len()];
    for (i, x) in m.values.iter().enumerate() {
        if let Op::Loaded(EffectId(e)) = x.op
            && live[i]
            && words.contains_key(&e)
        {
            loaded[i] = Some(e);
        }
    }
    let mut poisoned = vec![false; m.values.len()];
    let mut poison = |x: ValueId| {
        if let Some(e) = loaded[x.index()] {
            poisoned[e.index()] = true;
        }
    };
    for (i, x) in m.values.iter().enumerate() {
        if !live[i] {
            continue;
        }
        if let Op::Extract { value, index } = x.op
            && let Some(e) = loaded[value.index()]
        {
            let (s, n, _, mask) = words.get_mut(&e).expect("a candidate load");
            if index >= *n {
                poison(value);
            } else {
                let k = u32::from(index);
                *mask |= match s.bits() {
                    16 => 1 << (k / 2),
                    32 => 1 << k,
                    _ => 3 << (2 * k),
                };
            }
        } else {
            x.op.for_each_operand(&mut poison);
        }
        if let Some(g) = x.guard {
            poison(g.0);
        }
    }
    for b in &m.blocks {
        poison(b.exec.0);
        if let Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } =
            &b.terminator
        {
            poison(*c);
        }
        for e in b.terminator.edges() {
            poison(e.exec.0);
        }
    }
    words
        .into_iter()
        .filter(|(e, (.., dwords, mask))| !poisoned[e.index()] && *mask != u32::MAX >> (32 - dwords))
        .map(|(e, (.., mask))| (e, mask))
        .collect()
}

fn const_align(c: u32) -> u32 {
    1 << c.trailing_zeros().min(4)
}

fn u32_align(m: &Module, v: ValueId, depth: u8) -> u32 {
    let val = &m.values[v.index()];
    if depth == 0 || val.ty != Ty::U32 {
        return 1;
    }
    let a = |x: ValueId| u32_align(m, x, depth - 1);
    match &val.op {
        Op::Bits(b) => u32::try_from(*b).map_or(1, const_align),
        Op::Bitcast(src) if m.values[src.index()].ty == Ty::U32 => a(*src),
        Op::Select { yes, no, .. } => a(*yes).min(a(*no)),
        Op::Phi(arms) => arms.iter().map(|&(_, x)| a(x)).min().unwrap_or(1),
        Op::Int(op, args) => match (op, args.as_slice()) {
            (IntOp::Add | IntOp::Sub | IntOp::Or, &[x, y]) => a(x).min(a(y)),
            (IntOp::Mul | IntOp::Mul24 { signed: false }, &[x, y]) => (a(x) * a(y)).min(16),
            (IntOp::Mad24 { signed: false }, &[x, y, z]) => ((a(x) * a(y)).min(16)).min(a(z)),
            (IntOp::And, &[x, y]) => a(x).max(a(y)),
            (IntOp::Shl, &[x, s]) => match m.values[s.index()].op {
                Op::Bits(k) if m.values[s.index()].ty == Ty::U32 => (a(x) << (k & 31).min(4)).min(16),
                _ => a(x),
            },
            _ => 1,
        },
        _ => 1,
    }
}

fn byte_offset_align(
    m: &Module,
    offset: Option<ValueId>,
    soffset: Option<ValueId>,
    constant: i32,
) -> u32 {
    [offset, soffset]
        .into_iter()
        .flatten()
        .map(|v| u32_align(m, v, 8))
        .fold(const_align(constant as u32), u32::min)
}
