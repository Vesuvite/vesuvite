mod cse;
mod hoist;
mod phi_cse;
mod pressure;
pub(super) mod uniformity;
#[cfg(test)]
pub(in crate::v2) mod tests;
#[cfg(test)]
mod tests_mem;
#[cfg(test)]
mod tests_pressure;
#[cfg(test)]
mod records_tests;
#[cfg(test)]
mod w21_tests;
#[cfg(test)]
mod w23_tests;

use super::{PostCtx, PostPinned};
#[cfg(test)]
use super::dom_children;
use crate::v2::certify::live_values;
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::contracts::{Phase, V2Error};
use crate::v2::host::{HostModule, HostRemap};
use crate::v2::ir::{Args, BoolOp, CmpOp, CvtOp, FpMode, FpOp, HostOp, IntOp, Op, Ty, ValueId};
use crate::v2::pass::PassSpec;
use pressure::{CfgInfo, PressureModel};

pub(in crate::v2) use self::pressure::PressureBudget;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::optional("post::hoist_cse", Phase::Wave);

pub(super) struct PinnedSet {
    base: PostPinned,
    foldable_phi: Vec<bool>,
}

impl PinnedSet {
    pub fn compute(host: &HostModule, ctx: &PostCtx<'_>) -> Self {
        let mut base = PostPinned::compute(host, ctx);
        let kept = base.kept_mut();
        for &k in host.mem_meta.mem_plan.keys() {
            if let Some(v) = host.module.values.get(k.index())
                && !matches!(v.op, Op::Mem(_))
                && let Some(slot) = kept.get_mut(k.index())
            {
                *slot = true;
            }
        }
        let mut foldable_phi = vec![false; host.module.values.len()];
        for (i, v) in host.module.values.iter().enumerate() {
            let id = ValueId(i as u32);
            if matches!(v.op, Op::Phi(_)) {
                if !kept[i] && v.guard.is_none() && v.ty != Ty::Effect && !super::guest_owned(host, ctx, id) {
                    foldable_phi[i] = true;
                }
                kept[i] = true;
            } else if matches!(
                v.op,
                Op::EntryEffect
                    | Op::EntryExec
                    | Op::Input(_)
                    | Op::Slot(_)
                    | Op::DescriptorPhi(_)
                    | Op::Refused(_)
            ) {
                kept[i] = true;
            }
        }
        Self { base, foldable_phi }
    }

    #[inline]
    pub fn is_value(&self, v: ValueId) -> bool {
        self.base.is_kept(v)
    }

    #[inline]
    pub fn is_foldable_phi(&self, v: ValueId) -> bool {
        self.foldable_phi.get(v.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_twin(&self, v: ValueId) -> bool {
        self.base.is_twin(v)
    }

    #[inline]
    pub fn is_block(&self, b: usize) -> bool {
        self.base.is_block(b)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum SmallIds {
    Inline([ValueId; 4], u8),
    Heap(Box<[ValueId]>),
}

impl SmallIds {
    #[inline]
    pub(super) fn from_mapped(parts: &[ValueId], mut f: impl FnMut(ValueId) -> ValueId) -> Self {
        if parts.len() <= 4 {
            let mut buf = [ValueId(0); 4];
            for (dst, &src) in buf.iter_mut().zip(parts) {
                *dst = f(src);
            }
            Self::Inline(buf, parts.len() as u8)
        } else {
            Self::Heap(parts.iter().map(|&p| f(p)).collect())
        }
    }

    #[inline]
    pub(super) fn from_slice(parts: &[ValueId]) -> Self {
        if parts.len() <= 4 {
            let mut buf = [ValueId(0); 4];
            buf[..parts.len()].copy_from_slice(parts);
            Self::Inline(buf, parts.len() as u8)
        } else {
            Self::Heap(parts.into())
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum PureKey {
    Bits(u64),
    Bitcast(ValueId),
    Extract(ValueId, u8),
    Compose(SmallIds),
    Select(ValueId, ValueId, ValueId),
    Int(IntOp, Args),
    Fp(FpOp, Args, FpMode),
    Cvt(CvtOp, Args, FpMode),
    AddConst(ValueId, u32),
    Host(HostOp),
}

pub(super) fn is_commutative_int(op: IntOp) -> bool {
    matches!(
        op,
        IntOp::Add
            | IntOp::Mul
            | IntOp::MulHi { .. }
            | IntOp::And
            | IntOp::Or
            | IntOp::Xor
            | IntOp::Nand
            | IntOp::Nor
            | IntOp::Xnor
            | IntOp::Min { .. }
            | IntOp::Max { .. }
            | IntOp::Cmp { op: CmpOp::Eq | CmpOp::Neq | CmpOp::Lg, .. }
    )
}

pub(super) fn canon_int(mut op: IntOp, mut args: Args, mut resolve: impl FnMut(ValueId) -> ValueId) -> (IntOp, Args) {
    for a in args.as_mut_slice() {
        *a = resolve(*a);
    }
    match op {
        IntOp::Cmp { op: CmpOp::Gt, signed } => {
            if let [a, b] = args.as_mut_slice() {
                std::mem::swap(a, b);
                op = IntOp::Cmp { op: CmpOp::Lt, signed };
            }
        }
        IntOp::Cmp { op: CmpOp::Ge, signed } => {
            if let [a, b] = args.as_mut_slice() {
                std::mem::swap(a, b);
                op = IntOp::Cmp { op: CmpOp::Le, signed };
            }
        }
        _ if is_commutative_int(op) => {
            if let [a, b] = args.as_mut_slice()
                && *b < *a
            {
                std::mem::swap(a, b);
            }
        }
        _ => {}
    }
    (op, args)
}

pub(super) fn canon_pure_host(h: HostOp, mut resolve: impl FnMut(ValueId) -> ValueId) -> Option<HostOp> {
    Some(match h {
        HostOp::PushWord { .. }
        | HostOp::HostBlockAddress { .. }
        | HostOp::TableWord { .. }
        | HostOp::SubgroupLocalId
        | HostOp::LaneExists { .. }
        | HostOp::LogicalIndex { .. }
        | HostOp::GuestLaneId { .. } => h,
        HostOp::SamplerHeapSlot { index } => HostOp::SamplerHeapSlot { index: resolve(index) },
        HostOp::BufferLen { slot, ro } => HostOp::BufferLen { slot: resolve(slot), ro },
        HostOp::BindHandle { slot, key } => HostOp::BindHandle { slot: resolve(slot), key },
        HostOp::ImageExtent { image, level } => HostOp::ImageExtent { image: resolve(image), level: resolve(level) },
        HostOp::ImageLevels { image } => HostOp::ImageLevels { image: resolve(image) },
        HostOp::RecordCount { bytes, stride } => HostOp::RecordCount { bytes: resolve(bytes), stride: resolve(stride) },
        HostOp::SlotDesc { slot, kind } => HostOp::SlotDesc { slot: resolve(slot), kind },
        HostOp::HeapWord { base, index, word } => HostOp::HeapWord { base: resolve(base), index: resolve(index), word },
        HostOp::Ftz32 { value, inline, pos_zero, nonneg } => {
            HostOp::Ftz32 { value: resolve(value), inline, pos_zero, nonneg }
        }
        HostOp::FpSignMod { value, abs, neg } => {
            HostOp::FpSignMod { value: resolve(value), abs, neg }
        }
        HostOp::Clamp01 { value, dx10, flush_subnorm } => {
            HostOp::Clamp01 { value: resolve(value), dx10, flush_subnorm }
        }
        HostOp::FpHelper { kind, mut args } => {
            for a in args.as_mut_slice() {
                *a = resolve(*a);
            }
            HostOp::FpHelper { kind, args }
        }
        HostOp::Dot2Helper { site, flush_half, a, b, acc } => HostOp::Dot2Helper {
            site,
            flush_half,
            a: resolve(a),
            b: resolve(b),
            acc: resolve(acc),
        },
        HostOp::BoolLogic { op, lhs, rhs } => {
            let mut l = resolve(lhs);
            let mut r = rhs.map(&mut resolve);
            if matches!(op, BoolOp::And | BoolOp::Or)
                && let Some(rv) = r.as_mut()
                && *rv < l
            {
                std::mem::swap(&mut l, rv);
            }
            HostOp::BoolLogic { op, lhs: l, rhs: r }
        }
        HostOp::LaneBit { mask, half } => HostOp::LaneBit { mask: resolve(mask), half },
        _ => return None,
    })
}

fn canon_fp(mut op: FpOp, mut args: Args, mode: FpMode, mut resolve: impl FnMut(ValueId) -> ValueId) -> (FpOp, Args) {
    for a in args.as_mut_slice() {
        *a = resolve(*a);
    }
    let plain_mods = mode.absolute == [false; 3] && mode.negate == [false; 3] && mode.negate_hi == [false; 3];
    if plain_mods {
        match op {
            FpOp::Cmp(CmpOp::Gt) => {
                if let [a, b] = args.as_mut_slice() {
                    std::mem::swap(a, b);
                    op = FpOp::Cmp(CmpOp::Lt);
                }
            }
            FpOp::Cmp(CmpOp::Ge) => {
                if let [a, b] = args.as_mut_slice() {
                    std::mem::swap(a, b);
                    op = FpOp::Cmp(CmpOp::Le);
                }
            }
            FpOp::Cmp(CmpOp::Ngt) => {
                if let [a, b] = args.as_mut_slice() {
                    std::mem::swap(a, b);
                    op = FpOp::Cmp(CmpOp::Nlt);
                }
            }
            FpOp::Cmp(CmpOp::Nge) => {
                if let [a, b] = args.as_mut_slice() {
                    std::mem::swap(a, b);
                    op = FpOp::Cmp(CmpOp::Nle);
                }
            }
            FpOp::Add | FpOp::Mul | FpOp::Min | FpOp::Max | FpOp::Cmp(CmpOp::Eq | CmpOp::Neq | CmpOp::Lg) => {
                if let [a, b] = args.as_mut_slice()
                    && *b < *a
                {
                    std::mem::swap(a, b);
                }
            }
            _ => {}
        }
    }
    (op, args)
}

pub(super) fn pure_key(op: &Op, mut resolve: impl FnMut(ValueId) -> ValueId) -> Option<PureKey> {
    Some(match op {
        Op::Bits(k) => PureKey::Bits(*k),
        Op::Bitcast(v) => PureKey::Bitcast(resolve(*v)),
        Op::Extract { value, index } => PureKey::Extract(resolve(*value), *index),
        Op::Compose(parts) => PureKey::Compose(SmallIds::from_mapped(parts, resolve)),
        Op::Select { condition, yes, no } => PureKey::Select(resolve(*condition), resolve(*yes), resolve(*no)),
        Op::Int(iop, args) => {
            let (iop, args) = canon_int(*iop, *args, resolve);
            PureKey::Int(iop, args)
        }
        Op::Fp(fop, args, mode) => {
            let (fop, args) = canon_fp(*fop, *args, *mode, resolve);
            PureKey::Fp(fop, args, *mode)
        }
        Op::Cvt(cop, args, mode) => {
            let mut a = *args;
            for x in a.as_mut_slice() {
                *x = resolve(*x);
            }
            PureKey::Cvt(*cop, a, *mode)
        }
        Op::Host(h) => PureKey::Host(canon_pure_host(*h, resolve)?),
        _ => return None,
    })
}

fn is_sweepable_pure(
    host: &HostModule,
    pinned: &PinnedSet,
    def_pos: &[(u32, u32)],
    id: ValueId,
    quad: bool,
) -> bool {
    let Some(&(b, _)) = def_pos.get(id.index()).filter(|&&(b, _)| b != u32::MAX) else {
        return false;
    };
    let b = b as usize;
    if pinned.is_block(b) || pinned.is_twin(id) {
        return false;
    }
    if pinned.is_foldable_phi(id) {
        return true;
    }
    if pinned.is_value(id) {
        return false;
    }
    let v = &host.module.values[id.index()];
    if v.guard.is_some() || v.ty == Ty::Effect {
        return false;
    }
    let t = v.op.traits();
    if t.effect.is_some()
        || t.volatile
        || t.collective
        || t.derivative
        || t.helper_sensitive
        || (quad && v.op.uses_quad_derivatives(host.module.stage))
    {
        return false;
    }
    match &v.op {
        Op::Bits(_)
        | Op::Bitcast(_)
        | Op::Extract { .. }
        | Op::Compose(_)
        | Op::Select { .. }
        | Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..) => true,
        Op::Host(h) => canon_pure_host(*h, |u| u).is_some(),
        _ => false,
    }
}

pub(super) fn mark_dead_pure_ops(
    host: &HostModule,
    ctx: &PostCtx<'_>,
    pinned: &PinnedSet,
    def_pos: &[(u32, u32)],
    dead: &mut [bool],
) {
    let m = &host.module;
    let n_vals = m.values.len();
    let quad = ctx.execution.quad_derivatives;
    let mut sweepable = vec![false; n_vals];
    let mut work: Vec<ValueId> = Vec::new();
    for (i, &is_dead) in dead.iter().enumerate() {
        if is_dead {
            continue;
        }
        let id = ValueId(i as u32);
        if super::guest_owned(host, ctx, id) || !is_sweepable_pure(host, pinned, def_pos, id, quad) {
            work.push(id);
        } else {
            sweepable[i] = true;
        }
    }
    for b in &m.blocks {
        work.push(b.exec.0);
        work.extend(b.terminator.edges().map(|e| e.exec.0));
        match b.terminator {
            Terminator::If { condition, .. } => work.push(condition),
            Terminator::Switch { selector, .. } => work.push(selector),
            _ => {}
        }
    }
    let paired = !host.half_origin.is_empty();
    let live = live_values(n_vals, work, |v, out| {
        host.for_each_inst_input(v, paired, |u| out.push(u));
    });
    for i in 0..n_vals {
        if sweepable[i] && !live[i] && !dead[i] {
            dead[i] = true;
        }
    }
}

pub(in crate::v2) fn run_with_dom(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    dom: &Dominance,
    children: &[Vec<usize>],
) -> Result<HostRemap, V2Error> {
    run_with_dom_and_budget(host, ctx, dom, children, PressureBudget::default())
}

pub(in crate::v2) fn run_with_dom_and_budget(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    dom: &Dominance,
    children: &[Vec<usize>],
    budget: PressureBudget,
) -> Result<HostRemap, V2Error> {
    let n_vals = host.module.values.len();
    let n_blocks = host.module.blocks.len();
    if n_blocks == 0 || !dom.reachable(host.module.entry.0) {
        return Ok(HostRemap::identity(n_vals, n_blocks));
    }
    let pinned = PinnedSet::compute(host, ctx);
    let cfg = CfgInfo::compute(&host.module, dom);
    let mut pressure = PressureModel::analyze(host, ctx, dom, &cfg);
    hoist::run(host, dom, &cfg, &pinned, &mut pressure, &budget);
    let post_remap = cse::run(host, ctx, dom, children, &cfg, &pinned, &mut pressure, &budget)?;
    if !post_remap.is_identity() {
        super::seal_mem_meta::refresh_live_word_masks(host);
        host.refresh_relaxed_views();
    }
    Ok(HostRemap::values_only(post_remap, n_blocks))
}
